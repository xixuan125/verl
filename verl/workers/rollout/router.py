# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import functools
import logging
import os
import random
import uuid
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

import ray
from cachetools import LRUCache
from omegaconf import OmegaConf

from verl.utils.distributed.device import get_device_name
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.utils.misc.import_utils import load_class_from_fqn, resolve_config_path

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTING_CACHE_SIZE = 10000


class RequestLoadBalancer(Protocol):
    """Protocol for rollout inference load balancers.

    All strategies must satisfy this interface via structural subtyping.
    """

    def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:
        """Acquire a server for the given request.

        Args:
            request_id: Request identifier for sticky session routing.
            **extra: Keyword fields declared via :meth:`require_acquire_fields`
                (e.g. ``prompt_ids`` for content-aware routing). Only the
                declared fields are serialized into this RPC.

        Returns:
            A ``(server_id, actor_handle)`` tuple.

        Raises:
            RuntimeError: If no servers are available in the pool.
        """
        ...

    def require_acquire_fields(self) -> list[str]:
        """``generate()`` kwargs this router consumes at acquire time; only
        these are serialized into the ``acquire_server`` RPC (e.g.
        ``["prompt_ids"]``; ``[]`` if routing on ``request_id`` alone)."""
        ...

    def require_release_fields(self) -> list[str]:
        """Identity fields this router consumes at release time (currently
        only ``"request_id"``); ``[]`` if counting by ``server_id`` alone."""
        ...

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes.

        Args:
            server_id: Identifier of the server to release.
            request_id: Request identifier. Content-aware balancers that need
                the prompt length at release time look it up by this id from
                their own acquire-time bookkeeping, so the full token list is
                not re-serialized over RPC.
        """
        ...

    def add_servers(self, servers: dict[str, Any]) -> None:
        """Bulk-add servers to the load balancer pool.

        Args:
            servers: Mapping from ``server_id`` to ``actor_handle``.
        """
        ...

    def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the load balancer pool.

        Args:
            server_ids: List of server identifiers to remove.
        """
        ...

    def get_all_servers(self) -> list[str]:
        """List all active server IDs.

        Returns:
            List of server identifier strings.
        """
        ...

    def get_status(self) -> dict:
        """Return current load balancer state for debugging.

        Returns:
            A dictionary with ``servers``, ``total_inflight``,
            and ``active_servers`` keys.
        """
        ...

    def clear_sticky_cache(self) -> dict:
        """Clear sticky-session state to force request redistribution.

        Called by trainers on training/rollout phase switches and by
        fully-async rebalancing, so all strategies (plugins included)
        must implement it.

        Returns:
            A diagnostics dict, conventionally with ``cleared_entries``
            and ``server_loads`` keys.
        """
        ...

    def get_total_inflight(self) -> int:
        """Return the total in-flight requests across registered servers.

        Polled by fully-async drain/rebalance loops to wait for the
        pool to quiesce.
        """
        ...


class GlobalRequestLoadBalancer:
    """Global sticky-session + in-flight load balancer shared by all AgentLoopWorkers.

    When a sticky session points to a removed server, the cache entry is
    automatically invalidated and a new server is selected.

    This is a plain Python class (not a Ray actor). It is embedded in the
    LLMServerManager actor (:func:`create_embedded_load_balancer`) or
    actorized standalone (:func:`get_router_handle`, teacher models).
    Subclasses may override :meth:`acquire_server` to take full control of routing.

    Key features:
    - **Atomic acquire**: ``acquire_server()`` returns ``(server_id, handle)``
    - **Sticky Session**: Uses LRUCache to map request_id → server_id, ensuring
      multi-turn conversations route to the same server.
    - **Least-loaded Selection**: When no sticky session exists, selects the
      server with the fewest in-flight requests.
    - **Deterministic Routing**: When ``full_determinism=True``, routes every
      request by ``hash(request_id) % len(servers)`` over the full pool so the
      same request always routes to the same replica across runs.
    - **Dynamic Server Management**: Supports add/remove servers at runtime
      for hybrid scaling.
    """

    def __init__(
        self,
        servers: dict[str, ray.actor.ActorHandle],
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
    ):
        # Allow empty initial servers: in dynamic-resource-scheduling mode all
        # replicas are hybrid and will be registered later via add_servers().

        self._servers: dict[str, ray.actor.ActorHandle] = dict(servers)
        self._inflight_requests: dict[str, int] = {sid: 0 for sid in servers}
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)
        self._full_determinism = full_determinism

    def acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:
        """Acquire a server for the given request (sticky + least-loaded).

        Args:
            request_id: Request identifier for sticky session routing.

        Returns:
            A tuple of ``(server_id, actor_handle)`` in a single atomic call.
        """
        # Try sticky session first
        if request_id in self._request_id_to_server:
            server_id = self._request_id_to_server[request_id]
            # Check if server is still in the active pool
            if server_id in self._inflight_requests:
                self._inflight_requests[server_id] += 1
                return server_id, self._servers[server_id]
            # Server was removed, clear stale cache entry and re-select
            del self._request_id_to_server[request_id]

        # Select new server (least-loaded among available)
        if not self._inflight_requests:
            raise RuntimeError("No available servers in load balancer")

        if self._full_determinism:
            # Full-hash routing: same request_id always lands on the same replica
            # across runs. Least-loaded selection depends on async arrival timing,
            # which varies run-to-run, so it is bypassed entirely here.
            server_id = list(self._servers)[hash(request_id) % len(self._servers)]
        else:
            min_count = min(self._inflight_requests.values())
            candidates = [sid for sid, count in self._inflight_requests.items() if count == min_count]
            server_id = random.choice(candidates)
        self._request_id_to_server[request_id] = server_id
        self._inflight_requests[server_id] += 1
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes.

        ``request_id`` is accepted for signature parity with content-aware
        balancers (which look up the prompt length from their own
        acquire-time bookkeeping); this balancer tracks request counts only
        and ignores it.
        """
        if server_id not in self._inflight_requests:
            return
        if self._inflight_requests[server_id] > 0:
            self._inflight_requests[server_id] -= 1

    def require_acquire_fields(self) -> list[str]:
        """Sticky + least-inflight routing keys on ``request_id`` alone."""
        return []

    def require_release_fields(self) -> list[str]:
        """Counts by ``server_id``; no identity needed at release."""
        return []

    def add_servers(self, servers: dict[str, ray.actor.ActorHandle]) -> None:
        """Atomically add multiple servers to the load balancer pool.

        This is more efficient than calling :meth:`add_server` in a loop
        because it performs a single bulk update on the internal state.

        Args:
            servers: Dict mapping server_id → actor_handle for all servers
                to register.
        """
        for sid, handle in servers.items():
            self._inflight_requests[sid] = 0
            self._servers[sid] = handle
        logger.info(f"[GlobalLoadBalancer] added {len(servers)} servers")

    def remove_servers(self, server_ids: list[str]) -> None:
        """Atomically remove multiple servers from the load balancer pool.

        More efficient than calling :meth:`remove_server` in a loop.

        Args:
            server_ids: List of server identifiers to remove.
        """
        for sid in server_ids:
            self._inflight_requests.pop(sid, None)
            self._servers.pop(sid, None)
        logger.info(f"[GlobalLoadBalancer] removed {len(server_ids)} servers")

    def get_inflight_count(self, server_id: str) -> int:
        """Get number of in-flight requests for a server."""
        return self._inflight_requests.get(server_id, 0)

    def get_all_servers(self) -> list[str]:
        """Get list of all active server IDs."""
        return list(self._inflight_requests.keys())

    def clear_sticky_cache(self) -> dict:
        """Clear the sticky-session cache to force request redistribution.

        After clearing, all subsequent ``acquire_server()`` calls will select
        the least-loaded server (based on ``_inflight_requests``), which
        naturally balances load across all active replicas — including newly
        added ones with zero in-flight requests.

        Returns:
            A dict with ``cleared_entries`` (number of cache entries dropped)
            and ``server_loads`` (current per-server inflight counts for
            diagnostics).
        """
        cleared = len(self._request_id_to_server)
        self._request_id_to_server.clear()
        logger.info(
            f"[GlobalLoadBalancer] Sticky cache cleared: {cleared} entries dropped. "
            f"Server loads: {dict(self._inflight_requests)}"
        )
        return {
            "cleared_entries": cleared,
            "server_loads": dict(self._inflight_requests),
        }

    def get_status(self) -> dict:
        """Return current load balancer state for debugging."""
        return {
            "servers": dict(self._inflight_requests),
            "total_inflight": sum(self._inflight_requests.values()),
            "active_servers": len(self._inflight_requests),
            "registered_handles": list(self._servers.keys()),
        }

    def get_total_inflight(self) -> int:
        """Return the sum of in-flight requests across all currently registered servers."""
        return sum(self._inflight_requests.values())


def _resolve_load_balancer_spec(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
    router_config: dict | None = None,
) -> tuple[type, tuple[tuple, dict]]:
    """Resolve the load-balancer strategy and its constructor call.

    Precedence: ``load_balancer_cls`` (programmatic injection) > YAML plugin >
    the default strategy. The plugin comes either from ``router_config_path``
    (read here) or from ``router_config``, the same file already loaded by the
    caller. Returns ``(cls, (args, kwargs))`` for the ``servers`` pool;
    :func:`get_router_handle` launches it as an actor,
    :func:`create_embedded_load_balancer` instantiates it in-process.
    """
    if router_config is None and router_config_path and load_balancer_cls is None:
        router_config = load_router_config(router_config_path)

    if router_config is not None and load_balancer_cls is None:
        router_class = router_config.get("router_class", None)
        if not router_class:
            raise ValueError(
                "External router YAML must contain 'router_class'. "
                "Example: router_class: uni_agent.llm_router.KvcAwareRouter"
            )
        cls = _resolve_router_class(router_class)
        logger.info(
            "Creating plugin load balancer from YAML: class=%s, servers=%d, config=%s",
            router_class,
            len(servers),
            router_config,
        )
        # Plugin constructors take the whole loaded dict: (servers, yaml_config).
        return cls, ((servers, router_config), {})

    # Programmatic injection overrides the config-selected strategy: the YAML is
    # not even read. Warn so the mismatch doesn't fail silently.
    if load_balancer_cls is not None and (router_config is not None or router_config_path):
        source = f"router_config_path={router_config_path!r}" if router_config_path else "a loaded router config"
        logger.warning(
            "Both %s and load_balancer_cls=%s are set; the YAML plugin is ignored in favor of the injected subclass.",
            source,
            getattr(load_balancer_cls, "__name__", load_balancer_cls),
        )
    cls = load_balancer_cls or GlobalRequestLoadBalancer
    kwargs = dict(servers=servers, max_cache_size=DEFAULT_ROUTING_CACHE_SIZE)
    # The default GlobalRequestLoadBalancer honors the full_determinism flag
    # in acquire_server. A custom subclass overrides acquire_server and takes
    # full control of routing, so the flag is not forwarded to it.
    if cls is GlobalRequestLoadBalancer:
        kwargs["full_determinism"] = full_determinism
    return cls, ((), kwargs)


def load_router_config(router_config_path: str | None) -> dict | None:
    """Load a router YAML config into a plain dict, or return ``None`` when no path is set.

    The path is resolved against the working directory of the calling process,
    so callers that run in a driver process (e.g. the ``LLMServerManager``
    factory) load the file themselves and hand the dict to code that runs
    elsewhere. Hydra ``defaults`` blocks are rejected: inline the referenced
    configs or compose them inside the router plugin's constructor.
    """
    if not router_config_path:
        return None

    full_path = resolve_config_path(router_config_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Router config file not found: {full_path}")

    cfg = OmegaConf.load(full_path)
    if "defaults" in cfg:
        raise ValueError(
            f"Router config {full_path} uses a Hydra 'defaults' block, which is not "
            "supported. Inline the referenced configs or compose them inside the "
            "router plugin's constructor."
        )
    return OmegaConf.to_container(cfg, resolve=True)


def _resolve_router_class(router_class: str) -> type:
    """Validate and import a load-balancer class from an FQN string.

    Raises:
        TypeError: If the resolved object is not callable.
    """
    cls = load_class_from_fqn(router_class, "load balancer class")
    if not callable(cls):
        raise TypeError(
            f"'{router_class}' is not callable (type: {type(cls).__name__}). Expected a load balancer class."
        )
    return cls


def get_router_handle(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
    router_config: dict | None = None,
) -> Any:
    """Create a standalone load-balancer actor from router configuration.

    Teacher models and tests host routing outside the LLMServerManager; the
    rollout manager embeds its balancer via :func:`create_embedded_load_balancer`.

    Args:
        servers: ``{server_address: actor_handle}`` mapping.
        router_config_path: Optional external router YAML path. When set, a
            user-defined plugin is loaded; otherwise the default sticky-session
            + least-inflight strategy is used.
        full_determinism: Rollout-level ``rollout.full_determinism`` flag,
            forwarded to strategies that support deterministic routing.
        load_balancer_cls: Optional subclass of the default strategy's load
            balancer. Takes precedence over the config-selected strategy; not
            applicable to the YAML plugin.
        router_config: Preloaded YAML config taking precedence over the path.
    """
    cls, (args, kwargs) = _resolve_load_balancer_spec(
        servers=servers,
        router_config_path=router_config_path,
        router_config=router_config,
        full_determinism=full_determinism,
        load_balancer_cls=load_balancer_cls,
    )
    ray_cls = cls if isinstance(cls, ray.actor.ActorClass) else ray.remote(cls)
    return ray_cls.remote(*args, **kwargs)


def create_embedded_load_balancer(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
    router_config: dict | None = None,
) -> Any:
    """Create a plain (non-actor) load balancer for embedding inside a host actor.

    The LLMServerManager embeds the balancer and exposes its surface as its
    own RPC methods, so the manager's own pool updates become in-process
    calls. The strategy must be a plain class: a Ray actor class can only be
    launched as a separate actor, not embedded.

    Args:
        router_config_path: Optional external router YAML path, read in this process.
        router_config: The same config already loaded by the caller with
            :func:`load_router_config`. Used instead of reading the path again,
            which matters when the caller's working directory is the one the
            relative path is written against.
    """
    cls, (args, kwargs) = _resolve_load_balancer_spec(
        servers=servers,
        router_config_path=router_config_path,
        full_determinism=full_determinism,
        load_balancer_cls=load_balancer_cls,
        router_config=router_config,
    )
    if isinstance(cls, ray.actor.ActorClass):
        raise TypeError(
            f"{cls!r} is a Ray actor class; an embedded load balancer must be "
            "a plain class — the LLMServerManager actor is the host process. "
            "Remove @ray.remote from the plugin class and export it as a plain class: "
            "since the load balancer is embedded in the LLMServerManager actor, a plugin "
            "is instantiated in that actor instead of being launched as an actor of its own."
        )
    return cls(*args, **kwargs)


class PDDecodeRouterClient:
    """Reservation-aware client for the optional PD decode router actor."""

    @dataclass
    class _Reservation:
        client: Any
        router: Any
        routing_key: str
        reservation_id: str
        release_fields: dict[str, str]
        acquire_task: Any = None
        server_id: str | None = None
        peer: Any = None
        decode_task: Any = None
        cleanup_scheduled: bool = False

        def as_decode_peer(self) -> Any:
            async def remote(*args: Any, **kwargs: Any) -> Any:
                self.decode_task = asyncio.ensure_future(self.peer.generate.remote(*args, **kwargs))
                return await asyncio.shield(self.decode_task)

            return SimpleNamespace(generate=SimpleNamespace(remote=remote))

    _active_reservation: ContextVar[Any] = ContextVar("pd_decode_router_reservation")

    def __init__(
        self,
        router: Any,
        acquire_fields: Sequence[str],
        release_fields: Sequence[str],
        peer_ids: set[str],
    ) -> None:
        self._router = router
        self._acquire_fields = tuple(acquire_fields)
        self._release_fields = tuple(release_fields)
        self._peer_ids = set(peer_ids)
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()

    @property
    def active(self) -> bool:
        return self._router is not None

    @staticmethod
    def dispatch_scope(method):
        """Ensure the reservation owned by this dispatch is released and preserve cancellation."""

        @functools.wraps(method)
        async def wrapped(server, *args, **kwargs):
            client = getattr(server, "_pd_router_client", None)
            if client is None or not client.active:
                return await method(server, *args, **kwargs)

            reservation_var = PDDecodeRouterClient._active_reservation
            token = reservation_var.set(None)
            cancelled = None
            try:
                return await method(server, *args, **kwargs)
            except asyncio.CancelledError as exc:
                cancelled = exc
            finally:
                reservation = reservation_var.get()
                reservation_var.reset(token)
                if reservation is not None:
                    cleanup = asyncio.create_task(reservation.client.release(reservation))
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError as exc:
                            cancelled = cancelled or exc
                        except Exception:
                            logger.warning("PD decode router dispatch cleanup failed", exc_info=True)
                            break
            if cancelled is not None:
                raise cancelled

        return wrapped

    @classmethod
    async def create(cls, decode_peers: Sequence[Any], config: Any) -> "PDDecodeRouterClient | None":
        """Initialize optional NPU routing, leaving native selection in place when unavailable."""
        custom = config.custom or {}
        if not custom.get("pd_decode_router_enabled", False):
            return None
        router_config_path = custom.get("pd_decode_router_config_path")
        if not router_config_path:
            return None
        if get_device_name() != "npu":
            logger.warning("PD decode router is only supported on NPU; keeping native round-robin")
            return None

        try:
            router_config = load_router_config(router_config_path)
            if router_config.get("selector_class") == "round_robin":
                return None
            decode_addresses = await asyncio.gather(
                *[decode_peer.get_server_address.remote() for decode_peer in decode_peers]
            )
            decode_peer_ids = [
                f"http://[{host}]:{port}" if is_valid_ipv6_address(host) else f"http://{host}:{port}"
                for host, port in decode_addresses
            ]
            servers = dict(zip(decode_peer_ids, decode_peers, strict=True))
            router = get_router_handle(
                servers,
                router_config=router_config,
                full_determinism=getattr(config, "full_determinism", False),
            )
            acquire_fields, release_fields = await asyncio.gather(
                router.require_acquire_fields.remote(),
                router.require_release_fields.remote(),
            )
            client = cls(
                router,
                acquire_fields=acquire_fields,
                release_fields=release_fields,
                peer_ids=set(servers),
            )
        except Exception as exc:
            logger.warning(
                "PD decode router config %r failed to initialize; keeping native round-robin: %s",
                router_config_path,
                exc,
            )
            return None

        logger.info(
            "PD decode router actor enabled: config=%s (decode_candidates=%d)",
            router_config_path,
            len(decode_peers),
        )
        return client

    async def acquire(self, routing_key: str, prompt_ids: list[int]) -> Any:
        """Reserve a routed decode peer before prefill, or return None for native selection."""
        router = self._router
        if router is None:
            return None

        reservation_id = uuid.uuid4().hex
        reservation = self._Reservation(
            client=self,
            router=router,
            routing_key=routing_key,
            reservation_id=reservation_id,
            release_fields={"reservation_id": reservation_id},
        )
        acquire_fields = {
            "prompt_ids": list(prompt_ids),
            "reservation_id": reservation_id,
        }
        try:
            reservation.acquire_task = asyncio.ensure_future(
                router.acquire_server.remote(
                    request_id=routing_key,
                    **{name: value for name, value in acquire_fields.items() if name in self._acquire_fields},
                )
            )
            self._active_reservation.set(reservation)
            server_id, peer = await asyncio.shield(reservation.acquire_task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._router = None
            logger.warning("PD decode router acquire failed (%s); switching this P to native round-robin.", exc)
            return None

        reservation.server_id = server_id
        if server_id not in self._peer_ids:
            self._router = None
            logger.warning(
                "Decode router returned unknown server %r; switching this P to native round-robin.",
                server_id,
            )
            return None

        reservation.peer = peer
        return reservation.as_decode_peer()

    async def release(self, reservation: _Reservation) -> None:
        """Release the exact reservation; keep it until an already-running remote decode settles."""
        server_id = reservation.server_id
        if server_id is None:
            acquire = reservation.acquire_task
            if acquire is None:
                return
            try:
                server_id, _ = await acquire
            except (Exception, asyncio.CancelledError):
                return
            reservation.server_id = server_id

        decode_task = reservation.decode_task
        if decode_task is not None and not decode_task.done():
            if not reservation.cleanup_scheduled:
                reservation.cleanup_scheduled = True
                cleanup = asyncio.create_task(self.release(reservation))
                self._cleanup_tasks.add(cleanup)
                cleanup.add_done_callback(self._cleanup_tasks.discard)
                return
            try:
                await decode_task
            except (Exception, asyncio.CancelledError):
                pass

        try:
            await reservation.router.release_server.remote(server_id=server_id, **reservation.release_fields)
        except Exception as exc:
            self._router = None
            logger.warning("PD decode router release failed (%s); switching this P to round-robin.", exc)

    async def clear_cache(self) -> None:
        """Reset selector affinity, disabling the optional router if its RPC fails."""
        router = self._router
        if router is None:
            return
        try:
            await router.clear_sticky_cache.remote()
        except Exception as exc:
            self._router = None
            logger.warning(
                "PD decode router cache clear failed (%s); switching new requests to native round-robin.",
                exc,
            )
