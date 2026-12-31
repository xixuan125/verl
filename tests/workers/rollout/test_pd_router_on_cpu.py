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
"""CPU tests for the optional PD decode-router client in ``rollout.router``."""

import asyncio
import types
import unittest
from unittest.mock import AsyncMock, patch

from verl.workers.rollout.router import PDDecodeRouterClient


class TestPDDecodeRouterClient(unittest.TestCase):
    def _make_client(self, router):
        return PDDecodeRouterClient(
            router,
            acquire_fields=("prompt_ids", "reservation_id"),
            release_fields=("reservation_id",),
            peer_ids={"d1"},
        )

    def test_disabled_scope_directly_runs_original_method(self):
        class ServerWithoutClient:
            @PDDecodeRouterClient.dispatch_scope
            async def dispatch(self):
                return "native", PDDecodeRouterClient._active_reservation.get(None)

        class Server:
            @PDDecodeRouterClient.dispatch_scope
            async def dispatch(self):
                return "native", PDDecodeRouterClient._active_reservation.get(None)

        for client in (None, types.SimpleNamespace(active=False)):
            with self.subTest(client=client):
                Server._pd_router_client = client
                self.assertEqual(asyncio.run(Server().dispatch()), ("native", None))
        self.assertEqual(asyncio.run(ServerWithoutClient().dispatch()), ("native", None))

    def test_client_reserves_before_prefill_and_releases_after_decode(self):
        async def scenario():
            decode = AsyncMock(return_value="decoded")
            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode))
            acquire = AsyncMock(return_value=("d1", peer))
            release = AsyncMock()
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=acquire),
                release_server=types.SimpleNamespace(remote=release),
            )
            client = self._make_client(router)

            class Server:
                _pd_router_client = client

                @PDDecodeRouterClient.dispatch_scope
                async def dispatch(self):
                    peer = await client.acquire("session", [1, 2])
                    return await peer.generate.remote("payload")

            self.assertEqual(await Server().dispatch(), "decoded")
            acquire.assert_awaited_once()
            reservation_id = acquire.await_args.kwargs["reservation_id"]
            self.assertEqual(len(reservation_id), 32)
            self.assertEqual(
                acquire.await_args.kwargs,
                {"request_id": "session", "prompt_ids": [1, 2], "reservation_id": reservation_id},
            )
            release.assert_awaited_once_with(server_id="d1", reservation_id=reservation_id)
            decode.assert_awaited_once_with("payload")

        asyncio.run(scenario())

    def test_acquire_failure_and_unknown_server_return_none(self):
        async def run_case(failure):
            decode_peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=AsyncMock()))
            if failure == "acquire_error":
                acquire = AsyncMock(side_effect=RuntimeError("router down"))
            else:
                acquire = AsyncMock(return_value=("unknown", decode_peer))
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=acquire),
                release_server=types.SimpleNamespace(remote=AsyncMock()),
            )
            client = self._make_client(router)

            class Server:
                _pd_router_client = client

                @PDDecodeRouterClient.dispatch_scope
                async def dispatch(self):
                    return await client.acquire("session", [1])

            self.assertIsNone(await Server().dispatch())
            self.assertFalse(client.active)

        for failure in ("acquire_error", "unknown_server"):
            with self.subTest(failure=failure):
                asyncio.run(run_case(failure))

    def test_cancellation_keeps_reservation_until_remote_decode_settles(self):
        async def scenario():
            gate = asyncio.Event()
            decode_started = asyncio.Event()

            async def decode_remote(*args, **kwargs):
                decode_started.set()
                await gate.wait()
                return "decoded"

            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode_remote))
            release = AsyncMock()
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=release),
            )
            client = self._make_client(router)

            class Server:
                _pd_router_client = client

                @PDDecodeRouterClient.dispatch_scope
                async def dispatch(self):
                    peer = await client.acquire("session", [1])
                    return await peer.generate.remote()

            task = asyncio.create_task(Server().dispatch())
            await decode_started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.assert_not_awaited()
            self.assertEqual(len(client._cleanup_tasks), 1)
            gate.set()
            await asyncio.gather(*tuple(client._cleanup_tasks))
            release.assert_awaited_once()

        asyncio.run(scenario())

    def test_unexpected_cleanup_error_does_not_mask_dispatch_result(self):
        async def scenario():
            decode = AsyncMock(return_value="decoded")
            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode))
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=AsyncMock()),
            )
            client = self._make_client(router)
            client.release = AsyncMock(side_effect=RuntimeError("cleanup bug"))

            class Server:
                _pd_router_client = client

                @PDDecodeRouterClient.dispatch_scope
                async def dispatch(self):
                    peer = await client.acquire("session", [1])
                    return await peer.generate.remote()

            self.assertEqual(await Server().dispatch(), "decoded")

        asyncio.run(scenario())

    def test_clear_or_release_failure_disables_router_without_raising(self):
        async def scenario():
            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=AsyncMock(return_value="decoded")))
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("release failed"))),
                clear_sticky_cache=types.SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("clear failed"))),
            )
            client = self._make_client(router)

            class Server:
                _pd_router_client = client

                @PDDecodeRouterClient.dispatch_scope
                async def dispatch(self):
                    peer = await client.acquire("session", [1])
                    return await peer.generate.remote()

            self.assertEqual(await Server().dispatch(), "decoded")
            self.assertFalse(client.active)
            self.assertIsNone(await client.acquire("session", [1]))

            client._router = router
            await client.clear_cache()
            self.assertFalse(client.active)

        asyncio.run(scenario())


class TestCreatePDDecodeRouterClient(unittest.TestCase):
    def test_factory_reuses_existing_router_factory_and_protocol(self):
        async def scenario():
            peers = [
                types.SimpleNamespace(get_server_address=types.SimpleNamespace(remote=AsyncMock(return_value=address)))
                for address in [("::1", 8001), ("10.0.0.2", 8002)]
            ]
            config = types.SimpleNamespace(
                custom={"pd_decode_router_enabled": True, "pd_decode_router_config_path": "/router.yaml"},
                full_determinism=True,
            )
            actor = types.SimpleNamespace(
                require_acquire_fields=types.SimpleNamespace(
                    remote=AsyncMock(return_value=["prompt_ids", "reservation_id"])
                ),
                require_release_fields=types.SimpleNamespace(remote=AsyncMock(return_value=["reservation_id"])),
            )
            servers = {"http://[::1]:8001": peers[0], "http://10.0.0.2:8002": peers[1]}
            with (
                patch("verl.workers.rollout.router.get_device_name", return_value="npu"),
                patch("verl.workers.rollout.router.load_router_config", return_value={"router_class": "test.Router"}),
                patch("verl.workers.rollout.router.get_router_handle", return_value=actor) as factory,
            ):
                client = await PDDecodeRouterClient.create(peers, config)
            factory.assert_called_once_with(
                servers,
                router_config={"router_class": "test.Router"},
                full_determinism=True,
            )
            self.assertTrue(client.active)
            self.assertEqual(client._acquire_fields, ("prompt_ids", "reservation_id"))
            self.assertEqual(client._release_fields, ("reservation_id",))
            self.assertEqual(client._peer_ids, set(servers))
            actor.require_acquire_fields.remote.assert_awaited_once_with()
            actor.require_release_fields.remote.assert_awaited_once_with()

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
