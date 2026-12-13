import asyncio
import json
import unittest
from dataclasses import replace

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

import relay_server
from collab_protocol import (
    _b64encode,
    create_invite,
    decrypt_message,
    encrypt_message,
    parse_invite,
    sign_session_end,
    verify_session_end,
)


class CollaborationProtocolTests(unittest.TestCase):
    def test_invite_keeps_encryption_key_in_fragment_and_round_trips(self):
        host, code = create_invite("wss://relay.example.test")
        guest = parse_invite(code)

        self.assertNotIn("#", host.endpoint)
        self.assertIn("#", code)
        self.assertEqual(guest.endpoint, host.endpoint)
        self.assertEqual(guest.key, host.key)
        self.assertEqual(guest.auth_token, host.auth_token)
        self.assertIsNone(guest.host_private_key)

    def test_payload_is_encrypted_authenticated_and_room_bound(self):
        host, _ = create_invite("wss://relay.example.test")
        message = {"type": "comment", "text": "private laboratory data"}
        packet = encrypt_message(host, message)

        self.assertNotIn(message["text"], packet)
        self.assertEqual(decrypt_message(host, packet), message)
        wrong_key = replace(host, key=b"x" * 32)
        with self.assertRaisesRegex(ValueError, "verify"):
            decrypt_message(wrong_key, packet)

    def test_only_host_can_sign_session_end(self):
        host, code = create_invite("wss://relay.example.test")
        guest = parse_invite(code)
        signature = sign_session_end(host.host_private_key, host.room_id)

        self.assertTrue(verify_session_end(guest.host_public_key, host.room_id, signature))
        self.assertFalse(verify_session_end(guest.host_public_key, host.room_id, "invalid"))

    def test_internet_invites_require_secure_websocket_transport(self):
        with self.assertRaisesRegex(ValueError, "secure wss"):
            create_invite("ws://relay.example.test")
        with self.assertRaisesRegex(ValueError, "secure wss"):
            parse_invite("ws://relay.example.test/room/" + "a" * 24 + "/" + "b" * 43 + "#" + "c" * 43)


class RelayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_peers_exchange_ciphertext_and_host_can_end_room(self):
        async with serve(
            relay_server.handler,
            "127.0.0.1",
            0,
            process_request=relay_server.process_request,
            max_size=relay_server.MAX_MESSAGE_BYTES,
            max_queue=16,
            compression=None,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            invite, _ = create_invite(f"ws://127.0.0.1:{port}")
            auth = json.dumps({
                "type": "authenticate",
                "token": _b64encode(invite.auth_token),
                "host_key": _b64encode(invite.host_public_key),
            })
            async with connect(invite.endpoint) as host:
                await host.send(auth)
                async with connect(invite.endpoint) as guest:
                    await guest.send(auth)
                    packet = encrypt_message(invite, {
                        "type": "comment", "text": "encrypted note",
                    })
                    await guest.send(packet)
                    self.assertEqual(await asyncio.wait_for(host.recv(), 2), packet)
                    self.assertNotIn("encrypted note", packet)

                    signature = sign_session_end(invite.host_private_key, invite.room_id)
                    await host.send(json.dumps({"type": "end_session", "signature": signature}))
                    control = json.loads(await asyncio.wait_for(guest.recv(), 2))
                    self.assertEqual(control["type"], "session_ended")
                    self.assertTrue(verify_session_end(
                        invite.host_public_key, invite.room_id, control["signature"]
                    ))
                    with self.assertRaises(ConnectionClosed):
                        await asyncio.wait_for(guest.recv(), 2)
            async with connect(invite.endpoint) as revoked:
                await revoked.send(auth)
                with self.assertRaises(ConnectionClosed) as raised:
                    await asyncio.wait_for(revoked.recv(), 2)
                self.assertEqual(raised.exception.rcvd.code, 4403)

    async def test_relay_rejects_wrong_auth_token(self):
        async with serve(
            relay_server.handler,
            "127.0.0.1",
            0,
            max_size=relay_server.MAX_MESSAGE_BYTES,
            max_queue=16,
            compression=None,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            invite, _ = create_invite(f"ws://127.0.0.1:{port}")
            auth = json.dumps({
                "type": "authenticate",
                "token": _b64encode(b"x" * 32),
                "host_key": _b64encode(invite.host_public_key),
            })
            async with connect(invite.endpoint) as host:
                await host.send(json.dumps({
                    "type": "authenticate",
                    "token": _b64encode(invite.auth_token),
                    "host_key": _b64encode(invite.host_public_key),
                }))
                async with connect(invite.endpoint) as guest:
                    await guest.send(auth)
                    with self.assertRaises(ConnectionClosed) as raised:
                        await asyncio.wait_for(guest.recv(), 2)
                    self.assertEqual(raised.exception.rcvd.code, 4401)

    async def test_relay_rejects_unencrypted_application_frames(self):
        async with serve(
            relay_server.handler,
            "127.0.0.1",
            0,
            max_size=relay_server.MAX_MESSAGE_BYTES,
            max_queue=16,
            compression=None,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            invite, _ = create_invite(f"ws://127.0.0.1:{port}")
            async with connect(invite.endpoint) as client:
                await client.send(json.dumps({
                    "type": "authenticate",
                    "token": _b64encode(invite.auth_token),
                    "host_key": _b64encode(invite.host_public_key),
                }))
                await client.send(json.dumps({
                    "type": "comment", "text": "must not pass through the relay",
                }))
                with self.assertRaises(ConnectionClosed) as raised:
                    await asyncio.wait_for(client.recv(), 2)
                self.assertEqual(raised.exception.rcvd.code, 4400)


if __name__ == "__main__":
    unittest.main()
