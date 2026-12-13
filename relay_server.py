import asyncio
import hmac
import json
import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from collab_protocol import MAX_MESSAGE_BYTES, _b64decode


ROOM_PATH = re.compile(r"^/room/([A-Za-z0-9_-]{20,64})/([A-Za-z0-9_-]{43})$")
MAX_PEERS_PER_ROOM = 8
MAX_ACTIVE_ROOMS = 2000
REVOKED_ROOM_TTL = 24 * 60 * 60


@dataclass
class Room:
    auth_token: bytes
    host_key: bytes
    peers: set = field(default_factory=set)


rooms = {}
revoked_rooms = {}
rooms_lock = asyncio.Lock()


def process_request(connection: ServerConnection, request):
    if urlsplit(request.path).path == "/healthz":
        return Response(200, "OK", Headers({"Content-Type": "text/plain"}), b"ok\n")
    return None


async def handler(websocket: ServerConnection):
    match = ROOM_PATH.fullmatch(urlsplit(websocket.request.path).path)
    if not match:
        await websocket.close(4404, "Unknown relay path")
        return
    room_id, host_key_text = match.groups()
    try:
        host_key = _b64decode(host_key_text)
        if len(host_key) != 32:
            raise ValueError
        auth_packet = await asyncio.wait_for(websocket.recv(), timeout=10)
        if not isinstance(auth_packet, str) or len(auth_packet) > 1024:
            raise ValueError
        auth = json.loads(auth_packet)
        if not isinstance(auth, dict):
            raise ValueError
        auth_token = _b64decode(auth["token"])
        presented_host_key = _b64decode(auth["host_key"])
        if (
            auth.get("type") != "authenticate"
            or len(auth_token) != 32
            or presented_host_key != host_key
        ):
            raise ValueError
    except (asyncio.TimeoutError, AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        await websocket.close(4401, "Authentication failed")
        return

    async with rooms_lock:
        now = time.time()
        for expired_id, expires_at in list(revoked_rooms.items()):
            if expires_at <= now:
                revoked_rooms.pop(expired_id, None)
        if room_id in revoked_rooms:
            await websocket.close(4403, "This invite has been revoked")
            return
        room = rooms.get(room_id)
        if room is None:
            if len(rooms) >= MAX_ACTIVE_ROOMS:
                await websocket.close(4429, "Relay is full")
                return
            room = Room(auth_token, host_key)
            rooms[room_id] = room
        elif not hmac.compare_digest(room.auth_token, auth_token) or room.host_key != host_key:
            await websocket.close(4401, "Authentication failed")
            return
        if len(room.peers) >= MAX_PEERS_PER_ROOM:
            await websocket.close(4429, "Room is full")
            return
        room.peers.add(websocket)

    rate_window = time.monotonic()
    message_count = 0
    try:
        async for message in websocket:
            if not isinstance(message, str) or len(message.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await websocket.close(4400, "Message too large")
                break
            now = time.monotonic()
            if now - rate_window >= 60:
                rate_window, message_count = now, 0
            message_count += 1
            if message_count > 600:
                await websocket.close(4429, "Message rate limit exceeded")
                break
            try:
                candidate = json.loads(message)
                if not isinstance(candidate, dict):
                    raise ValueError
            except (json.JSONDecodeError, ValueError):
                await websocket.close(4400, "Invalid message envelope")
                break
            control = candidate if candidate.get("type") == "end_session" else None
            if control is not None:
                try:
                    Ed25519PublicKey.from_public_bytes(room.host_key).verify(
                        _b64decode(control["signature"]),
                        f"fitbench-end-session-v1:{room_id}".encode("ascii"),
                    )
                except (InvalidSignature, KeyError, TypeError, ValueError):
                    await websocket.close(4403, "Invalid host signature")
                    break
                async with rooms_lock:
                    revoked_rooms[room_id] = time.time() + REVOKED_ROOM_TTL
                control = {"type": "session_ended", "signature": control["signature"]}
                await asyncio.gather(
                    *(peer.send(json.dumps(control)) for peer in tuple(room.peers)),
                    return_exceptions=True,
                )
                await asyncio.gather(
                    *(peer.close(4000, "Session ended by host") for peer in tuple(room.peers)),
                    return_exceptions=True,
                )
                break
            try:
                if (
                    set(candidate) != {"version", "nonce", "ciphertext"}
                    or candidate["version"] != 1
                    or len(_b64decode(candidate["nonce"])) != 12
                    or len(_b64decode(candidate["ciphertext"])) < 16
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                await websocket.close(4400, "Encrypted message required")
                break
            await asyncio.gather(
                *(peer.send(message) for peer in tuple(room.peers) if peer is not websocket),
                return_exceptions=True,
            )
    except ConnectionClosed:
        pass
    finally:
        async with rooms_lock:
            room.peers.discard(websocket)
            if not room.peers:
                rooms.pop(room_id, None)


async def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "10000"))
    async with serve(
        handler,
        host,
        port,
        process_request=process_request,
        max_size=MAX_MESSAGE_BYTES,
        max_queue=16,
        compression=None,
        ping_interval=20,
        ping_timeout=20,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
