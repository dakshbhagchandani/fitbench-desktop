import base64
import binascii
import json
import re
import secrets
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


MAX_MESSAGE_BYTES = 16 * 1024 * 1024
ROOM_PATTERN = re.compile(r"^[A-Za-z0-9_-]{20,64}$")


def _b64encode(value):
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value):
    try:
        return base64.b64decode(
            value + "=" * (-len(value) % 4), altchars=b"-_", validate=True
        )
    except (ValueError, TypeError, binascii.Error) as error:
        raise ValueError("Invalid collaboration invite.") from error


def _derive(key, room_id, purpose):
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=room_id.encode("ascii"),
        info=f"fitbench-collaboration-v1:{purpose}".encode("ascii"),
    ).derive(key)


@dataclass(frozen=True)
class Invite:
    endpoint: str
    room_id: str
    key: bytes = field(repr=False)
    auth_token: bytes = field(repr=False)
    host_public_key: bytes
    host_private_key: Ed25519PrivateKey | None = field(default=None, repr=False, compare=False)


def create_invite(relay_url):
    parsed = urlsplit(relay_url.strip())
    if parsed.scheme not in ("wss", "ws") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Enter a relay URL starting with wss://.")
    if parsed.scheme != "wss" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Internet collaboration requires a secure wss:// relay.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Enter only the relay address, without a path or extra parameters.")
    try:
        parsed.port
    except ValueError as error:
        raise ValueError("The relay URL has an invalid port.") from error

    room_id = secrets.token_urlsafe(18)
    key = secrets.token_bytes(32)
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    auth_token = _derive(key, room_id, "relay-auth")
    endpoint = f"{parsed.scheme}://{parsed.netloc}/room/{room_id}/{_b64encode(public_key)}"
    invite = f"{endpoint}#{_b64encode(key)}"
    return Invite(endpoint, room_id, key, auth_token, public_key, private_key), invite


def parse_invite(invite_code):
    try:
        parsed = urlsplit(invite_code.strip())
    except (AttributeError, ValueError) as error:
        raise ValueError("That invite code is invalid or incomplete.") from error
    if parsed.scheme == "ws" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Internet collaboration requires a secure wss:// invite.")
    try:
        path = parsed.path.split("/")
        if (
            parsed.scheme not in ("wss", "ws")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or len(path) != 4
            or path[0] != ""
            or path[1] != "room"
        ):
            raise ValueError
        room_id, public_key_text = path[2], path[3]
        if not ROOM_PATTERN.fullmatch(room_id):
            raise ValueError
        key, public_key = _b64decode(parsed.fragment), _b64decode(public_key_text)
        if len(key) != 32 or len(public_key) != 32:
            raise ValueError
    except (ValueError, TypeError) as error:
        raise ValueError("That invite code is invalid or incomplete.") from error
    endpoint = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return Invite(endpoint, room_id, key, _derive(key, room_id, "relay-auth"), public_key)


def encrypt_message(invite, message):
    plaintext = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    nonce = secrets.token_bytes(12)
    ciphertext = AESGCM(_derive(invite.key, invite.room_id, "messages")).encrypt(
        nonce, plaintext, invite.room_id.encode("ascii")
    )
    packet = json.dumps(
        {"version": 1, "nonce": _b64encode(nonce), "ciphertext": _b64encode(ciphertext)},
        separators=(",", ":"),
    )
    if len(packet.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ValueError("This shared update is too large to send (16 MB maximum).")
    return packet


def decrypt_message(invite, packet):
    if not isinstance(packet, str) or len(packet.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ValueError("Invalid or oversized collaboration message.")
    try:
        envelope = json.loads(packet)
        if envelope.get("version") != 1:
            raise ValueError("Unsupported collaboration message version.")
        nonce = _b64decode(envelope["nonce"])
        ciphertext = _b64decode(envelope["ciphertext"])
        plaintext = AESGCM(_derive(invite.key, invite.room_id, "messages")).decrypt(
            nonce, ciphertext, invite.room_id.encode("ascii")
        )
        message = json.loads(plaintext)
    except (KeyError, TypeError, json.JSONDecodeError, ValueError, InvalidTag) as error:
        raise ValueError("Could not verify an encrypted collaboration message.") from error
    if not isinstance(message, dict):
        raise ValueError("Invalid collaboration message.")
    return message


def sign_session_end(private_key, room_id):
    return _b64encode(private_key.sign(f"fitbench-end-session-v1:{room_id}".encode("ascii")))


def verify_session_end(public_key, room_id, signature):
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            _b64decode(signature), f"fitbench-end-session-v1:{room_id}".encode("ascii")
        )
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False
