from collections import deque
import json
import threading

from PySide6 import QtCore
from websockets.sync.client import connect

from collab_protocol import (
    MAX_MESSAGE_BYTES,
    _b64encode,
    decrypt_message,
    encrypt_message,
    sign_session_end,
    verify_session_end,
)


class RelayClient(QtCore.QThread):
    message_received = QtCore.Signal(dict)
    status_changed = QtCore.Signal(str)
    error_occurred = QtCore.Signal(str)

    def __init__(self, invite, client_id, display_name):
        super().__init__()
        self.invite = invite
        self.client_id = client_id
        self.display_name = display_name
        self.outgoing = deque()
        self.outgoing_lock = threading.Lock()
        self.stopping = threading.Event()

    def send(self, message):
        if self.stopping.is_set():
            return
        kind = message.get("type")
        replace_key = (
            (kind, message.get("target"))
            if kind == "state" else (kind, None) if kind in ("proposal", "presence") else None
        )
        self._enqueue(encrypt_message(self.invite, message), replace_key)

    def _enqueue(self, packet, replace_key=None):
        with self.outgoing_lock:
            if replace_key is not None:
                self.outgoing = deque(
                    (key, item) for key, item in self.outgoing if key != replace_key
                )
            if len(self.outgoing) >= 16:
                raise ValueError("The collaboration connection is busy; wait before sending more.")
            self.outgoing.append((replace_key, packet))

    def _dequeue(self):
        with self.outgoing_lock:
            return self.outgoing.popleft()[1] if self.outgoing else None

    def _has_outgoing(self):
        with self.outgoing_lock:
            return bool(self.outgoing)

    def stop(self, end_session=False):
        if end_session and self.invite.host_private_key:
            packet = json.dumps({
                "type": "end_session",
                "signature": sign_session_end(self.invite.host_private_key, self.invite.room_id),
            })
            with self.outgoing_lock:
                self.outgoing.clear()
                self.outgoing.append((None, packet))
        self.stopping.set()

    def run(self):
        while not self.stopping.is_set():
            try:
                with connect(
                    self.invite.endpoint,
                    open_timeout=3,
                    close_timeout=2,
                    max_size=MAX_MESSAGE_BYTES,
                    ping_interval=20,
                    ping_timeout=20,
                ) as websocket:
                    websocket.send(json.dumps({
                        "type": "authenticate",
                        "token": _b64encode(self.invite.auth_token),
                        "host_key": _b64encode(self.invite.host_public_key),
                    }))
                    websocket.send(encrypt_message(self.invite, {
                        "type": "hello", "id": self.client_id, "name": self.display_name,
                    }))
                    self.status_changed.emit("Connected")
                    while not self.stopping.is_set() or self._has_outgoing():
                        while True:
                            packet = self._dequeue()
                            if packet is None:
                                break
                            websocket.send(packet)
                        try:
                            packet = websocket.recv(timeout=0.15)
                        except TimeoutError:
                            continue
                        if isinstance(packet, str) and packet.startswith("{"):
                            try:
                                control = json.loads(packet)
                            except json.JSONDecodeError:
                                control = {}
                            if control.get("type") == "session_ended":
                                if verify_session_end(
                                    self.invite.host_public_key,
                                    self.invite.room_id,
                                    control.get("signature", ""),
                                ):
                                    self.message_received.emit({"type": "session_ended"})
                                    self.stopping.set()
                                    break
                                self.error_occurred.emit("Ignored an unauthenticated session-close message.")
                                continue
                        try:
                            self.message_received.emit(decrypt_message(self.invite, packet))
                        except ValueError as error:
                            self.error_occurred.emit(str(error))
                if not self.stopping.is_set():
                    self.status_changed.emit("Reconnecting…")
            except Exception as error:
                if self.stopping.is_set():
                    break
                self.status_changed.emit(f"Disconnected — retrying: {error}")
            if not self.stopping.is_set():
                self.stopping.wait(2.0)
        self.status_changed.emit("Disconnected")
