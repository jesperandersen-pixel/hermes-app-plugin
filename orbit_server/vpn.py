"""WireGuard access for paired devices.

The tunnel itself is run by the separate `orbit-vpn` program (see `vpn/`).
This module decides who may use it: it makes a key and an address for each new
pairing code, keeps them while the device stays paired, and writes the list of
allowed peers to a file that `orbit-vpn` watches.

The client's private key exists only in the pairing link. It is never stored.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import logging
import os
from dataclasses import dataclass
from urllib.parse import urlencode

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from .config import Settings
from .db import Database, new_id, now_iso
from .errors import ApiError

log = logging.getLogger("orbit.vpn")

PAIRING_URI_SCHEME = "orbit"


@dataclass(frozen=True)
class VpnProfile:
    """What a new device needs to open the tunnel."""

    endpoint: str
    server_public_key: str
    client_private_key: str
    client_address: str
    server_url: str

    def pairing_uri(self, code: str) -> str:
        query = urlencode(
            {
                "v": "1",
                "code": code,
                "url": self.server_url,
                "endpoint": self.endpoint,
                "server_key": self.server_public_key,
                "key": self.client_private_key,
                "address": self.client_address,
            }
        )
        return f"{PAIRING_URI_SCHEME}://pair?{query}"


def new_keypair() -> tuple[str, str]:
    """(private, public), base64 as WireGuard writes them."""
    private = X25519PrivateKey.generate()
    raw_private = private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    raw_public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw_private).decode(), base64.b64encode(raw_public).decode()


# A peer is live while its device is paired, or while its pairing code can
# still be used.
_LIVE = """
    p.removed_at IS NULL AND (
        (p.device_id IS NOT NULL AND d.revoked_at IS NULL)
        OR (p.device_id IS NULL AND c.used_at IS NULL AND p.expires_at > :now)
    )
"""
_JOINS = """
    FROM vpn_peers p
    LEFT JOIN devices d ON d.id = p.device_id
    LEFT JOIN pairing_codes c ON c.id = p.pairing_code_id
"""


class VpnManager:
    def __init__(self, db: Database, settings: Settings):
        self._db = db
        self._settings = settings

    @property
    def enabled(self) -> bool:
        s = self._settings
        return bool(s.vpn_endpoint and s.vpn_server_public_key)

    def allocate(self, pairing_code_id: str, expires_at: str) -> VpnProfile:
        """Make a peer for a new pairing code. Call inside the code's transaction."""
        s = self._settings
        self._retire()
        network = ipaddress.ip_network(s.vpn_subnet)
        hosts = network.hosts()
        server_address = str(next(hosts))
        taken = {r["address"] for r in self._db.all("SELECT address FROM vpn_peers WHERE removed_at IS NULL")}
        address = next((str(h) for h in hosts if str(h) not in taken), None)
        if address is None:
            raise ApiError(503, "vpn_full", "No free VPN addresses. Remove a device first.")
        private, public = new_keypair()
        self._db.execute(
            "INSERT INTO vpn_peers (id, public_key, address, pairing_code_id, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (new_id(), public, address, pairing_code_id, now_iso(), expires_at),
        )
        return VpnProfile(
            endpoint=s.vpn_endpoint or "",
            server_public_key=s.vpn_server_public_key or "",
            client_private_key=private,
            client_address=address,
            server_url=s.vpn_server_url or f"http://{server_address}:8787",
        )

    def bind(self, pairing_code_id: str, device_id: str) -> None:
        """The code was claimed: the peer now belongs to that device."""
        self._db.execute(
            "UPDATE vpn_peers SET device_id = ? WHERE pairing_code_id = ? AND removed_at IS NULL",
            (device_id, pairing_code_id),
        )

    def _retire(self) -> None:
        self._db.execute(
            f"UPDATE vpn_peers SET removed_at = :now WHERE id IN (SELECT p.id {_JOINS}"
            f" WHERE p.removed_at IS NULL AND NOT ({_LIVE}))",
            {"now": now_iso()},
        )

    def sync(self) -> None:
        """Retire peers that lost their right to connect and rewrite the peers file."""
        if not self.enabled:
            return
        self._retire()
        rows = self._db.all("SELECT public_key, address FROM vpn_peers WHERE removed_at IS NULL ORDER BY address")
        peers = [{"public_key": r["public_key"], "address": r["address"]} for r in rows]
        path = self._settings.vpn_peers_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"peers": peers}, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
        log.info("vpn peers written: %d", len(peers))
