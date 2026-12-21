"""This Hermes' own WireGuard entrance for the phone app.

Every Hermes with the app plugin is its own entrance: `orbit-vpn` (built from
`vpn/` by `vpn/build-plugin.sh`, or fetched ready-made by `hermes app setup`) runs as a subprocess of the
gateway, listens on one UDP port, and leads every tunnel to exactly one place:
the plugin's app API on this container's loopback. A connected phone reaches
nothing else.

This module keeps the entrance's state in the Hermes home:

    <home>/app-vpn/server.key    the entrance's private key (0600)
    <home>/app-vpn/peers.json    the phones that may connect; orbit-vpn
                                 re-reads it within two seconds of a change

One peer is one paired phone. Pairing calls `add_peer()`, which makes the
phone's key and address and returns its tunnel profile; the phone's private
key is in that profile only and is never stored here. Unpairing calls
`remove_peer()`, which shuts the phone out at once.

Settings (environment):

    APP_VPN_PORT       UDP port the entrance listens on inside the container.
                       Unset: no entrance.
    APP_VPN_ENDPOINT   host:port phones dial (the home's public name and the
                       router port that leads here). Needed by add_peer().
    APP_VPN_SUBNET     addresses inside the tunnel (default 10.88.0.0/24; the
                       first is this end's)
    APP_API_PORT       the app API's port on loopback (default: APP_PORT, 8650)
    APP_VPN_HOME       where the state lives (default <HERMES_HOME>/app-vpn)
    APP_VPN_BINARY     the orbit-vpn program (default: orbit-vpn on the PATH,
                       else the one `hermes app setup` fetched into
                       <home>/app-vpn/bin, else bin/orbit-vpn next to this file)

The module uses only the standard library and `cryptography`, which Hermes
ships with.
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import fcntl
import ipaddress
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

logger = logging.getLogger(__name__)

DEFAULT_SUBNET = "10.88.0.0/24"
DEFAULT_API_PORT = 8650


class VpnUnavailable(RuntimeError):
    """The entrance is not set up (no APP_VPN_PORT or APP_VPN_ENDPOINT)."""


class VpnFull(RuntimeError):
    """No free address inside the tunnel."""


@dataclass(frozen=True)
class VpnProfile:
    """What a phone needs to open its tunnel to this Hermes. Holds the
    phone's private key: hand it to the phone once and keep it nowhere."""

    endpoint: str      # host:port the phone dials
    server_key: str    # this entrance's public key
    key: str           # the phone's private key
    address: str       # the phone's address inside the tunnel
    target: str        # the app API inside the tunnel, ip:port

    def as_app_json(self) -> dict[str, str]:
        """The fields of the app's `VPNProfile` (ios/Orbit/Tunnel.swift)."""
        return {
            "endpoint": self.endpoint,
            "serverKey": self.server_key,
            "key": self.key,
            "address": self.address,
            "target": self.target,
        }


# ---- settings


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def home() -> Path:
    explicit = _env("APP_VPN_HOME")
    if explicit:
        return Path(explicit)
    try:
        from hermes_constants import get_hermes_home
    except ImportError:
        return Path(_env("HERMES_HOME") or str(Path.home() / ".hermes")) / "app-vpn"
    return Path(get_hermes_home()) / "app-vpn"


def listen_port() -> Optional[int]:
    value = _env("APP_VPN_PORT")
    return int(value) if value else None


def api_port() -> int:
    return int(_env("APP_API_PORT") or _env("APP_PORT") or DEFAULT_API_PORT)


def _network() -> ipaddress.IPv4Network:
    return ipaddress.IPv4Network(_env("APP_VPN_SUBNET", DEFAULT_SUBNET))


def server_address() -> str:
    return str(next(_network().hosts()))


def binary() -> Path:
    """APP_VPN_BINARY, else orbit-vpn on the PATH, else the one `hermes app
    setup` fetched into the state folder, else bin/orbit-vpn here."""
    import shutil

    explicit = _env("APP_VPN_BINARY")
    if explicit:
        return Path(explicit)
    found = shutil.which("orbit-vpn")
    if found:
        return Path(found)
    fetched = home() / "bin" / "orbit-vpn"
    return fetched if fetched.exists() else Path(__file__).resolve().parent / "bin" / "orbit-vpn"


def _key_path() -> Path:
    return home() / "server.key"


def _peers_path() -> Path:
    return home() / "peers.json"


# ---- keys


def new_keypair() -> tuple[str, str]:
    """(private, public), base64 as WireGuard writes them."""
    private = X25519PrivateKey.generate()
    raw_private = private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    raw_public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw_private).decode(), base64.b64encode(raw_public).decode()


def _public_of(private_b64: str) -> str:
    private = X25519PrivateKey.from_private_bytes(base64.b64decode(private_b64.strip()))
    raw = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw).decode()


def _write_private(path: Path, text: str) -> None:
    """Writes a file only its owner can read, replacing it atomically."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """One writer at a time, also across processes."""
    directory = home()
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    fd = os.open(directory / ".lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _ensure_server_key() -> str:
    """The entrance's public key; makes the key pair the first time. Holds the lock."""
    path = _key_path()
    if not path.exists():
        private, _ = new_keypair()
        _write_private(path, private + "\n")
    return _public_of(path.read_text())


def server_public_key() -> str:
    with _locked():
        return _ensure_server_key()


# ---- peers


def _read_peers() -> list[dict]:
    try:
        data = json.loads(_peers_path().read_text())
    except FileNotFoundError:
        return []
    return list(data.get("peers") or [])


def _write_peers(peers: list[dict]) -> None:
    peers = sorted(peers, key=lambda p: ipaddress.IPv4Address(p["address"]))
    _write_private(_peers_path(), json.dumps({"peers": peers}, indent=1) + "\n")


def peers() -> list[dict]:
    """The phones that may connect: id, public_key, address, created_at."""
    with _locked():
        return _read_peers()


def add_peer(peer_id: str) -> VpnProfile:
    """Lets one phone in and returns its tunnel profile. A peer that already
    has this id gets a new key and keeps its address; the old key stops
    working. Raises VpnUnavailable or VpnFull."""
    peer_id = str(peer_id).strip()
    if not peer_id:
        raise ValueError("peer_id is empty")
    endpoint = _env("APP_VPN_ENDPOINT")
    if not endpoint:
        raise VpnUnavailable("APP_VPN_ENDPOINT is not set")
    with _locked():
        server_key = _ensure_server_key()
        current = _read_peers()
        old = next((p for p in current if p.get("id") == peer_id), None)
        others = [p for p in current if p.get("id") != peer_id]
        if old is not None:
            address = old["address"]
        else:
            taken = {p["address"] for p in others} | {server_address()}
            address = next((str(h) for h in _network().hosts() if str(h) not in taken), None)
            if address is None:
                raise VpnFull("no free address inside the tunnel; remove a phone first")
        private, public = new_keypair()
        others.append({
            "id": peer_id,
            "public_key": public,
            "address": address,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        })
        _write_peers(others)
    logger.info("app vpn: peer %s added at %s", peer_id, address)
    return VpnProfile(
        endpoint=endpoint,
        server_key=server_key,
        key=private,
        address=address,
        target=f"{server_address()}:{api_port()}",
    )


def remove_peer(peer_id: str) -> bool:
    """Shuts one phone out. Returns whether it was there."""
    with _locked():
        current = _read_peers()
        kept = [p for p in current if p.get("id") != str(peer_id)]
        if len(kept) == len(current):
            return False
        _write_peers(kept)
    logger.info("app vpn: peer %s removed", peer_id)
    return True


# ---- the entrance itself


def start_endpoint() -> Optional[subprocess.Popen]:
    """Starts orbit-vpn if the entrance is set up, else returns None. The
    program stops by itself if this process goes away."""
    port = listen_port()
    if port is None:
        return None
    program = binary()
    if not os.access(program, os.X_OK):
        logger.error("app vpn: %s is missing or not executable; no entrance", program)
        return None
    with _locked():
        _ensure_server_key()
        if not _peers_path().exists():
            _write_peers([])
    api = api_port()
    proc = subprocess.Popen(
        [str(program),
         "-key", str(_key_path()),
         "-peers", str(_peers_path()),
         "-listen", str(port),
         "-address", server_address(),
         "-port", str(api),
         "-target", f"127.0.0.1:{api}",
         "-exit-with-parent"],
        stdin=subprocess.DEVNULL,
    )
    logger.info("app vpn: entrance on udp %s leads to 127.0.0.1:%s (pid %s)", port, api, proc.pid)
    return proc


def stop_endpoint(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def main(argv: Optional[list[str]] = None) -> int:
    """Small command line for the owner and for tests:

        python3 vpn.py pubkey | peers | add ID | remove ID
    """
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["pubkey"]:
        print(server_public_key())
    elif args == ["peers"]:
        print(json.dumps(peers(), indent=1))
    elif len(args) == 2 and args[0] == "add":
        print(json.dumps(add_peer(args[1]).as_app_json()))
    elif len(args) == 2 and args[0] == "remove":
        return 0 if remove_peer(args[1]) else 1
    else:
        print(main.__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
