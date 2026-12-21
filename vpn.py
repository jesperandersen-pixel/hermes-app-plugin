"""This Hermes' WireGuard entrance for the phone app.

Every Hermes with the app plugin has an entrance: `orbit-vpn` (built from
`vpn/` by `vpn/build-plugin.sh`, or fetched ready-made by `hermes app setup`) runs as a subprocess of the
gateway, listens on one UDP port, and leads every tunnel to exactly one place:
the plugin's app API on this container's loopback. A connected phone reaches
nothing else.

Agents on one machine share one entrance, so the machine needs one open UDP
port however many agents it has. The state lies in the root Hermes home, which
the profiles of one Hermes have in common:

    <root>/app-vpn/server.key     the entrance's private key (0600)
    <root>/app-vpn/peers.json     the phones that may connect; orbit-vpn
                                  re-reads it within two seconds of a change
    <root>/app-vpn/entrance.json  the UDP port and the address phones dial,
                                  for the next agent set up here
    <root>/app-vpn/entrance.lock  held by the process that serves

Every agent's gateway starts orbit-vpn on the same files. The one that holds
the lock serves; the others stand by, and one takes over if it goes away. A
peer carries the port of its own agent's app API and reaches nothing else.

A profile set up before this, with its own `<profile>/app-vpn/server.key`,
keeps its own entrance and port: its phones hold that key.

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
    APP_VPN_HOME       where the state lives (default: see above)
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


def hermes_home() -> Path:
    """This profile's Hermes home."""
    try:
        from hermes_constants import get_hermes_home
    except ImportError:
        return Path(_env("HERMES_HOME") or str(Path.home() / ".hermes"))
    return Path(get_hermes_home())


def root_home() -> Path:
    """The Hermes home the profiles of this Hermes share: a profile lives in
    `<root>/profiles/<name>`."""
    here = hermes_home()
    return here.parent.parent if here.parent.name == "profiles" else here


def own_home() -> Path:
    return hermes_home() / "app-vpn"


def home() -> Path:
    """Where the entrance's state lies: APP_VPN_HOME, else this profile's own
    folder if it has a key from before entrances were shared, else the
    machine's shared one."""
    explicit = _env("APP_VPN_HOME")
    if explicit:
        return Path(explicit)
    own = own_home()
    return own if (own / "server.key").exists() else root_home() / "app-vpn"


def shared() -> bool:
    """Whether other agents may use this entrance too."""
    return not _env("APP_VPN_HOME") and home() == root_home() / "app-vpn"


def listen_port() -> Optional[int]:
    value = _env("APP_VPN_PORT")
    return int(value) if value else None


def api_port(port: Optional[int] = None) -> int:
    """This agent's app API port. A gateway that serves several profiles in
    one process passes it: the process's environment is then another
    agent's, and a wrong port here would make that agent's phones look like
    this one's."""
    return int(port or _env("APP_API_PORT") or _env("APP_PORT") or DEFAULT_API_PORT)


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


def entrance_path() -> Path:
    return home() / "entrance.json"


def entrance() -> dict:
    """The shared entrance's UDP port and public address, if one is set up:
    {"port": 51860, "endpoint": "host:51860"}."""
    try:
        data = json.loads(entrance_path().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("port") and data.get("endpoint") else {}


def write_entrance(port: int, endpoint: str) -> None:
    with _locked():
        _ensure_server_key()
        _write_private(entrance_path(), json.dumps({"port": int(port), "endpoint": endpoint}) + "\n")


def _mine(peer: dict, port: Optional[int] = None) -> bool:
    """Whether a peer is one of this agent's phones. One without a port is
    from before entrances were shared and belongs to the agent whose own
    folder this is."""
    if "port" in peer:
        return int(peer["port"]) == api_port(port)
    return home() == own_home() or bool(_env("APP_VPN_HOME"))


def stamp_unowned(port: int) -> int:
    """Gives the peers from before entrances were shared their agent's port.
    Returns how many."""
    with _locked():
        current = _read_peers()
        loose = [p for p in current if "port" not in p]
        for p in loose:
            p["port"] = int(port)
        if loose:
            _write_peers(current)
    return len(loose)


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


def peers(port: Optional[int] = None) -> list[dict]:
    """This agent's phones: id, public_key, address, port, created_at. Other
    agents' phones on a shared entrance are not listed."""
    with _locked():
        return [p for p in _read_peers() if _mine(p, port)]


def add_peer(peer_id: str, port: Optional[int] = None) -> VpnProfile:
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
        old = next((p for p in current if p.get("id") == peer_id and _mine(p, port)), None)
        others = [p for p in current if p is not old]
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
            "port": api_port(port),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        })
        _write_peers(others)
    logger.info("app vpn: peer %s added at %s", peer_id, address)
    return VpnProfile(
        endpoint=endpoint,
        server_key=server_key,
        key=private,
        address=address,
        target=f"{server_address()}:{api_port(port)}",
    )


def remove_peer(peer_id: str, port: Optional[int] = None) -> bool:
    """Shuts one of this agent's phones out. Returns whether it was there."""
    with _locked():
        current = _read_peers()
        kept = [p for p in current if not (p.get("id") == str(peer_id) and _mine(p, port))]
        if len(kept) == len(current):
            return False
        _write_peers(kept)
    logger.info("app vpn: peer %s removed", peer_id)
    return True


# ---- the entrance itself


def start_endpoint(listen: Optional[int] = None, api: Optional[int] = None) -> Optional[subprocess.Popen]:
    """Starts orbit-vpn if the entrance is set up, else returns None. The
    program stops by itself if this process goes away. `listen` and `api`
    are this agent's APP_VPN_PORT and app API port, when the caller knows
    them better than the process's environment does."""
    port = listen or listen_port()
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
    api = api_port(api)
    if home() == own_home():
        stamp_unowned(api)  # this agent's phones from before entrances were shared
    known = entrance().get("port")
    if shared() and known and int(known) != port:
        logger.warning("app vpn: APP_VPN_PORT is %s but this machine's entrance is on %s; using %s",
                       port, known, known)
        port = int(known)
    command = [str(program),
               "-key", str(_key_path()),
               "-peers", str(_peers_path()),
               "-listen", str(port),
               "-address", server_address(),
               "-port", str(api),
               "-target", f"127.0.0.1:{api}",
               "-exit-with-parent"]
    if can_share(program):
        command += ["-lock", str(home() / "entrance.lock")]
    elif shared() and entrance():
        logger.warning("app vpn: %s is from before agents shared an entrance; run `hermes app setup` "
                       "to fetch the new one", program)
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    logger.info("app vpn: entrance on udp %s leads to 127.0.0.1:%s (pid %s)", port, api, proc.pid)
    return proc


def can_share(program: Path) -> bool:
    """Whether this orbit-vpn knows -lock: one that does not would refuse to
    start with it."""
    try:
        result = subprocess.run([str(program), "-h"], capture_output=True, text=True, timeout=5,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return "-lock" in (result.stderr + result.stdout)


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
