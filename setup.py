"""`hermes app setup`: gets a Hermes with the app plugin ready for a phone.

It does what otherwise is done by hand after `hermes plugins install`:

- picks free ports and writes the plugin's settings to the Hermes `.env`
  (only the ones that are missing; nothing already there is changed),
- finds the address phones dial (this machine's public address, or
  `--endpoint`), or joins the entrance another agent on this machine already
  has, so that no new port has to be opened,
- fetches the tunnel program for this machine and checks it against the
  checksum in `tunnel.json`,

and then says what is left: the UDP port to open and the restart.

Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import platform
import socket
import stat
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
FIRST_PORT, FIRST_API_PORT, FIRST_VPN_PORT = 8650, 8660, 51860
# Services that answer with the caller's public address as plain text.
ADDRESS_SERVICES = ("https://api.ipify.org", "https://checkip.amazonaws.com", "https://ifconfig.me/ip")


class SetupError(RuntimeError):
    """Something the person has to settle; the message says what."""


# ---- the Hermes .env


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return values
    for line in lines:
        name, sep, value = line.strip().partition("=")
        if sep and name and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("'\"")
    return values


def append_env(path: Path, new: dict[str, str]) -> None:
    """Adds lines to the file where it is: a `.env` mounted into a container
    as a single file cannot be replaced, only written to."""
    if not new:
        return
    try:
        before = path.read_text()
    except OSError:
        before = ""
    text = "" if not before or before.endswith("\n") else "\n"
    text += "\n# The phone app (hermes app setup)\n" + "".join(f"{k}={v}\n" for k, v in new.items())
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a") as f:
        f.write(text)


# ---- ports and the address


def _free(port: int, kind: int) -> bool:
    with socket.socket(socket.AF_INET, kind) as s:
        try:
            s.bind(("0.0.0.0" if kind == socket.SOCK_DGRAM else "127.0.0.1", port))
        except OSError:
            return False
    return True


def free_port(first: int, kind: int = socket.SOCK_STREAM, taken: tuple[int, ...] = ()) -> int:
    for port in range(first, first + 200):
        if port not in taken and _free(port, kind):
            return port
    raise SetupError(f"no free port from {first} and 200 up")


def _fetch(url: str, limit: int = 64) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-app-setup"})
    with urllib.request.urlopen(request, timeout=8) as response:  # noqa: S310 (https, fixed list)
        return response.read(limit).decode("ascii", "replace").strip()


def public_address(fetch: Callable[[str], str] = _fetch) -> Optional[str]:
    """This machine's address as the internet sees it, or None."""
    for url in ADDRESS_SERVICES:
        try:
            address = ipaddress.ip_address(fetch(url))
        except (OSError, ValueError):
            continue
        if address.version == 4 and address.is_global:
            return str(address)
    return None


def endpoint_of(given: str, port: int, fetch: Callable[[str], str] = _fetch) -> str:
    """host:port phones dial. `given` is a host, or host:port when the port
    opened to the outside differs from the one listened on."""
    given = given.strip()
    if given:
        return given if ":" in given else f"{given}:{port}"
    address = public_address(fetch)
    if address is None:
        raise SetupError("could not find this machine's public address; "
                         "give it: hermes app setup --endpoint <host or address>")
    return f"{address}:{port}"


# ---- the tunnel program


def target() -> str:
    """This machine as the tunnel programs are named: linux-amd64, darwin-arm64."""
    system = platform.system().lower()
    machine = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower())
    return f"{system}-{machine}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, to: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-app-setup"})
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(to, "wb") as out:  # noqa: S310
                while block := response.read(1 << 20):
                    out.write(block)
            return
        except OSError:  # the release's files can be briefly out of reach
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def siblings(vpn) -> list[dict[str, str]]:
    """The settings of the other agents of this Hermes (the root and its
    profiles), so their ports are not taken twice."""
    root, here = vpn.root_home(), vpn.hermes_home()
    homes = [root] + sorted(p for p in (root / "profiles").glob("*") if p.is_dir())
    return [read_env(h / ".env") for h in homes if h != here]


def fetch_tunnel(to: Path, manifest: Optional[dict] = None,
                 download: Callable[[str, Path], None] = _download) -> Path:
    """Puts the tunnel program for this machine at `to`. What is fetched must
    match the checksum the plugin carries, or it is thrown away."""
    manifest = manifest or json.loads((HERE / "tunnel.json").read_text())
    name = target()
    wanted = (manifest.get("sha256") or {}).get(name)
    if not wanted:
        raise SetupError(f"there is no ready-made tunnel program for {name}; build one "
                         "(vpn/build-plugin.sh) and set APP_VPN_BINARY to it in .env")
    if to.exists() and _sha256(to) == wanted:
        return to
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + ".part")
    try:
        download(f"{manifest['url'].rstrip('/')}/orbit-vpn-{name}", part)
        if _sha256(part) != wanted:
            raise SetupError("the tunnel program that came down does not match its checksum; nothing was installed")
        os.chmod(part, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        os.replace(part, to)
    except OSError as err:
        raise SetupError(f"could not fetch the tunnel program: {err}") from err
    finally:
        part.unlink(missing_ok=True)
    return to


# ---- the command


def run(home: Path, vpn, endpoint: str = "", port: Optional[int] = None,
        fetch: Callable[[str], str] = _fetch,
        download: Callable[[str, Path], None] = _download, out=None) -> dict[str, str]:
    """Writes what is missing and returns the lines it added."""
    out = out or sys.stdout
    env_path = home / ".env"
    have = read_env(env_path)
    new: dict[str, str] = {}

    def setting(name: str) -> str:
        return new.get(name) or have.get(name) or ""

    for name in ("APP_VPN_BINARY", "APP_VPN_HOME"):
        if setting(name):
            os.environ.setdefault(name, setting(name))
    others = siblings(vpn)
    taken = tuple(int(o[name]) for o in others for name in ("APP_PORT", "APP_API_PORT")
                  if o.get(name, "").isdigit())

    if not setting("APP_PORT"):
        new["APP_PORT"] = str(free_port(FIRST_PORT, taken=taken))
    if not setting("APP_API_PORT"):
        new["APP_API_PORT"] = str(free_port(FIRST_API_PORT, taken=taken + (int(setting("APP_PORT")),)))
    os.environ["APP_API_PORT"] = setting("APP_API_PORT")

    # The entrance. One that is already on this machine is joined: same port,
    # same address, nothing new to open.
    there = vpn.entrance() if vpn.shared() else {}
    if not there and vpn.shared() and vpn.home() != vpn.own_home():
        # An agent set up before entrances were shared owns the shared folder:
        # the root profile. Its settings are the entrance's.
        owner = read_env(vpn.root_home() / ".env")
        if (vpn.home() / "server.key").exists() and owner.get("APP_VPN_PORT") and owner.get("APP_VPN_ENDPOINT"):
            there = {"port": int(owner["APP_VPN_PORT"]), "endpoint": owner["APP_VPN_ENDPOINT"]}
            if owner.get("APP_API_PORT", "").isdigit():
                vpn.stamp_unowned(int(owner["APP_API_PORT"]))
    joined = bool(there) and not setting("APP_VPN_PORT")
    if joined:
        if port and port != int(there["port"]):
            raise SetupError(f"this machine's entrance is already on UDP {there['port']}; leave --port out")
        new["APP_VPN_PORT"] = str(there["port"])
        new["APP_VPN_ENDPOINT"] = str(there["endpoint"])
    if not setting("APP_VPN_PORT"):
        new["APP_VPN_PORT"] = str(port or free_port(FIRST_VPN_PORT, socket.SOCK_DGRAM))
    elif port and int(setting("APP_VPN_PORT")) != port:
        raise SetupError(f".env already has APP_VPN_PORT={setting('APP_VPN_PORT')}; change it there")
    listen = int(setting("APP_VPN_PORT"))
    if not setting("APP_VPN_ENDPOINT"):
        new["APP_VPN_ENDPOINT"] = endpoint_of(endpoint, listen, fetch)
    elif endpoint and endpoint_of(endpoint, listen) != setting("APP_VPN_ENDPOINT"):
        raise SetupError(f".env already has APP_VPN_ENDPOINT={setting('APP_VPN_ENDPOINT')}; change it there")

    # The program: one that is already there (APP_VPN_BINARY, the PATH) is
    # kept; else the ready-made one is fetched into the entrance's folder,
    # also when the one fetched earlier is an older release.
    program = vpn.binary()
    place = vpn.home() / "bin" / "orbit-vpn"
    fetched = False
    if not os.access(program, os.X_OK) or program == place:
        before = _sha256(place) if place.exists() else ""
        program = fetch_tunnel(place, download=download)
        fetched = _sha256(place) != before
    if vpn.shared() and not vpn.entrance():
        vpn.write_entrance(listen, setting("APP_VPN_ENDPOINT"))

    append_env(env_path, new)

    public = setting("APP_VPN_ENDPOINT")
    outside = public.rsplit(":", 1)[-1]
    print("The phone app is set up." if new or fetched else "Already set up; nothing changed.", file=out)
    for name, value in new.items():
        print(f"  wrote {name}={value}", file=out)
    print(f"  tunnel program: {program}" + (" (fetched and checked)" if fetched else ""), file=out)
    print("", file=out)
    print("What is left:", file=out)
    step = 1
    if joined:
        print(f"  This machine already has an entrance on UDP {outside}: there is no port to open.", file=out)
        if not vpn.can_share(program):
            print("  The tunnel program here is from before agents shared an entrance; fetch the new one first.",
                  file=out)
    else:
        print(f"  {step}. Open UDP port {outside} from the internet to this machine"
              + (f" (it leads to UDP {listen} here)." if outside != str(listen) else "."), file=out)
        if Path("/.dockerenv").exists():
            print(f"     In Docker the container must publish it too:  - \"{outside}:{listen}/udp\"", file=out)
        step += 1
    print(f"  {step}. Restart this agent's gateway:  hermes gateway restart", file=out)
    if joined or fetched and len(siblings(vpn)) > 0:
        print("     Agents on this machine that were set up before plugin 0.4 share the entrance once they\n"
              "     are updated (hermes plugins update app) and their gateways restarted.", file=out)
    print(f"  {step + 1}. Show the code to scan:  hermes app pair --name <what the app calls this agent>", file=out)
    print(f"\nPhones will dial {public}.", file=out)
    return new
