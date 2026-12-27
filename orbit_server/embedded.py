"""The app's API inside the agent's own Hermes (the app plugin).

One Hermes is one person. The plugin starts this next to its channel: chat
goes through the channel in the same process, the agent's own things are read
and changed in its home (manage.LocalContainer), and everything the app keeps
(topics, files, the phone's key) lives in `<Hermes home>/app`. There is no
separate Orbit server.

    python -m orbit_server.embedded pair            prints a pairing code for the owner
    python -m orbit_server.embedded pair --link     a whole pairing link with a tunnel
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
from pathlib import Path

from .config import AgentConfig, Settings
from .db import Database
from .manage import LOCAL

log = logging.getLogger("orbit.embedded")

OWN = "own"
OWNER_NAME = "Ejer"
FEATURES = ("rooms", "library", "decisions", "season", "gameplan", "find", "coaching", "media", "alerts", "files", "intelligence")


def hermes_home() -> Path:
    """The Hermes home this runs in: Hermes' own answer when it is loaded,
    else HERMES_HOME, else /opt/data (the Hermes container)."""
    try:
        from hermes_constants import get_hermes_home
    except ImportError:
        return Path(os.environ.get("HERMES_HOME") or "/opt/data")
    return Path(get_hermes_home())


def own_env(home: Path) -> dict[str, str]:
    """The APP_* settings in this agent's own .env. A gateway that serves
    several profiles has one environment, so what is per agent is read from
    the agent's own file."""
    found: dict[str, str] = {}
    try:
        lines = (home / ".env").read_text().splitlines()
    except OSError:
        return found
    for line in lines:
        name, sep, value = line.strip().partition("=")
        if sep and name.startswith("APP_"):
            found[name] = value.strip().strip("'\"")
    return found


def _words(value: str) -> list[str]:
    return [w.strip() for w in value.split(",") if w.strip()]


def settings(home: Path, channel_url: str, key: str) -> Settings:
    env = own_env(home)
    # Additions for other apps (FIVE), off unless this agent's .env turns
    # them on: APP_FEATURES=rooms,library.
    features = frozenset(f for f in _words(env.get("APP_FEATURES", "")) if f in FEATURES)
    return Settings(
        features=features,
        mention_names=tuple(_words(env.get("APP_MENTION_NAMES", ""))),
        require_mention=env.get("APP_REQUIRE_MENTION", "true").lower() not in ("false", "0", "no"),
        library_dir=Path(env.get("APP_LIBRARY_DIR") or home / "app-library") if "library" in features else None,
        intelligence_provider=Path(env["APP_INTELLIGENCE_PROVIDER"]) if env.get("APP_INTELLIGENCE_PROVIDER") else None,
        quiet_seconds=float(env.get("APP_QUIET_SECONDS") or 90),
        dialog_seconds=float(env.get("APP_DIALOG_SECONDS") or 600),
        data_dir=home / "app",
        agents={
            OWN: AgentConfig(
                name=OWN, kind="hermes", base_url=channel_url, api_key=key,
                channel_url=channel_url, container=LOCAL, container_data_dir=str(home),
            )
        },
        default_agent=OWN,
        push_relay_url=os.environ.get("APP_PUSH_RELAY_URL") or None,
        push_relay_key=os.environ.get("APP_PUSH_RELAY_KEY") or None,
        # Scheduled tasks that deliver to the app arrive through the channel.
        task_watch_seconds=0,
        task_timezone=os.environ.get("TZ") or "Europe/Copenhagen",
    )


def owner(db: Database) -> str:
    """The one person, made the first time."""
    from .routes.accounts import create_user

    from .db import now_iso

    person = db.scalar("SELECT id FROM users ORDER BY created_at LIMIT 1") \
        or create_user(db, OWNER_NAME, "adult", "admin")
    # The Hermes is the person's own agent: what it sends on its own (a
    # scheduled task to the home chat) is theirs.
    db.execute("INSERT OR IGNORE INTO agent_bindings (user_id, agent_name, updated_at) VALUES (?, ?, ?)",
               (person, OWN, now_iso()))
    return person


def pairing_code(home: Path | None = None, member: dict | None = None) -> tuple[str, str]:
    """A new pairing code for the owner, or with `member` ({name, staff,
    role}) for a staff member who reaches only the staff's rooms and
    library: (code, valid until)."""
    from .routes.accounts import issue_pairing_code

    s = settings(home or hermes_home(), "", "")
    s.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(s.db_path)
    try:
        person = owner(db)
        if member is not None:
            person = staff_member(db, s, member["name"], member["staff"], member.get("role") or "staff")
        pairing = issue_pairing_code(db, person, None, s.pairing_code_ttl_seconds)
        return pairing.code, pairing.expires_at
    finally:
        db.close()


def _rooms(db: Database, s: Settings):
    from .agents import AgentRegistry
    from .rooms import RoomService

    if "rooms" not in s.features:
        raise SystemExit("Rooms are off for this agent: add APP_FEATURES=rooms to its .env")
    return RoomService(db, AgentRegistry(db, s), s)


def staff_member(db: Database, s: Settings, name: str, staff: str, role: str) -> str:
    """The person of that name in the staff, made the first time."""
    from .routes.accounts import create_user

    rooms = _rooms(db, s)
    name = " ".join(name.split())
    if not name:
        raise SystemExit("A member needs a name")
    rooms.add_staff(staff, staff)
    person = db.scalar(
        "SELECT u.id FROM users u JOIN staff_members m ON m.user_id = u.id"
        " WHERE m.staff_id = ? AND fold(u.name) = fold(?) AND u.disabled_at IS NULL", (staff, name))
    person = person or create_user(db, name, "adult", "member")
    rooms.add_member(staff, person, role)
    return person


def _vpn():
    """The plugin's tunnel entrance (plugins/app/vpn.py, next to this
    package), or None when this code runs elsewhere."""
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "vpn.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("app_vpn", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["app_vpn"] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def _load_app_settings(home: Path) -> None:
    """The plugin's own settings (APP_*) from the Hermes .env, as the gateway
    has them: a command run beside it does not. What the process already has
    wins."""
    try:
        lines = (home / ".env").read_text().splitlines()
    except OSError:
        return
    for line in lines:
        name, sep, value = line.strip().partition("=")
        if sep and name.startswith("APP_") and name not in os.environ:
            os.environ[name] = value.strip().strip("'\"")


def own_port(home: Path) -> int | None:
    """This agent's app API port as its own .env has it, whatever the
    process's environment says: it decides which phones are this agent's."""
    found: dict[str, str] = {}
    try:
        lines = (home / ".env").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        name, sep, value = line.strip().partition("=")
        if sep and name in ("APP_API_PORT", "APP_PORT"):
            found[name] = value.strip().strip("'\"")
    value = found.get("APP_API_PORT") or found.get("APP_PORT") or ""
    return int(value) if value.isdigit() else None


def pairing_link(home: Path | None = None, name: str = "", vpn=None, member: dict | None = None) -> str:
    """A new pairing link for the owner's phone, with its own tunnel to this
    Hermes: `orbit://pair?v=1&kind=hermes&...`. A secret until it is used."""
    from urllib.parse import quote, urlencode

    _load_app_settings(home or hermes_home())
    vpn = vpn or _vpn()
    if vpn is None:
        raise RuntimeError("no tunnel entrance next to the plugin (vpn.py)")
    code, _ = pairing_code(home, member)
    port = own_port(home or hermes_home())
    _tidy(home or hermes_home(), vpn, port)  # the code before this one is replaced now
    profile = vpn.add_peer(peer_id(code), port)
    query = {
        "v": "1",
        "kind": "hermes",
        "code": code,
        "url": f"http://{profile.target}",
        "endpoint": profile.endpoint,
        "server_key": profile.server_key,
        "key": profile.key,
        "address": profile.address,
    }
    if name:
        query["name"] = name
    # A space in the name as %20: an app from before 0.19.2's kit shows a "+" as it is.
    return "orbit://pair?" + urlencode(query, quote_via=quote)


PEER_PREFIX = "phone-"


def peer_id(code: str) -> str:
    """The tunnel access a pairing code brings: named after the code's hash,
    so it can be matched with the code and the device it became."""
    from .security import hash_secret, normalize_pairing_code

    return PEER_PREFIX + hash_secret(normalize_pairing_code(code))[:24]


# How long a removed phone can still reach the app API to be told so.
TOLD_DAYS = 7


def tidy_peers(db: Database, vpn, port: int | None = None) -> list[str]:
    """Removes the tunnel access of phones that can no longer use it: a code
    that ran out or was replaced before anyone used it, a phone that was
    removed long enough ago to have been told, and accesses from before they
    were tied to their code. Returns the removed ids. Runs when the app API starts, before each new pairing
    code and when a phone is removed; never on a timer."""
    from .db import now_iso

    now = now_iso()
    # A removed phone keeps the way in for a while, and nothing else: every
    # question it asks is answered `unauthorized`, which is how the app
    # learns that it is out and clears what it kept. Without the way in it
    # could not tell being removed from the agent being down.
    told = now_iso(-TOLD_DAYS * 86400)
    removed = []
    for peer in vpn.peers(port):
        pid = str(peer.get("id") or "")
        if not pid.startswith(PEER_PREFIX):
            continue
        code = db.one("SELECT id, used_at, expires_at FROM pairing_codes WHERE code_hash LIKE ?",
                      (pid[len(PEER_PREFIX):] + "%",)) if len(pid) == len(PEER_PREFIX) + 24 else None
        live = code is not None and (
            (code["used_at"] is None and code["expires_at"] > now)
            or db.scalar("SELECT 1 FROM devices WHERE pairing_code_id = ? AND (revoked_at IS NULL OR revoked_at > ?)",
                         (code["id"], told))
        )
        if not live and vpn.remove_peer(pid, port):
            removed.append(pid)
    return removed


def _tidy(home: Path, vpn, port: int | None = None) -> None:
    db = Database(settings(home, "", "").db_path)
    try:
        tidy_peers(db, vpn, port)
    finally:
        db.close()


class PluginVpn:
    """Stands in for the server's VPN in the app API: the plugin's own
    entrance has the phones. A removed phone is answered `unauthorized` from
    that moment, and loses the way in once it has had time to hear it."""

    enabled = False

    def __init__(self, db: Database, vpn, port: int | None = None):
        # The port is this agent's app API port. It is given, not read from
        # the environment: a gateway that serves several profiles has one
        # environment, and tidying with another agent's port would remove
        # that agent's phones.
        self._db, self._vpn, self._port = db, vpn, port

    def bind(self, code_id: str, device_id: str) -> None:
        pass

    def sync(self) -> None:
        try:
            gone = tidy_peers(self._db, self._vpn, self._port)
            if gone:
                log.info("tunnel access removed for %d phone(s)", len(gone))
        except Exception:
            log.exception("tunnel access not tidied")


async def serve(host: str, port: int, channel_url: str, key: str, home: Path | None = None) -> None:
    """Runs the app's API until cancelled. Never touches the process's
    signals: they belong to Hermes."""
    import uvicorn

    from .app import create_app

    s = settings(home or hermes_home(), channel_url, key)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(s)
    owner(app.state.db)
    vpn = _vpn()
    if vpn is not None:
        # No timer: what ran out is tidied at start, at the next pairing code
        # and when a phone is removed.
        app.state.vpn = PluginVpn(app.state.db, vpn, port)
        app.state.vpn.sync()

    class Quiet(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):
            yield

        def install_signal_handlers(self) -> None:
            pass

    server = Quiet(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False, lifespan="on"))
    log.info("app API on %s:%s", host, port)
    try:
        await server.serve()
    except asyncio.CancelledError:
        server.should_exit = True
        raise



def show_qr(link: str, out=None) -> None:
    """The pairing link as a QR code the phone can scan off the screen."""
    import sys

    out = out or sys.stdout
    try:
        import qrcode
    except ImportError:
        print("No QR code here (qrcode is missing). Paste this link into the app instead:", file=out)
        print(link, file=out)
        return
    qr = qrcode.QRCode(border=2)
    qr.add_data(link)
    qr.make(fit=True)
    qr.print_ascii(out=out, invert=True)
    print("Scan it in the app: Tilføj en agent, Scan kode. It works once, for ten minutes;"
          " show it to no one else.", file=out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="orbit_server.embedded")
    sub = parser.add_subparsers(dest="command", required=True)
    pair = sub.add_parser("pair", help="print a pairing code for the owner")
    pair.add_argument("--link", action="store_true", help="a whole pairing link with a tunnel (a secret)")
    pair.add_argument("--name", default="", help="what the app calls this Hermes")
    pair.add_argument("--qr", action="store_true", help="show the pairing link as a QR code in the terminal")
    pair.add_argument("--member", default="", help="pair a staff member (rooms feature) by name instead")
    pair.add_argument("--staff", default="", help="the staff the member is in (lowercase, dashes)")
    pair.add_argument("--role", default="staff", choices=("coach", "staff"))
    sub.add_parser("tidy", help="remove the tunnel access of phones that can no longer use it")
    sub.add_parser("members", help="list the staffs, their members and rooms")
    remove = sub.add_parser("member-remove", help="take a member out of a staff; out of their last staff, their phones are removed too")
    remove.add_argument("--staff", required=True)
    remove.add_argument("--member", required=True)
    room = sub.add_parser("room-add", help="a new room for a staff")
    room.add_argument("--staff", required=True)
    room.add_argument("--title", required=True)
    room.add_argument("--match", default=None, help="the match the room is about")
    lib = sub.add_parser("library-add", help="a new version of an item in a staff's library, from a JSON file")
    lib.add_argument("--staff", required=True)
    lib.add_argument("--item", required=True, help="lowercase, dashes")
    lib.add_argument("--file", required=True, help='JSON: {"kind", "title", "body", "data", "source", "match_id"}')
    lib.add_argument("--by", default="", help="who made it (default: the source)")
    args = parser.parse_args(argv)
    home = hermes_home()
    if args.command == "tidy":
        _load_app_settings(home)
        db = Database(settings(home, "", "").db_path)
        try:
            print(f"removed {len(tidy_peers(db, _vpn(), own_port(home)))}")
        finally:
            db.close()
        return
    if args.command == "pair":
        member = None
        if args.member:
            if not args.staff:
                raise SystemExit("--member needs --staff")
            member = {"name": args.member, "staff": args.staff, "role": args.role}
        if args.qr:
            show_qr(pairing_link(name=args.name, member=member))
        elif args.link:
            print(pairing_link(name=args.name, member=member))
        else:
            code, until = pairing_code(member=member)
            print(f"{code}\t{until}")
        return
    if args.command == "library-add":
        import json

        from .library import Library, LibraryError

        s = settings(home, "", "")
        if s.library_dir is None:
            raise SystemExit("The library is off for this agent: add library to APP_FEATURES in its .env")
        spec = json.loads(Path(args.file).read_text())
        try:
            v = Library(s.library_dir).put(
                args.staff, args.item, kind=spec.get("kind", "report"), title=spec.get("title", ""),
                body=spec.get("body", ""), data=spec.get("data"), source=spec.get("source", "Agent"),
                created_by=args.by or spec.get("source", "Agent"), match_id=spec.get("match_id"),
                based_on=spec.get("based_on"))
        except LibraryError as err:
            raise SystemExit(f"Not added: {err.message}")
        print(f"{v['id']} version {v['version']} sha256 {v['sha256']}")
        return
    s = settings(home, "", "")
    s.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(s.db_path)
    try:
        rooms = _rooms(db, s)
        if args.command == "members":
            for staff in db.all("SELECT id, name FROM staffs ORDER BY id"):
                print(f"{staff['id']}")
                for m in rooms.members(staff["id"]):
                    print(f"  {m['role']:6} {m['name']}")
                for r in db.all("SELECT id, title FROM rooms WHERE staff_id = ? ORDER BY created_at", (staff["id"],)):
                    print(f"  room   {r['title']} ({r['id']})")
        elif args.command == "member-remove":
            person = db.scalar(
                "SELECT u.id FROM users u JOIN staff_members m ON m.user_id = u.id"
                " WHERE m.staff_id = ? AND fold(u.name) = fold(?) AND m.removed_at IS NULL",
                (args.staff, args.member))
            if person is None:
                raise SystemExit("No such member in that staff")
            if rooms.remove_member(args.staff, person):
                # Their last staff here: the phones are removed, and so is
                # the tunnel access they came in by, once they have been told.
                _load_app_settings(home)
                vpn = _vpn()
                if vpn is not None:
                    tidy_peers(db, vpn, own_port(home))
                print("removed, and their phones with it")
            else:
                print("removed")
        elif args.command == "room-add":
            rooms.add_staff(args.staff, args.staff)
            print(rooms.add_room(args.staff, args.title, args.match))
    finally:
        db.close()


if __name__ == "__main__":
    main()
