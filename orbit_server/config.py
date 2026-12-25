"""Settings. Everything installation-specific comes from the environment or
from files outside the repo; nothing here names a host, key or person."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ALLOWED_TYPES = (
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "image/heic",
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "audio/mp4",
)


@dataclass(frozen=True)
class AgentConfig:
    name: str
    kind: str  # "fake" or "hermes"
    base_url: str | None = None
    api_key: str | None = None
    model: str = "hermes-agent"
    attachments_agent_path: str | None = None
    # The person's container, for looking after the agent (see manage.py).
    container: str | None = None
    container_data_dir: str = "/opt/data"
    # Shown in the app when the agent is someone's extra agent.
    title: str | None = None
    # The Hermes app channel (profile-template/plugins/app). When set, chat
    # goes through it instead of the API server, and the agent can write on
    # its own (scheduled tasks, send_message). Same key as the API server.
    channel_url: str | None = None


@dataclass
class Settings:
    data_dir: Path = Path("var")
    # The docker program used to reach a person's container, and the time zone
    # tasks made in the app follow.
    docker_path: str = "docker"
    task_timezone: str = "Europe/Copenhagen"
    # Apple push (APNs). Without a key file the server only logs notifications.
    apns_key_file: Path | None = None
    apns_key_id: str | None = None
    apns_team_id: str | None = None
    apns_topic: str | None = None
    apns_environment: str = "production"
    # Orbit's push relay, for an app API inside a Hermes (fase 8).
    push_relay_url: str | None = None
    push_relay_key: str | None = None
    # How often the server looks for finished scheduled tasks, in seconds.
    task_watch_seconds: float = 60
    agents: dict[str, AgentConfig] = field(default_factory=dict)
    # Agent used for users without a binding. None means such users get 503.
    default_agent: str | None = None

    pairing_code_ttl_seconds: int = 600
    pairing_max_failures: int = 5  # per client address per window
    pairing_max_failures_global: int = 30
    pairing_window_seconds: int = 600

    max_attachment_bytes: int = 15 * 1024 * 1024
    max_attachments_per_message: int = 5
    allowed_attachment_types: tuple[str, ...] = DEFAULT_ALLOWED_TYPES
    max_message_chars: int = 20_000

    agent_timeout_seconds: float = 600.0

    # WireGuard for devices outside the home. Off unless an endpoint and the
    # tunnel's public key are given. See docs/vpn.md.
    vpn_endpoint: str | None = None  # "host:port" as devices reach it
    vpn_server_public_key: str | None = None
    vpn_subnet: str = "10.88.0.0/24"  # the first address is the server's
    vpn_server_url: str | None = None  # default: http://<first address>:8787
    vpn_peers_file: Path | None = None  # default: <data_dir>/vpn-peers.json
    sse_keepalive_seconds: float = 15.0

    # Additions for other apps on the plugin (FIVE). All off by default, so
    # an agent behaves exactly as before until its owner turns them on.
    features: frozenset[str] = frozenset()
    # The agent rooms talk to; default: default_agent.
    rooms_agent: str | None = None
    # In rooms the agent answers only when it is addressed, the way Hermes'
    # own adapters do with require_mention. The patterns are names, matched
    # case-blind as whole words, with or without "@".
    require_mention: bool = True
    mention_names: tuple[str, ...] = ()
    # The staff library: one folder per staff, readable by other profiles
    # as a Hermes skills folder (skills.external_dirs).
    library_dir: Path | None = None
    # Feature "intelligence": the file of the package that knows the sport.
    intelligence_provider: Path | None = None
    # Feature "decisions": how long a discussion between coaches is quiet
    # before the agent reads it, and how long a person's dialogue with the
    # agent stays open without a word.
    quiet_seconds: float = 90
    dialog_seconds: float = 600

    @property
    def db_path(self) -> Path:
        return self.data_dir / "orbit.sqlite3"

    @property
    def agent_keys_dir(self) -> Path:
        """Keys to the agents people added from the app, one file each."""
        return self.data_dir / "agent-keys"

    @property
    def attachments_dir(self) -> Path:
        return self.data_dir / "attachments"

    @property
    def vpn_peers_path(self) -> Path:
        return self.vpn_peers_file or self.data_dir / "vpn-peers.json"


def load_agents(path: Path, env: dict[str, str] | None = None) -> dict[str, AgentConfig]:
    """Read the agents file. Keys are resolved from env vars or key files."""
    env = os.environ if env is None else env
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    agents: dict[str, AgentConfig] = {}
    for name, entry in raw.get("agents", {}).items():
        kind = entry.get("kind")
        if kind not in ("fake", "hermes"):
            raise ValueError(f"agent {name!r}: kind must be 'fake' or 'hermes'")
        api_key = None
        if kind == "hermes":
            if not entry.get("base_url"):
                raise ValueError(f"agent {name!r}: base_url is required")
            if "api_key" in entry:
                raise ValueError(
                    f"agent {name!r}: do not put the key in the file; "
                    "use api_key_env or api_key_file"
                )
            if entry.get("api_key_env"):
                api_key = env.get(entry["api_key_env"])
            elif entry.get("api_key_file"):
                api_key = Path(entry["api_key_file"]).expanduser().read_text().strip()
            if not api_key:
                raise ValueError(f"agent {name!r}: no API key found")
        agents[name] = AgentConfig(
            name=name,
            kind=kind,
            base_url=entry.get("base_url"),
            api_key=api_key,
            model=entry.get("model", "hermes-agent"),
            attachments_agent_path=entry.get("attachments_agent_path"),
            container=entry.get("container"),
            container_data_dir=entry.get("container_data_dir", "/opt/data"),
            title=entry.get("title"),
            channel_url=entry.get("channel_url"),
        )
    return agents


def settings_from_env(dev: bool = False) -> Settings:
    settings = Settings(data_dir=Path(os.environ.get("ORBIT_DATA_DIR", "var")))
    agents_file = os.environ.get("ORBIT_AGENTS_FILE")
    if agents_file:
        settings.agents = load_agents(Path(agents_file))
    settings.default_agent = os.environ.get("ORBIT_DEFAULT_AGENT") or None
    settings.vpn_endpoint = os.environ.get("ORBIT_VPN_ENDPOINT") or None
    key_file = os.environ.get("ORBIT_VPN_PUBLIC_KEY_FILE")
    if key_file:
        settings.vpn_server_public_key = Path(key_file).expanduser().read_text().strip()
    settings.vpn_subnet = os.environ.get("ORBIT_VPN_SUBNET") or settings.vpn_subnet
    settings.vpn_server_url = os.environ.get("ORBIT_VPN_SERVER_URL") or None
    if os.environ.get("ORBIT_VPN_PEERS_FILE"):
        settings.vpn_peers_file = Path(os.environ["ORBIT_VPN_PEERS_FILE"]).expanduser()
    settings.docker_path = os.environ.get("ORBIT_DOCKER", settings.docker_path)
    settings.task_timezone = os.environ.get("ORBIT_TASK_TIMEZONE", settings.task_timezone)
    if os.environ.get("ORBIT_APNS_KEY_FILE"):
        settings.apns_key_file = Path(os.environ["ORBIT_APNS_KEY_FILE"]).expanduser()
        settings.apns_key_id = os.environ.get("ORBIT_APNS_KEY_ID")
        settings.apns_team_id = os.environ.get("ORBIT_APNS_TEAM_ID")
        settings.apns_topic = os.environ.get("ORBIT_APNS_TOPIC")
        settings.apns_environment = os.environ.get("ORBIT_APNS_ENVIRONMENT", "production")
        if not (settings.apns_key_id and settings.apns_team_id and settings.apns_topic):
            raise ValueError("ORBIT_APNS_KEY_FILE needs ORBIT_APNS_KEY_ID, ORBIT_APNS_TEAM_ID and ORBIT_APNS_TOPIC")
    if dev:
        settings.agents.setdefault("fake", AgentConfig(name="fake", kind="fake"))
        settings.default_agent = settings.default_agent or "fake"
    if settings.default_agent:
        default = settings.agents.get(settings.default_agent)
        if default is None:
            raise ValueError(f"default agent {settings.default_agent!r} is not configured")
        if default.kind != "fake":
            # A real agent holds one person's memory and files; it must never
            # be shared by falling back to it.
            raise ValueError("the default agent must be of kind 'fake'")
    return settings
