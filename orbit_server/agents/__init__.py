"""Agent adapters and the registry that maps a user to their agent."""

from __future__ import annotations

import os
from pathlib import Path

from ..config import AgentConfig, Settings
from ..db import Database, new_id, now_iso
from ..errors import ApiError
from ..manage import LOCAL, Container, DockerContainer, LocalContainer
from .base import (
    Agent,
    AgentAttachment,
    AgentError,
    AgentEvent,
    AgentRequest,
    FileLost,
    FileOut,
    Heard,
    TextDelta,
    TextReplace,
    ToolProgress,
)
from .channel import HermesChannel
from .fake import FakeAgent
from .hermes import HermesAgent

__all__ = [
    "Agent",
    "AgentAttachment",
    "AgentError",
    "AgentEvent",
    "AgentRegistry",
    "AgentRequest",
    "FakeAgent",
    "FileLost",
    "FileOut",
    "Heard",
    "HermesAgent",
    "HermesChannel",
    "TextDelta",
    "TextReplace",
    "ToolProgress",
]


def build_agent(config: AgentConfig, settings: Settings) -> Agent:
    if config.kind == "fake":
        return FakeAgent()
    if config.channel_url:
        return HermesChannel(
            config.channel_url, config.api_key or "", max_file_bytes=settings.max_attachment_bytes
        )
    return HermesAgent(
        base_url=config.base_url or "",
        api_key=config.api_key or "",
        model=config.model,
        attachments_agent_path=config.attachments_agent_path,
        timeout=settings.agent_timeout_seconds,
    )


class AgentRegistry:
    """Resolves a user id to that user's agent, and to nobody else's."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        overrides: dict[str, Agent] | None = None,
        containers: dict[str, Container] | None = None,
    ):
        self._db = db
        self._settings = settings
        self._agents: dict[str, Agent] = dict(overrides or {})
        self._containers: dict[str, Container] = dict(containers or {})

    def names(self) -> set[str]:
        added = {r["name"] for r in self._db.all("SELECT name FROM added_agents")}
        return set(self._settings.agents) | set(self._agents) | added

    def _config(self, name: str | None) -> AgentConfig | None:
        """From the agent file, or for an agent added from the app, from the
        database and its key file."""
        if name is None:
            return None
        if name in self._settings.agents:
            return self._settings.agents[name]
        row = self._db.one("SELECT * FROM added_agents WHERE name = ?", (name,))
        if row is None:
            return None
        try:
            key = Path(row["key_file"]).read_text().strip()
        except OSError:
            raise ApiError(503, "agent_not_configured", "This agent's key is missing on the server") from None
        return AgentConfig(
            name=name, kind="hermes", base_url=row["base_url"], api_key=key, title=row["title"],
            channel_url=row["channel_url"],
        )

    def added_by(self, user_id: str) -> set[str]:
        rows = self._db.all("SELECT name FROM added_agents WHERE user_id = ?", (user_id,))
        return {r["name"] for r in rows}

    def add(self, user_id: str, title: str, base_url: str, api_key: str) -> str:
        """Keeps a Hermes the user pointed at, as one of their extra agents."""
        name = "x" + new_id()[:12]
        folder = self._settings.agent_keys_dir
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        key_file = folder / f"{name}.key"
        with os.fdopen(os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(api_key)
        now = now_iso()
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO added_agents (name, user_id, title, base_url, key_file, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (name, user_id, title, base_url, str(key_file), now),
            )
            self._db.execute(
                "INSERT INTO agent_links (user_id, agent_name, added_at) VALUES (?, ?, ?)", (user_id, name, now)
            )
        return name

    async def remove(self, user_id: str, name: str) -> None:
        """Forgets an agent the user added: its address and its key. The
        conversations with it stay readable."""
        row = self._db.one("SELECT * FROM added_agents WHERE name = ? AND user_id = ?", (name, user_id))
        if row is None:
            raise ApiError(404, "not_found", "Agent not found")
        with self._db.transaction():
            self._db.execute("DELETE FROM agent_links WHERE agent_name = ?", (name,))
            self._db.execute("DELETE FROM added_agents WHERE name = ?", (name,))
        Path(row["key_file"]).unlink(missing_ok=True)
        agent = self._agents.pop(name, None)
        if agent is not None:
            await agent.aclose()

    def channels(self) -> dict[str, HermesChannel]:
        """The agents that talk through the app channel, by name."""
        configs = list(self._settings.agents.values())
        for row in self._db.all("SELECT name FROM added_agents WHERE channel_url IS NOT NULL"):
            try:
                config = self._config(row["name"]) if row["name"] not in self._agents else None
            except ApiError:
                config = None  # its key is missing; it cannot be reached anyway
            if config is not None:
                configs.append(config)
        for config in configs:
            if config.channel_url and config.name not in self._agents:
                self._agents[config.name] = build_agent(config, self._settings)
        return {name: a for name, a in self._agents.items() if isinstance(a, HermesChannel)}

    def people_of(self, name: str) -> list[str]:
        """Who an agent writes to when it writes on its own: the people whose
        own agent it is, else the person it is linked to."""
        rows = self._db.all("SELECT user_id FROM agent_bindings WHERE agent_name = ? ORDER BY user_id", (name,))
        if not rows:
            rows = self._db.all("SELECT user_id FROM agent_links WHERE agent_name = ?", (name,))
        return [r["user_id"] for r in rows]

    def own_name(self, user_id: str) -> str | None:
        name = self._db.scalar("SELECT agent_name FROM agent_bindings WHERE user_id = ?", (user_id,))
        return name or self._settings.default_agent

    def linked(self, user_id: str) -> list[str]:
        rows = self._db.all("SELECT agent_name FROM agent_links WHERE user_id = ? ORDER BY added_at", (user_id,))
        return [r["agent_name"] for r in rows if r["agent_name"] in self.names()]

    def resolve(self, user_id: str, agent: str | None) -> str | None:
        """The name to store on a conversation: None for the user's own
        agent, the name for one of their extra agents. Anything else is not
        theirs and does not exist as far as they can tell."""
        if agent is None or agent == self.own_name(user_id):
            return None
        if agent not in self.linked(user_id):
            raise ApiError(404, "not_found", "Agent not found")
        return agent

    def describe(self, user_id: str) -> list[dict]:
        """The user's agents, their own first."""
        items = []
        own = self.own_name(user_id)
        mine = self.added_by(user_id)
        for name in ([own] if own in self.names() else []) + self.linked(user_id):
            config = self._config(name)
            items.append(
                {
                    "name": name,
                    "title": None if name == own else ((config.title if config else None) or name.capitalize()),
                    "own": name == own,
                    "manageable": name in self._containers or bool(config and config.container),
                    "removable": name in mine,
                }
            )
        return items

    def _still_theirs(self, user_id: str, agent: str | None) -> str | None:
        if agent is None:
            return self.own_name(user_id)
        if agent not in self.linked(user_id):
            raise ApiError(503, "agent_not_configured", "This agent is no longer set up for this user")
        return agent

    def for_user(self, user_id: str, agent: str | None = None) -> Agent:
        """`agent` is what resolve() returned for this user when the
        conversation was made. It is checked again: the agent may have been
        taken away since."""
        name = self._still_theirs(user_id, agent)
        if name is None or name not in self.names():
            raise ApiError(503, "agent_not_configured", "No agent is set up for this user yet")
        if name not in self._agents:
            self._agents[name] = build_agent(self._config(name), self._settings)
        return self._agents[name]

    def named(self, name: str) -> Agent:
        """An agent by its name, for what belongs to no one person (rooms)."""
        if name not in self.names():
            raise ApiError(503, "agent_not_configured", "No agent is set up for rooms")
        if name not in self._agents:
            self._agents[name] = build_agent(self._config(name), self._settings)
        return self._agents[name]

    def container_for(self, user_id: str, agent: str | None = None) -> Container:
        """The container of that user's own agent, and of nobody else's."""
        name = self._still_theirs(user_id, agent)
        return self.container_of(name)

    def container_of(self, name: str | None) -> Container:
        """An agent's container by its name, for what belongs to no one
        person (a staff's season)."""
        if name and name in self._containers:
            return self._containers[name]
        config = self._config(name)
        if config is None or not config.container:
            raise ApiError(503, "agent_not_manageable", "This agent cannot be looked after from the app yet")
        if config.container == LOCAL:
            # Running inside the agent's own Hermes (the app plugin).
            self._containers[name] = LocalContainer(config.container_data_dir)
        else:
            self._containers[name] = DockerContainer(
                self._settings.docker_path, config.container, config.container_data_dir
            )
        return self._containers[name]

    async def aclose(self) -> None:
        for agent in self._agents.values():
            await agent.aclose()
