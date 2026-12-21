"""The person's own agent: personality, memory and tasks. See manage.py."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from .. import manage
from ..db import new_id
from ..errors import ApiError
from ..deps import Auth

router = APIRouter(tags=["agent"])
log = logging.getLogger("orbit.agent")


class Personality(BaseModel):
    text: str = Field(max_length=40_000, description="The agent's SOUL.md, as plain text.")


class Memory(BaseModel):
    id: str
    kind: str = Field(description="`user`: about the person. `agent`: the agent's own notes.")
    text: str


class MemoryList(BaseModel):
    items: list[Memory]


class MemoryText(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)


class Task(BaseModel):
    id: str
    name: str
    prompt: str
    schedule: str = Field(description="The schedule as Hermes holds it (a cron expression).")
    time: str | None = Field(description="HH:MM, when the schedule is a plain time of day.")
    days: list[int] | None = Field(description="0 (Sunday) to 6; empty means every day.")
    enabled: bool
    next_run_at: str | None
    last_run_at: str | None
    last_status: str | None
    silent: bool = Field(default=False, description="The last run chose to say nothing.")


class TaskList(BaseModel):
    items: list[Task]


class NewTask(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    prompt: str = Field(min_length=1, max_length=4_000)
    time: str = Field(description="HH:MM")
    days: list[int] = Field(default_factory=list, max_length=7)


class TaskResult(BaseModel):
    ran_at: str | None
    text: str


class Ability(BaseModel):
    name: str
    title: str = Field(description="Hermes' own English name for the toolset.")
    enabled: bool


class AbilityList(BaseModel):
    items: list[Ability]


class Switch(BaseModel):
    enabled: bool


class Connection(BaseModel):
    name: str
    target: str
    enabled: bool


class ConnectionList(BaseModel):
    items: list[Connection]


class NewConnection(BaseModel):
    name: str = Field(max_length=31)
    url: str = Field(max_length=510)
    token: str | None = Field(default=None, max_length=4_000, description="Key for the service, if it needs one.")


def _platform(request: Request, auth) -> str:
    """The Hermes platform the app reaches the agent by: its tools are the
    ones that count."""
    agents = request.app.state.agents
    name = agents.resolve(auth.user_id, request.query_params.get("agent")) or agents.own_name(auth.user_id)
    return manage.APP_PLATFORM if name in agents.channels() else manage.PLATFORM


def _box(request: Request, auth) -> manage.Container:
    """My own agent's container, or with `?agent=<name>` one of my extra
    agents'. An agent the server only points at has none (503)."""
    agents = request.app.state.agents
    return agents.container_for(auth.user_id, agents.resolve(auth.user_id, request.query_params.get("agent")))


@router.get("/agent/personality", response_model=Personality, summary="The agent's personality")
async def get_personality(auth: Auth, request: Request) -> Personality:
    return Personality(text=await _box(request, auth).read("SOUL.md"))


@router.put("/agent/personality", response_model=Personality, summary="Replace the agent's personality")
async def put_personality(body: Personality, auth: Auth, request: Request) -> Personality:
    box = _box(request, auth)
    await box.write("SOUL.md", body.text.rstrip() + "\n")
    return Personality(text=await box.read("SOUL.md"))


@router.get("/agent/memories", response_model=MemoryList, summary="What the agent remembers")
async def get_memories(auth: Auth, request: Request) -> MemoryList:
    entries = await manage.list_memories(_box(request, auth))
    return MemoryList(items=[Memory(id=e.id, kind=e.kind, text=e.text) for e in entries])


@router.put("/agent/memories/{memory_id}", status_code=204, summary="Correct one memory")
async def put_memory(memory_id: str, body: MemoryText, auth: Auth, request: Request) -> Response:
    await manage.change_memory(_box(request, auth), memory_id, body.text)
    return Response(status_code=204)


@router.delete("/agent/memories/{memory_id}", status_code=204, summary="Forget one memory")
async def delete_memory(memory_id: str, auth: Auth, request: Request) -> Response:
    await manage.change_memory(_box(request, auth), memory_id, None)
    return Response(status_code=204)


@router.get("/agent/tasks", response_model=TaskList, summary="Tasks the agent does on its own")
async def get_tasks(auth: Auth, request: Request) -> TaskList:
    return TaskList(items=[Task(**t) for t in await manage.list_tasks(_box(request, auth))])


@router.post("/agent/tasks", response_model=TaskList, status_code=201, summary="Make a task")
async def post_task(body: NewTask, auth: Auth, request: Request) -> TaskList:
    box = _box(request, auth)
    await manage.create_task(
        box, body.name.strip(), body.prompt.strip(), body.time, body.days,
        request.app.state.settings.task_timezone,
    )
    return TaskList(items=[Task(**t) for t in await manage.list_tasks(box)])


async def _act(request: Request, auth, task_id: str, verb: str) -> Response:
    box = _box(request, auth)
    await manage.require_task(box, task_id)
    await box.hermes("cron", verb, task_id)
    return Response(status_code=204)


@router.post("/agent/tasks/{task_id}/pause", status_code=204, summary="Pause a task")
async def pause_task(task_id: str, auth: Auth, request: Request) -> Response:
    return await _act(request, auth, task_id, "pause")


@router.post("/agent/tasks/{task_id}/resume", status_code=204, summary="Resume a task")
async def resume_task(task_id: str, auth: Auth, request: Request) -> Response:
    return await _act(request, auth, task_id, "resume")


@router.delete("/agent/tasks/{task_id}", status_code=204, summary="Remove a task")
async def delete_task(task_id: str, auth: Auth, request: Request) -> Response:
    return await _act(request, auth, task_id, "remove")


@router.post("/agent/tasks/{task_id}/run", status_code=202, summary="Run a task now")
async def run_task(task_id: str, auth: Auth, request: Request) -> Response:
    """Starts the run and returns at once; the result is read with `/result`."""
    box = _box(request, auth)
    await manage.require_task(box, task_id)

    async def run() -> None:
        try:
            await box.hermes("cron", "run", task_id, timeout=900)
        except Exception as exc:  # The person sees the outcome under the task.
            log.warning("task run failed: %s", type(exc).__name__)

    task = asyncio.create_task(run())
    request.app.state.background.add(task)
    task.add_done_callback(request.app.state.background.discard)
    return Response(status_code=202)


@router.get("/agent/tasks/{task_id}/result", response_model=TaskResult, summary="A task's latest result")
async def task_result(task_id: str, auth: Auth, request: Request) -> TaskResult:
    return TaskResult(**await manage.last_result(_box(request, auth), task_id))


@router.get("/agent/abilities", response_model=AbilityList, summary="What the agent can do")
async def get_abilities(auth: Auth, request: Request) -> AbilityList:
    box = _box(request, auth)
    return AbilityList(items=[Ability(**a) for a in await manage.list_abilities(box, _platform(request, auth))])


@router.put("/agent/abilities/{name}", status_code=204, summary="Switch an ability on or off")
async def put_ability(name: str, body: Switch, auth: Auth, request: Request) -> Response:
    await manage.set_ability(_box(request, auth), name, body.enabled, _platform(request, auth))
    return Response(status_code=204)


@router.get("/agent/connections", response_model=ConnectionList, summary="Services the agent is connected to")
async def get_connections(auth: Auth, request: Request) -> ConnectionList:
    return ConnectionList(items=[Connection(**c) for c in await manage.list_connections(_box(request, auth))])


@router.post("/agent/connections", response_model=ConnectionList, status_code=201, summary="Connect a service")
async def post_connection(body: NewConnection, auth: Auth, request: Request) -> ConnectionList:
    box = _box(request, auth)
    await manage.add_connection(box, body.name.strip(), body.url.strip(), (body.token or "").strip() or None)
    return ConnectionList(items=[Connection(**c) for c in await manage.list_connections(box)])


@router.put("/agent/connections/{name}", status_code=204, summary="Switch a connection on or off")
async def put_connection(name: str, body: Switch, auth: Auth, request: Request) -> Response:
    box = _box(request, auth)
    await manage.require_connection(box, name)
    await box.hermes("mcp", "enable" if body.enabled else "disable", name)
    return Response(status_code=204)


@router.delete("/agent/connections/{name}", status_code=204, summary="Remove a connection")
async def delete_connection(name: str, auth: Auth, request: Request) -> Response:
    box = _box(request, auth)
    await manage.require_connection(box, name)
    await box.hermes("mcp", "remove", name, answers="y\n")
    return Response(status_code=204)


# --- Connections that need the person to sign in (OAuth) --------------------

LOGIN_LIFETIME = 600  # seconds a sign-in may stay open


class LoginStart(BaseModel):
    name: str = Field(max_length=31)
    url: str = Field(max_length=510)


class LoginStarted(BaseModel):
    login_id: str | None = Field(description="Empty when the service needed no sign-in and is connected already.")
    authorize_url: str | None = Field(description="Open this in a browser on the phone.")
    callback_port: int | None = Field(description="The phone's 127.0.0.1 port the service sends the browser back to.")


class LoginFinish(BaseModel):
    redirect_url: str = Field(max_length=8_000, description="The address the browser was sent back to.")


def _logins(request: Request) -> dict:
    state = request.app.state
    if not hasattr(state, "connection_logins"):
        state.connection_logins = {}
    return state.connection_logins


def _drop_login(request: Request, user_id: str) -> None:
    entry = _logins(request).pop(user_id, None)
    if entry:
        entry[1].stop()
        entry[2].cancel()


@router.post("/agent/connections/login", response_model=LoginStarted, status_code=201,
             summary="Start connecting a service that needs a sign-in")
async def start_connection_login(body: LoginStart, auth: Auth, request: Request) -> LoginStarted:
    _drop_login(request, auth.user_id)  # One sign-in at a time per person.
    login = manage.ConnectionLogin(_box(request, auth), body.name.strip(), body.url.strip())
    authorize_url = await login.start()
    if not authorize_url:
        return LoginStarted(login_id=None, authorize_url=None, callback_port=None)
    login_id = new_id()

    async def expire() -> None:
        await asyncio.sleep(LOGIN_LIFETIME)
        entry = _logins(request).get(auth.user_id)
        if entry and entry[0] == login_id:
            _drop_login(request, auth.user_id)

    _logins(request)[auth.user_id] = (login_id, login, asyncio.create_task(expire()))
    return LoginStarted(login_id=login_id, authorize_url=authorize_url, callback_port=login.port)


@router.post("/agent/connections/login/{login_id}", response_model=ConnectionList,
             summary="Finish a sign-in with the address the browser was sent back to")
async def finish_connection_login(login_id: str, body: LoginFinish, auth: Auth, request: Request) -> ConnectionList:
    entry = _logins(request).get(auth.user_id)
    if not entry or entry[0] != login_id:
        raise ApiError(404, "not_found", "No sign-in is waiting")
    login = entry[1]
    try:
        await login.finish(body.redirect_url.strip())
    finally:
        _drop_login(request, auth.user_id)
    return ConnectionList(items=[Connection(**c) for c in await manage.list_connections(login.box)])


@router.delete("/agent/connections/login/{login_id}", status_code=204, summary="Give up a sign-in")
async def cancel_connection_login(login_id: str, auth: Auth, request: Request) -> Response:
    entry = _logins(request).get(auth.user_id)
    if entry and entry[0] == login_id:
        login = entry[1]
        _drop_login(request, auth.user_id)
        try:
            await manage._keep_only_if_working(login.box, login.name)
        except ApiError:
            await login.forget()  # Nothing was kept, as it should be.
    return Response(status_code=204)
