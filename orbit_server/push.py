"""Outgoing notifications: a durable queue and a provider interface.

The only provider so far writes a log line. APNs arrives in phase 4 as another
PushProvider; the queue and its callers stay the same.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Protocol

from .db import Database, new_id, now_iso

log = logging.getLogger("orbit.push")

MAX_ATTEMPTS = 5


@dataclass(frozen=True)
class Notification:
    id: str
    user_id: str
    kind: str
    title: str
    body: str
    payload: dict
    device_push_tokens: list[str]
    topics: dict[str, str] = field(default_factory=dict)  # token -> app, for phones that said which


class PushProvider(Protocol):
    name: str

    async def send(self, notification: Notification) -> None:
        """Deliver one notification, or raise."""
        ...


class LogPushProvider:
    """Logs that a notification would be sent. Title and body are left out of
    the log on purpose: they can contain private text."""

    name = "log"

    async def send(self, notification: Notification) -> None:
        log.info(
            "push %s kind=%s user=%s devices=%d",
            notification.id,
            notification.kind,
            notification.user_id,
            len(notification.device_push_tokens),
        )


class PushQueue:
    def __init__(self, db: Database, provider: PushProvider):
        self._db = db
        self._provider = provider
        self.allowed = None  # asked before a notification goes out (alerts.py)

    def enqueue(self, user_id: str, kind: str, title: str, body: str, payload: dict | None = None) -> str:
        notification_id = new_id()
        title = self._team(title, payload)
        self._db.execute(
            "INSERT INTO push_queue (id, user_id, kind, title, body, payload, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)",
            (notification_id, user_id, kind, title, body, json.dumps(payload or {}), now_iso()),
        )
        return notification_id

    def _team(self, title: str, payload: dict | None) -> str:
        """With APP_PUSH_TEAM_NAME on, a notification about a staff has the
        staff's own name as its title, so a phone in several teams shows which
        one it is about. Off by default: the title is as the sender wrote it."""
        import os
        staff = (payload or {}).get("staff_id")
        if not staff or os.environ.get("APP_PUSH_TEAM_NAME", "").strip().lower() not in ("1", "true", "yes", "on"):
            return title
        row = self._db.one("SELECT name FROM staffs WHERE id = ?", (staff,))
        return row["name"] if row and row["name"] and row["name"] != staff else title

    async def dispatch_pending(self) -> int:
        """Send everything queued. Returns how many were sent."""
        sent = 0
        rows = self._db.all("SELECT * FROM push_queue WHERE status = 'queued' ORDER BY created_at")
        for row in rows:
            taken = self._db.execute(
                "UPDATE push_queue SET busy_until = ? WHERE id = ? AND status = 'queued'"
                " AND (busy_until IS NULL OR busy_until < ?)", (now_iso(60), row["id"], now_iso())).rowcount
            if not taken:
                continue  # another process is sending it
            if self.allowed is not None and not self.allowed(row):
                self._db.execute("UPDATE push_queue SET status = 'failed', last_error = 'no_access' WHERE id = ?", (row["id"],))
                continue
            phones = self._db.all("SELECT push_token, push_topic FROM devices WHERE user_id = ? AND revoked_at IS NULL"
                                  " AND push_token IS NOT NULL", (row["user_id"],))
            notification = Notification(
                id=row["id"],
                user_id=row["user_id"],
                kind=row["kind"],
                title=row["title"],
                body=row["body"],
                payload=json.loads(row["payload"]),
                device_push_tokens=[p["push_token"] for p in phones],
                topics={p["push_token"]: p["push_topic"] for p in phones if p["push_topic"]},
            )
            try:
                await self._provider.send(notification)
            except Exception as exc:  # a provider failure must not lose the row
                attempts = row["attempts"] + 1
                status = "failed" if attempts >= MAX_ATTEMPTS else "queued"
                self._db.execute(
                    "UPDATE push_queue SET attempts = ?, status = ?, last_error = ?, busy_until = NULL WHERE id = ?",
                    (attempts, status, type(exc).__name__, row["id"]),
                )
                continue
            self._db.execute(
                "UPDATE push_queue SET status = 'sent', provider = ?, attempts = attempts + 1,"
                " sent_at = ? WHERE id = ?",
                (self._provider.name, now_iso(), row["id"]),
            )
            sent += 1
        return sent


class ApnsProvider:
    """Sends through Apple's push service with a token key (.p8).

    One request per device. A device Apple no longer knows is reported to
    `forget_token`, so the server stops sending to it. The notification fails
    (and is retried by the queue) only when no device could be reached for
    another reason.
    """

    name = "apns"
    HOSTS = {"production": "https://api.push.apple.com", "development": "https://api.sandbox.push.apple.com"}

    def __init__(self, key_file, key_id: str, team_id: str, topic: str, environment: str = "production",
                 forget_token=None, client=None):
        from cryptography.hazmat.primitives.serialization import load_pem_private_key

        self._key = load_pem_private_key(open(key_file, "rb").read(), password=None)
        self._key_id, self._team_id, self._topic = key_id, team_id, topic
        self._host = self.HOSTS[environment]
        self._forget = forget_token or (lambda token: None)
        self._client = client
        self._jwt: tuple[float, str] | None = None

    def _token(self) -> str:
        """Apple wants a fresh signed token at most once an hour."""
        import base64
        import time

        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

        now = time.time()
        if self._jwt and now - self._jwt[0] < 45 * 60:
            return self._jwt[1]

        def b64(data: bytes) -> str:
            return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

        header = b64(json.dumps({"alg": "ES256", "kid": self._key_id}).encode())
        claims = b64(json.dumps({"iss": self._team_id, "iat": int(now)}).encode())
        signature = self._key.sign(f"{header}.{claims}".encode(), ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(signature)
        token = f"{header}.{claims}.{b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"
        self._jwt = (now, token)
        return token

    def _http(self):
        if self._client is None:
            import importlib.util

            import httpx

            if importlib.util.find_spec("h2") is None:
                # Apple only speaks HTTP/2. The app plugin does not install h2,
                # since its pushes go through the relay.
                raise RuntimeError("Direct APNs needs the h2 package (httpx[http2]); use the push relay instead.")
            self._client = httpx.AsyncClient(http2=True, timeout=15)
        return self._client

    async def send(self, notification: Notification) -> None:
        if not notification.device_push_tokens:
            return
        aps: dict = {"alert": {"title": notification.title, "body": notification.body}, "sound": "default"}
        thread = notification.payload.get("conversation_id") or notification.payload.get("task_id")
        if thread:
            aps["thread-id"] = thread
        if notification.payload.get("conversation_id"):
            aps["category"] = "reply"  # the phone offers to answer from the notification
        body = {"aps": aps, "kind": notification.kind, **notification.payload}
        headers = {
            "authorization": f"bearer {self._token()}",
            "apns-topic": self._topic,
            "apns-push-type": "alert",
            "apns-priority": "10",
            "apns-collapse-id": notification.id[:64],
        }
        reached, failures = 0, []
        for device in notification.device_push_tokens:
            response = await self._http().post(f"{self._host}/3/device/{device}", json=body, headers=headers)
            if response.status_code == 200:
                reached += 1
                continue
            reason = ""
            try:
                reason = response.json().get("reason", "")
            except ValueError:
                pass
            if response.status_code == 410 or reason in ("BadDeviceToken", "Unregistered", "DeviceTokenNotForTopic"):
                self._forget(device)
                continue
            failures.append(f"{response.status_code} {reason}")
        if failures and not reached:
            raise RuntimeError("apns: " + ", ".join(failures))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class RelayPushProvider:
    """Sends through Orbit's push relay (push-relay/), for an app API that
    runs inside a Hermes and holds no Apple key itself. The relay answers per
    phone; phones Apple will never take again are forgotten."""

    name = "relay"

    def __init__(self, url: str, key: str, forget_token=None):
        self._url = url.rstrip("/") + "/v1/push"
        self._key = key
        self._forget = forget_token or (lambda token: None)
        self._client = None

    def _http(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=20)
        return self._client

    async def send(self, notification: Notification) -> None:
        if not notification.device_push_tokens:
            return
        apps: dict[str | None, list[str]] = {}
        for token in notification.device_push_tokens[:20]:
            apps.setdefault(notification.topics.get(token), []).append(token)
        sent, failed = False, []
        for topic, tokens in apps.items():
            result = await self._post(notification, topic, tokens)
            sent = sent or bool(result.get("sent"))
            failed += result.get("failed") or []
            for token in result.get("gone", []):
                self._forget(token)
        if failed and not sent:
            raise RuntimeError("push relay: " + ", ".join(str(f.get("status")) for f in failed))

    async def _post(self, notification: Notification, topic: str | None, tokens: list[str]) -> dict:
        conversation = notification.payload.get("conversation_id")
        body = {
            "device_tokens": tokens,
            "title": notification.title[:500],
            "body": notification.body[:2000],
            "payload": {"kind": notification.kind, **notification.payload},
            "collapse_id": notification.id[:64],
        }
        if topic:
            body["topic"] = topic
        thread = conversation or notification.payload.get("task_id")
        if thread:
            body["thread_id"] = thread
        if conversation:
            body["category"] = "reply"  # the phone offers to answer from the notification
        response = await self._http().post(self._url, json=body, headers={"authorization": f"Bearer {self._key}"})
        if response.status_code != 200:
            raise RuntimeError(f"push relay: {response.status_code}")
        return response.json()

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

