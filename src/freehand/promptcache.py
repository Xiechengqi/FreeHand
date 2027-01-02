"""Whether a background request would be paid for mostly from the provider's prompt cache. Nobody asked for such a
request, so one that would bill the whole conversation again is not sent.

No provider says beforehand what its cache holds. The call trace has the next best thing: the last request exactly as
it was sent, when, and how much of it the provider said it had read from its cache or written to it."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from freehand.runtime.agent import Agent

MAX_AGE_S = 240            # Anthropic keeps an entry for five minutes from the start of the request that used it
MIN_SHARE = 0.8            # of the new request, by the last one's count, that the cache has to hold
TAIL = 1 << 20
# What may differ from the last request and leave its prefix as it was. For Claude, a changed tool_choice does not.
OUTPUT_LIMITS = {"max_tokens", "max_completion_tokens", "max_output_tokens"}


class Cold(Exception):
    """The cache would not cover the request. Nothing was sent."""


def _last_exchange(path: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The last request in the trace and its answer, if it has one."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - TAIL))
            lines = f.read().splitlines()
    except OSError:
        return None
    answer = None
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:                        # cut by the seek, or by a crash
            continue
        if rec.get("kind") == "response" and answer is None:
            answer = rec
        elif rec.get("kind") == "request":
            return (rec, answer) if answer and answer.get("n") == rec.get("n") and answer.get("ok") else None
    return None


def _count(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _unmarked(item: dict[str, Any]) -> dict[str, Any]:
    """*item* without cache breakpoints. They move to the newest message with every request, and where one goes, Chat
    Completions turns the message's text into a list with that text in it."""
    content = item.get("content")
    if not isinstance(content, list):
        return item
    blocks = [{k: v for k, v in b.items() if k != "cache_control"} if isinstance(b, dict) else b for b in content]
    if len(blocks) == 1 and isinstance(blocks[0], dict) and blocks[0].keys() == {"type", "text"}:
        if blocks[0]["type"] == "text":
            return {**item, "content": blocks[0]["text"]}
    return {**item, "content": blocks}


class Warm:
    """What the cache should hold after the last request of *agent*. Raises Cold if that is too little."""

    def __init__(self, agent: Agent) -> None:
        found = _last_exchange(agent.trace.requests)
        if not found:
            raise Cold("no finished request to compare with")
        self.sent, answer = found
        self.items = list(agent.trace.last)
        self.blobs = agent.trace.blobs
        if self.sent["n"] != agent.trace.n or self.sent["items"] != len(self.items):
            raise Cold("the conversation went on elsewhere")
        usage = answer.get("usage") if isinstance(answer.get("usage"), dict) else {}
        details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        self.tokens = _count(details.get("cached_tokens")) + _count(details.get("cache_write_tokens"))
        # The last reply is new to the cache, and so is the instruction after it.
        if self.tokens < MIN_SHARE * (_count(usage.get("input_tokens")) + _count(usage.get("output_tokens"))) or (
                not self.tokens):
            raise Cold("the last request was not cached")
        self.check_age()

    @property
    def settings(self) -> str:
        """Identifies the model, tools and settings of the conversation's requests."""
        return str(self.sent["frame"])

    def check_age(self) -> None:
        if not 0 <= time.time() - self.sent["ts"] < MAX_AGE_S:
            raise Cold("the cache may have expired")

    def check(self, body: dict[str, Any], key: str) -> None:
        """Raise Cold unless *body*, which is about to be sent, begins as the last request did."""
        self.check_age()
        if key != self.sent["key"]:
            raise Cold("another request format")
        recorded = self._recorded({self.settings, *self.items})
        before = recorded[self.settings]
        free = OUTPUT_LIMITS | (set() if "claude" in str(body.get("model")).lower() else {"tool_choice"})
        for name in (set(before) | set(body)) - free - {key}:
            if before.get(name) != body.get(name):
                raise Cold(f"{name} changed")
        items, old = body[key], [_unmarked(recorded[h]) for h in self.items]
        new = [_unmarked(item) for item in items[:len(old)]]
        # Claude's closing system note goes out as the person's once others follow it, with the same words. The cache
        # holds everything before it.
        if new and old[-1].get("role") == "system" and new[-1].get("role") == "user":
            new[-1] = {**new[-1], "role": "system"}
        if len(items) <= len(old) or new != old:
            raise Cold("the conversation changed")

    def _recorded(self, hashes: set[str]) -> dict[str, Any]:
        found = {}
        try:
            with self.blobs.open(encoding="utf-8") as f:
                for line in f:
                    if line[6:70] in hashes:
                        found[line[6:70]] = json.loads(line)["v"]
        except (OSError, ValueError, KeyError):
            pass
        if len(found) < len(hashes):
            raise Cold("the last request cannot be read")
        return found

    def used(self, response: dict[str, Any]) -> bool:
        """Whether the provider did read the conversation from its cache."""
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        return _count(details.get("cached_tokens")) >= self.tokens / 2


class CachedOnly(Agent):
    """A disposable agent whose provider cannot send a request the cache would not cover."""

    warm: Warm

    def sending(self, body: dict[str, Any], key: str, cache_points: list[int] | None = None) -> None:
        self.warm.check(body, key)                # the last thing a provider does before it connects
        super().sending(body, key, cache_points)
