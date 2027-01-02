"""A request nobody asked for is sent only when the provider's prompt cache should pay for most of it."""
import json
import threading
import time

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, tool_use
from fakes import FakeResponses, say
from freehand import promptcache, session, suggestions
from freehand.runtime import providers
from freehand.runtime.agent import Agent
from repl_driver import wait_until

CACHED = {"input_tokens": 100, "cache_creation_input_tokens": 50, "cache_read_input_tokens": 9850}
CHAT_CACHED = {"prompt_tokens": 10000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 9800}}
COLD = {"input_tokens": 10000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


@pytest.fixture(autouse=True)
def enabled(monkeypatch, isolated_home):
    session.save_setting("next_question", True)
    monkeypatch.setattr(Agent, "credentials", lambda self, force_refresh=False: ("test-key", "api_key"))


def main_turn(agent, message="Fix the bug"):
    """One real request of the conversation, and its reply, as the agent loop leaves them."""
    agent.items.append(agent.provider.user([{"type": "input_text", "text": message}]))
    kept, _, _ = agent.provider.digest(agent._send_once("test-key", "api_key"))
    agent.items.extend(kept)
    agent.save_transcript()


def conversation(tmp_path, srv, provider="anthropic", **cfg):
    agent = Agent(tmp_path / "session")
    agent.log_to_stderr = False
    agent.cfg.update(provider=provider, api_base=srv.url, workdir=str(tmp_path),
                     model="claude-opus-5-5" if provider == "anthropic" else "fake", **cfg)
    agent.provider = providers.get(provider)
    agent.prompt = "The system prompt"
    main_turn(agent)
    return agent


def ask(agent, manager=None):
    manager = manager or suggestions.Suggestions(agent.state_dir / "suggestion.json", lambda _: None)
    manager.request(suggestions.turn_id(agent), agent)
    wait_until(lambda: manager.saved.get("status") != "pending", what="the suggestion")
    wait_until(lambda: manager.agent is None, what="its request to end")
    return manager


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_a_warm_cache_gets_the_same_request_with_one_message_more(tmp_path, provider):
    factory, script = {"openai-responses": (FakeResponses, [[say("Fixed.")], [say("Add a test")]]),
                       "openai-chat": (lambda script: FakeChat(script, usage=CHAT_CACHED),
                                       [{"content": "Fixed."}, {"content": "Add a test"}]),
                       "anthropic": (FakeAnthropic, [[text("Fixed.")], [text("Add a test")]])}[provider]
    srv = factory(script)
    try:
        agent = conversation(tmp_path, srv, provider, request_extra={"provider": {"data_collection": "deny"}})
        before = (agent.h / "transcript.json").read_bytes(), json.dumps(agent.meta)
        assert ask(agent).saved["text"] == "Add a test"
        main, extra = srv.requests
        key = "input" if provider == "openai-responses" else "messages"
        limits = {"max_tokens", "max_completion_tokens", "max_output_tokens"}
        changed = {name for name in main.keys() | extra.keys() if main.get(name) != extra.get(name)} - {key}
        assert changed <= limits | (set() if provider == "anthropic" else {"tool_choice"})
        assert "Predict the person's next message" in json.dumps(extra[key][-1])
        assert before == ((agent.h / "transcript.json").read_bytes(), json.dumps(agent.meta))
    finally:
        srv.close()


def test_claude_behind_openrouter_is_recognized_though_its_breakpoints_move(tmp_path, monkeypatch):
    srv = FakeChat([{"content": "Fixed."}, {"content": "Done."}, {"content": "Add a test"}], usage=CHAT_CACHED)
    monkeypatch.setattr(providers, "_chat_target", lambda base, model: ("openrouter.ai", model, "claude-opus-5.6"))
    try:
        agent = conversation(tmp_path, srv, "openai-chat")
        agent.cfg["model"] = "anthropic/claude-opus-5.6"
        main_turn(agent, "Go on")
        assert "cache_control" in json.dumps(srv.requests[1]["messages"][-1])
        assert "cache_control" not in json.dumps(srv.requests[1]["messages"][1])
        assert ask(agent).saved["text"] == "Add a test"
        assert "tool_choice" not in srv.requests[2]
        # a word changed in an earlier message is still a change
        main_turn(agent, "And now?")
        agent.items[0] = {**agent.items[0], "content": "Fix the bugs"}
        agent.save_transcript()
        assert ask(agent).saved["status"] == "skipped" and len(srv.requests) == 4
    finally:
        srv.close()


def test_a_closing_system_note_does_not_stop_suggestions(tmp_path):
    """Claude gets the status line as a system message while it is the last one, and as the person's after that."""
    srv = FakeAnthropic([[text("Looking.")], [text("Fixed.")], [text("Add a test")]], usage=CACHED)
    try:
        agent = conversation(tmp_path, srv)
        agent.items.append(agent.provider.user([{"type": "input_text", "text": "Go on"}]))
        agent.items.append({"role": "system", "content": "[harness] turn 1"})
        kept, _, _ = agent.provider.digest(agent._send_once("test-key", "api_key"))
        agent.items.extend(kept)
        agent.save_transcript()
        assert srv.requests[1]["messages"][-1]["role"] == "system"
        assert ask(agent).saved["text"] == "Add a test"
    finally:
        srv.close()


def expire(agent, monkeypatch):
    now = time.time()
    monkeypatch.setattr(promptcache.time, "time", lambda: now + promptcache.MAX_AGE_S + 1)


def edit(agent, monkeypatch):
    agent.items[0] = agent.provider.user([{"type": "input_text", "text": "Something shorter"}])
    agent.save_transcript()


@pytest.mark.parametrize("change", [
    expire, edit,
    lambda agent, _: agent.cfg.update(model="claude-sonnet-5-5"),
    lambda agent, _: agent.cfg.update(reasoning_effort="max"),
    lambda agent, _: setattr(agent, "prompt", "Another system prompt"),
    lambda agent, monkeypatch: monkeypatch.setattr(Agent, "tools", property(lambda self: [])),
], ids=["expired", "edited", "model", "effort", "prompt", "tools"])
def test_nothing_is_sent_when_the_cache_no_longer_fits(tmp_path, monkeypatch, change):
    srv = FakeAnthropic([[text("Fixed.")], [text("MUST NOT BE ASKED FOR")]], usage=CACHED)
    try:
        agent = conversation(tmp_path, srv)
        change(agent, monkeypatch)
        assert ask(agent).saved == {"turn": suggestions.turn_id(agent), "status": "skipped", "text": ""}
        assert len(srv.requests) == 1                      # the conversation's own
    finally:
        srv.close()


def test_nothing_is_sent_when_the_provider_reports_no_cache(tmp_path):
    srv = FakeAnthropic([[text("Fixed.")], [text("MUST NOT BE ASKED FOR")]], usage=COLD)
    try:
        assert ask(conversation(tmp_path, srv)).saved["status"] == "skipped"
        assert len(srv.requests) == 1
    finally:
        srv.close()


def test_one_miss_ends_suggestions_until_the_settings_change(tmp_path):
    srv = FakeAnthropic([[text("Fixed.")], [text("Add a test")], [text("Done.")], [text("Released.")],
                         [text("Write the notes")]], usage=CACHED)
    try:
        agent = conversation(tmp_path, srv)
        srv.usage = COLD                                   # the cache looked warm, and was not
        manager = ask(agent)
        assert manager.saved["text"] == "Add a test" and len(srv.requests) == 2       # paid for, so shown
        srv.usage = CACHED
        main_turn(agent, "Add a test")
        assert ask(agent, manager).saved["status"] == "skipped" and len(srv.requests) == 3
        # the same after a restart
        assert ask(agent, suggestions.Suggestions(manager.path, lambda _: None)).saved["status"] == "skipped"
        agent.cfg["model"] = "claude-sonnet-5-5"
        main_turn(agent, "Release it")
        assert ask(agent, manager).saved["text"] == "Write the notes" and len(srv.requests) == 5
    finally:
        srv.close()


def test_two_requests_for_nothing_end_suggestions_too(tmp_path):
    marker = tmp_path / "MUST_NOT_EXIST"
    use = tool_use("bash", 1, command=f"touch {marker}")
    srv = FakeAnthropic([[text("One")], [use], [text("Two")], ([text("Thinking aloud")], "max_tokens"), [text("Three")]],
                        usage=CACHED)
    try:
        agent = conversation(tmp_path, srv)
        manager = ask(agent)
        for message in ("Second", "Third"):
            main_turn(agent, message)
            ask(agent, manager)
            assert not manager.saved["text"]
        assert manager.saved["status"] == "skipped" and len(srv.requests) == 5 and not marker.exists()
    finally:
        srv.close()


def test_typing_first_is_not_held_against_suggestions(tmp_path, monkeypatch):
    srv = FakeAnthropic([[text("Fixed.")]], usage=CACHED)
    started = threading.Event()
    try:
        agent = conversation(tmp_path, srv)

        def slow(self, token, kind):
            self._req = 1
            started.set()
            self._cancel.wait(5)
            self._check_cancel()

        monkeypatch.setattr(Agent, "_send_once", slow)
        manager = suggestions.Suggestions(agent.state_dir / "suggestion.json", lambda _: None)
        manager.request(suggestions.turn_id(agent), agent)
        assert started.wait(5)
        manager.cancel()
        wait_until(lambda: manager.agent is None, what="the request to end")
        assert manager.saved["status"] == "cancelled" and not manager.given_up_path.exists()
    finally:
        srv.close()
