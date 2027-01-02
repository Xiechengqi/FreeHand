"""Single, optional requests to local scripted providers; nothing here contacts a model service."""
from __future__ import annotations

import json
import threading

import pytest

import test_server as api
from fake_providers import FakeAnthropic, text
from fakes import FakeResponses, say
from repl_driver import wait_until
from freehand import session, suggestions
from freehand.runtime.agent import Agent

client = api.client


def finished(manager):
    wait_until(lambda: manager.saved.get("status") != "pending", what="the background suggestion")
    return manager.saved


def warm_conversation(tmp_path, monkeypatch, *then):
    import test_prompt_cache as cache
    session.save_setting("next_question", True)
    monkeypatch.setattr(Agent, "credentials", lambda self, force_refresh=False: ("test-key", "api_key"))
    srv = FakeAnthropic([[text("Fixed.")], *then], usage=cache.CACHED)
    return srv, cache.conversation(tmp_path, srv)


@pytest.mark.parametrize("reply", ["", "  ", "x" * 161, "one\ntwo", "```bad```", "# Heading", "- Option"])
def test_empty_or_malformed_suggestions_are_not_displayed(reply):
    assert suggestions.clean(reply) == ""


def test_pending_on_service_restart_and_cancellation_before_request_do_not_retry(tmp_path):
    path = tmp_path / "suggestion.json"
    path.write_text(json.dumps({"turn": "one", "status": "pending", "text": ""}))
    manager = suggestions.Suggestions(path, lambda _: None)
    agent = Agent(tmp_path / "session")
    assert manager.request("one", agent)["status"] == "cancelled"
    manager.cancel("two")
    assert manager.request("two", agent) == {"turn": "two", "status": "cancelled", "text": ""}


@pytest.mark.parametrize("timeout", [False, True])
def test_running_request_can_be_cut_and_late_results_are_discarded(tmp_path, monkeypatch, isolated_home, timeout):
    srv, agent = warm_conversation(tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()
    cancelled = []
    original_cancel = Agent.cancel

    def cancel(agent):
        cancelled.append(True)
        original_cancel(agent)

    def credentials(agent, force_refresh=False):
        started.set()
        release.wait(5)
        return "test-key", "api_key"

    monkeypatch.setattr(Agent, "credentials", credentials)
    monkeypatch.setattr(Agent, "cancel", cancel)
    monkeypatch.setattr(suggestions, "TIMEOUT_S", 0.1 if timeout else 10)
    manager = suggestions.Suggestions(tmp_path / "suggestion.json", lambda _: None)
    turn = suggestions.turn_id(agent)
    manager.request(turn, agent)
    try:
        assert started.wait(5)
        if timeout:
            wait_until(lambda: cancelled, what="the timeout to cancel the request")
        else:
            manager.cancel(turn)
            assert cancelled
        release.set()
        wait_until(lambda: manager.agent is None, what="the cancelled job to clean up")
        assert finished(manager)["status"] == "cancelled" and not manager.saved["text"]
        assert len(srv.requests) == 1
    finally:
        release.set()
        manager.cancel()
        srv.close()


def create(client, tmp_path):
    session.set_trust(tmp_path, True)
    status, made = client.request("/api/sessions", {})
    assert status == 200
    return made["id"], client.hub.controller(made["id"])


def test_setting_defaults_scopes_and_boolean_validation(client, tmp_path):
    assert client.request("/api/settings")[1]["values"]["next_question"] is None
    sid, first = create(client, tmp_path)
    assert not first.state()["next_question"] and first.state()["suggestion_turn"] is None
    for value in (True, False, None):
        status, settings = client.request("/api/settings", {"key": "next_question", "value": value})
        assert status == 200 and settings["values"]["next_question"] is value
        _, controller = create(client, tmp_path)
        assert controller.state()["next_question"] is (value is True)
    assert first.state()["next_question"] is False
    for value in (1, 0, "true", [], {}):
        assert client.request("/api/settings", {"key": "next_question", "value": value})[0] == 400
        assert client.request(f"/api/sessions/{sid}/config", {"key": "next_question", "value": value})[0] == 409
    first.busy = True
    assert client.request(f"/api/sessions/{sid}/config", {"key": "next_question", "value": True})[0] == 200
    assert not first.pending and not first.state()["next_question"]
    assert session.read_settings()["next_question"] is True
    first.busy = False
    first.apply_pending()
    assert first.state()["next_question"] is True and session.read_settings()["next_question"] is True


def test_api_generates_only_after_completed_turn_and_never_changes_agent_context_or_accounting(client, tmp_path):
    srv = FakeResponses([[say("Fixed it. Want a regression test?")], [say("Add a regression test")]])
    try:
        session.save_setting("api_base", srv.url)
        sid, c = create(client, tmp_path)
        c.send("Fix this failure")
        wait_until(lambda: not c.busy, what="the main turn")
        turn = c.state()["suggestion_turn"]
        path = f"/api/sessions/{sid}/suggestion"
        assert turn and client.request(path, {"turn": "wrong"})[1]["status"] == "stale"
        assert client.request(path, {"turn": turn})[1]["status"] == "disabled"
        c.configure("next_question", True)
        before = (c.dir / "transcript.json").read_bytes(), (c.dir / ".state" / "meta.json").read_bytes()
        c.mine()
        assert client.request(path, {"turn": turn})[0] == 200
        assert finished(c.suggestions)["text"] == "Add a regression test"
        assert before == ((c.dir / "transcript.json").read_bytes(), (c.dir / ".state" / "meta.json").read_bytes())
        assert client.request(path, {"turn": turn})[1]["text"] == "Add a regression test"
        assert len(srv.requests) == 2
        assert any(e["type"] == "suggestion" for e in c.buffer)
        c.busy = True
        assert client.request(path, {"turn": turn})[1]["status"] == "disabled"
        c.busy = False
        c.emit({"type": "turn_end", "status": "error", "summary": "failed"})
        assert client.request(path, {"turn": turn})[1]["status"] == "stale"
        assert len(srv.requests) == 2
    finally:
        srv.close()


def test_failure_is_silent_and_is_not_retried_whatever_the_settings_allow(tmp_path, monkeypatch, isolated_home):
    srv, agent = warm_conversation(tmp_path, monkeypatch, ("error", 503, {"error": {"message": "test unavailable"}}))
    agent.cfg.update(request_max_retries=100, stream_max_retries=100, unbounded_connection_retries=True)
    manager = suggestions.Suggestions(tmp_path / "suggestion.json", lambda _: None)
    try:
        turn = suggestions.turn_id(agent)
        manager.request(turn, agent)
        assert finished(manager)["status"] == "failed"
        assert manager.request(turn, agent)["status"] == "failed"
        assert len(srv.requests) == 2
    finally:
        manager.cancel()
        srv.close()


def test_enabled_setting_alone_never_starts_a_request_and_stale_events_are_suppressed(client, tmp_path):
    _, controller = create(client, tmp_path)
    controller.configure("next_question", True)
    controller.emit({"type": "turn_end", "status": "replied", "summary": "done"})
    turn = controller.state()["suggestion_turn"]
    assert turn and not controller.suggestions.saved and controller.suggestions.agent is None
    controller.invalidate_suggestion(persist=False)
    controller.publish_suggestion({"turn": turn, "status": "ready", "text": "Continue"})
    assert not any(event["type"] == "suggestion" for event in controller.buffer)
    marker = json.loads((controller.dir / ".state" / "workbench.json").read_text())
    assert marker["turn_id"] == turn
    controller.invalidate_suggestion()
    assert "turn_id" not in json.loads((controller.dir / ".state" / "workbench.json").read_text())


def test_reopened_controller_preserves_completed_turn_and_cached_prediction(client, tmp_path):
    from freehand.control import Controller

    _, controller = create(client, tmp_path)
    controller.configure("next_question", True)
    controller.emit({"type": "turn_end", "status": "replied", "summary": "done"})
    turn = controller.state()["suggestion_turn"]
    cached = {"turn": turn, "status": "ready", "text": "Add a regression test"}
    controller.suggestions.save(cached)
    controller.closed = True
    reopened = Controller(controller.dir, controller.cwd)
    try:
        assert reopened.state()["suggestion_turn"] == turn
        assert reopened.suggest(turn) == cached
        assert reopened.suggestions.agent is None
    finally:
        reopened.closed = True
        reopened.suggestions.cancel()
