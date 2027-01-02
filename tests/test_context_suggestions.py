"""Suggestions in the terminal and web share the conversation's prefix, never a draft or an agent loop."""
import json
import threading

import pytest

import browser_ui
import test_next_question as existing
import test_web_timeline as timeline
from fake_providers import text
from fakes import FakeResponses, say
from freehand import session, suggestions
from freehand.runtime.agent import Agent
from repl_driver import Driver, wait_until

page = timeline.page


def enable():
    session.save_setting("next_question", True)


def check_prefix(srv):
    main, prediction = srv.requests
    for key in ("instructions", "tools", "model", "prompt_cache_key", "reasoning"):
        assert prediction[key] == main[key]
    assert prediction["input"][:len(main["input"])] == main["input"]
    assert prediction["tool_choice"] == "none"
    assert "Predict the person's next message" in str(prediction["input"][-1])
    assert prediction["max_output_tokens"] <= 512


def test_terminal_opt_in_ghost_accept_and_dismiss(tmp_path):
    srv = FakeResponses([[say("Would you like tests?")], [say("Add tests")]])
    session.save_setting("api_base", srv.url)
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        drv.send("/suggestions\r")
        wait_until(lambda: drv.app.asking == "Suggest your next message", timeout=4)
        drv.send("\x1b[B\r")
        wait_until(lambda: session.read_settings().get("next_question") is True, timeout=4)
        drv.wait_idle()
        assert not srv.requests
        drv.turn("Build it")
        area = drv.app.prompt
        wait_until(lambda: area._suggestion() == "Add tests", timeout=4)
        def drawn():
            screen = area.app.renderer.last_rendered_screen
            return screen and any("Add tests  Tab" in "".join(row[x].char for x in sorted(row))
                                  for row in screen.data_buffer.values())

        wait_until(drawn, timeout=3, what="the rendered ghost and Tab hint")
        assert not area.buffer.text and "Add tests" not in drv.out
        check_prefix(srv)
        drv.send("\r")
        drv.send("\t")
        wait_until(lambda: area.buffer.text == "Add tests", timeout=4)
        assert drv.app.turns_started == 1
        drv.send("\x15")
        wait_until(lambda: area._suggestion() == "Add tests", timeout=4)
        drv.send("\x1b[C")
        wait_until(lambda: area.buffer.text == "Add tests", timeout=4)
        drv.send("\x15\x1b")
        wait_until(lambda: not area.buffer.text and not drv.app.suggestion, timeout=4)
        assert len(srv.requests) == 2 and drv.app.turns_started == 1
        assert "Add tests" not in str(drv.app.agent.items)
    finally:
        drv.quit()
        srv.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_terminal_no_extra_request_when_off_or_after_an_early_draft(tmp_path, enabled):
    srv = FakeResponses([[say("Done")]])
    session.save_setting("api_base", srv.url)
    if enabled:
        enable()
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        drv.turn("Build it")
        if enabled:
            drv.send("draft only")
            wait_until(lambda: drv.app.prompt.buffer.text == "draft only")
        threading.Event().wait(0.45)
        assert len(srv.requests) == 1 and not drv.app.suggestion
        if enabled:
            drv.send("\x15")
    finally:
        drv.quit()
        srv.close()


def test_two_interfaces_share_one_request(tmp_path, monkeypatch, isolated_home):
    srv, agent = existing.warm_conversation(tmp_path, monkeypatch, [text("Run the regression tests")])
    path = agent.state_dir / "suggestion.json"
    first, second = [suggestions.Suggestions(path, lambda _: None) for _ in range(2)]
    turn = suggestions.turn_id(agent)
    try:
        first.request(turn, agent)
        second.request(turn, agent)
        assert existing.finished(first)["text"] == "Run the regression tests"
        assert second.request(turn, agent)["status"] == "ready" and len(srv.requests) == 2
    finally:
        first.cancel()
        second.cancel()
        srv.close()


def test_turning_it_off_during_setup_prevents_the_call(tmp_path, monkeypatch, isolated_home):
    srv, agent = existing.warm_conversation(tmp_path, monkeypatch, [text("A stale suggestion")])
    started, release = threading.Event(), threading.Event()

    def credentials(_):
        started.set()
        release.wait(5)
        return "test-key", "api_key"

    monkeypatch.setattr(Agent, "credentials", credentials)
    manager = suggestions.Suggestions(agent.state_dir / "suggestion.json", lambda _: None)
    try:
        manager.request(suggestions.turn_id(agent), agent)
        assert started.wait(3)
        session.save_setting("next_question", False)
        release.set()
        assert existing.finished(manager)["status"] == "cancelled" and len(srv.requests) == 1
    finally:
        release.set()
        manager.cancel()
        srv.close()


@pytest.mark.parametrize("reply", ["!touch marker", "/quit", "\x1b[2J", "line\rbreak"])
def test_no_command_or_control_as_a_suggestion(reply):
    assert not suggestions.clean(reply)


def test_web_real_turn_inherits_prefix_and_never_sends_the_hint(page, tmp_path):
    enable()
    session.set_trust(tmp_path, True)
    srv = FakeResponses([[say("Do you want tests?")], [say("Add regression tests")]])
    session.save_setting("api_base", srv.url)
    try:
        sid = page.eval("api('/api/sessions', {}).then(made => made.id)")
        page.eval(f"openSession({json.dumps(sid)}).then(() => true)")
        page.eval("api(at('message'), {text:'Fix this'}).then(() => true)")
        page.wait_for("!$('next-question').hidden", timeout=6)
        check_prefix(srv)
        assert page.eval("$('input').value") == ""
        page.eval("$('input').focus()")
        browser_ui.key(page, "Tab")
        assert page.eval("$('input').value") == "Add regression tests" and len(srv.requests) == 2
        assert not page.eval("$('log').textContent.includes('Add regression tests')")
    finally:
        srv.close()


def test_terminal_typing_cancels_only_the_pending_prediction(tmp_path, monkeypatch):
    enable()
    srv = FakeResponses([[say("What else?")]])
    session.save_setting("api_base", srv.url)
    started, release = threading.Event(), threading.Event()
    original = Agent._send_once

    def delayed(agent, token, kind):
        if agent._summary_request is None:
            return original(agent, token, kind)
        started.set()
        release.wait(5)
        return {"status": "completed", "output": [say("Late answer")]}

    monkeypatch.setattr(Agent, "_send_once", delayed)
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        drv.turn("Go")
        assert started.wait(4)
        drv.send("keep this draft")
        wait_until(lambda: drv.app.prompt.buffer.text == "keep this draft", timeout=3)
        release.set()
        wait_until(lambda: drv.app.suggestions.agent is None, timeout=3)
        assert drv.app.suggestions.saved["status"] == "cancelled" and not drv.app.agent._cancel.is_set()
        assert drv.app.prompt.buffer.text == "keep this draft" and not drv.app.suggestion
        drv.send("\x15")
    finally:
        release.set()
        drv.quit()
        srv.close()
