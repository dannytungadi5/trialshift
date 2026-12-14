"""Tests for TrialShift's routing, scoring and reply correlation.

They exercise the pure functions in agent.py, so no network and no running
agent are needed.
"""
import importlib.util
import os
import sys
import types

import pytest


def load_agent_module():
    """Import agent.py with the uagents package stubbed out."""
    for name in [
        "uagents",
        "uagents_core",
        "uagents_core.contrib",
        "uagents_core.contrib.protocols",
        "uagents_core.contrib.protocols.chat",
    ]:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["uagents"].Agent = lambda **kw: types.SimpleNamespace(
        include=lambda *a, **k: None, run=lambda: None
    )
    sys.modules["uagents"].Context = object
    sys.modules["uagents"].Protocol = lambda **kw: types.SimpleNamespace(
        on_message=lambda **k: (lambda f: f)
    )
    for attr in ("ChatMessage", "ChatAcknowledgement", "TextContent"):
        setattr(sys.modules["uagents_core.contrib.protocols.chat"], attr, object)

    path = os.path.join(os.path.dirname(__file__), "agent.py")
    spec = importlib.util.spec_from_file_location("trialshift_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


agent_mod = load_agent_module()


@pytest.mark.parametrize(
    "job,template",
    [
        ("I need an agent to summarise daily reports. Test one for me.", "report_digest"),
        ("I need an agent to check product claims. Test one for me.", "product_claim"),
        ("I need an agent to build schedules. Test one for me.", "schedule"),
        ("tolong ringkas laporan mingguan ini", "report_digest"),
        ("cek klaim produk suplemen ini", "product_claim"),
        ("bikin jadwal rapat dengan klien beda zona waktu", "schedule"),
    ],
)
def test_routing(job, template):
    assert agent_mod.pick_template(job) == template


@pytest.mark.parametrize("job", ["book me a flight to bali", "write me a poem", ""])
def test_unsupported_jobs_are_refused(job):
    assert agent_mod.pick_template(job) is None


def test_echo_scores_zero_and_gets_no_latency_credit():
    tasks = agent_mod.TEMPLATES["product_claim"]
    pairs = [(t, "echo: " + t["prompt"], "arrival order") for t in tasks]
    points, notes = agent_mod.score_trial(pairs, slowest_s=0.9)
    assert points == 0
    assert agent_mod.verdict_for(points, 3)[0] == "PASS"
    assert any("latency: 0 of 15" in n for n in notes)


def test_fixture_lands_in_trial_range():
    for template in ("report_digest", "product_claim", "schedule"):
        answers = agent_mod.FIXTURE[template]
        pairs = [(t, answers[t["key"]], "fixture") for t in agent_mod.TEMPLATES[template]]
        points, _ = agent_mod.score_trial(pairs, slowest_s=None)
        assert 25 <= points < 70, template


def test_correlation_priority():
    trial = {
        "id": "ab12cd",
        "tasks": [("core", "x"), ("trap", "y"), ("trap2", "z")],
        "replies": {},
        "sent": {"m1": "trap"},
    }

    class WithId:
        msg_id = "m1"

    class Fresh:
        msg_id = "other"

    assert agent_mod.match_reply(trial, WithId(), "anything") == ("trap", "protocol msg_id")
    assert agent_mod.match_reply(trial, Fresh(), "see ab12cd-trap2") == ("trap2", "task token in reply")
    assert agent_mod.match_reply(trial, Fresh(), "no identifiers here") == ("core", "arrival order")
