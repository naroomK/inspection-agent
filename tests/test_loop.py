"""The loop, exercised against a fake Claude. No network, no API key."""

from agent.approval import Approvals
from agent.loop import run_inspection
from conftest import FakeClient, text, tool


def _run(board, script, tmp_path, **kw):
    return run_inspection(
        board, "board.png",
        client=FakeClient(script),
        approvals=Approvals(job="board.png", path=tmp_path / "q.jsonl"),
        **kw)


def test_happy_path(board, tmp_path):
    script = [
        [text("Let me look at the candidates."), tool("list_regions")],
        [tool("classify_region", region_id=1, label="defect",
              severity="major", reason="high contrast void", confidence=0.9)],
        [tool("write_report", verdict="FAIL",
              summary="One major void found.",
              recommended_action="Rework before shipping.")],
    ]
    res = _run(board, script, tmp_path)
    assert res.verdict == "FAIL"
    assert res.stopped_because == "report_written"
    assert res.report["summary"] == "One major void found."
    assert res.turns == 3


def test_tool_errors_are_returned_not_raised(board, tmp_path):
    """A bad tool call must come back to the model as an error, so it can
    correct itself, rather than crashing the run."""
    script = [
        [tool("crop_region", region_id=999)],
        [tool("write_report", verdict="REVIEW", summary="recovered",
              recommended_action="look again")],
    ]
    res = _run(board, script, tmp_path)
    assert res.verdict == "REVIEW"
    failed = [t for t in res.trace if t.get("ok") is False]
    assert failed and "999" in failed[0]["error"]


def test_escalation_downgrades_a_pass(board, tmp_path):
    script = [
        [tool("flag_for_human", reason="too blurred to judge")],
        [tool("write_report", verdict="PASS", summary="seems ok",
              recommended_action="ship")],
    ]
    res = _run(board, script, tmp_path)
    assert res.verdict == "REVIEW"
    assert res.report["escalations"]


def test_never_silently_passes_when_no_report_is_written(board, tmp_path):
    script = [[text("I have nothing to add.")]]      # model stops, no report
    res = _run(board, script, tmp_path)
    assert res.verdict == "REVIEW"
    assert res.stopped_because == "complete"


def test_runaway_is_capped_and_escalated(board, tmp_path, monkeypatch):
    monkeypatch.setattr("agent.loop.MAX_TURNS", 4)
    script = [[tool("list_regions")]]                 # loops forever
    res = _run(board, script, tmp_path)
    assert res.stopped_because == "max_turns"
    assert res.verdict == "REVIEW"
    assert res.turns == 4


def test_on_step_is_called_for_each_tool(board, tmp_path):
    seen = []
    script = [
        [tool("list_regions")],
        [tool("write_report", verdict="PASS", summary="clean",
              recommended_action="ship")],
    ]
    _run(board, script, tmp_path, on_step=lambda k, d: seen.append((k, d)))
    names = [d.get("name") for k, d in seen if k == "tool"]
    assert names == ["list_regions", "write_report"]


def test_token_usage_is_accumulated(board, tmp_path):
    script = [
        [tool("list_regions")],
        [tool("write_report", verdict="PASS", summary="clean",
              recommended_action="ship")],
    ]
    res = _run(board, script, tmp_path)
    assert res.input_tokens == 200 and res.output_tokens == 100


def test_the_model_sees_the_tools_and_the_rubric(board, tmp_path):
    script = [[tool("write_report", verdict="PASS", summary="x",
                    recommended_action="y")]]
    client = FakeClient(script)
    run_inspection(board, "b.png", client=client,
                   approvals=Approvals(job="b", path=tmp_path / "q.jsonl"))
    sent = client.messages.calls[0]
    assert {t["name"] for t in sent["tools"]} == {
        "list_regions", "crop_region", "classify_region",
        "flag_for_human", "write_report"}
    assert "ESCALATION" in sent["system"]
