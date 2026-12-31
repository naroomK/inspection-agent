import pytest

from agent.approval import Approvals
from agent.tools import SCHEMA, Toolbox, ToolError


@pytest.fixture
def box(board, tmp_path):
    return Toolbox(board, "board.png",
                   Approvals(job="board.png", path=tmp_path / "q.jsonl"))


def test_list_regions_shape(box):
    out = box.list_regions()
    assert out["count"] == len(out["regions"])
    assert out["image"]["width"] == 640
    assert {"id", "area_px", "contrast"} <= set(out["regions"][0])


def test_crop_returns_an_image_block(box):
    blocks = box.crop_region(region_id=1)
    assert blocks[1]["type"] == "image"
    assert blocks[1]["source"]["media_type"] == "image/png"


def test_crop_rejects_unknown_region(box):
    with pytest.raises(ToolError):
        box.crop_region(region_id=999)


def test_classify_validates_its_inputs(box):
    box.classify_region(1, "defect", "major", "scratch", 0.8)
    assert box.classified[1]["label"] == "defect"
    with pytest.raises(ToolError):
        box.classify_region(1, "banana", "major", "x")
    with pytest.raises(ToolError):
        box.classify_region(1, "defect", "catastrophic", "x")


def test_escalation_forces_review_even_if_model_says_pass(box):
    """The rubric says an escalated run cannot PASS. Enforced in code."""
    box.flag_for_human(reason="image too dark to judge")
    box.write_report("PASS", "looks fine", "ship it")
    assert box.report["verdict"] == "REVIEW"


def test_report_without_escalation_keeps_its_verdict(box):
    box.write_report("PASS", "nothing found", "ship it")
    assert box.report["verdict"] == "PASS"


def test_approval_is_written_to_the_queue(board, tmp_path):
    q = tmp_path / "q.jsonl"
    box = Toolbox(board, "b.png", Approvals(job="b.png", path=q))
    box.flag_for_human(reason="needs eyes", region_ids=[1, 2])
    assert q.exists() and "needs eyes" in q.read_text()


def test_dispatch_rejects_unknown_tool(box):
    with pytest.raises(ToolError):
        box.call("rm_rf", {})


def test_every_schema_entry_has_an_implementation(box):
    for spec in SCHEMA:
        assert callable(getattr(box, spec["name"], None)), spec["name"]
        assert spec["description"] and spec["input_schema"]["type"] == "object"
