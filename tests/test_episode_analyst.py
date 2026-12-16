import json
from PIL import Image
import pytest
from scripts.episode_analyst import TraceWorkspace


def test_search_inspect_crop_and_citations(tmp_path):
    trace = tmp_path / "episode.jsonl"
    image = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "images/target_front.png"}}
        ],
    }
    trace.write_text(
        json.dumps(
            {"turn": 1, "messages": [image], "tool_calls": [], "tool_results": []}
        )
        + "\n"
    )
    (tmp_path / "images").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "images/target_front.png")
    work = TraceWorkspace(tmp_path, tmp_path / "journal.jsonl")
    assert work.search("front", 1)["turns"] == [1]
    with pytest.raises(ValueError):
        work.validate({"citations": [1]})
    assert "front" in str(work.inspect(1, 0))
    assert work.picture("front", [0, 0, 16, 16])["content"][-1]["type"] == "image"
    with pytest.raises(ValueError):
        work.picture("../hidden", [])
    with pytest.raises(ValueError):
        work.picture("front", [0, 0, 99, 99])
    assert work.validate({"citations": [1]})["inspected"] == [1]
