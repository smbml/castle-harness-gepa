
import pytest

from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.tools import ToolDispatcher
from test_harness import FakeEnv


def test_git_child_skill_and_real_geometry_tool(tmp_path):
    store = CandidateRepo(tmp_path / "repo")
    child = Candidate(
        {"geometry.md": "Measure the bounds before placing a part."},
        {
            "width": {
                "description": "Read a part width",
                "parameters": {"type": "object", "properties": {}},
                "code": "def run(args):\n    return {'width': 2 + 3}\n",
            }
        },
    )
    sha = store.commit(store.base, child)
    assert sha != store.base and store.parent(sha) == store.base
    assert store.load(sha) == child
    dispatcher = ToolDispatcher(
        FakeEnv(), tmp_path / "memory", tmp_path / "scratch", child
    )
    assert dispatcher.dispatch("width", {}) == {"width": 5}
    assert child.schemas()[0]["function"]["name"] == "width"
    with pytest.raises(ValueError):
        Candidate({"../bad.md": "escape"}, {})
    with pytest.raises(ValueError):
        Candidate({}, {"submit": child.tools["width"]})


def test_sandbox_reads_images_but_cannot_read_host_files(tmp_path):
    import socket
    from PIL import Image

    sentinel = tmp_path / "private"
    sentinel.write_text("controller-only")
    image = tmp_path / "top.png"
    Image.new("RGB", (8, 7)).save(image)
    env = FakeEnv()
    env.target_image_paths = {"target_top.png": image}
    dispatcher = ToolDispatcher(env, tmp_path / "memory", tmp_path / "scratch")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        code = f"""from pathlib import Path
from PIL import Image
import socket, numpy as np
assert not Path({str(sentinel)!r}).exists()
assert socket.socket().connect_ex(('127.0.0.1', {listener.getsockname()[1]})) != 0
print(np.asarray(Image.open('target_top.png')).shape)"""
        result = dispatcher.dispatch("run_python", {"code": code})
    assert result["returncode"] == 0, result
    assert "(7, 8, 3)" in result["stdout"]
