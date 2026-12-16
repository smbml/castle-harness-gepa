from castle_harness.pilot_gpu import available, seconds_left
import sqlite3
import subprocess
import pytest
from castle_harness import pilot_gpu


def test_known_child_failure_releases_unused_gpu_time(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pilot_gpu, "_query", lambda field: "" if "pid" in field else "GPU-test, 0, 15"
    )
    with pytest.raises(subprocess.CalledProcessError):
        pilot_gpu.run_on_gpu(tmp_path, ["/bin/false"], timeout=30)
    with sqlite3.connect(tmp_path / "gpu.sqlite") as db:
        seconds, status = db.execute("SELECT seconds,status FROM jobs").fetchone()
    assert status == "exit-1" and seconds < 30


def test_admission_and_final_reserve():
    assert available(set(), 0, 15)
    assert not available({123}, 0, 15)
    assert not available(set(), 8, 15)
    assert not available(set(), 0, 9000)
    assert seconds_left(30 * 3600, final=False) == 0
    assert seconds_left(30 * 3600, final=True) == 18 * 3600
