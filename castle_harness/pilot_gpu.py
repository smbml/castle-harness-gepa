"""Admit a single simulator process only while physical GPU 0 is available."""

import fcntl
import os
import signal
import sqlite3
import subprocess
import time
from pathlib import Path


def available(pids, utilization, used_mib):
    return not pids and utilization == 0 and used_mib < 256


def seconds_left(used, final):
    return max(0, (48 if final else 30) * 3600 - used)


def _query(field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", field, "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()


def _pids():
    return {int(line) for line in _query("--query-compute-apps=pid").splitlines()}


def _foreign(pid, group):
    try:
        return os.getpgid(pid) != group
    except ProcessLookupError:
        return False


def run_on_gpu(directory, argv, *, final=False, timeout=3660):
    """Reserve time before launch, refund unused seconds after process exit."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with sqlite3.connect(directory / "gpu.sqlite") as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, label, started, seconds, status)"
            )
            used = db.execute("SELECT coalesce(sum(seconds),0) FROM jobs").fetchone()[0]
            duration = min(timeout, seconds_left(used, final))
            if duration <= 0:
                raise RuntimeError("GPU study budget reached")
            while True:
                uuid, util, memory = _query(
                    "--query-gpu=uuid,utilization.gpu,memory.used"
                ).split(", ")
                if available(_pids(), int(util), int(memory)):
                    break
                time.sleep(30)
            start = time.monotonic()
            job = db.execute(
                "INSERT INTO jobs(label,started,seconds,status) VALUES(?,?,?,?)",
                (" ".join(map(str, argv)), time.time(), duration, "reserved"),
            ).lastrowid
            db.commit()
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=uuid,
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CASTLE_PILOT_GPU_UUID=uuid,
                MUJOCO_GL="egl",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )
            child = subprocess.Popen(argv, env=env, start_new_session=True)
            status = "interrupted"
            try:
                while child.poll() is None:
                    if any(_foreign(pid, child.pid) for pid in _pids()):
                        raise RuntimeError("another job started on GPU 0")
                    if time.monotonic() - start >= duration:
                        raise RuntimeError("GPU time allowance reached")
                    try:
                        child.wait(timeout=min(3, duration))
                    except subprocess.TimeoutExpired:
                        pass
                status = f"exit-{child.returncode}"
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, argv)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                db.execute(
                    "UPDATE jobs SET seconds=?,status=? WHERE id=?",
                    (time.monotonic() - start, status, job),
                )
                db.commit()
