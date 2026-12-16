"""Execute episode code in an offline Linux namespace with explicit file mounts."""

import json
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

MAX_RESULT_BYTES = 262_144
_RESULT_FILENAME = ".castle_tool_result.json"


def _package_roots() -> list[Path]:
    """Return site-packages roots for both direct Pixi Python and venv-over-Pixi."""
    roots: list[Path] = []
    for candidate in (
        Path(sysconfig.get_path("platlib")),
        Path(sys.base_prefix)
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages",
    ):
        resolved = candidate.resolve()
        if resolved.is_dir() and resolved not in roots:
            roots.append(resolved)
    return roots


def _lib_dynload() -> Path:
    base_lib = (
        Path(sys.base_prefix)
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/lib-dynload"
    )
    if base_lib.is_dir():
        return base_lib.resolve()
    return (Path(sysconfig.get_path("platlib")).parent / "lib-dynload").resolve()


def execute(code, scratch, memory, images, arguments=None):
    work = scratch / "work"
    work.mkdir(exist_ok=True)
    result_file = work / _RESULT_FILENAME
    if result_file.exists():
        result_file.unlink()
    command = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--setenv",
        "HOME",
        "/episode",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
    ]
    command.extend(
        ["--ro-bind", str(Path(sys.executable).resolve()), "/usr/bin/python3.12"]
    )
    for path in (
        "/usr/bin/prlimit",
        "/usr/lib/python3.12",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        command.extend(["--ro-bind", path, path])
    command.extend(
        [
            "--ro-bind",
            str(_lib_dynload()),
            "/usr/lib/python3.12/lib-dynload",
        ]
    )
    mounted_pkgs: set[str] = set()
    for root in _package_roots():
        for name in ("numpy", "numpy.libs", "PIL", "pillow.libs", "scipy", "scipy.libs"):
            if name in mounted_pkgs:
                continue
            path = root / name
            if path.is_dir():
                command.extend(["--ro-bind", str(path), "/packages/" + name])
                mounted_pkgs.add(name)
    command.extend(
        ["--bind", str(work), "/episode", "--bind", str(memory), "/episode/memory"]
    )
    for name in ("task.json", "state.json"):
        command.extend(["--ro-bind", str(scratch / name), "/episode/" + name])
    for name, path in images.items():
        filename = (
            "target_" + name + ".png" if name in ("top", "front", "side") else name
        )
        if filename in ("target_top.png", "target_front.png", "target_side.png"):
            command.extend(["--ro-bind", str(path), "/episode/" + filename])
    prelude = "import sys; sys.path.insert(0, '/packages')\n"
    if arguments is not None:
        code += (
            "\nimport json as _castle_json, pathlib as _castle_pathlib\n"
            "_castle_out = _castle_json.dumps(run(_castle_json.load(sys.stdin)), allow_nan=False)\n"
            f"_castle_pathlib.Path('/episode/{_RESULT_FILENAME}').write_text(_castle_out)\n"
        )
    command.extend(
        [
            "--chdir",
            "/episode",
            "/usr/bin/prlimit",
            "--cpu=55",
            "--as=2147483648",
            "--fsize=8388608",
            "--nproc=64",
            "--",
            "/usr/bin/python3.12",
            "-I",
            "-c",
            prelude + code,
        ]
    )
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            result = subprocess.run(
                command,
                input=json.dumps(arguments).encode(),
                stdout=out,
                stderr=err,
                timeout=60,
                check=False,
            )
            status = {"returncode": result.returncode}
        except subprocess.TimeoutExpired:
            status = {"returncode": None, "timeout": True}
        for name, stream in (("stdout", out), ("stderr", err)):
            stream.seek(max(0, stream.tell() - 4000))
            status[name] = stream.read().decode(errors="replace")
    if arguments is not None and result_file.is_file():
        try:
            raw = result_file.read_bytes()
            if len(raw) > MAX_RESULT_BYTES:
                status["result_error"] = (
                    f"Tool result exceeds {MAX_RESULT_BYTES} bytes ({len(raw)} bytes)"
                )
            else:
                status["result"] = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            status["result_error"] = f"Invalid tool JSON result: {exc}"
        finally:
            result_file.unlink(missing_ok=True)
    return status
