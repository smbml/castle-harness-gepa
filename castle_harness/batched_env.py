"""GPU-batched Castle simulator pool using MJ-Warp ModelPool and ActivePathControl.

Runs multiple Castle episodes concurrently inside a single GPU process. Worlds
waiting on LLM API replies or CPU motion planning are masked out on the GPU via
``ActivePathControl`` (``mjw.step_active``), preserving their exact physical
state while ready worlds step together in lockstep Warp batches.
"""

from __future__ import annotations

from collections import defaultdict
import concurrent.futures
import dataclasses
import functools
import json
import math
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
from typing import Any, Callable

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import castle_reasoning.runtime.control.active as active
import castle_reasoning.runtime.control.batch_tracking as batch_tracking
import castle_reasoning.runtime.execution.batching as batching
import castle_reasoning.runtime.execution.preparation as preparation
import castle_reasoning.runtime.execution.segments as segments
import castle_reasoning.runtime.execution.session as session
import castle_reasoning.runtime.execution.success as success
import castle_reasoning.runtime.execution.workers as workers
import castle_reasoning.runtime.planning.collision as collision
import castle_reasoning.runtime.planning.manipulation as manipulation
import castle_reasoning.runtime.simulation.world_slots as world_slots

from castle_harness.env import _TrajectoryBuffer
from castle_harness.target_images import render_target_views


@dataclasses.dataclass(frozen=True)
class TaskAsset:
    """Immutable loaded task files for one Castle attempt directory."""

    attempt_dir: Path
    plan: dict[str, Any]
    config: dict[str, Any]
    active_part_count: int
    execution_order: list[int]
    model: mujoco.MjModel
    start_qpos: np.ndarray
    start_qvel: np.ndarray
    demo_final_qpos: np.ndarray
    topology_key: tuple[Any, ...]


def load_task_asset(attempt_dir: str | Path) -> TaskAsset:
    """Load and cache-prepare the compiled model, plan, and initial state."""
    root = Path(attempt_dir).resolve()
    plan = json.loads((root / "plan.json").read_text())
    config_path = root / "execution_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    active_part_count = int(plan.get("active_part_count", len(plan["sizes"])))
    order_path = root / "execution_order.json"
    order_doc = json.loads(order_path.read_text()) if order_path.is_file() else {}
    execution_order = list(
        order_doc.get("assembly", plan.get("assembly_order", []))
    )
    model = mujoco.MjModel.from_binary_path(str(root / "model.mjb"))
    with np.load(root / "replay.npz") as replay:
        start_qpos = replay["qpos"][0].copy()
        start_qvel = replay["qvel"][0].copy()
        demo_final_qpos = replay["qpos"][-1].copy()
    topology_key = (
        int(model.nq),
        int(model.nv),
        int(model.nbody),
        int(model.njnt),
        int(model.ngeom),
        round(float(model.opt.timestep), 9),
        int(model.opt.cone),
        int(model.opt.solver),
        int(model.opt.iterations),
    )
    return TaskAsset(
        attempt_dir=root,
        plan=plan,
        config=config,
        active_part_count=active_part_count,
        execution_order=execution_order,
        model=model,
        start_qpos=start_qpos,
        start_qvel=start_qvel,
        demo_final_qpos=demo_final_qpos,
        topology_key=topology_key,
    )


class _BatchedGroup(session.ConstructionGroup):
    """Own one batched GPU MJWarpEngine and coordinate N concurrent episode slots."""

    def __init__(
        self,
        collector,
        pool: world_slots.ModelPool,
        assets: list[TaskAsset],
        initial_indices: list[int],
        *,
        planning_workers: int,
        planner_start_method: str = "forkserver",
        planning_watchdog_seconds: float = 120.0,
        max_rollbacks: int = 0,
    ):
        self.pool = pool
        self.assets = assets
        self._snapshot_lock = threading.Lock()
        self.idle_scenes: dict[int, collision.Scene] = {}
        self.slot_model_index: list[int] = list(initial_indices)
        super().__init__(
            collector,
            float("inf"),
            [assets[i].attempt_dir / "model.mjb" for i in initial_indices],
        )
        self.runners: list[session.Runner | None] = [None] * collector.engine.nworld
        self.max_rollbacks = int(max_rollbacks)
        self.rollback_count = 0
        self.planner_start_method = planner_start_method
        self.planning_watchdog_seconds = float(planning_watchdog_seconds)
        context = workers.planner_context(self.planner_start_method)
        self.planning_permits = context.BoundedSemaphore(max(1, int(planning_workers)))
        self.preparation_permits = context.BoundedSemaphore(max(1, int(planning_workers)))
        self.preparation_cancelled = context.Event()
        self.preparation_sources = [
            preparation.Source(w, 0, 0, 1, f"model-{initial_indices[w]}")
            for w in range(collector.engine.nworld)
        ]
        self.segments = segments.SegmentExecutor(
            collector.controller,
            self.deadline,
            pause_planning_worlds=True,
            skip_paused_preparation=True,
            preparation_sources=self.preparation_sources,
        )
        self.stage = batching.SlotGroup(
            collector.engine.nworld,
            self.advance,
            self.waiting,
            self.reset_slots,
            pause_planning_worlds=True,
        )
        self.stage.on_error = self.preparation_cancelled.set

    def snapshot_for_world(self, world: int) -> tuple[np.ndarray, np.ndarray]:
        with self._snapshot_lock:
            return (
                self.snapshot["qpos"][world].copy(),
                self.snapshot["qvel"][world].copy(),
            )

    def record_execution(self, requests, results):
        with self._snapshot_lock:
            super().record_execution(requests, results)

    def waiting(self, world: int):
        runner = self.runners[world]
        if runner is None:
            qpos, _ = self.snapshot_for_world(world)
            scene = self.idle_scenes.get(world)
            if scene is None or scene.model is not self.native_models[world]:
                scene = collision.Scene(self.native_models[world], qpos)
                self.idle_scenes[world] = scene
            return batch_tracking.Request(
                manipulation.hold_segment(qpos, ticks=2, name="batch_wait"),
                scene,
                -1,
                guard=False,
            )
        return super().waiting(world)

    def reset_slots(self, requests: dict[int, dict[str, Any]]) -> dict[int, dict[str, np.ndarray]]:
        """Reset only requested worlds on the GPU coordinator thread."""
        if not requests:
            return {}
        worlds = list(requests)
        if self.segments.pending is not None and any(
            self.segments.pending[w] is not None for w in worlds
        ):
            raise RuntimeError("Cannot reset a slot with an unfinished GPU segment")
        engine = self.collector.engine
        qpos = np.zeros((engine.nworld, engine.native_model.nq), np.float32)
        qvel = np.zeros((engine.nworld, engine.native_model.nv), np.float32)
        mask = np.zeros(engine.nworld, dtype=bool)
        model_indices: list[int] = []
        for world in worlds:
            req = requests[world]
            model_indices.append(int(req["model_index"]))
            qpos[world] = req["qpos"]
            qvel[world] = req["qvel"]
            mask[world] = True
        self.pool.select(worlds, model_indices)
        world_slots.reset(self.collector.controller, mask, qpos=qpos, qvel=qvel)
        with self._snapshot_lock:
            self.snapshot = engine.snapshot()
        for world in worlds:
            req = requests[world]
            model_index = int(req["model_index"])
            asset = self.assets[model_index]
            self.slot_model_index[world] = model_index
            self.preparation_sources[world] = preparation.Source(
                world,
                self.preparation_sources[world].slot_epoch + 1,
                0,
                1,
                f"model-{model_index}",
            )
            self.last[world] = None
            self.model_paths[world] = asset.attempt_dir / "model.mjb"
            if req.get("new_runner", True) or self.runners[world] is None:
                self.runners[world] = session.Runner(
                    self,
                    world,
                    asset.plan,
                    req["output_dir"],
                    planning_seconds=float(asset.config.get("planning_seconds", 8.0)),
                    deadline=float("inf"),
                    seed=int(asset.config.get("seed", 0)),
                    shuffle_grasps=True,
                )
        with self._snapshot_lock:
            return {
                world: {
                    key: value[world : world + 1].copy()
                    for key, value in self.snapshot.items()
                }
                for world in worlds
            }

    def restore(self, world: int, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Restore one world to a passed segment boundary inside a stage."""
        runner = self.runners[world]
        assert runner is not None
        self.stage.reset(
            world,
            {
                "model_index": self.slot_model_index[world],
                "qpos": qpos,
                "qvel": qvel,
                "output_dir": runner.output,
                "new_runner": False,
            },
        )
        self.rollback_count += 1


class SlotCastleEnv:
    """CastleEnv-compatible facade backed by one slot of a GPU-batched pool."""

    def __init__(
        self,
        group: _BatchedGroup,
        world: int,
        model_index: int,
        asset: TaskAsset,
        *,
        record_trajectory: bool = False,
        trajectory_stride: int = 5,
        target_mode: str = "image",
    ):
        if trajectory_stride < 1:
            raise ValueError("trajectory_stride must be positive")
        if target_mode not in {"positions", "image"}:
            raise ValueError("target_mode must be positions or image")
        self._group = group
        self._world = world
        self._model_index = model_index
        self._asset = asset
        self.attempt_dir = asset.attempt_dir
        self.plan = asset.plan
        self.config = asset.config
        self.active_part_count = asset.active_part_count
        self.execution_order = asset.execution_order
        self.model = asset.model
        self.start_qpos = asset.start_qpos
        self.start_qvel = asset.start_qvel
        self.demo_final_qpos = asset.demo_final_qpos
        self.record_trajectory = bool(record_trajectory)
        self.trajectory_stride = int(trajectory_stride)
        self.target_mode = target_mode
        self.target_image_paths: dict[str, Path] = {}
        self._trajectory = (
            _TrajectoryBuffer(self.trajectory_stride)
            if self.record_trajectory
            else None
        )
        self._output = Path(tempfile.mkdtemp(prefix=f"castle-slot-{world}-"))
        self.sim_steps = 0
        self._stage_seq = 0
        self.started = time.perf_counter()
        self.reset()

    def close(self) -> None:
        shutil.rmtree(self._output, ignore_errors=True)

    @property
    def wall_s(self) -> float:
        return time.perf_counter() - self.started

    def reset(self) -> dict[str, Any]:
        """Reset only this world slot to its recorded initial parked state."""
        self._group.stage.reset(
            self._world,
            {
                "model_index": self._model_index,
                "qpos": self.start_qpos.copy(),
                "qvel": self.start_qvel.copy(),
                "output_dir": self._output,
                "new_runner": True,
            },
        )
        self.sim_steps = 0
        self.started = time.perf_counter()
        if self._trajectory is not None:
            qpos, qvel = self._snapshot()
            if not self._trajectory.qpos:
                self._trajectory.append(qpos, qvel)
            else:
                start = self._trajectory.last_index
                self._trajectory.append(qpos, qvel)
                self._trajectory.finish_segment(
                    start,
                    "reset_scene",
                    None,
                    {},
                    {"ok": True},
                    qpos,
                    qvel,
                )
        return self.observe()

    def _snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self._group.snapshot_for_world(self._world)

    def _healthy(self) -> bool:
        try:
            qpos, qvel = self._snapshot()
        except Exception:  # noqa: BLE001
            return False
        return bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())

    @staticmethod
    def _yaw_deg(quaternion_wxyz: np.ndarray) -> float:
        quat = np.asarray(quaternion_wxyz, dtype=float)
        rotation = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        return float(rotation.as_euler("zyx", degrees=True)[0])

    def _part_state(self, part: int, qpos: np.ndarray) -> dict[str, Any]:
        pose = qpos[14 + 7 * part : 21 + 7 * part]
        size = np.asarray(self.plan["sizes"][part], dtype=float)
        angle = float(
            np.rad2deg(success.orientation_error(pose[None, 3:], size[None])[0])
        )
        return {
            "index": part,
            "size_m": size.tolist(),
            "position": pose[:3].tolist(),
            "yaw_deg": self._yaw_deg(pose[3:]),
            "upright": bool(angle <= 5.0),
            "orientation_error_deg": angle,
        }

    def observe(self) -> dict[str, Any]:
        import castle_reasoning.runtime.simulation.robot as robot

        qpos, _ = self._snapshot()
        closure = float(qpos[6] / 0.8)
        return {
            "parts": [
                self._part_state(part, qpos) for part in range(self.active_part_count)
            ],
            "arm_at_home": bool(np.max(np.abs(qpos[:6] - robot.HOME)) <= 0.04),
            "gripper_state": {
                "closure": closure,
                "open": bool(np.max(np.abs(qpos[6:14])) <= 0.08),
            },
            "sim_steps": self.sim_steps,
            "wall_s": self.wall_s,
        }

    def task_spec(self) -> dict[str, Any]:
        parts = []
        for part in range(self.active_part_count):
            spec: dict[str, Any] = {
                "index": part,
                "size_m": list(map(float, self.plan["sizes"][part])),
                "target_yaw_deg": 0.0,
            }
            if self.target_mode == "positions":
                spec["target_position"] = list(map(float, self.plan["target"][part]))
            parts.append(spec)
        task: dict[str, Any] = {"parts": parts}
        if self.target_mode == "image":
            task["images"] = ["top", "front", "side"]
        return task

    def render_target_images(self, output_dir: str | Path) -> dict[str, Path]:
        if self.target_mode != "image":
            raise ValueError("target images are only available in image mode")
        self.target_image_paths = render_target_views(
            self.demo_final_qpos,
            self.plan["sizes"],
            output_dir,
            self.active_part_count,
        )
        return self.target_image_paths

    def _run_stage(self, name: str, goals: np.ndarray, order: list[int], stage_plan: dict[str, Any]):
        runner = self._group.runners[self._world]
        assert runner is not None
        original_plan = runner.plan
        runner.plan = stage_plan
        try:
            check, episode = self._group.run_world(self._world, name, goals, order)
            used = int(check.get("recorded_control_steps", len(episode["action"])))
            self.sim_steps += used
            if self._trajectory is not None:
                self._trajectory.append_episode(episode["qpos"], episode["qvel"])
            return check, episode, used
        finally:
            runner.plan = original_plan

    def move_part(
        self,
        part: int,
        x: float,
        y: float,
        z: float,
        yaw_deg: float = 0.0,
    ) -> dict[str, Any]:
        if self._trajectory is None:
            return self._move_part_impl(part, x, y, z, yaw_deg)
        start = self._trajectory.last_index
        args = {
            "part": part,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "yaw_deg": float(yaw_deg),
        }
        try:
            result = self._move_part_impl(part, x, y, z, yaw_deg)
        except Exception as error:  # noqa: BLE001
            result = {
                "ok": False,
                "fatal": not self._healthy(),
                "part": part,
                "reason": f"{type(error).__name__}: {error}",
            }
        try:
            qpos, qvel = self._snapshot()
        except Exception:  # noqa: BLE001
            qpos, qvel = self._trajectory.qpos[-1], self._trajectory.qvel[-1]
        self._trajectory.finish_segment(
            start, "move_part", part, args, result, qpos, qvel
        )
        return result

    def _move_part_impl(
        self,
        part: int,
        x: float,
        y: float,
        z: float,
        yaw_deg: float = 0.0,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        destination = np.asarray([x, y, z], dtype=float)
        result: dict[str, Any] = {"ok": False, "fatal": False, "part": part}
        if not isinstance(part, int) or part < 0 or part >= self.active_part_count:
            return {**result, "reason": "invalid_part", "sim_steps": 0}
        if not np.isfinite(np.r_[destination, yaw_deg]).all():
            return {**result, "reason": "nonfinite_request", "sim_steps": 0}
        size = np.asarray(self.plan["sizes"][part], dtype=float)
        symmetry = 90.0 if math.isclose(size[0], size[1]) else 180.0
        yaw_error = abs(((float(yaw_deg) + symmetry / 2) % symmetry) - symmetry / 2)
        if yaw_error > 1e-6:
            return {
                **result,
                "reason": "unsupported_yaw",
                "detail": "Castle's planner accepts upright center goals only.",
                "sim_steps": 0,
            }
        used = 0
        try:
            qpos, _ = self._snapshot()
            current = qpos[14:].reshape(-1, 7)
            goals = np.asarray(self.plan["target"], dtype=float).copy()
            parking = np.asarray(self.plan["parking"], dtype=float).copy()
            goals[: self.active_part_count] = current[: self.active_part_count, :3]
            parking[: self.active_part_count] = current[: self.active_part_count, :3]
            goals[part] = destination
            stage_plan = dict(self.plan)
            stage_plan["parking"] = parking
            stage_plan["fixed_parts"] = sorted(
                set(self.plan.get("fixed_parts", ()))
                | (set(range(self.active_part_count)) - {part})
            )
            self._stage_seq += 1
            check, _, used = self._run_stage(
                f"move_{self._stage_seq}_{part}",
                goals,
                [part],
                stage_plan,
            )
            if check.get("passed"):
                result.update(ok=True, reason=None)
            else:
                reason = check.get("reason")
                if reason is None:
                    failed = [
                        key
                        for key in ("pose_valid", "settled", "dynamics")
                        if check.get(key) is False
                        or (
                            isinstance(check.get(key), dict)
                            and check[key].get("passed") is False
                        )
                    ]
                    reason = "stage_check_failed"
                    if failed:
                        reason += ":" + ",".join(failed)
                result.update(reason=str(reason))
        except Exception as error:  # noqa: BLE001
            result.update(reason=f"{type(error).__name__}: {error}", sim_steps=used)
            if not self._healthy():
                result["fatal"] = True
        try:
            qpos, _ = self._snapshot()
            final = self._part_state(part, qpos)
            position_error = float(
                np.linalg.norm(np.asarray(final["position"]) - destination)
            )
            result.update(
                final_pose=final,
                error={
                    "position_m": position_error,
                    "yaw_deg": abs(float(final["yaw_deg"]) - float(yaw_deg)),
                },
            )
        except Exception as error:  # noqa: BLE001
            result.update(
                ok=False,
                fatal=True,
                reason=f"state_read_error:{type(error).__name__}: {error}",
            )
        result.update(sim_steps=used, wall_s=time.perf_counter() - started)
        if not self._healthy():
            result.update(ok=False, fatal=True, reason="nonfinite_or_broken_sim")
        return result

    def _per_part_errors(
        self, qpos: np.ndarray, goals: np.ndarray, sizes: np.ndarray
    ) -> list[dict[str, Any]]:
        poses = np.asarray(qpos)[14:].reshape(-1, 7)
        errors = []
        for part in range(self.active_part_count):
            position_error = float(np.linalg.norm(poses[part, :3] - goals[part]))
            orientation_error = float(
                np.rad2deg(
                    success.orientation_error(
                        poses[part : part + 1, 3:],
                        sizes[part : part + 1],
                    )[0]
                )
            )
            errors.append(
                {
                    "index": part,
                    "position_error_m": position_error,
                    "orientation_error_deg": orientation_error,
                    "upright": orientation_error <= 5.0,
                    "correct": position_error <= 0.005 and orientation_error <= 5.0,
                }
            )
        return errors

    def check(self) -> dict[str, Any]:
        if self._trajectory is None:
            return self._check_impl()
        start = self._trajectory.last_index
        try:
            result = self._check_impl()
        except Exception as error:  # noqa: BLE001
            result = {
                "passed": False,
                "fatal": not self._healthy(),
                "failing_checks": [f"checker_error:{type(error).__name__}:{error}"],
            }
        try:
            qpos, qvel = self._snapshot()
        except Exception:  # noqa: BLE001
            qpos, qvel = self._trajectory.qpos[-1], self._trajectory.qvel[-1]
        self._trajectory.finish_segment(start, "submit", None, {}, result, qpos, qvel)
        return result

    def _check_impl(self) -> dict[str, Any]:
        started = time.perf_counter()
        failures: list[str] = []
        goals = np.asarray(self.plan["target"], dtype=float)
        sizes = np.asarray(self.plan["sizes"], dtype=float)
        try:
            qpos, _ = self._snapshot()
            parking = np.asarray(self.plan["parking"], dtype=float).copy()
            current = qpos[14:].reshape(-1, 7)
            parking[: self.active_part_count] = current[: self.active_part_count, :3]
            stage_plan = dict(self.plan)
            stage_plan["parking"] = parking
            stage_plan["fixed_parts"] = sorted(
                set(self.plan.get("fixed_parts", ()))
                | set(range(self.active_part_count))
            )
            self._stage_seq += 1
            check, episode, _ = self._run_stage(
                f"terminal_check_{self._stage_seq}",
                goals,
                [],
                stage_plan,
            )
            qpos_trace = episode["qpos"]
            hold = {
                key: check[key]
                for key in (
                    "position_error_m",
                    "orientation_error_deg",
                    "drift_m",
                    "surface_speed_m_s",
                    "home_error_rad",
                    "gripper_error_rad",
                    "pose_valid",
                    "settled",
                    "passed",
                )
                if key in check
            }
            contacts = success.contact_report(
                self.model, qpos_trace, self.plan["supports"]
            )
            check["passed"] &= contacts["passed"]
        except Exception as error:  # noqa: BLE001
            try:
                current_qpos, _ = self._snapshot()
                per_part = self._per_part_errors(current_qpos, goals, sizes)
            except Exception:  # noqa: BLE001
                per_part = []
            return {
                "passed": False,
                "fatal": not self._healthy(),
                "parts_correct": sum(item["correct"] for item in per_part),
                "per_part_errors": per_part,
                "failing_checks": [f"checker_error:{type(error).__name__}:{error}"],
                "sim_steps": self.sim_steps,
                "wall_s": self.wall_s,
            }
        if not hold.get("pose_valid", False):
            failures.append("pose_valid")
        if not hold.get("settled", False):
            failures.append("settled")
        failures.extend(contacts["failures"])
        if check.get("reason") is not None:
            failures.append(str(check["reason"]))
        per_part = self._per_part_errors(qpos_trace[-1], goals, sizes)
        passed = bool(
            check.get("reason") is None and hold.get("passed") and contacts["passed"]
        )
        return {
            "passed": passed,
            "fatal": not self._healthy(),
            "parts_correct": sum(item["correct"] for item in per_part),
            "per_part_errors": per_part,
            "failing_checks": failures,
            "hold": hold,
            "contacts": contacts,
            "sim_steps": self.sim_steps,
            "wall_s": self.wall_s,
            "check_wall_s": time.perf_counter() - started,
            "goal_field": "plan.json[target]",
            "support_field": "plan.json[supports]",
        }

    def trajectory(self) -> dict[str, Any]:
        if self._trajectory is None:
            return {
                "qpos": np.empty((0, self.model.nq), dtype=np.float32),
                "qvel": np.empty((0, self.model.nv), dtype=np.float32),
                "segments": [],
            }
        return self._trajectory.as_dict()


@dataclasses.dataclass
class EpisodeJob:
    """One episode queued for batched GPU execution."""

    job_id: str
    attempt_dir: Path
    runner: Callable[[SlotCastleEnv], Any]
    target_mode: str = "image"
    record_trajectory: bool = False
    trajectory_stride: int = 5


def _run_topology_bucket(
    jobs: list[EpisodeJob],
    assets_by_dir: dict[Path, TaskAsset],
    *,
    device: str,
    max_worlds: int | None,
    planning_workers: int | None,
    planner_start_method: str,
) -> dict[str, Any]:
    """Execute all compatible-topology jobs inside a single GPU ModelPool."""
    unique_dirs = list(dict.fromkeys(job.attempt_dir.resolve() for job in jobs))
    assets = [assets_by_dir[d] for d in unique_dirs]
    dir_to_idx = {d: i for i, d in enumerate(unique_dirs)}
    models = [asset.model for asset in assets]
    worlds = len(jobs) if max_worlds is None else max(1, min(len(jobs), int(max_worlds)))
    initial_indices = [dir_to_idx[jobs[w].attempt_dir.resolve()] for w in range(worlds)]

    pool = world_slots.ModelPool(models, initial_indices, device=device)
    first_asset = assets[initial_indices[0]]
    collector = session.make_session(
        models[initial_indices[0]],
        worlds=worlds,
        seed=int(first_asset.config.get("seed", 0)),
        device=device,
        native_models=pool.native_models,
        capacity_models=models,
    )
    collector.engine.model = pool.model
    pool.model.block_dim.linesearch_iterative = int(
        first_asset.config.get("line_search_threads", 128)
    )
    collector.engine.native_models = pool.native_models
    collector.controller = active.ActivePathControl(collector)
    # Initialize every slot to its initial task's start state before workers start.
    collector.reset(
        qpos=np.stack([assets[i].start_qpos for i in initial_indices]),
        qvel=np.stack([assets[i].start_qvel for i in initial_indices]),
    )
    n_plan = (
        planning_workers
        if planning_workers is not None
        else max(1, min(worlds, (os.cpu_count() or 8) // 2))
    )
    group = _BatchedGroup(
        collector,
        pool,
        assets,
        initial_indices,
        planning_workers=n_plan,
        planner_start_method=planner_start_method,
        planning_watchdog_seconds=float(
            first_asset.config.get("planning_watchdog_seconds", 120.0)
        ),
        max_rollbacks=int(first_asset.config.get("max_rollbacks", 0)),
    )

    job_queue: queue.Queue[EpisodeJob] = queue.Queue()
    for job in jobs:
        job_queue.put(job)
    results: dict[str, Any] = {}
    errors: dict[str, BaseException] = {}
    lock = threading.Lock()

    def slot_worker(world: int) -> None:
        try:
            while True:
                try:
                    job = job_queue.get_nowait()
                except queue.Empty:
                    break
                model_index = dir_to_idx[job.attempt_dir.resolve()]
                asset = assets[model_index]
                env = SlotCastleEnv(
                    group,
                    world,
                    model_index,
                    asset,
                    record_trajectory=job.record_trajectory,
                    trajectory_stride=job.trajectory_stride,
                    target_mode=job.target_mode,
                )
                try:
                    outcome = job.runner(env)
                    with lock:
                        results[job.job_id] = outcome
                except BaseException as exc:  # noqa: BLE001
                    with lock:
                        errors[job.job_id] = exc
                finally:
                    env.close()
                    group.stage.finish(world)
        finally:
            group.stage.close(world)

    group.stage.run([functools.partial(slot_worker, w) for w in range(worlds)])
    if errors:
        first_id = next(iter(errors))
        raise RuntimeError(
            f"Batched evaluation failed on {len(errors)}/{len(jobs)} jobs; "
            f"first ({first_id}): {type(errors[first_id]).__name__}: {errors[first_id]}"
        ) from errors[first_id]
    return results


def run_batched_episodes(
    jobs: list[EpisodeJob],
    *,
    devices: list[str] | tuple[str, ...] = ("cuda:1",),
    max_worlds_per_pool: int | None = None,
    planning_workers: int | None = None,
    planner_start_method: str = "forkserver",
) -> dict[str, Any]:
    """Group episodes by MuJoCo topology and run each bucket in a single GPU batch.

    When multiple devices are provided (e.g. ``["cuda:1", "cuda:3"]``), distinct
    topology buckets execute concurrently across those GPUs with zero cross-process
    GPU contention.
    """
    if not jobs:
        return {}
    if not devices:
        raise ValueError("At least one CUDA device is required")
    unique_dirs = list(dict.fromkeys(job.attempt_dir.resolve() for job in jobs))
    assets_by_dir = {d: load_task_asset(d) for d in unique_dirs}

    buckets: dict[tuple[Any, ...], list[EpisodeJob]] = defaultdict(list)
    for job in jobs:
        key = assets_by_dir[job.attempt_dir.resolve()].topology_key
        buckets[key].append(job)

    # Run largest buckets first so short buckets do not sit on the tail.
    ordered_buckets = sorted(
        buckets.values(),
        key=lambda b: (-len(b), -assets_by_dir[b[0].attempt_dir.resolve()].active_part_count),
    )

    if len(devices) == 1 or len(ordered_buckets) == 1:
        merged: dict[str, Any] = {}
        for bucket in ordered_buckets:
            merged.update(
                _run_topology_bucket(
                    bucket,
                    assets_by_dir,
                    device=devices[0],
                    max_worlds=max_worlds_per_pool,
                    planning_workers=planning_workers,
                    planner_start_method=planner_start_method,
                )
            )
        return merged

    device_queue: queue.Queue[str] = queue.Queue()
    for dev in devices:
        device_queue.put(dev)

    def run_bucket(bucket: list[EpisodeJob]) -> dict[str, Any]:
        dev = device_queue.get()
        try:
            return _run_topology_bucket(
                bucket,
                assets_by_dir,
                device=dev,
                max_worlds=max_worlds_per_pool,
                planning_workers=planning_workers,
                planner_start_method=planner_start_method,
            )
        finally:
            device_queue.put(dev)

    merged = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_bucket, bucket) for bucket in ordered_buckets]
        for fut in futures:
            merged.update(fut.result())
    return merged
