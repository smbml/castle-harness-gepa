# Castle Harness GEPA — Meta-Harness Evolution vs. Continual Prompt Reflection

An evaluation and self-improvement harness for the [Castle Reasoning Benchmark](https://github.com/smbml/castle-reasoning-benchmark) comparing two test-time adaptation paradigms without weight updates on a UR5e block-stacking robot in MuJoCo-Warp:

1. **Continual Prompt Reflection & Notes (Fixed MDP):** Online sequential `keep + reflect` loop that rewrites `lessons.md` after each episode and persists `memory/` across tasks (building on upstream [castle-harness](https://github.com/lianegalanti/castle-harness)).
2. **GEPA v2 Meta-Harness Evolution (Reshaped MDP):** Offline outer-loop harness evolution (`castle_harness/gepa_v2.py`) using a Bubblewrap-jailed Claude Opus 5.5 author (zero access to `plan.json` or ground-truth poses), native single-process MuJoCo-Warp GPU batching (`castle_harness/batched_env.py`, **3.07×** speedup with exact physics parity), and dense partial-success shaping (`castle_harness/scoring.py`) to jointly evolve `tools/`, `skills/`, `prompt.md`, and `orchestration.py` for a Claude Haiku 4.5 runtime actor.

---

## Key Results

All controlled arms evaluate on the 9-task dev suite (`U0008, U0080, U0149, U0002, U0007, U0011, U0012, U0024, U0052`; 173 total blocks, 7–31 parts) plus zero-shot unseen held-out suites (5 shared tasks / 53 parts; 10 extended tasks / 143 parts). Binary pass requires every part within **5 mm** and **5°**, exact support contacts, and a **1.0 s** stable hold.

| Method (Actor) | Offline GEPA | Online Reflection | PNG Access | Direct Orch. Dispatch | Dev Pass (9 tasks) | Dev Partial | Held-Out (5 shared) | Held-Out (10 unseen) | Actor Tokens / 9-task | Author / Reflect Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Haiku 4.5 (`wipe`) | No | No | No (VLM) | No | 0/9 (0.0%) | `0.069` | 0/5 (`0.095`) | 0/10 (`0.057`) | 9.65M | $0 |
| Prompt Reflection VLM (Haiku, 3 seeds) | No | **Yes** | No (VLM) | No | 0/27 (0.0%) | `0.024` | 0/15 (`0.051`) | — | 11.88M / seed | 109k tok / seed |
| Prompt Reflection + PNG (Haiku, 3 seeds) | No | **Yes** | **Yes** (`run_python`) | No | 0/27 (0.0%) | `0.031` | 0/15 (`0.039`) | — | 10.64M / seed | 110k tok / seed |
| GEPA `no_png` R2 (Haiku) | **Yes** | No | No (VLM) | No | 0/9 (0.0%) | `0.134` | 0/5 (`0.047`) | — | 5.76M | $5.93 |
| GEPA `no_png` + Reflection (3 seeds) | **Yes** | **Yes** | No (VLM) | No | 0/27 (0.0%) | `0.041` | 0/15 (`0.110`) | — | 7.05M / seed | $5.93 + 81k / seed |
| Opus 5.5 Baseline (VLM-only, 6 seeds)† | No | No | No (VLM) | No | 31/54 (57.4%) | — | — | — | 3.58M / seed | $0 |
| Opus 5.5 Prompt Reflection (VLM, 6 seeds)† | No | **Yes** | No (VLM) | No | 40/54 (74.1%) | — | — | — | 4.10M / seed | +14% tok |
| GEPA `llm_tools` R2 (Haiku) | **Yes** | No | **Yes** (tools) | **No** (in-loop) | **7/9 (77.8%)** *(Pareto 8/9)* | `0.904` | **5/5 (100%)** | — | 4.91M | $5.93 |
| GEPA `llm_tools` + Reflection (3 seeds) | **Yes** | **Yes** | **Yes** (tools) | **No** (in-loop) | **21/27 (77.8%)** | `0.889` | **14/15 (93.3%)** | — | 5.72M / seed | $5.93 + 101k / seed |
| **Full GEPA (`full`, R3)** | **Yes** | No | **Yes** (tools) | **Yes** (compiler) | **9/9 (100%)*** *(6/9 at 40m)* | **`1.000`** | **5/5 (100%)** | **9/10 (90.0%, 141/143 parts)** | **0** | $8.17 |

*\*Full GEPA R3 (`1d563584`) had zero physical failures on all 9 dev tasks; re-verifying the 3 tasks clipped by the 40-minute evolution wall cap (`U0012`, `U0024`, `U0052`) at `max_wall_s=5400` passed 3/3 cleanly (`results/gepa_v2_ablations/full/verify_wallcap_1d563584.json`).*  
*†Opus 5.5 6-seed VLM-only continual study from upstream `lianegalanti/castle-harness`: 12 paired wins vs. 3 losses (two-sided sign test `p = 0.035`); frozen `lessons.md` tied baseline 2/3 on 3 unseen tasks.*

Full per-task breakdowns, trace analyses, and specification-gaming audit are in [`ABLATION_SUMMARY.md`](ABLATION_SUMMARY.md) (mirrored at [`results/gepa_v2_ablations/SUMMARY.md`](results/gepa_v2_ablations/SUMMARY.md)).

---

## Saved Evolved Harnesses, Patches & Results

Every intermediate and final GEPA harness is saved directly as readable source code alongside round-by-round `.patch` diffs and evaluation logs:

| Artifact | Path | What's Inside |
| :--- | :--- | :--- |
| **Full GEPA R2 & R3** | [`results/gepa_v2_ablations/full/`](results/gepa_v2_ablations/full/) | `candidate_round2_d4d6696ce65b/evolved/`, `best_candidate_1d563584ff9a/evolved/`, `diffs/*.patch`, `REPORT.md`, `state.json`, `verify_wallcap_1d563584.json` |
| **GEPA `llm_tools` R1 & R2** | [`results/gepa_v2_ablations/llm_tools/`](results/gepa_v2_ablations/llm_tools/) | `candidate_round1_93dbebfb9ff1/evolved/`, `best_candidate_b77a95f52a6c/evolved/`, `diffs/*.patch`, `REPORT.md`, `state.json` |
| **GEPA `no_png` R1 & R2** | [`results/gepa_v2_ablations/no_png/`](results/gepa_v2_ablations/no_png/) | `candidate_round1_047bbb4e38e2/evolved/`, `best_candidate_bdde53dfc661/evolved/`, `diffs/*.patch`, `REPORT.md`, `state.json` |
| **Continual & Hybrid (Haiku, 3 seeds)** | [`results/continual_haiku_ablation/`](results/continual_haiku_ablation/) | 168 episodes across 4 arms × 3 task orders, `results.jsonl`, `reflections.jsonl`, `lessons.md`, `lessons_snapshots/`, and frozen held-out transfer results |
| **Opus 5.5 Continual Reference** | [`results/claude_opus55_continual_vs_baseline/`](results/claude_opus55_continual_vs_baseline/) | Paired baseline vs. continual prompt reflection results and `lessons_snapshots/` |
| **GPU Batching Benchmark** | [`results/gepa_v2_ablations/gpu_benchmark.json`](results/gepa_v2_ablations/gpu_benchmark.json) | 3.07× wall-clock speedup measurement (`72.6 s` vs. `223.1 s` per episode, exact step parity) |

You can load any saved evolved harness directly in Python with `Candidate.from_dir(...)`:

```python
from castle_harness.candidates import Candidate

cand = Candidate.from_dir("results/gepa_v2_ablations/llm_tools/best_candidate_b77a95f52a6c/evolved")
print("Tools:", sorted(cand.tools), "Skills:", sorted(cand.skills))
```

---

## Setup

Requires **Linux x86_64**, [Pixi](https://pixi.sh/), Bubblewrap (`bwrap`) with user namespaces enabled, and an **NVIDIA GPU** with EGL support.

```bash
pixi install --locked
pixi run --locked check-runtime
```

### Download Benchmark Tasks

The locked manifest pins `castle-reasoning-benchmark` and patched `mujoco-warp` to public commit [`06c65431`](https://github.com/smbml/castle-reasoning-benchmark/tree/06c65431640a96e5eadec37ffeb553279fb51f4b) and downloads verified task artifacts into `dataset/` (override with `CASTLE_ROOT`):

```bash
# 1. Default 9-task dev suite (U0008, U0080, U0149, U0002, U0007, U0011, U0012, U0024, U0052)
pixi run --locked download-tasks

# 2. Unseen 10-task held-out suite
TASKS=U0297,U0337,U0236,U0078,U0396,U0161,U0094,U0256,U0290,U0158 \
  pixi run --locked download-tasks --max-download-mb 2048
```

### Optional Claude Agent SDK Setup (for GEPA v2 & Claude SDK Actor Runs)

GEPA v2 authoring and the Haiku `claude-sdk` arms use the official `claude-agent-sdk` paired with a signed-in local `claude` CLI:

```bash
pixi run --locked python -m pip install -r requirements-claude.txt
```

---

## Running Experiments

### 1. Deterministic Scripted Reference (No Model Server Required)

```bash
TASKS=U0008 pixi run --locked run-scripted
```

### 2. Baseline & Continual Prompt Reflection (`run.py`)

```bash
# Standard Anthropic API baseline (--condition wipe) or continual reflection (--condition keep --reflect)
export ANTHROPIC_API_KEY="<your-key>"
pixi run --locked run \
  --backend anthropic \
  --model claude-opus-5-5 \
  --target-mode image \
  --condition keep --reflect \
  --order-seed 0 \
  --out runs/manual/continual_seed0
```

### 3. Re-Run Offline GEPA v2 Meta-Harness Evolution

```bash
# Choose --mode full | llm_tools | no_png
pixi run --locked python -m castle_harness.gepa_v2 \
  --mode llm_tools \
  --actor-model claude-haiku-4-5 \
  --author-model claude-opus-5-5 \
  --devices cuda:0 \
  --rounds 2 \
  --out runs/gepa_v2_llm_tools
```

### 4. Evaluate a Saved Evolved Harness from Disk (`Candidate.from_dir`)

```bash
# Example: evaluate evolved llm_tools R2 with Haiku in the loop (direct dispatch disabled)
pixi run --locked python scripts/verify_wallcap.py \
  --candidate-dir results/gepa_v2_ablations/llm_tools/best_candidate_b77a95f52a6c/evolved \
  --tasks U0008,U0080,U0149 \
  --device cuda:0 \
  --no-orchestration-tool-dispatch \
  --out runs/eval_llm_tools_r2
```

### 5. Re-Run GPU-Batched Continual Prompt Reflection & Hybrid GEPA Arms

```bash
# Runs all 4 Haiku arms (continual_vlm, continual_png, gepa_nopng_continual, gepa_tools_continual)
# in lockstep inside a single 4-world BatchedCastlePool, loading GEPA harnesses directly from results/
pixi run --locked python -m castle_harness.continual_batched \
  --order-seed 0 \
  --device cuda:0 \
  --heldout-tasks U0297,U0337,U0236,U0078,U0161 \
  --out runs/continual_ablation/seed0
```

### 6. Native GPU Batching Benchmark & Video Rendering

```bash
# Benchmark single-process MuJoCo-Warp batching vs. competing processes
pixi run --locked python scripts/benchmark_batched_gpu.py

# Render a recorded episode trajectory to MP4
pixi run --locked render TRAJECTORY.npz ATTEMPT_DIR EPISODE.jsonl OUTPUT.mp4
```

---

## Tests

```bash
pixi run --locked test
```

Tests cover harness orchestration, `Candidate.from_dir` loading of all saved evolved harnesses, dense partial-success scoring, trace profiling, Bubblewrap sandbox isolation, runtime coordination, and campaign index resolution.

---

## Attribution & License

Derived from Liane Galanti's [castle-harness](https://github.com/lianegalanti/castle-harness) and built for the [Castle Reasoning Benchmark](https://github.com/smbml/castle-reasoning-benchmark) (Samuel M. Bateman, Liane Galanti, and Mingtong Zhang). Released under the [MIT License](LICENSE).
