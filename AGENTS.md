# AGENTS.md

## Project Overview

`spotlight-lab` is an independent research and engineering workspace studying tool-output compression, lexical relevance ranking, recoverable spill cuts, trace observation, and offline ranking distillation for [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi). All rights are reserved (`UNLICENSED`).

It comprises three distinct areas:
1. **Local opt-in OMP tool-result shaper** (`spotlight/extension/spotlight-ext.ts`): Offline lexical windowing, line caps, repeated-line collapse, and recoverable spill files without cloud calls or model weights.
2. **Passive trace recorder & ranking collector** (`spotlight/extension/spotlight-train.ts`, `spotlight/extension/spotlight-collector.ts`): Opt-in instrumentation (`omp-spotlight-recorder`) for observing authorized OMP Spotlight tool traces locally or across a private TLS LAN.
3. **Offline PyTorch ranking & distillation experiments** (`spotlight/model/`): Synthetic and replay evaluation scripts, two-stage/hybrid/cross-encoder/attention scorer experiments, and protocol alignment tests (datasets and weights are excluded from Git).

## Directory & Module Map

- `package.json` & `package-lock.json`: Root development dependencies (`typescript`, `@types/node`) for strict offline typechecking.
- `spotlight/01-review.md`, `spotlight/02-implementation-plan.md`, `spotlight/03-own-model.md`, `spotlight/README.md`: Architecture notes, shaping protocol design, local shaper configuration, and distillation roadmap.
- `spotlight/extension/`:
  - `spotlight-ext.ts`, `window.ts`, `spills.ts`: Local opt-in OMP shaper extension, lexical window scorer, and bounded spill storage/recovery markers.
  - `spotlight-train.ts`, `spotlight-collector.ts`, `package.json`, `README.md`, `NOTICE`: Standalone `omp-spotlight-recorder` extension and Bun local/LAN collector (`127.0.0.1:8787` or mutual-IP TLS `:8787`).
  - `workload.ts`: Reproducible offline evaluation harness comparing native OMP, fixed-window, and lexical shaping over scripted repository tasks.
  - `fixtures/` & `*.test.ts`: Synthetic OMP providers, TLS helpers, and `bun:test` unit/smoke suites.
- `spotlight/model/`:
  - `RESULTS.md`: Historical offline experiment notes and evaluation caveats.
  - `attention.py`, `contrast.py`, `crossenc.py`, `hybrid.py`, `neural.py`, `objectives.py`, `offline.py`, `offline_data.py`, `outcomes.py`, `prospective.py`, `train.py`, `two_stage.py`: PyTorch/NumPy ranking models, training objectives, and offline dataset pipelines.
  - `anchor_audit.py`, `attention_eval.py`, `coverage_eval.py`, `head_eval.py`, `held_task.py`, `rank_eval.py`, `replay.py`, `replay.ts`: Ranking and coverage evaluators.
  - `gen_data.py`: External data generation helper (**never run as a routine setup or test step**; it can issue external requests).
  - `test_*.py`: Offline Python `unittest` suites using synthetic fixtures.
- `.github/workflows/check.yml`: Offline CI workflow running `npm ci --ignore-scripts`, CPU PyTorch/NumPy setup, strict `tsc --noEmit`, `bun test`, Python `unittest`, and tag-triggered recorder tarball packaging.

## Tech Stack & Prerequisites

- **TypeScript / Extension Runtime**: Bun `1.4.2+`, Node.js `22+` (for `npm ci --ignore-scripts`), TypeScript `^7.1.2`, and OpenSSL 3 (for TLS collector tests). Standalone `omp` (`19.8.2`+) is optional for unit tests (native CLI smoke tests skip automatically when `omp` is absent).
- **Model Experiments**: Python `3.13` with CPU `torch==2.11.0` and `numpy==2.5.5`.

## Verified Commands

Run from the repository root:

```sh
# Install pinned TypeScript development dependencies without running lifecycle scripts
npm ci --ignore-scripts

# Set up Python virtual environment for model unit tests (POSIX)
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install numpy==2.5.5

# Strict TypeScript typecheck across extension modules and model replay helper
bun ./node_modules/typescript/bin/tsc --noEmit --strict --target es2022 --module preserve --types node spotlight/extension/*.ts spotlight/model/replay.ts

# Run extension and collector unit tests (synthetic fixtures & loopback listeners)
bun test ./spotlight/extension/

# Run offline Python ranking/model unit tests without writing .pyc files
python -B -m unittest discover -s spotlight/model -p 'test_*.py'

# Optional: run scripted offline shaper evaluation workload (requires standalone omp)
bun spotlight/extension/workload.ts --revision HEAD
```

To launch OMP manually with the local shaper for one session (with upstream Spotlight disabled):

```sh
# POSIX
SPOTLIGHT_EXT=1 omp --no-extensions -e ./spotlight/extension/spotlight-ext.ts
```

```powershell
# PowerShell
$env:SPOTLIGHT_EXT = '1'
try { omp --no-extensions -e ./spotlight/extension/spotlight-ext.ts }
finally { Remove-Item Env:SPOTLIGHT_EXT -ErrorAction SilentlyContinue }
```

## Conventions & Safety Notes

- **Keep components opt-in and inert on load**: Loading `spotlight-ext.ts` without `SPOTLIGHT_EXT=1` or `spotlight-train.ts` without `SPOTLIGHT_TRAIN` must remain a safe no-op. Never override user OMP profiles or persist collector URL overrides (`STENCIL_SPOTLIGHT_URL`, `SPOTLIGHT_TRAIN_URL`) into permanent profile configs.
- **No external calls in tests**: Keep all automated tests offline using synthetic data and loopback sockets. Do not invoke `spotlight/model/gen_data.py` or contact live inference/Stencil endpoints during setup or verification.
- **Sensitive spill & capture data**: Local shaper spills (`~/.omp/spotlight-spills`) and recorder outputs (`~/.omp/spotlight-training/*.jsonl`) can contain verbatim tool output and secrets. Keep all captures, `.jsonl` datasets, model checkpoints, TLS keys (`.key`/`.crt`), and tokens outside the repository.
- **Packaging**: Only `package.json`, `spotlight-train.ts`, `spotlight-collector.ts`, `README.md`, and `NOTICE` from `spotlight/extension/` belong in `omp-spotlight-recorder-<version>.tgz` archives—never `node_modules`, tests, shaper code, or training data.
