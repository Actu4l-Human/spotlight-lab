# Spotlight review

A review of how OMP's **Spotlight** works, and a plan for our own implementation that runs natively inside OMP.

- `01-review.md` — what Spotlight is, its architecture, wire protocol, shaping pipeline, and the knobs.
- `02-implementation-plan.md` — how we build our own version, natively in OMP: a four-step MVP (size gate, line
cap, seen-collapse, lexical window) plus a spill file and read-back footer, with the rest as later phases.
- `03-own-model.md` — how we make our own Spotlight *model*: the contract to satisfy, three routes from
"any chat model behind our own route" to a distilled local scorer, and the order of work.

## Local work

- `extension/spotlight-train.ts` — optional local training-data recorder, **not** the shaper. To opt in for an approved workspace, set `SPOTLIGHT_TRAIN=1` for the process and run `omp -e ./spotlight/extension/spotlight-train.ts`.
- `model/RESULTS.md` — synthetic ranking experiments and evaluation limits. These do not establish task-level savings.
- The offline lexical shaper and recovery flow are planned in `02-implementation-plan.md`; no model or cloud service is required by that design.

### Recorder controls

Only eligible top-level `read` and `grep` results for a single local workspace file are recorded. `SPOTLIGHT_TRAIN_MIN` defaults to 400 characters; results above 16,384 characters are skipped. Recording stops at 16 MiB per file. The default is a new file under `~/.omp/spotlight-training/`. To override it, set `SPOTLIGHT_TRAIN_OUT` to a new absolute `.jsonl` path in an existing private directory. Existing files are never overwritten.

Rows contain tool text, relative path, selected arguments, intent and pseudonymous call/session IDs. Filtering is heuristic, not a guarantee of redaction. Windows inherits directory permissions. Treat captures as sensitive, delete them when no longer needed and do not commit or upload them.

## Upstream reference

The review used omp 19.8.x sources on `github.com/can1357/oh-my-pi` (main branch) and the
published docs at `omp.sh/docs`. Local install: `C:\Users\local\AppData\Local\Tern\omp\bin\omp.exe`, version 19.8.2.

## The one-paragraph version

Spotlight is an **experiment-gated tool-output shaper and relevance ranker**. When
`spotlight.experiment.enabled: true` and access granted, eligible tool results can be rewritten before reaching the model:
long source reads become outlines, docs fold to relevant sections, test logs cut to failures, data dumps compact
losslessly, lines the agent has already seen collapse, and anything still over budget is cut to the lines a
cloud model ranks most relevant to the call's intent. Cuts leave coordinate markers (`… [A-B]`, `↺ :A-B`,
`[cut: local://N.log]`) so the model can read the hidden lines back. The same ranker ranks `find` candidates and
scores transcript regions during compaction. It is off by default, needs a Stencil credential, and degrades to
deterministic unranked rules when the ranker is unavailable.
