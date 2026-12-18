# Spotlight review

This directory contains an offline OMP tool-result shaper, research on upstream Spotlight and separate model experiments.

- `01-review.md` — what Spotlight is, its architecture, wire protocol, shaping pipeline, and the knobs.
- `02-implementation-plan.md` — how we build our own version, natively in OMP: a four-step MVP (size gate, line
cap, seen-collapse, lexical window) plus a spill file and read-back footer, with the rest as later phases.
- `03-own-model.md` — how we make our own Spotlight *model*: the contract to satisfy, three routes from
"any chat model behind our own route" to a distilled local scorer, and the order of work.

## Run the local shaper

From the repository root, with upstream Spotlight disabled, opt in for one session:

```sh
SPOTLIGHT_EXT=1 omp --no-extensions -e ./spotlight/extension/spotlight-ext.ts
```

In PowerShell:

```powershell
$env:SPOTLIGHT_EXT = '1'
try { omp --no-extensions -e ./spotlight/extension/spotlight-ext.ts }
finally { Remove-Item Env:SPOTLIGHT_EXT -ErrorAction SilentlyContinue }
```

Loading the extension alone does nothing. It needs neither a Stencil credential nor the training recorder. It defaults to `grep` only. Native `read` must be active and allowed to access the spill directory. Do not enable this in sessions whose access policy forbids reading there. A visible upstream Spotlight trace or enabled `PI_SPOTLIGHT_EXPERIMENT` disables shaping; OMP does not expose all effective settings to extensions.

Optional `SPOTLIGHT_EXT_CONFIG` is a JSON object, **not** an OMP settings namespace. For example, to include whole-file reads and shell output:

```json
{"tools":["grep","read","bash"],"budget":{"search":2600,"other":3900,"program":7800},"lineCap":400,"minSavingChars":200}
```

The character budget includes markers and the footer. Errors, mixed blocks, pre-cut output, raw/ranged reads, instruction files and spill reads pass through. If the complete result cannot be saved, or the cut would save too little, the original result stays visible. `… [A-B]` and `↺ :A-B` identify omitted and previously displayed **output rows**, not source lines. Use `read` on the absolute `[cut: <path>]` as `<path>:A-B:raw` to recover them. This recovers only what OMP delivered to the hook.

**Spills contain verbatim tool output, potentially including secrets.** Default storage is `~/.omp/spotlight-spills` outside the checkout. Use only a private directory. On Windows choose a location under your user profile and check its inherited ACL. Settings `spillDir` (absolute), `maxBytes` (default 64 MiB) and `maxAgeMs` (default seven days) control storage. Spills survive shutdown for resumption; expiration is opportunistic, not a secure deletion deadline. When a reference is unavailable, rerun the tool more narrowly. Do not share spills.

`stencil.spotlight` session entries contain decision and size metadata, retained/omitted spans for cuts, elapsed time and opaque identifiers, not output text. `recoveryOf` identifies a spill read (check its outcome); `rerunOf` is a heuristic for repeated arguments, not proof a cut caused the repeat.

## Separate training work

- `extension/spotlight-train.ts` — optional local training-data recorder, **not** the shaper. To opt in for an approved workspace, set `SPOTLIGHT_TRAIN=1` for the process and run `omp -e ./spotlight/extension/spotlight-train.ts`.
- `model/RESULTS.md` — synthetic ranking experiments and evaluation limits. These do not establish task-level savings.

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
