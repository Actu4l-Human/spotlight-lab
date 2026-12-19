# Spotlight review

This directory contains an offline OMP tool-result shaper, research on upstream Spotlight and separate model experiments.

- `01-review.md` — what Spotlight is, its architecture, wire protocol, shaping pipeline, and the knobs.
- `02-implementation-plan.md` — how we build our own version, natively in OMP: a four-step MVP (size gate, line
cap, seen-collapse, lexical window) plus a spill file and read-back footer, with the rest as later phases.
- `03-own-model.md` — how we make our own Spotlight *model*: the contract to satisfy, three routes from
"any chat model behind our own route" to a distilled local scorer, and the order of work.

## Capture upstream Spotlight on another machine

For [direct LAN collection](extension/README.md#remote-omp-local-collector), run the HTTPS collector here and install only the plugin on the remote machine. No tunnel or separate remote Bun installation is needed.

Use the **passive recorder**, not the local shaper, for remote work with upstream Spotlight/Whiskers. See the [install, consent, and capture guide](extension/README.md). Use `SPOTLIGHT_TRAIN=spotlight` for metadata only; this mode suppresses the local shaper, including its recovery check. Never assume an untraced or score-free call is a Whiskers label.

For **actual teacher score vectors**, run the optional [single-file loopback collector](extension/README.md#collect-ranking-pairs) with Bun. Installing the recorder alone never activates the collector. It records sensitive ranking candidates even when the passive observer is metadata-only.

Build the standalone transfer archive from the project root (no `node_modules`, training data, credentials, local shaper or tests):

```sh
mkdir -p dist
tar -czf dist/omp-spotlight-recorder-1.4.1.tgz -C spotlight/extension package.json spotlight-train.ts spotlight-collector.ts README.md
sha256sum dist/omp-spotlight-recorder-1.4.1.tgz
```

## Replay the local shaper evaluation

`bun spotlight/extension/workload.ts --revision fcb9789` compares native OMP, fixed windows and lexical selection on four scripted tasks over committed repository files. Use `--task legacy` for the original five calls or `--repeat 3` to rotate the order. The harness uses isolated profiles, an offline scripted provider and the OMP tokenizer. It does not open real session histories or measure provider billing or unscripted task success.

On OMP 19.8.2 the four-task run covered 16 primary calls and 31 evidence checks per mode. Native/fixed/lexical costs including one-time guidance, extra calls and tool text were 7,374/9,453/8,042 estimated o200k tokens. Every mode ultimately retained all evidence; fixed needed seven recovery reads and lexical two, including a deliberate recovery test. The original task alone improved from 3,006 to 2,827 lexical tokens after reducing the prompt, marker and path lengths. This was not a net win across short independent sessions. Keep the local shaper opt-in.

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

Loading the extension alone does nothing. It needs neither a Stencil credential nor the training recorder. It defaults to `grep` only. A visible upstream Spotlight trace or enabled `PI_SPOTLIGHT_EXPERIMENT` disables shaping; OMP does not expose all effective settings to extensions.

**Recovery check:** At session start the shaper asks the agent to use native `read` on a small, non-sensitive marker in the session's spill directory. This adds one tool call under the normal approval policy. Until that call returns the exact marker, tool results pass through unchanged. If the check is blocked, do not override policy. A successful read establishes access at that time, not a permanent grant for every file. A subsequent failed or partial recovery disables further cuts. Restart the session after resolving access problems.

Optional `SPOTLIGHT_EXT_CONFIG` is a JSON object, **not** an OMP settings namespace. Use exact tool names, including extension and MCP tool names. `{"tools":["*"]}` opts into all eligible direct tool results, including tools installed later. Only use this if their output is appropriate for local spill storage. For example:

```json
{"tools":["grep","glob","find","read","bash","eval","task","wait","edit","write","ast_edit"],"budget":{"search":2600,"other":3900,"program":7800,"report":12000},"lineCap":400,"minSavingChars":200}
```

Search covers `grep`, `glob` and `find`; program covers `bash` and `eval`; reports include `task`, `wait`, edit/write results and diffs. All other tools use `other`. Text blocks are joined with newlines and shaped together; media remain intact. Set `lexical:false` for the fixed-window evaluation control. This hook shapes returned text, not the internal candidate ranking of `find` or transcript compaction.

The character budget includes markers and the footer. Errors, failed or incomplete shell runs, media-only results, pre-cut output, raw/ranged reads, instruction files and spill reads pass through. So do results containing a line larger than 4,096 UTF-8 bytes including its terminator: a line selector cannot split a single oversized row. If your host enforces a lower raw-read limit, leave shaping disabled. If the complete result cannot be saved, or the cut would save too little, the original result stays visible.

`… [A-B]` and `↺ :A-B` identify omitted and previously displayed **output rows**, not source lines. Use `read` on the absolute `[cut: <path>]` as `<path>:A-B:raw` to recover them. Use smaller ranges for large gaps. This recovers only what OMP delivered to the hook. Repeated-line collapse requires identical output and source identity; it is disabled for file reads because OMP can supersede an earlier read.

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
