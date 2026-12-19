# OMP Spotlight recorder

The installed plugin is a **passive observer**, not the local shaper. It records completed main-agent tool calls and the Spotlight evidence OMP exposes. It adds no model prompt, tool calls or network client. For floating-point scores, the package also ships a separate [opt-in forwarding process](#collect-ranking-pairs). Neither component enables Whiskers or grants access.

## Install on another machine

Use OMP 19.8.2 (tested version). Copy `omp-spotlight-recorder-1.1.0.tgz` to the other machine, verify its SHA-256 against the sender's value, and unpack into a new persistent directory. The archive contains only this README, `package.json`, `spotlight-train.ts` and `spotlight-collector.ts`. No checkout or npm install needed. Only the standalone collector needs the Bun CLI (tested with 1.4.2). Skip `omp install` if using just the collector.

```sh
mkdir omp-spotlight-recorder
tar -xzf omp-spotlight-recorder-1.1.0.tgz -C omp-spotlight-recorder
omp install ./omp-spotlight-recorder
```

The local install links the directory: keep it in place. Restart OMP. Alternatively skip `omp install` and add `-e ./omp-spotlight-recorder/spotlight-train.ts` to each invocation. Choose one method, not both. Do not install the whole source checkout into an extension discovery directory.

## Collect ranking pairs

Only run this on a trusted single-user host with authorization to forward to Stencil Cloud and retain ranking inputs and outputs for training. **The collector saves unredacted source, questions and ordered item text**, potentially including credentials or proprietary material. `SPOTLIGHT_TRAIN_TEXT` controls only the passive plugin. OMP sends its real Stencil bearer to the configured endpoint. Never point it at another process, expose the port, or leave an override in a profile. Do not use this for a custom deployment or auth gateway: the only upstream is `https://cloud.stencil.so/v1/spotlight`.

1. On the machine running OMP, start `bun spotlight-collector.ts` from the unpacked directory. Check that this process reports `Listening on http://127.0.0.1:8787/v1/spotlight` **before** starting OMP. If startup fails or the port is occupied, stop; do not set the override.
2. In a second terminal, use an authorized, already enabled upstream Spotlight profile. Leave the local shaper off. On POSIX run:

```sh
STENCIL_SPOTLIGHT_URL=http://127.0.0.1:8787/v1/spotlight SPOTLIGHT_TRAIN=spotlight omp
```

PowerShell (in a fresh terminal without preexisting overrides):

```powershell
$env:STENCIL_SPOTLIGHT_URL = 'http://127.0.0.1:8787/v1/spotlight'
$env:SPOTLIGHT_TRAIN = 'spotlight'
try { omp } finally { Remove-Item Env:STENCIL_SPOTLIGHT_URL, Env:SPOTLIGHT_TRAIN }
```

3. Exit OMP first, clear any override, then stop the collector with Ctrl+C. If the collector exits unexpectedly, stop the configured session. The collector does not retry or implement a fallback upstream.

The collector writes one new private `~/.omp/spotlight-training/spotlight-scores-<uuid>.jsonl` per launch. Optional `SPOTLIGHT_COLLECTOR_OUT` sets a new absolute `.jsonl` path in an existing private directory outside the working directory and Git checkouts. Use owner-only permissions (0700 on POSIX, private inherited ACL on Windows). No size cap or rotation; monitor disk space. A write failure stops capture but not forwarding. Full `request.state` (task, messages, commands, intent) is omitted from disk by default; only set `SPOTLIGHT_COLLECTOR_STATE=1` on the collector with explicit approval. Upstream still receives the original request.

Only valid successful ranking pairs are eligible. Requests travel unchanged, including zstd bodies. GET access probes and errors are not examples. Each row has `timestamp`, `ms`, upstream `requestId` if present, a per-launch pseudonymous `sessionId` if available, `request` and `reply`. Match `request.items[i]` with `reply.answers[q].scores[i]` for each `request.questions[q].probe`. Keep duplicate items and request boundaries. `request.model` is the requested alias, `reply.model` the resolved ID. These items are the teacher's input, not necessarily the full tool output. Observer IDs are independent: do not guess joins from timestamps. Check a capture without printing source text:

```sh
jq -c '{model:.reply.model,items:(.request.items|length),vectors:(.reply.answers|map_values(.scores|length)),ms}' capture.jsonl
```

## Record a session with the passive plugin

Installation alone is inert. First confirm the remote OMP profile is already authorized to use upstream Spotlight and its configured model. Upstream Spotlight can send tool text and conversation state to a cloud service; enabling it is a separate decision. Do not enable it on private work without approval. The recorder never changes those settings. Keep the local shaper off. Do not use `--no-extensions` with an installed plugin.

POSIX shell, from the approved project:

```sh
SPOTLIGHT_TRAIN=spotlight omp
```

PowerShell:

```powershell
$env:SPOTLIGHT_TRAIN = 'spotlight'
try { omp } finally { Remove-Item Env:SPOTLIGHT_TRAIN }
```

Use `SPOTLIGHT_TRAIN_TEXT=1` **only if approved to store source text, relative paths, selected arguments and intent**. In Spotlight mode this adds an `observation` for eligible single-workspace-file `read` and `grep` calls. Without it, the recorder does not store prompts, commands, content, filenames, artifact URLs or raw call/session IDs. `SPOTLIGHT_TRAIN=1` is a different, text-only dataset mode, not the upstream trace observer.

## Check the data before a long run

Make a normal tool call. Look for a new `~/.omp/spotlight-training/spotlight-train-<uuid>.jsonl`. OMP must actually execute a tool; ordinary chat produces no rows. To choose a destination, set `SPOTLIGHT_TRAIN_OUT` to a **new absolute** `.jsonl` filename in an existing private directory outside any repository. Never reuse a filename between launches. A writer stops at 16 MiB or on a write failure. On Windows check the directory's inherited ACL; POSIX files are created owner-only. Treat all captures as sensitive, keep them local, and remove them after use. No rotation, deletion or upload happens automatically.

Optional local check with `jq`, replacing the filename:

```sh
jq -s 'group_by([.status,.spotlight.model]) | map({status:.[0].status,model:.[0].spotlight.model,count:length})' capture.jsonl
```

- `ranked` means a ranking request was described and at least one numeric line rank was recorded. Check `spotlight.model` for a `whiskers-…` ID. `other` masks unfamiliar models. This is evidence from OMP, not a network receipt.
- `traced` means upstream Spotlight attached a trace without sufficient ranking evidence. Small calls, deterministic shaping and capped results can be here. `score-free` is the unranked control. `holdout:true` describes a hypothetical cut; do not count its reported savings as actual.
- `untraced` means no recognized trace was attached. If all calls are untraced, check the active OMP version, `spotlight.experiment.enabled`, tool selection and profile. If no ranked calls appear on large eligible outputs, check authorized Stencil access, model selection and offline restrictions. Do not assume the capture is labeled by Whiskers. `error` retains no tool payload.

Rows have `version`, millisecond timestamp `at`, `tool` (unrecognized names become `other`), per-load pseudonymous `sessionId` and `callId`, and `status`. Available `spotlight` fields include model family/version, thinking level, recognized steps, character/token counts, `holdout`, `scoreFree`, and original-line telemetry. `heat` is OMP's ordinal 0–9 rank string (`-` unscored), not raw probabilities. `why` records retention reasons; traces can be partial or truncated to 5,000 rows. An optional `observation` is filtered text from `tool_result`, not necessarily the original ranked lines or final model output. Do not zip it to `heat` without confirming alignment. Secret filtering is heuristic. Text eligibility defaults to 400–16,384 characters (`SPOTLIGHT_TRAIN_MIN` controls the minimum).

To stop capture, unset the recorder environment variables and restart. To remove the linked plugin, use `omp plugin uninstall omp-spotlight-recorder`. Uninstalling does not delete recordings.
