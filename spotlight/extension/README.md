# OMP Spotlight recorder

The installed plugin observes main-agent and subagent tool calls without changing prompts or results. It writes locally unless you explicitly configure [remote delivery](#remote-omp-local-collector). The separate [forwarding process](#collect-ranking-pairs) can also capture floating-point ranking scores. Neither component enables Whiskers or grants access.

## Install on another machine

Use OMP 19.8.2 (tested version). Copy `omp-spotlight-recorder-1.7.0.tgz` to the other machine, verify its SHA-256 against the sender's value, and unpack into a new persistent directory. The archive contains this README, `NOTICE`, `package.json`, `spotlight-train.ts` and `spotlight-collector.ts`. No checkout or npm install needed. Only the standalone collector needs the Bun CLI (tested with 1.4.2). Skip `omp install` if using just the collector.

```sh
mkdir omp-spotlight-recorder
tar -xzf omp-spotlight-recorder-1.7.0.tgz -C omp-spotlight-recorder
omp install ./omp-spotlight-recorder
```

The local install links the directory: keep it in place. Restart OMP. Alternatively skip `omp install` and add `-e ./omp-spotlight-recorder/spotlight-train.ts` to each invocation. Choose one method, not both. Do not install the whole source checkout into an extension discovery directory.

## Full training capture (1.4+)

In 1.7, set `SPOTLIGHT_TASK_ID` once per independent engineering task and `SPOTLIGHT_REPO_ID` consistently per repository across hosts. Use globally unique task labels, shared by related agents and resumed runs. Set `SPOTLIGHT_OMP_VERSION` to the installed version. Labels are optional (1–96 ASCII letters, digits, dot, underscore or hyphen); missing labels are unknown, not independent families. `event.capture` includes these labels, recorder version, a random per-load runId and sequence, cumulative drops and queue size before enqueue, elapsed milliseconds from execution start where available, UTF-16 text length, rendered line count and recognized clipping markers. Counts cover received blocks, not original source lines. A run ID is not a task ID. Terminal drops may not appear until another row succeeds.

1.6.1 distinguishes `unchanged` (no Spotlight steps and zero reported saving, not necessarily identical bytes) from `no_original`. `event.spotlightProcessing` preserves independent control and size flags alongside the primary reason. Native integration tested with OMP 19.8.4.

From 1.6, inspect `event.spotlightAnchorReason` on result/end events for anchor eligibility and rejection diagnostics. Count unique calls, not duplicate stages. An eligible mapping still needs independent text and heat verification. File-aware reads, holdouts and score-free controls must not be treated as ordinary anchored windows. Agent `parentId` is **not** a parent session identifier; task dispatch references are heuristic and cannot certify independent task families.

From 1.5, `event.spotlightOriginal` can include matching upstream journal request, failure and candidate counts and optional `candidateAnchors` pairs of zero-based rendered line and wire item indices. Verify the actual candidate strings and heatmap before using these hints. They do not recover hidden text. No tool-supplied artifact path is opened.

Upgrade the receiver first, then set `SPOTLIGHT_TRAIN=full` instead of `spotlight` on the remote host. This includes subagents and writes the JSON-serializable OMP `tool_execution_start`, `tool_result` and `tool_execution_end` events separately, including failures, original identifiers, arguments, intent, content and details as exposed by each hook. Group version 2 rows by `sessionId`, `agent.id` and `event.toolCallId`; count end events, not rows. Some advisor calls expose only `tool_result`. Host-side filtering and prior shaping cannot be reversed. The 16 MiB limit is per event in full mode, not per file. Monitor disk space. Authentication headers are never recorded, but tool events may themselves contain secrets. Use only for authorized work. The collector's state-enabled mode now keeps the original ranking session ID when provided. Session IDs alone cannot identify a particular ranking request.

## Remote OMP, local collector

Connect directly over HTTPS on a trusted private LAN. No tunnel, reverse proxy or separate remote Bun installation is required. Install the plugin remotely; keep `spotlight-collector.ts` on the workstation. Replace example addresses `192.168.1.20` (collector) and `192.168.1.30` (remote OMP host) with your actual stable private IPv4 addresses. Only permit inbound TCP 8787 from that client on your private network. Do not port-forward it to the Internet.

Use a trusted PEM certificate with the **collector IP in the subject alternative name** and its matching private key. For a temporary dedicated self-signed certificate, in a private directory outside any checkout:

```sh
printf '[req]\ndistinguished_name=dn\n[dn]\n' > collector.cnf
openssl req -config collector.cnf -x509 -newkey rsa:3072 -nodes -days 90 -subj "/CN=Spotlight" -addext "subjectAltName=IP:192.168.1.20" -keyout collector.key -out collector.crt
```

Keep the private key only on the collector, readable only by your account. Transfer only the public `collector.crt` to the remote host through a trusted channel and verify its fingerprint. For a private CA use its CA certificate on the remote host instead. Never disable TLS verification. Provision the same random **independent** `SPOTLIGHT_COLLECTOR_TOKEN` (e.g. 64 random hex characters from a password manager) to both processes. Never reuse a Stencil key. Avoid putting secrets in shell history or project files; child processes may inherit environment variables.

Local PowerShell, with the token already set:

```powershell
$env:SPOTLIGHT_COLLECTOR_HOST = '192.168.1.20'
$env:SPOTLIGHT_COLLECTOR_CLIENT = '192.168.1.30'
$env:SPOTLIGHT_COLLECTOR_CERT = "$HOME\collector.crt"
$env:SPOTLIGHT_COLLECTOR_KEY = "$HOME\collector.key"
bun spotlight-collector.ts
```

Check for `Authenticated observations enabled` and `Listening on https://192.168.1.20:8787/v1/spotlight`. All four LAN values are required together. Omit all four for local-only HTTP. The collector checks the connecting socket IP for both routes, not forwarding headers.

Remote POSIX shell, with the same token set:

```sh
NODE_EXTRA_CA_CERTS="$HOME/collector.crt" \
SPOTLIGHT_TRAIN=spotlight \
SPOTLIGHT_TRAIN_URL=https://192.168.1.20:8787/v1/observations \
PI_SPOTLIGHT_EXPERIMENT=1 STENCIL_SPOTLIGHT_URL=https://192.168.1.20:8787/v1/spotlight omp
```

**Two independent routes:** `SPOTLIGHT_TRAIN_URL` sends observer rows with the collector token instead of writing remotely. `STENCIL_SPOTLIGHT_URL` sends the OMP client's Stencil bearer and raw ranking inputs to the trusted workstation, which forwards them to Stencil Cloud. Use only if authorized to retain those inputs for training. For metadata only, omit `STENCIL_SPOTLIGHT_URL` and leave `SPOTLIGHT_TRAIN_TEXT` unset. For scores only, you need only the ranking override and certificate trust, not the plugin or observer token.

Check the local `spotlight-train-*.jsonl` and `spotlight-scores-*.jsonl` files; not every tool is ranked. Delivery is ordered and best effort. Full mode queues up to 256 rows or 32 MiB per recorder, and allows three seconds plus two milliseconds per KiB from dispatch. Overflow drops the incoming row; rejection or timeout drops just that request. Warnings report the first and every hundredth drop. Other modes keep their 32-row queue, three-second timeout and stop-on-failure behavior. Invalid configuration stops all modes. No retries, redirects or local fallback. The plugin drains pending sends at agent end/shutdown. Exit OMP before stopping the collector. Do not persist URL overrides in profiles.

## Collect ranking pairs

OMP 19.8.3 gates `omp spot`, `find` ranking and compaction on `spotlight.experiment.enabled`. The following launch examples opt in explicitly. Only use with approved data and authorized upstream access. To pause collection exit the recording session and unset both URL overrides and `SPOTLIGHT_TRAIN`; leave the experiment off if you want no upstream ranking.

Only run this on a trusted single-user host with authorization to forward to Stencil Cloud and retain ranking inputs and outputs for training. **The collector saves unredacted source, questions and ordered item text**, potentially including credentials or proprietary material. `SPOTLIGHT_TRAIN_TEXT` controls only the passive plugin. OMP sends its real Stencil bearer to the configured endpoint. Never point it at another process, expose the port, or leave an override in a profile. Do not use this for a custom deployment or auth gateway: the only upstream is `https://cloud.stencil.so/v1/spotlight`.

1. On the machine running OMP, start `bun spotlight-collector.ts` from the unpacked directory. Check that this process reports `Listening on http://127.0.0.1:8787/v1/spotlight` **before** starting OMP. If startup fails or the port is occupied, stop; do not set the override.
2. In a second terminal, use an authorized, already enabled upstream Spotlight profile. Leave the local shaper off. On POSIX run:

```sh
PI_SPOTLIGHT_EXPERIMENT=1 STENCIL_SPOTLIGHT_URL=http://127.0.0.1:8787/v1/spotlight SPOTLIGHT_TRAIN=spotlight omp
```

PowerShell (in a fresh terminal without preexisting overrides):

```powershell
$env:PI_SPOTLIGHT_EXPERIMENT = '1'
$env:STENCIL_SPOTLIGHT_URL = 'http://127.0.0.1:8787/v1/spotlight'
$env:SPOTLIGHT_TRAIN = 'spotlight'
try { omp } finally { Remove-Item Env:STENCIL_SPOTLIGHT_URL, Env:SPOTLIGHT_TRAIN, Env:PI_SPOTLIGHT_EXPERIMENT }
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

Make a normal tool call. Look for a new `~/.omp/spotlight-training/spotlight-train-<uuid>.jsonl` on the destination machine. Ordinary chat produces no rows. For local-only recording, `SPOTLIGHT_TRAIN_OUT` accepts a **new absolute** `.jsonl` filename in an existing private directory outside any repository. Never reuse a filename between launches. A recorder stops at 16 MiB or on failure. On Windows check the directory's inherited ACL; POSIX files are created owner-only. Treat captures as sensitive and remove them after use.

Optional local check with `jq`, replacing the filename:

```sh
jq -s 'group_by([.status,.spotlight.model]) | map({status:.[0].status,model:.[0].spotlight.model,count:length})' capture.jsonl
```

- `ranked` means a ranking request was described and at least one numeric line rank was recorded. Check `spotlight.model` for a `whiskers-…` ID. `other` masks unfamiliar models. This is evidence from OMP, not a network receipt.
- `traced` means upstream Spotlight attached a trace without sufficient ranking evidence. Small calls, deterministic shaping and capped results can be here. `score-free` is the unranked control. `holdout:true` describes a hypothetical cut; do not count its reported savings as actual.
- `untraced` means no recognized trace was attached. If all calls are untraced, check the active OMP version, `spotlight.experiment.enabled`, tool selection and profile. If no ranked calls appear on large eligible outputs, check authorized Stencil access, model selection and offline restrictions. Do not assume the capture is labeled by Whiskers. `error` retains no tool payload.

Rows have `version`, millisecond timestamp `at`, `tool` (unrecognized names become `other`), per-load pseudonymous `sessionId` and `callId`, and `status`. Available `spotlight` fields include model family/version, thinking level, recognized steps, character/token counts, `holdout`, `scoreFree`, and original-line telemetry. `heat` is OMP's ordinal 0–9 rank string (`-` unscored), not raw probabilities. `why` records retention reasons; traces can be partial or truncated to 5,000 rows. An optional `observation` is filtered text from `tool_result`, not necessarily the original ranked lines or final model output. Do not zip it to `heat` without confirming alignment. Secret filtering is heuristic. Text eligibility defaults to 400–16,384 characters (`SPOTLIGHT_TRAIN_MIN` controls the minimum).

To stop capture, unset the recorder environment variables and restart. To remove the linked plugin, use `omp plugin uninstall omp-spotlight-recorder`. Uninstalling does not delete recordings.
