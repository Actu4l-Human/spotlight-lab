# Plan: local Spotlight for OMP

The goal is to reduce total model context without losing evidence or increasing failed tasks. The default extension must work offline, without a Stencil credential, a trained model, or OMP's Spotlight experiment. It is a **tool-result shaper**, not a replacement for OMP's internal `find` ranking or compaction.

## 0. What exists and what comes next

- `extension/spotlight-train.ts` is an optional observer. It does not shape results, label examples, or send them for training. Its observations are the text at its handler, not necessarily the final text the model sees. Do not enable collection just to run the shaper.
- `model/` contains synthetic-data experiments, not a production scorer. See `model/RESULTS.md` before interpreting historical numbers. No checkpoint is required for the MVP.
- `extension/spotlight-ext.ts` is the opt-in factory. `window.ts` selects and maps lines, and `spills.ts` owns storage. `grep` is the default; whole-file `read` and `bash` are separately opt-in. See [activation and recovery](README.md#run-the-local-shaper). The acceptance gates below define what to test; a passing fixture is not evidence of savings on real tasks.

## 1. Extension boundary

Use a default-exported factory and the public `tool_result` hook. Return only changed content; preserve `details`, `isError`, block ordering and all non-text data. Initially bypass mixed results entirely. Do not shadow `read` or depend on internal OMP modules. At integration time verify the actual events, handler order and session hooks on the installed OMP version; a local TypeScript interface cannot verify loading.

OMP may already have outlined or paged `read`, minimised shell output or spilled an artifact. We can recover only the **received text**, never the unseen original file. Check truncation metadata, pagination notices and existing cut/spill markers; character count alone cannot identify a partial result. Pass ambiguous or already-shaped results through unchanged. Run with upstream Spotlight disabled; bypass on a detected conflict. Do not assume an extension can change upstream settings.

OMP 19.8.2's [loader](https://github.com/can1357/oh-my-pi/blob/v19.8.2/packages/coding-agent/src/extensibility/extensions/loader.ts#L98-L101) expects a callable module or default export. The [result event](https://github.com/can1357/oh-my-pi/blob/v19.8.2/packages/coding-agent/src/extensibility/shared-events.ts#L380-L395) includes effective `input` and `toolCallId`, but the [agent loop](https://github.com/can1357/oh-my-pi/blob/v19.8.2/packages/agent/src/agent-loop.ts#L3439-L3485) extracts `i` before interception. Capture `tool_execution_start.intent` from the [lifecycle mirror](https://github.com/can1357/oh-my-pi/blob/v19.8.2/packages/coding-agent/src/extensibility/extensions/lifecycle-mirror.ts#L160-L188) and join it to [tool_result](https://github.com/can1357/oh-my-pi/blob/v19.8.2/packages/coding-agent/src/extensibility/extensions/wrapper.ts#L703-L727) by session and call ID. Bound pending entries, consume on every result including skips, and clear abandoned calls on execution end and lifecycle changes. Fall back to search terms or file name, not the tool name. With no useful terms, still produce a stable head/tail and diagnostic window.

## 2. Deterministic MVP

Access is verified through a native raw read of a generated, non-sensitive session marker before the first cut. No model cooperation or a denied check means no shaping. Do not infer approval from filesystem access alone. The result gate also rejects lines over 4,096 UTF-8 bytes including EOL and failed, background or incomplete shell output. Keep seen-collapse conservative for exact matching results and never collapse repeated file reads that the host can supersede.

1. **Gate.** Off by default. Start with an explicit tool allowlist. Bypass errors, empty/non-text or mixed content, raw and bounded reads, instruction files, internal URLs, `local://` artifacts, and every read of our own spill directory (including aliases and range selectors). Preserve existing notices. Skip small results. Fail open on uncertain eligibility.
2. **Map coordinates before editing.** Keep the received text verbatim. Each displayed line maps to one or more 1-based lines in that text. Keep file headings and original `path:line` prefixes distinct from spill coordinates. For example, spill line 8 can describe source line 900. Never tell the agent to read source line 8 in that case.
3. **Cap and collapse.** For lines over 400 characters retain 280 plus a visible truncation marker. Collapse runs of previously shown lines to `↺ :A-B`, never the last command line. Key seen state by session, branch, source identity, coordinates and content; skip collapse without reliable identity. Remember only text actually returned, not omitted lines or clipped suffixes. Bound memory and invalidate on edits, compaction, branch changes, session switches and restoration. Concurrent calls must not mark each other's pending cuts as seen.
4. **Select a window.** Reserve head, tail, relevant file headings and diagnostics. Rank remaining lines by intent-word overlap weighted by inverse line frequency, with stable line-index ties. Include neighbours and look past bracket-only lines for the signature. Emit in original order with `… [A-B]` for gaps. A scorer only selects survivors; it never decides whether recovery is available.
5. **Check the rendered result.** Include headings, all markers, newlines and the full footer in the budget. Require at least 200 characters of net savings. If mandatory context cannot fit, the cut is ambiguous or there is no worthwhile saving, return the original without changing seen state.
6. **Persist before publishing.** Every lossy transformation, including cap-only and collapse-only results, requires a successful spill. Use a private per-user directory outside the checkout, per-session isolation and generated unique filenames, not raw input paths or IDs. Write exclusively to a private temporary file and atomically publish on the same filesystem. Never overwrite another call's output. If storage, access or publication fails, return the original. Finish with `[cut: <absolute path>]` and explain `<path>:A-B:raw` recovery in the agent guidance. Verify the path works with OMP's actual access policy and Windows selectors. Recovery must not trigger another cut.
7. **Journal outcomes.** Append a `stencil.spotlight` entry with session/branch and call identity, tool, input/output character counts, decisions, retained/omitted spans, elapsed time and an opaque spill ID. Record bypass and failure reasons without text, commands or credentials. Link follow-up range reads and repeated calls to the original cut; distinguish observed recovery from inferred reruns. Journal failures must not fail a tool. Raw training capture is separately consented, never a prerequisite.

Keep spills across shutdown for resumed sessions. Enforce bounded retention by age and bytes, prune only owned expired files, protect active sessions and report expired recovery references honestly. Never promise indefinite recovery. If a new spill would exceed quota and nothing can be safely pruned, bypass the cut.

## 3. Extension settings

`SPOTLIGHT_EXT=1` is required. `SPOTLIGHT_EXT_CONFIG` optionally contains the following JSON object. These are extension-local values, not entries in OMP's YAML schema.

```json
{
  "tools": ["grep"],
  "budget": {"search": 2600, "other": 3900, "program": 7800},
  "lineCap": 400,
  "minSavingChars": 200,
  "spillDir": "",
  "maxBytes": 67108864,
  "maxAgeMs": 604800000
}
```

Budgets are rendered character ceilings for applied cuts, not token estimates. Expand the allowlist only after tool-specific fixtures pass. No ranker URL, experiment coins or model settings in v1.

## 4. Acceptance gates

| Scenario | Required evidence |
| --- | --- |
| Load and disable | A real OMP session loads the default factory; disabled, small, error, raw, mixed, pre-cut and excluded results are unchanged. |
| Large search | A known middle match retains its filename and context, output fits the budget including footer, and each omitted range reads back exactly from the spill. |
| Lossy edge cases | Cap-only and repeated-line cuts are recoverable; unrelated identical lines remain visible; the final command line survives. |
| Recovery | Read a spill normally and by raw range without a nested spill. Resume a session and recover before expiry. |
| Failure | Denied write, quota exhaustion, failed publication or unusable recovery path returns the original without stale seen entries. |
| Isolation | Interleaved calls, cancellation, edits, compaction, branch changes and session switches cannot cross-contaminate intent or seen state. |
| Offline operation | Run without network, model files or Stencil credentials. No capture unless independently enabled. |

## 5. Measure before adding a model

Replay the same representative tasks with native OMP, a fixed window without scoring, and the lexical MVP. Keep upstream settings, tool budgets and task inputs fixed. Measure total model tokens including markers, retries and recovery, relevant-line recall at budget, re-reads, clawbacks, task completion, recovery success, p50/p95 added latency and fallback frequency. Require positive net savings, successful recovery for every tested cut and no material task-quality regression before broadening use.

Only then compare a learned scorer on the same workloads. Keep complete requests together, hold out whole sessions/repositories for real generalisation claims, and test checkpoint reload in a fresh process. Teacher agreement is a diagnostic, not the release criterion. A timeout, invalid score vector or unavailable model must fall back to lexical selection. HTTP scoring, richer structural folding, compaction and dashboards are separate decisions driven by observed failures or savings, not prerequisites.
