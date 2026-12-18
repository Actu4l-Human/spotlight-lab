# Plan: our own Spotlight, native to OMP

Goal: a local tool-output shaper loaded as an OMP extension. Same contract as upstream Spotlight — rewrite the
model-facing tool text, leave coordinates behind, degrade to deterministic rules — but no Stencil Cloud, no
experiment scaffolding, and no dependence on omp's internal module layout.

The MVP is four things: a size gate, a line cap, seen-collapse, and a lexical window, with a spill file and a
read-back footer. Everything else upstream carries exists to *measure a cloud ranker*; we add it only if the
MVP earns it.

## 0. What the extension API gives us, and the one real gap

`tool_result` rewrites `content`/`details`/`isError` after a tool runs (handlers run in load order, 30 s
budget); `tool_call` can block, revise input or add context; `before_agent_start` appends system-prompt
guidance; `appendEntry`/`getBranch` journal and restore; `registerTool`/`registerCommand`/`pi.exec`/`ctx.ui.*`
are all there.

The gap that decides the design: **an extension cannot turn off pi's `read` summarizer or the bash minimizer.**
Upstream's experiment does exactly that (`read.summarize.*`, `shellMinimizer.*` off for the session) so it sees
the whole file. We do not. Concretely, with default settings:

- `read.defaultLimit` is 300 lines, and `read.summarize.enabled` is true, so a whole-file code read arrives
  already outlined and paged. Our shaper sees the page, not the file.
- `tools.artifactSpillThreshold` is 50 KB, so oversized `bash` output arrives as head + a spill pointer.

That is not fatal — the valve, seen-collapse and line cap are all text-level and work on whatever we are handed
— but it does cap the value, and it decides open question (b) below.

## 1. Architecture

```
extension/
  index.ts        register(): handlers, settings, opt-outs
  context.ts      per-session CallContext (intent from the call's own `i`, recent commands)
  score.ts        lexical scorer: intent-word overlap x inverse line frequency, + high-signal bonus
  shape/
    cap.ts        400-char line cap
    seen.ts       seen-set and ↺ :A-B collapse
    valve.ts      budget window: head+tail, then best-first with neighbours, bracket-aware
    markers.ts    … [A-B], footer, spill writer
  journal.ts      appendEntry entries
  prompts/        the "read narrowly" system-prompt rule
```

Three types carry the design: a **View** (lines + spans back to source coordinates), a **scorer**
(`(items, ctx) => number[] | null`), and a **journal**. Everything else is pure functions over those.

## 2. MVP

1. **Size gate.** Skip `isError`, images-only results, opted-out tools, and anything under budget (start at
   3,900 chars / 40 lines, matching upstream).
2. **Line cap.** Lines over 400 chars keep 280.
3. **Seen-collapse.** Keep a per-session set of lines we have already shown; runs of them become `↺ :A-B`.
   Never collapse the last line of command output.
4. **Lexical window.** Over budget: head and tail first, then best-first by score with neighbours, looking past
   bracket-only lines so a signature shows above its `{`. Gaps are `… [A-B]`.
5. **Spill + footer.** Write the original to `<agentDir>/spotlight/<sessionId>/<callId>.txt` and end with
   `[cut: <path>]`, so the model can read the hidden range back.
6. **Journal.** `appendEntry("stencil.spotlight", { toolCallId, tool, inChars, outChars, steps })`.

Acceptance: a long `grep` result comes back cut, with coordinates, and the hidden range is readable from the
spill path. That is the whole product; the rest is tuning.

## 3. Later phases, in the order they pay off

| Phase | Adds | Only when |
| --- | --- | --- |
| Structure | keep `# dir/` / `## file` headings, `git log` commit headers, fill small gaps | cuts start hiding the thing that names a line |
| Layers | source outline, doc folding, test-run folding, lossless dump compaction | a specific tool's output dominates the savings table |
| A/B coins | holdout 0.05, score-free 0.15 | we want to know whether a layer earns its markers |
| Ranker | optional HTTP scorer behind the same `{state, source, items, questions, model}` shape, so a Whiskers-compatible endpoint drops in by URL | the lexical scorer's cuts start causing reruns |
| Compaction | `session_before_compact` ranking regions | context pressure shows up in real sessions |
| Stats | a script over our own journal: savings, reruns, clawbacks | after two layers exist, not before |

## 4. Settings

```yaml
stencilSpotlight:
  enabled: false
  tools: ["*"]
  budget: { search: 2600, other: 3900, program: 7800 }
  lineCap: 400
  minSavingChars: 200
  spillDir: ""        # default <agentDir>/spotlight
```

No `holdout`, `scoreFree`, `ranker`, `thinking` or `timeoutMs` in v1; they arrive with their phases.

## 5. Decisions

**(b) settled: do not wrap `read`.** Registering a same-named tool that calls `ctx.invokeTool` would let us
shape the whole file, but it also means owning `read`'s selector parsing, `:raw` semantics, URL handling and
`local://` paging — a large surface for one tool's benefit, and it breaks the moment omp changes `read`. Ship
the generic `tool_result` shaper first. Revisit only if the savings table shows `read` dominating and the page
cap is what is hurting.

**(a) settled: lexical only in v1.** The HTTP ranker is a phase, not a dependency.

Remaining: where the spill dir lives (default `<agentDir>/spotlight`, pruned on `session_shutdown`).

## 6. Risks

| Risk | Mitigation |
| --- | --- |
| We shape text omp already truncated, so we cut a cut | Compare `inChars` against the spill threshold; skip results already at the cap |
| Two shapers fighting a future upstream experiment | Opt out when `spotlight.experiment.enabled` is true |
| Spill files pile up | Per-session dir, pruned on `session_shutdown` |
| 30 s handler budget | No network in v1; the work is pure string handling |
| Subagents share module state | All per-session state inside the factory, keyed by session id |

## 7. First concrete step

One file, `spotlight-ext.ts`, loaded with `omp --no-extensions -e ./spotlight-ext.ts`: size gate, line cap,
seen-collapse, lexical window, spill, footer, journal. Run it against a real session and look at the journal
before adding anything.
