# How OMP Spotlight works

Reviewed against `can1357/oh-my-pi` @ main (omp 19.8.2, 2026-12-18). Source paths below are repo-relative.

## 1. What it is

Spotlight is not a tool the model calls. It is a **session-level experiment** that rewrites the *model-facing*
text of tool results, plus a ranker reused by two other subsystems:

| Use | Where | What it ranks |
| --- | --- | --- |
| Tool-output shaping | `src/spotlight/` | Lines (or line-groups) of one tool result, against the call's intent |
| `find` ranking | `src/spotlight/session.ts:standaloneFindSpotlight` | Candidate file paths, instead of the `judge` role |
| Contextual compaction | `src/session/compaction/spotlight.ts` | Transcript "shake regions", to decide what survives `/shake`-style compaction |

The shaping half is the interesting one: it is a *replacement* for pi's own `read` summarizer and `bash`
minimizer, and it is measured against them with random holdouts.

## 2. Gate and lifecycle

`spotlight.experiment.enabled` (env `PI_SPOTLIGHT_EXPERIMENT`, default **false**) starts a `SpotlightExperiment`
per session (`src/spotlight/session.ts`). Subagent sessions get one too; helper sessions do not.

Access is decided in three layers (`src/spotlight/access.ts`):

1. **Policy** — `models.noSpotlight` / `models.offline` forbid calls, except to the default endpoint when the
   session's own model is served by Stencil.
2. **Credential** — `STENCIL_API_KEY`, else the `stencil` credential in auth storage, else a Tern pane token
   (`src/stencil/credential.ts:peekStencilAuth`).
3. **Account verdict** — cached in `agent.db`, shared across processes, keyed by token: `granted` after a 200
   (until the token expires), `denied` after a 403 `waitlisted`/`forbidden` or a 402. A denial pauses requests
   for hours and is reported once per process (`src/spotlight/client.ts`).

No credential → shaping still runs, with unranked rules, and the session warns once. A ranking failure never
fails the tool call.

## 3. The wire protocol

`POST <spotlight.url>` — default `https://cloud.stencil.so/v1/spotlight`, Bearer = the Stencil credential.
Bodies are `identity`, `gzip` or `zstd`; 32 MiB cap. No retries: the caller is inside a tool call.

```ts
// src/spotlight/client.ts
interface SpotlightState { task?: string; commands?: string[]; said?: string; intent?: string }

interface SpotlightRequest {
  state: SpotlightState;          // conversation context, fields cut to 2000 chars
  source: string;                 // the command / read that produced the items
  items: readonly string[];       // 1..N items, each one or more lines
  questions: Record<string, string>; // 1..32 probes; id -> question text
  thinking?: "low" | "med" | "high" | "max";
}

interface SpotlightReply {
  scores: Record<string, number[]>; // per question, per item, in [0,1]; comparable within one request only
  inputTokens: number; costUsd: number; ms: number; requestId: string | null;
}
```

Headers carry the client identity and the agent session id; the reply carries `Stencil-Cost-Usd`, `x-request-id`
and standard backoff hints. The auth gateway can front it (`omp auth-gateway serve`, route
`packages/ai/src/auth-gateway/routes/spotlight.ts`) so a client uses the gateway's Stencil account and the body
is relayed byte-for-byte, preserving status, error code and cost header.

The probe used for shaping is one question, `line`, with the text
`The most important line in this output is: ` (`src/prompts/spotlight/shape-probe.md`). Compaction uses two more:
a followup-relevance probe and an active-working-state probe.

### The ranker model: `whiskers-latest`

`model` is a field of the POST body, not a header, and its value comes from `spotlight.model`, default
`whiskers-latest` (`src/spotlight/settings.ts`, from `STENCIL_SPOTLIGHT_MODELS[0]`). The accepted set is
pinned in the catalog: `rules.json` → `behavior.spotlightModels: ["whiskers-latest", "whiskers-1.0.0"]`
(`packages/catalog/src/wire/stencil-cloud.ts`).

So **Whiskers is the model behind Spotlight, not a part of it.** Spotlight is the service and the shaping
pipeline; Whiskers is the one knob that decides which model scores the items. `-latest` floats, `whiskers-1.0.0`
pins. A custom endpoint accepts other wire ids, which is why the setting is a free string rather than an enum of
Stencil's own. Note the body's `thinking` defaults to `"low"` in `#post` while the setting defaults to `med`, so
a caller that omits it gets `low`.

#### Observed live against `cloud.stencil.so` (2026-12-18)

`whiskers-latest` is reachable with the local Stencil credential and answers in ~0.25 s. Verified behaviour:

- **`whiskers-latest` resolves to `whiskers-1.0.0`.** The reply echoes `"model":"whiskers-1.0.0"`, and the two
  ids return byte-identical scores on the same request. The alias is currently a pin, not a moving target.
- **The reply is not the shape in `SpotlightReply`.** The wire body is
  `{"answers":{"<qid>":{"scores":[…]}}, "model":"…", "usage":{"input_tokens":N}}` — nested under `answers`, with
  token count under `usage`. `parseReply` in `src/spotlight/client.ts` is what flattens that to
  `scores`/`inputTokens`; `costUsd` and `ms` come from headers and the clock, not the body.
- **`whiskers-bogus` → `404 {"error":"model_not_found"}`.** The endpoint validates the model id.
- **The probe is free text, not a template.** Replacing the shaping probe with
  `Summarise what this output tells us about the retry delay:` re-ranked the same items completely
  (top line moved from index 1 to index 2). Whiskers scores against whatever question you give it.
- **Multiple questions work in one request.** Two probes cost 772 input tokens against 387 for one — the items
  are re-read per question, so question count is roughly linear in cost.
- **`thinking` changes the score distribution, not the winner.** On the same items the top line scored 1.0 at
  every level, but the runner-up fell from 0.74 (`low`) to 0.24 (`med`), 0.17 (`high`), 0.13 (`max`). Higher
  levels sharpen the ranking; latency went 0.27 s → 0.30 s → 0.40 s → 0.41 s.
- **`state` is optional.** Omitting it still ranks, and differently: the top line changed from index 1 to index 2.
- **The account is `exempt`** (`stencil-billed-to: exempt`), so `Stencil-Cost-Usd` is absent and `costUsd` is 0.
- **`/v1/models` does not list Whiskers** — it returns the inference catalog only. Spotlight models are a
  separate, catalog-pinned set.

#### Is Whiskers a rerank model?

Exposed only as a question-conditioned list scorer; its architecture is not observable from the API. What is
observable is which routes serve it — exactly one:

| Route | `whiskers-latest` |
| --- | --- |
| `POST /v1/spotlight` | 200 |
| `POST /v1/rerank` | 404 `No /v1 route serves /v1/rerank` |
| `POST /v1/chat/completions` | 404 `Model "whiskers-latest" is not available` |

The contract: you give it a state, a source, a list of items and one or more free-text probes; it returns one
score per item per probe. `questions: {}` is rejected with `422 questions must hold at least one question.`

Measured properties, and why each matters to the shaping pipeline:

- **Deterministic.** The same request three times returned identical scores to the last digit.
- **Position-sensitive.** Identical items in a different order scored differently: `["alpha","beta","gamma"]`
  gave `[1.0, 0.660, 0.289]`, reversed gave `[1.0, 0.241, 0.084]`. Scores are *within-request* comparisons, not
  absolute values — which is exactly why `Scorer` documents scores as "comparable within one call only" and the
  valve re-sorts per result instead of thresholding.
- **Not tie-invariant.** Five identical `"same"` items scored `[1.0, 0.429, 0.251, 0.330, 0.099]` — unequal, and
  not monotone in position. Identical lines therefore do not reliably score identically, so a cut cannot treat
  equal lines as equal by score alone.
- **`state` is optional and inert when empty.** `{}` and an omitted `state` give identical scores; a populated
  `state` changes them.
- **Cost is per question, not per item set.** One probe over 5 items: 387 input tokens; two probes: 772.
- **`thinking` sharpens the distribution without moving the winner** (top line 1.0 at every level; runner-up
  0.74 → 0.24 → 0.17 → 0.13 from `low` to `max`).

The special part is the interface: a reranker asks "which of these matches the query", Whiskers asks "which of
these answers *this* probe", and the probe is arbitrary English. That is what lets one model serve three
different jobs — the shaping probe (`The most important line in this output is:`), the compaction followup
probe, and the compaction working-state probe — with no per-task model or fine-tune. It is also why the
deterministic layers matter: a scorer that is position-sensitive and not tie-invariant cannot be trusted alone,
so it only ever picks *which* lines survive a budget the rules have already set.

## 4. The shaping pipeline

Entry points (`src/spotlight/index.ts`): `shapeToolText`, `shapeToolBlocks`, `shapeToolResult`, `shapeToolParts`,
`shapeCalledTool`. `read`, `bash` and `eval` shape *their own* results inside execution; every other tool is
shaped by a generic hook after its call returns, after pi's artifact spill and output notices.

Order of operations inside `shapeSubject` (`src/spotlight/shape/shape.ts`):

1. **Base layers**, each producing a `View` (lines + per-line spans back to file coordinates):
   - `outline.ts` — whole-file and long **source** reads (>~3k chars) become a declaration skeleton; body
     allowance goes to bodies the conversation names and to source-ranked passages, each carrying its enclosing
     signature. Knobs: `MIN_WINDOW 200`, `TARGET_SHARE 0.2`, `KEEP_SHARE 0.15`, `MIN_FOLD 6`, `MIN_HIDDEN 0.2`.
   - `docs.ts` — long Markdown (>6k, >80 lines) keeps every heading and folds section bodies to
     `… [lines A-B]`.
   - `test-runs.ts` — test/lint runs reduce to failure sections, failure detail, summary, `path:line:col` lines
     and the tail; other runs of 3+ lines become one counted marker into the saved log.
   - `dumps.ts` + `compact.ts` — JSON and other structured output compacted **losslessly** under a header naming
     where the verbatim text is. Short outputs (≤40 lines, ≤6000 chars) pass through.
2. **Already-seen collapse** (`state.ts`, `window.ts:witnessedRuns`) — runs of lines the session has already
   shown become `↺ :A-B`. The last line of command output is never collapsed. An `edit` result's own rows count
   as shown.
3. **Line cap** — lines over 400 chars keep 280 (except `:raw`).
4. **The size valve** (`window.ts:frameLines`) — search output over ~2.6k chars is cut to ~2k; other results
   over ~3.9k to ~3k; program output to ~7.8k; and up to ~12k for outlines, source printed through the shell,
   subagent reports, edit results, `pr://`/`issue://` threads and diffs. Selection is head+tail first, then
   best-first by score with neighbours, looking past bracket-only lines so a signature shows above its `{`.
   Peaks get complete passages, bought by exchange inside the same footprint, at most half the window new.
5. **Structure preservation** — `keepHeadings` (`# dir/`, `## file`, table column names), `keepCommitHeaders`
   (`commit`/`Author:`/`Date:` and subject above every shown `git log` line, commit names in gaps),
   `fillSmallGaps`, `uniformShape` (output repeating 1–3 line shapes cut to the differing lines), `isDiff`,
   `isGrid`.
6. **Intent bias** (`intentLines`) — lines holding a word of the call's `i` intent that few lines hold are kept
   first; a too-common word takes its first and last line.

Every cut records a per-line reason (`s` structure, `a` chosen on score, `c` neighbour/context, `b` over budget,
`r` already seen, `f` folded noise) and a trace in `details.spotlight`.

### What stays whole

`:raw` reads; `local://` spills; `agent://`, `skill://`, `rule://` and instruction Markdown on first read;
bounded line ranges that all end; images and non-text blocks; calls a tool makes itself.

### Failure and measurement

- A failed or timed-out ranking (default budget `spotlight.timeoutMs` = 5000 ms) falls back to the unranked
  rules; any shaping error keeps the unshaped result.
- **Holdout** (`spotlight.experiment.holdout`, default 0.05): shaping always runs, but when the coin lands the
  model gets the plain result and the journal keeps the would-be cut. A random counterfactual.
- **Score-free** (`spotlight.experiment.scoreFree`, default 0.15): shaped without calling Spotlight, so scored
  and unscored cuts are comparable.
- **Savings gate**: a cut saving under 100 tokens against the plain result is not applied (`plain-cap`).
- Journal entries in `session.jsonl`: `spotlight:session`, `spotlight:shape` (per result: steps, in/out chars and
  tokens, plain baseline, ms, ranker usage and cost, coins), `spotlight:find`.
- `packages/stats/src/spotlight-aggregator.ts` + `spotlight-measures.ts` build the dashboard from those entries:
  savings, compactions avoided, reruns caused by a cut, clawbacks.

## 5. Settings

```yaml
spotlight:
  experiment:
    enabled: true        # default false
    holdout: 0.05
    scoreFree: 0.15
    tools: ["*"]         # or a name list
  url: https://cloud.stencil.so/v1/spotlight
  model: <spotlight model id>
  thinking: med          # low | med | high | max
  timeoutMs: 5000
```

Env: `PI_SPOTLIGHT_EXPERIMENT`, `PI_SPOTLIGHT_HOLDOUT`, `PI_SPOTLIGHT_SCORE_FREE`, `PI_SPOTLIGHT_TOOLS`,
`STENCIL_SPOTLIGHT_URL`, `STENCIL_CLOUD_URL`, `STENCIL_API_KEY`, `PI_INTENT_DESC`, `PI_INTENT_PROMPT`.
Launch flags: `--no-spotlight` (restrict to the active provider), `--offline` (also restricts judge calls).

## 6. The intent field

Experiment sessions rewrite the `i` parameter description and add system-prompt guidance
(`src/prompts/spotlight/intent-field.md`, `intent-guidance.md`): every tool call carries
`Brief label: detail`, 2–6 words capitalised, with the detail naming functions, behaviour, errors or values.
The UI shows the label; Spotlight and the session keep the full intent, and the ranker scores against it.

## 7. Observations worth carrying into our own build

1. **Ranking is cheap and optional; shaping is the product.** The deterministic layers (outline, docs, tests,
   dumps, seen-collapse, valve) do most of the work. The model only picks *which* lines survive the valve.
2. **Coordinates are the contract.** Every hidden run names its exact file lines, and the saved copy gets a
   `local://` URL. Without that, a cut is lossy in a way the model cannot repair.
3. **Counterfactuals are built in.** Holdout and score-free coins make the experiment measurable rather than
   anecdotal; any reimplementation should keep an equivalent, even if it is a single flag.
4. **The gate is per call, not per session.** Policy, credential and account verdict are checked at request time
   and cached in a shared DB, so a dead cloud never stalls a tool call.
5. **Structure beats score.** Headings, commit headers and table column names are forced back in after ranking,
   because a shown line without its heading names nothing.
