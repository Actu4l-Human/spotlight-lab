# Making our own Spotlight model

Spotlight's model is a black box behind one route, so "our own" means matching the **contract**, not the
architecture. Everything below is what the live endpoint and the client source tell us; nothing about how
Whiskers is built is observable, and we should not pretend otherwise.

## 1. The contract we have to satisfy

`POST /v1/spotlight`, Bearer credential, body:

```json
{ "model": "...", "state": {...}, "source": "...", "items": ["..."],
  "questions": { "line": { "probe": "..." } }, "thinking": "low|med|high|max" }
```

Reply: `{"answers":{"<qid>":{"scores":[…]}}, "model":"…", "usage":{"input_tokens":N}}`, one score per item per
question, in `[0,1]`, comparable **within one request only**.

Behaviour our client already depends on, and therefore ours must too:

- 200 with scores covering every item of every question, else the client throws `bad_reply`.
- `422` when `questions` is empty.
- `404 {"error":"model_not_found"}` for an unknown model id.
- Scores need not be sorted, need not be distinct, and may depend on item order.

That is the whole surface. A model that satisfies it is a Spotlight model.

## 2. Step 0: test a model inside omp before writing any extension

Upstream already takes a custom endpoint, so route A can be exercised today with no extension code at all:

```yaml
spotlight:
  experiment:
    enabled: true
  url: http://127.0.0.1:8787/v1/spotlight   # or STENCIL_SPOTLIGHT_URL
  model: spotlight-local                     # our wire id, spotlight.model
  thinking: low
```

with `STENCIL_API_KEY` set to whatever bearer our server expects. Upstream's own holdout and score-free coins
and its `spotlight:shape` journal then measure our model against the unranked rules and against Whiskers, in
the real shaping, `find` and compaction paths — the measurement work in §5 for free.

So the first thing to build is a ~100-line local server implementing §1, not an extension. It answers the
question that decides everything after it: does a trained-or-prompted ranker beat the deterministic rules at
all? If it does not, the extension's HTTP-ranker phase is unnecessary and the lexical scorer is the product.

## 3. Three ways to have one, in ascending effort

### A. Use an existing model behind our own route (days)

This is step 0's server, with a chat model behind it instead of a trained one. It takes the Spotlight body,
builds one prompt per question, calls any chat model, and returns scores. No training. The prompt is the model:

```
You are ranking lines of tool output.
Probe: {probe}
State: {state}   Source: {source}
Numbered items:
1. …
Return JSON: {"scores":[<0..1 per item>]}. Highest = best answer to the probe.
```

Ask for JSON, parse, clamp to `[0,1]`, and if the count is wrong, retry once then answer with the lexical
scorer's own numbers. This is exactly the "Ranker" phase of `02-implementation-plan.md` with the URL pointed
at us.

### B. Distil into a small local scorer (weeks)

Whiskers scores at ~0.25 s and ~390 input tokens for five items. A chat model in front of that is slower and
costs more per call, and Spotlight calls it inside every tool call. So: generate training data with option A,
then train something small.

- **Data.** Ourselves. The journal already records every shaped result; add the pre-cut items and the intent.
  Labels come from *outcomes*, not from Whiskers: a line that a later call re-reads, or that a cut had to give
  back, was relevant. Upstream's dashboard measures exactly these (reruns, clawbacks), which is the argument
  for building the stats script before the model.
- **Model.** A cross-encoder or a small bi-encoder over (probe, state, source, item) → scalar. Nothing exotic;
  the job is narrow and the items are short lines.
- **Serving.** Same route shape, local, no network. Now the ranker is free and fast enough to call per tool.

### C. Train for the actual objective (months, optional)

Ranking loss is a proxy. The real objective is "did the agent avoid a re-read". Once B exists and the journal
has a few thousand shaped calls, the label is the outcome and the loss can be pairwise-over-survivors rather
than pointwise. Only worth it if B's cuts still cause reruns.

## 4. What our model must do that Whiskers demonstrably does

Measured properties we should keep, because the pipeline is built around them:

| Property | Why the pipeline needs it |
| --- | --- |
| Deterministic | A cut must be reproducible from the journal |
| Position-sensitive allowed, but *documented* | The valve re-sorts per result and never thresholds across calls |
| Cheap per question, not per item set | Compaction asks two probes at once |
| Optional `state` | Shaping calls it without conversation context sometimes |
| Bounded latency | 5 s budget inside a tool call; miss it and the unranked rules take over |

Tie-invariance is **our design preference, not a contract requirement** — nothing in the wire shape or the
client demands distinct-or-equal scores. We want it because Whiskers is not tie-invariant (five identical
items scored `[1.0, 0.429, 0.251, 0.330, 0.099]`) and a cut that spreads equal lines apart has no reason to
keep one over another. Equal lines should score equal; a tie-break by index is fine, a position-dependent
spread is not.

## 5. Settings, if we ship one

```yaml
stencilSpotlight:
  ranker:
    mode: local          # lexical | http | local-model
    url: ""              # our /v1/spotlight-compatible route
    model: spotlight-local
    timeoutMs: 5000
    thinking: low        # our own; ignored by a non-Conversational backend
```

`mode: local` is the lexical scorer from the MVP. `http` is option A. `local-model` is option B once it exists.

## 6. Order of work

0. **Step 0, no extension:** ~100-line local server implementing §1, pointed at by `spotlight.url`, with
   `spotlight.experiment.enabled: true`. Upstream's holdout coin and journal do the measuring.
1. If step 0's model wins, ship the extension MVP with the lexical scorer as the fallback and the HTTP ranker
   aimed at that server. If it does not, ship the MVP lexical-only and drop the ranker phase.
2. Add the journal fields needed for outcome labels: pre-cut items, intent, and a re-read/clawback counter.
3. Only if the ranker wins and latency or cost hurts, distil to option B.

Do not start at C, and do not start at B before the journal can label it.
