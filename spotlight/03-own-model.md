# Making our own Spotlight model

[Stencil's Spotlight article](https://stencil.so/blog/spotlight) describes reading relevance from transformer attention without generating tokens or post-training; higher thinking levels run more layers. The exact backbone, prompt, heads, aggregation and exit layers are not disclosed. Matching the API does not require reproducing those internals. The API measurements below are separate from the vendor's architecture description.

`model/attention.py` tests an independent hypothesis: use a frozen [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) causal model, place intent and probe after ordered items, and pool query-to-item attention at several depths. The experimental depths do not correspond to known Whiskers settings. Teacher agreement and artifact rereads are not judged needed-line retention or task success. Run offline only on approved captures; no automatic integration.

### Attention pilot: one untuned configuration, no conclusion on mechanism

The first comparison contained 24 requests across two task labels and 21 comparable reconstructed cuts, with no exact original renders. The 2,048-token ceiling excluded 85 requests. Query-last placement and uniform averaging over nine heads were choices, not known Whiskers internals. The ridge and hybrid scorers benefited from teacher supervision; the base MiniLM encoder and SmolLM2 did not receive Whiskers training. Neither a mechanism ranking nor an optimal exit depth follows from these measurements. The observed layer-18 advantage is exploratory. Keep the research directions open and production defaults unchanged.

`head_eval.py` uses those same already-inspected requests for two-way task-held-out diagnostics. It fits linear weights on frozen head masses, compares against a shared-head control and refits contextual ridge on the same teacher labels. Neither task is an untouched test set. No original Pilot 04 training data is required.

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

## 2. Where a model fits

Build and measure the offline lexical shaper first, as specified in `02-implementation-plan.md`. The wire contract above is for optional HTTP compatibility, not a requirement for an in-process scorer. Compare candidate scores against the lexical baseline with the same budget, recovery and selection rules.

Upstream's `spotlight.url` can be useful for a separate compatibility experiment, but changing a URL does not remove upstream policy, credential or account checks. Never forward a real Stencil credential or private captures to another endpoint. Holdout and score-free trials are not a direct comparison of two models.

## 3. Three ways to have one, in ascending effort

### A. Use an existing model behind our own route (days)

An optional local server can use a chat model instead of a trained ranker. It takes the Spotlight body,
builds one prompt per question, calls any chat model, and returns scores. No training. The prompt is the model:

```
You are ranking lines of tool output.
Probe: {probe}
State: {state}   Source: {source}
Numbered items:
1. …
Return JSON: {"scores":[<0..1 per item>]}. Highest = best answer to the probe.
```

Treat tool text as untrusted data. Validate one finite score in `[0,1]` per item per question. On malformed replies, missing scores or timeout, fall back to the lexical scorer and count the fallback separately.

### B. Distil into a small local scorer (weeks)

`model/` contains exploratory teacher-score experiments on synthetic pools. These are not outcome labels. See `model/RESULTS.md` for evaluation limitations.

- **Data.** Use only explicitly approved examples. A recorder observation supplies candidates, not evidence of a successful cut. Link separately collected outcomes by session and call; a re-read is a noisy signal, not proof of irrelevance for all other lines. Never send captures to an external teacher by default.
- **Training.** Compare stable lexical features and a small encoder. Batch whole requests for pairwise loss. Split before training by complete request and, for real workloads, session or repository. Disjoint `(item, probe)` pairs do not imply disjoint text.
- **Serving.** Version tokenizer and weights together. Check fresh-process predictions, recall and latency before integration. Keep lexical scoring available without a model.

### C. Train for the actual objective (months, optional)

Ranking loss is a proxy. The real objective is "did the agent avoid a re-read". Once B exists and the journal
has a few thousand shaped calls, the label is the outcome and the loss can be pairwise-over-survivors rather
than pointwise. Only worth it if B's cuts still cause reruns.

## 4. Local scorer requirements

Design targets for our scorer, not guarantees about the remote implementation:

| Property | Why the pipeline needs it |
| --- | --- |
| Deterministic | Identical input, settings and model version should reproduce a cut; the metadata journal alone cannot reconstruct raw text |
| Position-sensitive allowed, but *documented* | The valve re-sorts per result and never thresholds across calls |
| Cheap per question, not per item set | Compaction asks two probes at once |
| Optional `state` | Shaping calls it without conversation context sometimes |
| Bounded latency | Enforce a deadline inside the tool call; on timeout use lexical selection |

Tie-invariance is **our design preference, not a contract requirement** — nothing in the wire shape or the
client demands distinct-or-equal scores. We want it because Whiskers is not tie-invariant (five identical
items scored `[1.0, 0.429, 0.251, 0.330, 0.099]`) and a cut that spreads equal lines apart has no reason to
keep one over another. Equal lines should score equal; a tie-break by index is fine, a position-dependent
spread is not.

## 5. Settings, if we ship one

```yaml
stencilSpotlight:
  ranker:
    mode: lexical        # lexical | http | local-model
    url: ""              # our /v1/spotlight-compatible route
    model: spotlight-local
    timeoutMs: 5000
    thinking: low        # our own; ignored by a non-Conversational backend
```

`lexical` is the MVP behaviour. `http` is option A. `local-model` is option B once it exists. These settings are proposed for a later phase only.

## 6. Order of work

1. Ship and measure the offline lexical extension, including recovery and metadata-only outcome tracking.
2. Compare native, unscored and lexical runs. Identify failures that a learned ranker could resolve.
3. Evaluate optional A or B on independent workloads. Require net token savings without material task or latency regressions before enabling either.
4. Consider C only with enough reliable outcome data. Keep the lexical path independent throughout.
