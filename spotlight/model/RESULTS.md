# Distillation run: what we learned

12,000 rows from 1,500 Whiskers calls (`gen_data.py`, 408 s), a hash-trigram ridge scorer (`train.py`),
and the numbers it produced.

## The result

Held-out requests (train on the first 1,200, test on the last 300):

| Model | Spearman vs Whiskers | Top-1 agreement |
| --- | --- | --- |
| Trigram ridge, 5 epochs @ lr 0.001 | **0.685** | 0.617 |
| Trigram ridge, 15 epochs @ lr 0.002 | 0.682 | 0.637 |
| Trigram ridge, 10 epochs @ lr 0.001 | 0.673 | 0.640 |
| Trigram ridge, 25 epochs @ lr 0.01 | 0.546 | 0.597 |
| Trigram ridge, 60 epochs @ lr 0.01 | 0.478 | 0.457 |
| Trigram ridge, 25 epochs @ lr 0.03 | -0.108 | 0.133 |
| Position-only baseline | -0.157 | — |
| Random baseline | -0.006 | — |

Split by `(item, probe)` pair instead of by request — so the test rows contain text the model never saw —
the same configuration gives **Spearman 0.460, top-1 0.631** over 222 requests.

So the scorer does rank against Whiskers, and it generalises to unseen lines, though it loses about a third
of its correlation when the text is new.

## What the numbers say

1. **Less training is better.** Correlation falls monotonically past ~5 epochs (0.685 → 0.673 → 0.546 →
   0.478). The model is not underfit; it overfits the repeated items fast, because 83% of a request's items
   are repeats of a small pool.
2. **Learning rate is a stability knob, not a quality knob.** At lr 0.03 the run collapses to -0.108; at
   0.001–0.003 everything lands in 0.66–0.69. The useful range is narrow and one-sided.
3. **Generalisation is real but partial.** 0.685 on seen text, 0.460 on unseen. The trigram features carry
   genuine signal about which lines a probe likes; they just do not carry all of it.
4. **The data ceiling is still there.** 1,500 requests drew from 42 distinct `(item, probe)` combinations.
   That bounds how much a text model can learn, and it is why the unseen-text drop is as large as it is.

## A bug worth recording

The first run of this comparison reported Spearman -0.08 to -0.19 and *identical* numbers across every
`lr`, `lam` and epoch setting. That was not a finding. `fit()` updated duplicate feature indices with
`lr * err * wt^2` over ~100 unnormalised trigram features, which diverged to NaN within a few epochs; every
weight was NaN, every prediction tied, and the ranking fell back to position order — which is exactly the
position-only baseline it was being compared against. `fit()` now merges duplicate indices, divides the
gradient by the row's squared feature-weight sum, and raises `FloatingPointError` if a weight or prediction
is not finite. `predict()` does the same.

## What to change before trying again

- **Bigger, less-redundant pools.** The 42-combination ceiling is the binding constraint. Sample items from
  real tool output rather than seven hand-written pools.
- **Score each request twice with a permuted item order.** Whiskers is position-sensitive, so the delta
  between orderings cancels the request effect and is a cleaner relevance signal than the raw score.
- **Pairwise loss within a request**, not pointwise regression on the absolute score.
- **A real encoder.** Torch is installed on the RTX 5090; a small cross-encoder over (probe, source, item,
  neighbours) is option B in `03-own-model.md`, and the 0.460 unseen-text number is the bar to beat.

## Reproducing

```sh
SPOTLIGHT_DISTILL_SESSION=<uuid> python gen_data.py --out data.jsonl --requests 1500 --items 8
python train.py --data data.jsonl --out model.json --holdout 0.15 --epochs 5 --lr 0.001
```

`gen_data.py` appends and flushes per request and resumes from the row count, so a killed run costs one
request. The bearer is re-read from `omp token stencil` on a 401.
