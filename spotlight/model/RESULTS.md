# Distillation results: request-level holdout

The locally generated `data.jsonl` contains 12,000 item rows in 1,500 complete, eight-item requests with scores labeled `whiskers-1.0.0`. The corrected evaluation shuffles sorted request IDs with seed 0 and holds out 15%: 1,275 training requests (10,200 rows), 225 held-out requests (1,800 rows). No request contributes rows to both partitions.

## Prospective evaluation v2 (separate from the historical holdout)

`prospective.py upgrade ROOT ASSETS` copies the v1 coefficients and population into a separately sealed v2 lock without refitting. Use `screen ROOT ASSETS --snapshot DIR` before `evaluate ROOT ASSETS --snapshot DIR`; evaluation is single-use. The 10 tasks, 3 repositories, 10–12 requests per task and 100 comparable cuts are provisional operational targets, not statistical power estimates. Request bootstrap intervals ignore clustering. Task resampling assumes genuinely independent work and cannot verify independence from labels alone.
## Offline ridge run

Measured with Python 3.13.17 on `data.jsonl` using five epochs, learning rate `0.001`, and weight decay `0.001`:

| Scorer | Mean Spearman | Top-1 agreement |
| --- | ---: | ---: |
| Hash-trigram regression | 0.619 | 0.493 |
| Earlier position first | 0.108 | 0.151 |
| Seeded random ordering | 0.018 | 0.138 |

All scorers use exactly the same complete held-out requests. Each request contributes equally. Spearman uses average ranks for ties and counts constant rankings as zero. Top-1 compares the earliest maximum-scoring item in each ranking, in request order.

Earlier figures are not directly comparable. The old `train.py` shuffled individual rows, despite the write-up describing a request split; the test metric could rank fragments of requests whose other items were in training. The old trainer also updated with an extra feature-weight factor and omitted structural weights at prediction time because it looked them up by a different index than it exported. The earlier unseen-text and hyperparameter conclusions are not established by this run. The local `model.json` is unchanged and was not used for the table.

## Limits

- Held-out **requests** are not held-out **content**. The data draws from 42 distinct items and six probes. All 249 distinct `(item, probe)` pairs in holdout also occur in training (252 in training); only 56.3% of items in a held-out request are distinct on average. This measures agreement on new combinations of familiar material, not generalization to unseen text, probes, or real tool output.
- Whiskers scores are teacher labels, not relevance judgments. Agreement can reflect position effects or other teacher preferences; it does not establish fewer re-reads, better task outcomes, or acceptable tool-call latency.
- The new cross-encoder was exercised offline with tiny synthetic pairwise and pointwise runs, including save and reload; no corpus-scale cross-encoder quality or speed numbers are reported. Earlier local `.pt` files predate tokenizer metadata and used a process-salted Python hash that could also map text to padding token 0. Their original token mapping cannot be recovered from the checkpoints; train a new checkpoint to use the versioned loader.

## Reproduce offline

From `spotlight/model`, use the bundled snapshot (SHA-256 `d36aa67113725f7bddc1868134b9878ad5f5afa4165659079a70a495026fed56`). Write to separate output filenames; neither command calls a cloud service.

```sh
python -B train.py --data data.jsonl --out model-rerun.json --holdout 0.15 --seed 0 --epochs 5 --lr 0.001 --lam 0.001
```

To run a new cross-encoder experiment on the **same** holdout, with PyTorch installed (CPU smoke tests used PyTorch `2.11.0+cu128`):

```sh
python -B crossenc.py --data data.jsonl --out crossenc-rerun.pt --holdout 0.15 --seed 0 --epochs 8 --lr 0.003 --batch 256 --loss pairwise
```

Use `--loss pointwise` and a different output path for the control. Both losses use intact requests, with the batch size as a target row count; a request larger than the target runs in its own batch. `crossenc.py` evaluates the reloaded checkpoint, not the in-memory training model. The seed controls the split, initialization, and batch order; PyTorch device and version differences can still affect numerical results.

Run focused offline tests from `spotlight/model` with `python -B -m unittest test_training`.
