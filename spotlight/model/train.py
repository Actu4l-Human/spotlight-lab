"""Train our own Spotlight scorer by distilling Whiskers' scores.

The student is a small hash-trigram ridge regressor over (probe, source, kind, item) text features. It is
deliberately not a transformer: the job is to rank short lines of tool output, the training signal is a cloud
model's scores, and the whole point is a scorer that runs inside a tool call for free.

Trained on data.jsonl from gen_data.py. Writes model.json (features + weights) and reports held-out ranking
quality: Spearman correlation with Whiskers per request, and top-1 agreement.

Usage:  python train.py --data data.jsonl --out model.json --holdout 0.15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import chain
from pathlib import Path

# Feature groups. Text features are hashed trigrams of a normalised string; the metadata features are
# positional and structural, because Whiskers' scores depend on them and a small model should be allowed to
# learn that rather than have it thrown away.
TRIGRAM_DIM = 1 << 14
# Keep the existing exported slots for metadata weights.
METADATA_START = TRIGRAM_DIM + 2


def load_rows(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as data:
        return [json.loads(line) for line in data if line.strip()]


def split_requests(
    rows: list[dict], holdout: float, *, seed: int = 0,
) -> tuple[list[list[dict]], list[list[dict]]]:
    """Seeded split by request ID, independent of input row order."""
    if not 0 < holdout < 1:
        raise ValueError("holdout must be strictly between 0 and 1")
    by_request: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_request[row["request"]].append(row)
    if len(by_request) < 2:
        raise ValueError("need at least two requests for a train/holdout split")

    ids = sorted(by_request)
    for request_id in ids:
        group = by_request[request_id]
        group.sort(key=lambda row: row["position"])
        for i, row in enumerate(group):
            if row["position"] != i or row["n"] != len(group):
                raise ValueError(f"request {request_id} has missing, duplicate, or inconsistent positions")
            score = row["score"]
            if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                raise ValueError(f"request {request_id} has a score outside [0, 1]")

    random.Random(seed).shuffle(ids)
    held_out = min(len(ids) - 1, math.ceil(len(ids) * holdout))
    cut = len(ids) - held_out
    return [by_request[k] for k in ids[:cut]], [by_request[k] for k in ids[cut:]]


def norm(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else " " for ch in text).strip()


def trigrams(text: str) -> list[str]:
    t = " " + norm(text) + " "
    if len(t) <= 3:
        return [t] if t.strip() else []
    return [t[i : i + 3] for i in range(len(t) - 2)]


def hash_index(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") % TRIGRAM_DIM


def features(row: dict) -> list[tuple[int, float]]:
    feats: list[tuple[int, float]] = []
    for group, weight in (("probe", 1.0), ("source", 0.6)):
        for tri in trigrams(row[group]):
            feats.append((hash_index(group + ":" + tri), weight))
    # Cross features let the model learn "this probe likes this kind of line".
    probe = "x:" + row["probe"][:24] + "|"
    kind = "k:" + row["kind"] + "|"
    for tri in trigrams(row["item"]):
        feats.append((hash_index("item:" + tri), 1.0))
        feats.append((hash_index(probe + tri), 0.8))
        feats.append((hash_index(kind + tri), 0.8))
    n = row["n"]
    pos = row["position"]
    feats.extend((
        (METADATA_START + 5, 1.0),
        (METADATA_START + 4, pos / n),
        (METADATA_START + 3, float(pos == 0)),
        (METADATA_START + 2, float(pos == n - 1)),
        (METADATA_START + 1, len(row["item"]) / 200.0),
        (METADATA_START, float(not row["item"].strip())),
    ))
    return feats


def fit(
    rows: list[dict], lam: float, epochs: int = 25, lr: float = 0.01, *, seed: int = 0,
) -> dict[int, float]:
    """Fit squared error with normalized sparse SGD and decay on touched weights.

    Merge duplicate indices before the update. Dividing the residual by the row's squared feature norm
    keeps steps on long lines from overwhelming those on short ones.
    """
    w = [0.0] * (METADATA_START + 6)
    rng = random.Random(seed)
    order = list(range(len(rows)))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            row = rows[i]
            y = row["score"]
            merged: dict[int, float] = defaultdict(float)
            for idx, wt in features(row):
                merged[idx] += wt
            scale = sum(wt * wt for wt in merged.values()) or 1.0
            pred = sum(w[idx] * wt for idx, wt in merged.items())
            err = (pred - y) / scale
            for idx, wt in merged.items():
                w[idx] -= lr * (err * wt + lam * w[idx])
                if not math.isfinite(w[idx]):
                    raise FloatingPointError(f"SGD diverged on a row with score {y}")
    return {i: v for i, v in enumerate(w) if v != 0.0}


def predict(weights: dict[int, float], row: dict) -> float:
    total = sum(v * wt for idx, wt in features(row) for v in (weights.get(idx, 0.0),) if v)
    if not math.isfinite(total):
        raise FloatingPointError("prediction is not finite; the model diverged during fit()")
    return total


def spearman(a: list[float], b: list[float]) -> float:
    def rank(xs: list[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        out = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    ra, rb = rank(a), rank(b)
    n = len(a)
    if n < 2:
        return 0.0
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = math.sqrt(sum((ra[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((rb[i] - mb) ** 2 for i in range(n)))
    return num / (da * db) if da and db else 0.0


def ranking_metrics(truth: list[float], prediction: list[float]) -> tuple[float, bool]:
    # Inputs are position-ordered so both top-1 argmaxes break ties by earliest item.
    positions = range(len(truth))
    return spearman(truth, prediction), max(positions, key=truth.__getitem__) == max(positions, key=prediction.__getitem__)


def report_metrics(name: str, metrics: list[tuple[float, bool]]) -> None:
    if metrics:
        rhos, top1 = zip(*metrics)
        print(f"{name}: {len(metrics)} requests  spearman {sum(rhos) / len(rhos):.3f}  top-1 {sum(top1) / len(top1):.3f}")
    else:
        print(f"{name}: no held-out requests with at least two items")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.jsonl")
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0, help="request split, training order, and random baseline seed")
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    rows = load_rows(args.data)
    try:
        train_groups, test_groups = split_requests(rows, args.holdout, seed=args.seed)
    except ValueError as exc:
        ap.error(str(exc))
    train = list(chain.from_iterable(train_groups))
    print(f"train {len(train_groups)} requests ({len(train)} rows), "
          f"holdout {len(test_groups)} requests ({len(rows) - len(train)} rows), seed {args.seed}")
    weights = fit(train, args.lam, epochs=args.epochs, lr=args.lr, seed=args.seed)
    print(f"non-zero weights: {len(weights)}")

    model_metrics, position_metrics, random_metrics = [], [], []
    baseline = random.Random(args.seed)
    for group in test_groups:
        if len(group) < 2:
            continue
        truth = [r["score"] for r in group]
        model_metrics.append(ranking_metrics(truth, [predict(weights, r) for r in group]))
        position_metrics.append(ranking_metrics(truth, [-r["position"] for r in group]))
        shuffled = list(range(len(group)))
        baseline.shuffle(shuffled)
        random_metrics.append(ranking_metrics(truth, shuffled))
    report_metrics("Trigram model", model_metrics)
    report_metrics("Earlier position first", position_metrics)
    report_metrics("Random order", random_metrics)

    Path(args.out).write_text(
        json.dumps({"dim": TRIGRAM_DIM, "weights": {str(k): v for k, v in weights.items()}}), encoding="utf-8"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
