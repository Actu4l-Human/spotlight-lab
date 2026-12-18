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
from pathlib import Path

# Feature groups. Text features are hashed trigrams of a normalised string; the metadata features are
# positional and structural, because Whiskers' scores depend on them and a small model should be allowed to
# learn that rather than have it thrown away.
TRIGRAM_DIM = 1 << 14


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
    for group, weight in (("probe", 1.0), ("source", 0.6), ("item", 1.0)):
        for tri in trigrams(row[group]):
            feats.append((hash_index(group + ":" + tri), weight))
    # Cross features: probe x item trigrams, so the model can learn "this probe likes this kind of line".
    for tri in trigrams(row["item"]):
        feats.append((hash_index("x:" + row["probe"][:24] + "|" + tri), 0.8))
        feats.append((hash_index("k:" + row["kind"] + "|" + tri), 0.8))
    # Structural features Whiskers' scores demonstrably depend on.
    n = max(row["n"], 1)
    pos = row["position"]
    feats.append(((-1), 1.0))
    feats.append(((-2), pos / n))
    feats.append(((-3), 1.0 if pos == 0 else 0.0))
    feats.append(((-4), 1.0 if pos == n - 1 else 0.0))
    feats.append(((-5), len(row["item"]) / 200.0))
    feats.append(((-6), 1.0 if not row["item"].strip() else 0.0))
    return feats


def fit(rows: list[dict], lam: float, epochs: int = 25, lr: float = 0.01) -> dict[int, float]:
    """Ridge regression by sparse SGD with weight decay.

    The feature space is 16k wide and each row touches a few dozen indices, so a dense normal-equation solve
    is wasteful; decayed SGD on the sparse gradient is cheaper and converges fine at this size.

    Two things keep it finite. Duplicate indices are merged, so a trigram seen twice in one row is one update
    rather than two. And the gradient is divided by the row's squared feature-weight sum, which bounds the
    step: a raw `lr * err * wt^2` over ~100 unnormalised features diverges to NaN within a few epochs.
    """
    dim = TRIGRAM_DIM + 8
    w = [0.0] * dim
    for _ in range(epochs):
        random.shuffle(rows)
        for row in rows:
            y = row["score"]
            merged: dict[int, float] = defaultdict(float)
            for idx, wt in features(row):
                merged[idx] += wt
            scale = sum(wt * wt for wt in merged.values()) or 1.0
            pred = sum(w[idx] * wt for idx, wt in merged.items())
            err = pred - y
            for idx, wt in merged.items():
                w[idx] -= lr * ((err * wt * wt) / scale + lam * w[idx])
            for idx in merged:
                if not math.isfinite(w[idx]):
                    raise FloatingPointError(f"SGD diverged on a row with score {y}")
    return {i: v for i, v in enumerate(w) if v != 0.0 and math.isfinite(v)}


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.jsonl")
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    random.Random(0).shuffle(rows)
    cut = int(len(rows) * (1 - args.holdout))
    train, test = rows[:cut], rows[cut:]
    print(f"{len(rows)} rows, train {len(train)}, test {len(test)}")

    weights = fit(train, args.lam, epochs=args.epochs, lr=args.lr)
    print(f"non-zero weights: {len(weights)}")

    # Per-request ranking quality. Requests are identified by their own index, which gen_data.py derives from
    # the seed, so a group is one real Whiskers call rather than a (probe, source, n) key that collides.
    groups: dict[int, list[dict]] = defaultdict(list)
    for row in test:
        groups[row["request"]].append(row)
    rhos, top1, n_req, overlap = [], [], 0, []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r["position"])
        if len(group) < 3:
            continue
        n_req += 1
        rhos.append(spearman([r["score"] for r in group], [predict(weights, r) for r in group]))
        best_t = max(range(len(group)), key=lambda i: group[i]["score"])
        best_p = max(range(len(group)), key=lambda i: predict(weights, group[i]))
        top1.append(1.0 if best_t == best_p else 0.0)
        overlap.append(len({r["item"] for r in group}) / len(group))
    if rhos:
        print(f"requests: {n_req}  spearman {sum(rhos) / len(rhos):.3f}  top-1 {sum(top1) / len(top1):.3f}")
        print(f"mean distinct-item share per request: {sum(overlap) / len(overlap):.3f}")

    Path(args.out).write_text(
        json.dumps({"dim": TRIGRAM_DIM, "weights": {str(k): v for k, v in weights.items()}}), encoding="utf-8"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
