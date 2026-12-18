"""A cross-encoder Spotlight scorer, distilled from Whiskers' scores.

Where train.py scores one line at a time from hashed trigrams, this scores a line *in the context of the
request it came from*: the input is the probe, the source, and the item with its neighbours around it, so the
model can learn "this line answers that probe among these items" — the thing the trigram model cannot see.

Architecture is a small transformer encoder (4 layers, 4 heads, d=128) over a BPE-free character-trigram
vocabulary, pooled by mean, with a scalar head. It is deliberately tiny: the point is a scorer that runs
inside a tool call, not a leaderboard entry.

Trains with a pairwise logistic loss over items within one request, which is the objective the valve
actually uses (it only ever compares lines against each other), rather than regressing the absolute score.

Usage:  python crossenc.py --data data.jsonl --out crossenc.pt --epochs 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

VOCAB_SIZE = 4096
DIM = 128
LAYERS = 4
HEADS = 4
MAX_CHARS = 512
MARGIN = 1.0
SCALE = 10.0


def tokenize(text: str) -> list[int]:
    """Character trigrams hashed into a fixed vocabulary. No tokenizer dependency, no OOV."""
    t = text.lower()
    if len(t) < 3:
        return [hash(t) % VOCAB_SIZE] if t else []
    return [hash(t[i : i + 3]) % VOCAB_SIZE for i in range(len(t) - 2)]


def encode(probe: str, source: str, item: str, neighbours: str) -> list[int]:
    """One input: probe, source, the item, and its neighbours as context."""
    return (
        tokenize("P " + probe)[: 64]
        + tokenize("S " + source)[: 32]
        + tokenize("I " + item)[: 256]
        + tokenize("N " + neighbours)[: 128]
    )


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, DIM, padding_idx=0)
        layer = nn.TransformerEncoderLayer(DIM, HEADS, DIM * 2, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, LAYERS)
        self.head = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, 1))
        # The head starts near zero, so every pairwise difference starts near zero and the loss sits at its
        # flat point. A unit-scale head gives the ranking loss something to bite on from step one.
        nn.init.normal_(self.head[-1].weight, std=1.0)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.emb(ids), src_key_padding_mask=~mask)
        summed = (h * mask.unsqueeze(-1)).sum(dim=1)
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.head(summed / counts).squeeze(-1)


class RequestDataset(Dataset):
    """One item per sample, carrying its request's probe, source and neighbours."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.encodings = [
            encode(r["probe"], r["source"], r["item"], r.get("neighbours", "")) for r in rows
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, float, int]:
        ids = self.encodings[i][:MAX_CHARS]
        pad = MAX_CHARS - len(ids)
        tensor = torch.zeros(MAX_CHARS, dtype=torch.long)
        tensor[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask = torch.ones(MAX_CHARS, dtype=torch.bool)
        if pad:
            mask[len(ids) :] = False
        return tensor, torch.tensor(float(self.rows[i]["score"]), dtype=torch.float32), self.rows[i]["request"]


def pairwise_loss(pred: torch.Tensor, score: torch.Tensor, req: torch.Tensor) -> torch.Tensor:
    """Logistic pairwise ranking loss over items sharing a request.

    Batched: one boolean mask of valid pairs, then a single softplus over the selected differences. The
    per-request loop this replaced ran 300-odd tiny reductions per batch and never moved the loss off 0.693.
    """
    same = req.unsqueeze(0) == req.unsqueeze(1)
    diff_s = (score.unsqueeze(0) - score.unsqueeze(1)).abs()
    keep = same & (diff_s > 0)
    if not bool(keep.any()):
        return pred.sum() * 0.0
    diff_p = (pred.unsqueeze(0) - pred.unsqueeze(1))[keep]
    # Scale the differences so the loss sees a signal at the head's natural output scale. Raw differences
    # are ~0.03 wide, softplus is flat there, and the loss sits at its minimum without the model moving.
    return torch.nn.functional.softplus(MARGIN - diff_p * SCALE).mean()


def pointwise_mse(pred: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Regression on Whiskers' score. Used as the control: same encoder, same data, no ranking loss."""
    return torch.nn.functional.mse_loss(pred, score)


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
    ap.add_argument("--out", default="crossenc.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument(
        "--loss",
        choices=("pairwise", "pointwise"),
        default="pairwise",
        help="pairwise ranks within a request; pointwise regresses Whiskers' score as a control",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}" + (f" {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    by_req: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_req[row["request"]].append(row)
    # Neighbours: the items around each line in its own request, so the model sees context.
    for group in by_req.values():
        group.sort(key=lambda r: r["position"])
        for i, row in enumerate(group):
            lo, hi = max(0, i - 2), min(len(group), i + 3)
            row["neighbours"] = " | ".join(g["item"] for g in group[lo:hi] if g is not row)

    requests = sorted(by_req)
    cut = int(len(requests) * 0.8)
    train_req, test_req = set(requests[:cut]), set(requests[cut:])
    train_rows = [r for k in train_req for r in by_req[k]]
    test_rows = [r for k in test_req for r in by_req[k]]
    print(f"{len(rows)} rows, train {len(train_rows)}, test {len(test_rows)}")

    model = Encoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(0)

    for epoch in range(args.epochs):
        model.train()
        order = list(train_rows)
        random.Random(epoch).shuffle(order)
        loader = DataLoader(RequestDataset(order), batch_size=args.batch, shuffle=False, generator=gen)
        total = 0.0
        batches = 0
        for ids, score, req in loader:
            ids, score, req = ids.to(device), score.to(device), req.to(device)
            pred = model(ids, ids != 0)
            loss = (
                pairwise_loss(pred, score, req)
                if args.loss == "pairwise"
                else pointwise_mse(pred, score)
            )
            opt.zero_grad()
            loss.backward()
            # Clip: the pairwise loss on a 1024-row batch produces gradient norms an order of magnitude
            # apart between steps, and unclipped steps overshoot into a flat loss.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            batches += 1
        print(
            f"  epoch {epoch + 1}/{args.epochs} loss {total / max(batches, 1):.4f}",
            flush=True,
        )

    model.eval()
    rhos, top1 = [], []
    with torch.no_grad():
        for k in sorted(test_req):
            group = sorted(by_req[k], key=lambda r: r["position"])
            if len(group) < 3:
                continue
            ds = RequestDataset(group)
            ids = torch.stack([ds[i][0] for i in range(len(group))]).to(device)
            pred = model(ids, ids != 0).cpu().tolist()
            truth = [r["score"] for r in group]
            rhos.append(spearman(truth, pred))
            bt = max(range(len(group)), key=lambda i: truth[i])
            bp = max(range(len(group)), key=lambda i: pred[i])
            top1.append(1.0 if bt == bp else 0.0)
    if rhos:
        print(f"held-out requests {len(rhos)}  spearman {sum(rhos) / len(rhos):.3f}  top-1 {sum(top1) / len(top1):.3f}")

    torch.save({"state": model.state_dict(), "dim": DIM, "layers": LAYERS, "vocab": VOCAB_SIZE}, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
