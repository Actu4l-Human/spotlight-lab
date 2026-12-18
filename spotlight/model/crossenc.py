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
import hashlib
import random
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .train import load_rows, ranking_metrics, report_metrics, split_requests
else:
    from train import load_rows, ranking_metrics, report_metrics, split_requests

PAD_ID = 0
VOCAB_SIZE = 4096
# Bump when any text encoding rule, including encode()'s field prefixes or limits, changes.
TOKENIZER_VERSION = "blake2b-trigram-v1"
DIM = 128
LAYERS = 4
HEADS = 4
MAX_CHARS = 512
MARGIN = 1.0
SCALE = 10.0
CHECKPOINT_CONFIG = {
    "tokenizer_version": TOKENIZER_VERSION,
    "pad_id": PAD_ID,
    "vocab": VOCAB_SIZE,
    "dim": DIM,
    "layers": LAYERS,
    "heads": HEADS,
    "max_chars": MAX_CHARS,
}


def tokenize(text: str, limit: int | None = None) -> list[int]:
    """Hash lowercased Unicode trigrams with a process-independent mapping; zero is padding only."""
    t = text.lower()
    n = max(1, len(t) - 2) if t else 0
    if limit is not None:
        n = min(n, limit)
    return [
        1 + int.from_bytes(hashlib.blake2b(t[i : i + 3].encode("utf-8"), digest_size=4).digest(), "big")
        % (VOCAB_SIZE - 1)
        for i in range(n)
    ]


def encode(probe: str, source: str, item: str, neighbours: str) -> list[int]:
    """One input: probe, source, the item, and its neighbours as context."""
    return (
        tokenize("P " + probe, 64)
        + tokenize("S " + source, 32)
        + tokenize("I " + item, 256)
        + tokenize("N " + neighbours, 128)
    )


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, DIM, padding_idx=PAD_ID)
        layer = nn.TransformerEncoderLayer(DIM, HEADS, DIM * 2, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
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


def save_checkpoint(model: Encoder, path: str | Path) -> None:
    torch.save({**CHECKPOINT_CONFIG, "state": model.state_dict()}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> Encoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("invalid cross-encoder checkpoint")
    for key, expected in CHECKPOINT_CONFIG.items():
        actual = checkpoint.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"incompatible cross-encoder {key}; expected {expected!r}")

    state = checkpoint.get("state")
    model = Encoder()
    expected_state = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected_state.keys():
        raise ValueError("invalid cross-encoder checkpoint state keys")
    for key, expected in expected_state.items():
        tensor = state[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.device.type != "cpu" or tensor.shape != expected.shape
                or tensor.dtype != expected.dtype or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"invalid cross-encoder checkpoint state tensor {key}")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class RequestDataset(Dataset):
    """One item per sample, carrying its request's probe, source and neighbours."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.encodings = [
            encode(r["probe"], r["source"], r["item"], r.get("neighbours", "")) for r in rows
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        ids = self.encodings[i][:MAX_CHARS]
        tensor = torch.full((MAX_CHARS,), PAD_ID, dtype=torch.long)
        tensor[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        return tensor, torch.tensor(self.rows[i]["score"], dtype=torch.float32), self.rows[i]["request"]


def request_batches(
    groups: list[list[dict]], batch_size: int, rng: random.Random,
) -> Iterator[list[int]]:
    """Shuffle requests and batch their flattened row indices without splitting any request."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    ranges = []
    start = 0
    for group in groups:
        end = start + len(group)
        ranges.append(range(start, end))
        start = end
    rng.shuffle(ranges)

    batch: list[int] = []
    for request in ranges:
        if batch and len(batch) + len(request) > batch_size:
            yield batch
            batch = []
        # An oversized request gets its own batch rather than losing cross-boundary pairs.
        batch.extend(request)
    if batch:
        yield batch


def pairwise_loss(pred: torch.Tensor, score: torch.Tensor, req: torch.Tensor) -> torch.Tensor:
    """Logistic ranking loss, one comparison per unequal-score pair within a request."""
    same = req.unsqueeze(0) == req.unsqueeze(1)
    # Signed, and only the upper triangle: `score_i - score_j > 0` says which item is better, so
    # `diff_p = pred_i - pred_j` is the one being pushed positive. Taking .abs() and keeping both (i,j)
    # and (j,i) puts every pair in twice with opposite signs, and d = 0 minimises it — which is why the
    # loss sat at log(2), then at softplus(MARGIN), whatever the lr, margin, scale or clipping.
    diff_s = score.unsqueeze(0) - score.unsqueeze(1)
    keep = same & (diff_s > 0)
    if not bool(keep.any()):
        return pred.sum() * 0.0
    diff_p = (pred.unsqueeze(0) - pred.unsqueeze(1))[keep]
    return torch.nn.functional.softplus(MARGIN - diff_p * SCALE).mean()


def pointwise_mse(pred: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Regression on Whiskers' score. Used as the control: same encoder, same data, no ranking loss."""
    return torch.nn.functional.mse_loss(pred, score)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.jsonl")
    ap.add_argument("--out", default="crossenc.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=256, help="target row count; requests are kept intact")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0, help="request split, model initialization, and batch order seed")
    ap.add_argument(
        "--loss",
        choices=("pairwise", "pointwise"),
        default="pairwise",
        help="pairwise ranks within a request; pointwise regresses Whiskers' score as a control",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}" + (f" {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    if args.batch < 1:
        ap.error("batch size must be positive")
    rows = load_rows(args.data)
    try:
        train_groups, test_groups = split_requests(rows, args.holdout, seed=args.seed)
    except ValueError as exc:
        ap.error(str(exc))
    # Split before adding context so all neighbours stay within the same request and partition.
    for group in chain(train_groups, test_groups):
        for i, row in enumerate(group):
            lo, hi = max(0, i - 2), min(len(group), i + 3)
            row["neighbours"] = " | ".join(g["item"] for g in group[lo:hi] if g is not row)

    dataset = RequestDataset(list(chain.from_iterable(train_groups)))
    print(f"train {len(train_groups)} requests ({len(dataset)} rows), "
          f"holdout {len(test_groups)} requests ({len(rows) - len(dataset)} rows), seed {args.seed}")

    torch.manual_seed(args.seed)
    model = Encoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(args.seed)
    rng = random.Random(args.seed)

    for epoch in range(args.epochs):
        model.train()
        loader = DataLoader(dataset, batch_sampler=request_batches(train_groups, args.batch, rng), generator=gen)
        total = 0.0
        batches = 0
        for ids, score, req in loader:
            ids, score, req = ids.to(device), score.to(device), req.to(device)
            pred = model(ids, ids != PAD_ID)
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

    save_checkpoint(model, args.out)
    del model, opt
    model = load_checkpoint(args.out, device)
    print(f"wrote and reloaded {args.out}")

    metrics = []
    with torch.inference_mode():
        for group in test_groups:
            if len(group) < 2:
                continue
            ds = RequestDataset(group)
            ids = torch.stack([ds[i][0] for i in range(len(group))]).to(device)
            pred = model(ids, ids != PAD_ID).cpu().tolist()
            metrics.append(ranking_metrics([r["score"] for r in group], pred))
    report_metrics(f"Cross-encoder ({args.loss})", metrics)


if __name__ == "__main__":
    main()
