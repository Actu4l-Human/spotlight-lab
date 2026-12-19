"""Request-level rank agreement and item-level train/test overlap."""

import math
import re
from collections.abc import Iterator

from train import spearman


_DISCOUNTS = tuple(1.0 / math.log2(rank + 2) for rank in range(10))
_DIGIT_RUN = re.compile(r"\d+")


def _item_cost(item: str) -> int:
    # Spotlight measures JavaScript string length; count astral characters twice.
    extra_units = 0 if item.isascii() else sum(1 for char in item if ord(char) > 0xFFFF)
    return len(item) + extra_units + 1  # one additional unit for the newline


def _packed(order: list[int], costs: list[int], budget: int) -> Iterator[int]:
    for index in order:
        if budget <= 0:
            break
        if costs[index] <= budget:
            budget -= costs[index]
            yield index


def metrics(
    truth: list[float], prediction: list[float], items: list[str], budget: int
) -> dict[str, float]:
    """Compare aligned scores for one request (nonnegative teacher scores).

    Top-k and budget selection break ties by earliest input position; Spearman
    uses average ranks for ties. NDCG uses the teacher scores as linear gains.
    Overlap is divided by min(10, item count). Budget recall counts the fraction
    of teacher-selected positions also packed by the student; each ranking
    greedily skips items that cannot fit whole, with a newline, in UTF-16 units.
    Empty requests, zero ideal gain and an empty teacher pack contribute 0.0 to
    their respective metrics; a request with no rank variance has Spearman 0.0.
    """
    if len(truth) != len(prediction) or len(truth) != len(items):
        raise ValueError("truth, prediction and items must have the same length")
    if not items:
        return dict(spearman=0.0, ndcg10=0.0, top1=0.0, overlap10=0.0, recall_budget=0.0)

    positions = range(len(items))
    ideal = sorted(positions, key=truth.__getitem__, reverse=True)
    student = sorted(positions, key=prediction.__getitem__, reverse=True)
    ideal_top = ideal[:len(_DISCOUNTS)]
    student_top = student[:len(_DISCOUNTS)]
    ideal_gain = sum(truth[i] * discount for i, discount in zip(ideal_top, _DISCOUNTS))
    student_gain = sum(truth[i] * discount for i, discount in zip(student_top, _DISCOUNTS))

    recall = 0.0
    if budget > 0:
        costs = [_item_cost(item) for item in items]
        ideal_pack = set(_packed(ideal, costs, budget))
        if ideal_pack:
            recall = sum(i in ideal_pack for i in _packed(student, costs, budget)) / len(ideal_pack)

    return dict(
        spearman=spearman(truth, prediction),
        ndcg10=student_gain / ideal_gain if ideal_gain else 0.0,
        top1=float(ideal[0] == student[0]),
        overlap10=len(set(ideal_top).intersection(student_top)) / len(ideal_top),
        recall_budget=recall,
    )


def _normalized(item: str) -> str:
    return _DIGIT_RUN.sub("0", " ".join(item.casefold().split()))


def leakage(train_items: list[str], test_items: list[str]) -> dict[str, float]:
    """Return disjoint shares of test occurrences seen in the training items.

    Exact string matches take precedence. A near duplicate matches only after
    case folding, collapsing whitespace and replacing digit runs with a single
    zero. This is surface normalization, not semantic similarity. With either
    input empty, both shares are 0.0.
    """
    if not train_items or not test_items:
        return dict(exact=0.0, near_duplicate=0.0)

    exact_items = set(train_items)
    normalized_items = {_normalized(item) for item in exact_items}
    exact = near = 0
    for item in test_items:
        if item in exact_items:
            exact += 1
        elif _normalized(item) in normalized_items:
            near += 1
    return dict(exact=exact / len(test_items), near_duplicate=near / len(test_items))
