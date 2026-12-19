"""Read-only audit of paired frozen full-event captures. Never opens tool paths."""
from collections import Counter
from dataclasses import dataclass, field
import re
import json
from pathlib import Path
import sys
from offline_data import join_requests


# Only strip the recognized OMP pagination notice beyond the recorded render boundary.
NOTICE = re.compile(r'\[Showing lines \d+-\d+ of \d+(?: \(\d+(?:\.\d+)?(?:KiB|KB) limit\))?\. '
                    r'Use [^\r\n]+ to continue(?:\. (?:Read|See|Use) local://\d+\.log for full output)?\]')


@dataclass
class ReadEvidence:
    confidence: str
    reason: str
    anchors: list = field(default_factory=list)
    proposed: int = 0
    coordinates: str = 'none'
    suffix: bool = False
    recovered: bool = False


def reconstruct_read(original, rendered, items, out_chars):
    mapping = original.get('map')
    start, total, heat = (original.get(k) for k in ('start', 'lines', 'heat'))
    if ('windows' in original or type(start) is not int or start < 1 or type(total) is not int
            or not 1 <= total <= 5000 or not isinstance(mapping, list) or not mapping
            or not isinstance(heat, str) or len(heat) > total or not re.fullmatch('[0-9-]+', heat)):
        return ReadEvidence('rejected', 'metadata')
    positions = [i+1 for i, ch in enumerate(heat) if ch != '-']
    if len(positions) != len(items):
        return ReadEvidence('rejected', 'candidate_count')
    lines = rendered.split('\n')
    suffix = len(lines) != len(mapping)
    if suffix:
        if (len(lines) != len(mapping)+2 or lines[-2] or not NOTICE.fullmatch(lines[-1])):
            return ReadEvidence('rejected', 'unknown_suffix')
        lines = lines[:-2]
    if type(out_chars) is not int or len('\n'.join(lines).encode('utf-16-le')) != 2*out_chars:
        return ReadEvidence('rejected', 'render_length')
    ids = {pos: i for i, pos in enumerate(positions)}
    points, last = [], 0
    for i, pos in enumerate(mapping):
        if pos is None:
            continue
        bounds = pos if isinstance(pos, list) else [pos, pos]
        if len(bounds) != 2 or not all(type(v) is int for v in bounds) or not last < bounds[0] <= bounds[1]:
            return ReadEvidence('rejected', 'invalid_order')
        points.append((i, pos, *bounds))
        last = bounds[1]
    candidates = []
    for offset in sorted({0, start-1}):
        if not points or points[0][2] <= offset or last > total+offset:
            continue
        pairs = [(i, ids[pos-offset]) for i, pos, _, _ in points if type(pos) is int and pos-offset in ids]
        verified = [(i, j) for i, j in pairs if lines[i] == items[j]]
        if verified:
            mode = 'absolute' if offset else 'relative' if start > 1 else 'base'
            candidates.append(ReadEvidence('complete' if len(verified) == len(pairs) else 'partial',
                                           'matched', verified, len(pairs), mode, suffix, suffix or start > 1))
    if len(candidates) > 1:
        return ReadEvidence('ambiguous', 'multiple_offsets')
    if not candidates:
        return ReadEvidence('rejected', 'no_valid_match')
    return candidates[0]


def audit(folder):
    with (folder/'scores').open('rb') as stream:
        scores = list(map(json.loads, stream))
    observations, groups = [], Counter()
    with (folder/'events').open('rb') as stream:
        for row in map(json.loads, stream):
            event = row['event']
            if event['type'] != 'tool_execution_end':
                continue
            result = event.get('result') or {}
            trace = (result.get('details') or {}).get('spotlight') or {}
            original = trace.get('original') or {}
            fingerprint = original.get('heat', '').replace('-', '')
            if fingerprint and not trace.get('scoreFree'):
                observations.append((row['sessionId'], fingerprint, event))
    for i, event in join_requests(scores, observations).items():
        reason = event.get('spotlightAnchorReason')
        if not reason:
            continue
        items = scores[i]['request']['items']
        result = event['result']
        text = result['content'][0]['text']
        original = result['details']['spotlight']['original']
        anchors = event.get('spotlightOriginal', {}).get('candidateAnchors', [])
        if reason == 'path_read' and event['toolName'] == 'read':
            evidence = reconstruct_read(original, text, items, result['details']['spotlight'].get('outChars'))
            groups['read', evidence.confidence, evidence.coordinates, evidence.suffix, evidence.reason] += 1
            continue
        lines = text.split('\n')
        ok = bool(anchors) and all(lines[a] == items[b] for a, b in anchors)
        tool = event['toolName'] if event['toolName'] in ('read','grep','bash') else 'other'
        groups[tool, reason, ok] += 1
    return groups


if __name__ == '__main__':
    print(audit(Path(sys.argv[1])))
