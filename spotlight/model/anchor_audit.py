"""Read-only audit of paired frozen full-event captures. Never opens tool paths."""
from collections import Counter
import json
from pathlib import Path
import sys
from offline_data import join_requests


def verified_read(original, rendered, items):
    mapping = original.get('map') or []
    lines = rendered.split('\n')
    heat = original.get('heat', '')
    if original.get('start') != 1 or 'windows' in original or len(mapping) != len(lines):
        return []
    positions = [i+1 for i, v in enumerate(heat) if v.isdigit()]
    if len(positions) != len(items) or len(heat) > original['lines'] or original['lines'] > 5000:
        return []
    ids = {pos: i for i, pos in enumerate(positions)}
    anchors = []
    last = 0
    for i, pos in enumerate(mapping):
        if pos is None:
            continue
        bounds = pos if isinstance(pos, list) else [pos, pos]
        if len(bounds) != 2 or not all(type(v) is int for v in bounds) or not last < bounds[0] <= bounds[1] <= original['lines']:
            return []
        last = bounds[1]
        if type(pos) is int and pos in ids and lines[i] == items[ids[pos]]:
            anchors.append((i, ids[pos]))
    return anchors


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
            anchors = verified_read(original, text, items)
        lines = text.split('\n')
        ok = bool(anchors) and all(lines[a] == items[b] for a, b in anchors)
        tool = event['toolName'] if event['toolName'] in ('read','grep','bash') else 'other'
        groups[tool, reason, ok] += 1
    return groups


if __name__ == '__main__':
    print(audit(Path(sys.argv[1])))
