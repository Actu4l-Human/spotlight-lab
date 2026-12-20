"""Conservative outcome counts for ordered full-event captures; never read captured paths."""
import json
import ntpath
import re
from collections import defaultdict
from dataclasses import dataclass


START = 'tool_execution_start'
RESULT = 'tool_result'
END = 'tool_execution_end'
SELECTORS = re.compile(r':-?[0-9]+(?:[-+][0-9]*)?(?:,-?[0-9]+(?:[-+][0-9]*)?)*\Z')
ARTIFACT = re.compile(r'local://[\w.-]+(?:/[\w.-]+)*', re.ASCII)


def _record(value):
    return value if isinstance(value, dict) else {}


def _id(value):
    return isinstance(value, str) and bool(value)


def _read_base(path):
    if not isinstance(path, str):
        return None
    path = path.removesuffix(':raw')
    return SELECTORS.sub('', path).removesuffix(':raw')


def _file_path(path):
    if _id(path) and '://' not in path and not any(char in path for char in ';*?[]\0\n\r'):
        return path
    return None


def _args_key(args):
    # Field order is not semantic; JSON serialization preserves nested types and array order.
    return json.dumps(args, sort_keys=True, separators=(',', ':'))


def _cut_trace(event, result):
    trace = _record(_record(result.get('details')).get('spotlight'))
    flags = _record(event.get('spotlightProcessing'))
    if (event.get('isError') is not False or trace.get('tool') != event['toolName']
            or type(trace.get('savedTokens')) is not int
            or any(source.get(key) is True for source in (trace, flags) for key in ('holdout', 'gated'))
            or event.get('spotlightAnchorReason') == 'holdout'):
        return None
    steps = trace.get('steps')
    if not isinstance(steps, list) or not any(isinstance(step, str) and step not in ('none', 'plain-cap') for step in steps):
        return None
    before = trace.get('plainChars', trace.get('inChars'))
    after = trace.get('outChars')
    if type(before) is int and type(after) is int and 0 <= after < before:
        return _record(trace.get('original'))
    return None


@dataclass(slots=True)
class _Call:
    tool: str
    first: int
    args: dict | None = None
    input: dict | None = None
    returned: int | None = None
    failed: bool | None = None
    complete: bool = False
    original: dict | None = None
    resolved_path: str | None = None

    @property
    def recorded_args(self):
        return self.args if self.args is not None else self.input

    @property
    def target_arg(self):
        return _record(self.input if self.input is not None else self.args).get('path')

    def capture(self, kind, event, position):
        if kind == START:
            if self.args is None and isinstance(event.get('args'), dict):
                self.args = event['args']
            return
        if kind == RESULT and self.input is None and isinstance(event.get('input'), dict):
            self.input = event['input']
        if self.complete or (kind == RESULT and self.returned is not None):
            return
        self.returned = position
        self.complete = kind == END
        self.failed = event.get('isError')
        result = _record(event.get('result')) if self.complete else event
        self.resolved_path = _file_path(_record(result.get('details')).get('resolvedPath')) or self.resolved_path
        original = _cut_trace(event, result)
        if original is not None:
            # Keep only evidence needed for matching, not the rest of the trace or result payload.
            self.original = {key: original[key] for key in ('url', 'path') if _id(original.get(key))}
        else:
            self.original = None

    def file_targets(self):
        original_path = _file_path(_record(self.original).get('path'))
        raw = (_file_path(_read_base(self.target_arg)) if self.tool == 'read'
               else _file_path(self.target_arg) if self.tool in ('edit', 'write') else None)
        canonical = self.resolved_path or next((path for path in (original_path, raw) if path and ntpath.isabs(path)), None)
        return {path for path in (raw, original_path, canonical) if path}, canonical


@dataclass(eq=False, slots=True)
class _Cut:
    next_call: int
    canonical: str | None
    attempted: bool = False
    recovered_at: int | None = None
    edited: bool = False
    edited_after_recovery: bool = False


def _lanes(events):
    lanes = defaultdict(dict)
    for position, row in enumerate(events):
        row = _record(row)
        if row.get('version') != 2:
            continue
        session, agent, event = row.get('sessionId'), _record(row.get('agent')), _record(row.get('event'))
        agent_id, kind = agent.get('id'), agent.get('kind')
        call_id, tool, stage = event.get('toolCallId'), event.get('toolName'), event.get('type')
        if kind not in ('main', 'sub') or stage not in (START, RESULT, END):
            continue
        if not all(_id(value) for value in (session, agent_id, call_id, tool)):
            continue
        calls = lanes[session, kind, agent_id]
        call = calls.get(call_id)
        if call is None:
            call = calls[call_id] = _Call(tool, position)
        if tool == call.tool:
            call.capture(stage, event, position)
    return lanes.values()


def _analyze_lane(calls, report):
    cuts = sorted((call for call in calls if call.original is not None), key=lambda call: call.returned)
    report['observed_cuts'] += len(cuts)
    report['artifact_cuts'] += sum(ARTIFACT.fullmatch(call.original.get('url', '')) is not None for call in cuts)
    remaining = iter(cuts)
    pending = next(remaining, None)
    if pending is None:
        return
    artifacts = {}
    repeats = defaultdict(dict)
    edit_targets = defaultdict(list)
    recovery = report['artifact_recovery']
    repeat_counts = report['exact_repeats']
    edits = report['subsequent_edits']
    for call in calls:
        while pending is not None and pending.returned < call.first:
            targets, canonical = pending.file_targets()
            cut = _Cut(call.first, canonical)
            url = pending.original.get('url')
            if url and ARTIFACT.fullmatch(url):
                artifacts[url] = cut
            if pending.recorded_args is not None:
                repeats[pending.tool][_args_key(pending.recorded_args)] = cut
            for target in targets:
                edit_targets[target].append(cut)
            pending = next(remaining, None)

        if call.tool == 'read' and artifacts:
            cut = artifacts.get(_read_base(call.target_arg))
            if cut is not None:
                if not cut.attempted:
                    recovery['attempted_cuts'] += 1
                    cut.attempted = True
                if call.failed is True:
                    recovery['failed_reads'] += 1
                if call.failed is False:
                    if cut.recovered_at is None:
                        recovery['recovered_cuts'] += 1
                        recovery['immediate_cuts' if call.first == cut.next_call else 'later_cuts'] += 1
                        cut.recovered_at = call.returned
                    else:
                        cut.recovered_at = min(cut.recovered_at, call.returned)

        by_args = repeats.get(call.tool)
        if by_args and call.recorded_args is not None:
            cut = by_args.pop(_args_key(call.recorded_args), None)
            if cut is not None:
                repeat_counts['cuts'] += 1
                repeat_counts['immediate_cuts' if call.first == cut.next_call else 'later_cuts'] += 1

        if call.tool in ('edit', 'write') and call.complete and call.failed is False and edit_targets:
            targets, canonical = call.file_targets()
            for target in targets:
                for cut in edit_targets.get(target, ()):
                    if cut.canonical and canonical and cut.canonical != canonical:
                        continue
                    if not cut.edited:
                        edits['matched_cuts'] += 1
                        cut.edited = True
                    if not cut.edited_after_recovery and cut.recovered_at is not None and cut.recovered_at < call.first:
                        edits['after_recovery_cuts'] += 1
                        cut.edited_after_recovery = True


def analyze(events):
    """Aggregate snapshot rows in observation order, separately per session and agent.

    A cut is a successful, non-control Spotlight rendering shorter than its plain
    (or input) character baseline. Prefer execution_end; fall back to tool_result
    for calls without an end. Only a subsequent native read explicitly targeting
    the recorded original local URI can recover a cut. A successful ranged read
    counts as access, not proof the whole original was read. If an artifact URI or
    exact tool/args pair is reused, attribute to its latest preceding cut.

    Immediate means the next distinct observed invocation after the cut returned;
    classify by its first recorded stage, not when its result completed. Separate
    exact-args repeats are a weak proxy and include incomplete attempts. Edits are
    successful native edit/write completions targeting the same explicit file;
    neither search scopes nor inferred aliases establish a file match. Count a cut
    once per outcome. No observed outcome establishes causality, and a frozen
    prefix cannot rule out subsequent recovery. Full mode records neither agent
    turns nor agent/model usage; null means unavailable, not zero.
    """
    report = dict(
        observed_cuts=0, artifact_cuts=0,
        artifact_recovery=dict(attempted_cuts=0, recovered_cuts=0, immediate_cuts=0, later_cuts=0, failed_reads=0),
        exact_repeats=dict(cuts=0, immediate_cuts=0, later_cuts=0),
        subsequent_edits=dict(matched_cuts=0, after_recovery_cuts=0),
        agent_turns=None, agent_usage=None,
    )
    for calls in _lanes(events):
        _analyze_lane(calls.values(), report)
    return report
