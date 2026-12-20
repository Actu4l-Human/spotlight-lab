import json
import unittest

from outcomes import analyze


ABSENT = object()
SYNTHETIC_ARTIFACT = 'local://123.log'


def trace(tool='grep', url=SYNTHETIC_ARTIFACT, **fields):
    original = {} if url is None else {'url': url}
    return dict(tool=tool, original=original, steps=['window'],
                inChars=300, outChars=100, savedTokens=50, **fields)


def stage(call, tool, kind, *, args=ABSENT, status=False, spotlight=None,
          details=None, session='session-a', agent='agent-a'):
    event = dict(toolCallId=call, toolName=tool, type=kind)
    if kind == 'tool_execution_start':
        if args is not ABSENT:
            event['args'] = args
    else:
        output = dict(content=[{'type': 'text', 'text': 'synthetic-private-output'}],
                      details={**(details or {})})
        if spotlight is not None:
            output['details']['spotlight'] = spotlight
        if status is not None:
            event['isError'] = status
        if kind == 'tool_result':
            event.update(output)
            if args is not ABSENT:
                event['input'] = args
        else:
            event['result'] = output
    return dict(version=2, at=1, sessionId=session,
                agent={'kind': 'main', 'id': agent}, event=event)


def start(call, tool, args, **fields):
    return stage(call, tool, 'tool_execution_start', args=args, **fields)


def result(call, tool, **fields):
    return stage(call, tool, 'tool_result', **fields)


def end(call, tool, **fields):
    return stage(call, tool, 'tool_execution_end', **fields)


class OutcomesTests(unittest.TestCase):
    def test_counts_applied_shortening_once_not_controls_or_native_spills(self):
        normal = trace()
        rows = [
            result('cut', 'grep', spotlight=normal), end('cut', 'grep', spotlight=normal),
            end('holdout', 'grep', spotlight=trace(holdout=True)),
            end('gate', 'grep', spotlight=trace(gated=True)),
            end('no-shrink', 'grep', spotlight={**normal, 'outChars': 300}),
            end('native-baseline', 'grep', spotlight=trace(plainChars=100)),
            end('native-spill', 'bash', details={'meta': {'artifact': SYNTHETIC_ARTIFACT}}),
            end('ranker-free-cut', 'grep', spotlight=trace(url=None, scoreFree=True)),
            result('earlier-not-final', 'grep', spotlight=normal),
            end('earlier-not-final', 'grep', status=True, spotlight=normal),
            end('missing-status', 'grep', status=None, spotlight=normal),
            result('advisor-only', 'grep', spotlight=trace(url=None)),
        ]
        report = analyze(row for row in rows)
        self.assertEqual(report['observed_cuts'], 3)
        self.assertEqual(report['artifact_cuts'], 1)
        self.assertIsNone(report['agent_turns'])
        self.assertIsNone(report['agent_usage'])

    def test_recovery_is_scoped_successful_and_measured_from_invocation(self):
        first = 'local://12.log'
        second = 'local://123.log'
        rows = [
            start('too-early', 'read', {'path': first}),
            end('cut-one', 'grep', spotlight=trace(url=first)),
            end('too-early', 'read'),
            result('other-session', 'read', args={'path': first}, session='session-b'),
            result('other-agent', 'read', args={'path': first}, agent='agent-b'),
            start('read-one', 'read', {'path': first + ':raw:5-10,30'}),
            start('parallel', 'glob', {}),
            end('read-one', 'read'),
            end('cut-two', 'grep', spotlight=trace(url=second)),
            result('fail', 'read', args={'path': second}, status=True),
            result('non-read', 'grep', args={'path': second}),
            result('wrong-path', 'read', args={'path': second + '.bak'}),
            result('multitarget', 'read', args={'path': second + ';another.txt'}),
            result('read-two', 'read', args={'path': second + ':-10:raw'}),
            result('again', 'read', args={'path': second}),
        ]
        report = analyze(iter(rows))
        recovery = report['artifact_recovery']
        self.assertEqual(recovery['attempted_cuts'], 2)
        self.assertEqual(recovery['recovered_cuts'], 2)
        self.assertEqual(recovery['immediate_cuts'], 1)
        self.assertEqual(recovery['later_cuts'], 1)
        self.assertEqual(recovery['failed_reads'], 1)

    def test_previous_artifact_reference_does_not_prove_recovery(self):
        rows = [
            end('older', 'grep', spotlight=trace()),
            end('newer', 'grep', spotlight=trace()),
            start('not-complete', 'read', {'path': SYNTHETIC_ARTIFACT}),
            result('error', 'read', args={'path': SYNTHETIC_ARTIFACT}, status=False),
            end('error', 'read', status=True),
        ]
        self.assertEqual(analyze(iter(rows))['artifact_recovery'], {
            'attempted_cuts': 1, 'recovered_cuts': 0, 'immediate_cuts': 0,
            'later_cuts': 0, 'failed_reads': 1,
        })

    def test_exact_repeats_use_full_recorded_args_and_are_not_recovery(self):
        args = {'pattern': 'synthetic-private-pattern', 'options': {'lines': [1], 'force': True}}
        reordered = {'options': {'force': True, 'lines': [1]}, 'pattern': 'synthetic-private-pattern'}
        rows = [
            start('cut-one', 'grep', args), end('cut-one', 'grep', spotlight=trace()),
            start('repeat-now', 'grep', reordered),
            start('cut-two', 'grep', {}), end('cut-two', 'grep', spotlight=trace()),
            start('no-args', 'grep', ABSENT),
            start('different-type', 'grep', {**args, 'options': {'lines': [1], 'force': 1}}),
            start('same-args-other-tool', 'find', {}),
            start('same-args-other-agent', 'grep', {}, agent='agent-b'),
            start('repeat-later', 'grep', {}),
            end('cut-without-args', 'grep', spotlight=trace()), start('unknown', 'grep', ABSENT),
        ]
        report = analyze(iter(rows))
        self.assertEqual(report['exact_repeats'], {'cuts': 2, 'immediate_cuts': 1, 'later_cuts': 1})
        self.assertEqual(report['artifact_recovery']['recovered_cuts'], 0)
        encoded = json.dumps(report)
        for private in ('synthetic-private', SYNTHETIC_ARTIFACT, 'session-a', 'agent-a', 'cut-one'):
            self.assertNotIn(private, encoded)

    def test_same_file_edits_are_observed_only_after_successful_completion(self):
        path = 'C:/synthetic-private-root/source.py'
        rows = [
            start('old-edit', 'edit', {'path': path}),
            result('read-cut', 'read', args={'path': path + ':1-50'}, spotlight=trace(tool='read')),
            end('old-edit', 'edit'),
            start('parallel-edit', 'edit', {'path': path}),
            start('recovery', 'read', {'path': SYNTHETIC_ARTIFACT}),
            end('recovery', 'read'), end('parallel-edit', 'edit'),
            start('failed-edit', 'edit', {'path': path}), end('failed-edit', 'edit', status=True),
            result('not-confirmed', 'write', args={'path': path}),
            start('different-file', 'write', {'path': path + '.bak'}), end('different-file', 'write'),
            start('other-agent', 'edit', {'path': path}, agent='agent-b'),
            end('other-agent', 'edit', agent='agent-b'),
        ]
        self.assertEqual(analyze(iter(rows))['subsequent_edits'], {'matched_cuts': 1, 'after_recovery_cuts': 0})
        rows.extend([start('write-after', 'write', {'path': path}), end('write-after', 'write')])
        self.assertEqual(analyze(iter(rows))['subsequent_edits'], {'matched_cuts': 1, 'after_recovery_cuts': 1})

    def test_edit_targets_are_not_inferred_from_search_paths_or_result_text(self):
        path = 'synthetic-private.py'
        rows = [
            start('search', 'grep', {'path': path}), end('search', 'grep', spotlight=trace()),
            end('file-aware-search', 'grep', spotlight={**trace(), 'original': {'path': path}}),
            start('edit', 'edit', {'path': path}), end('edit', 'edit'),
        ]
        self.assertEqual(analyze(iter(rows))['subsequent_edits']['matched_cuts'], 1)


if __name__ == '__main__':
    unittest.main()
