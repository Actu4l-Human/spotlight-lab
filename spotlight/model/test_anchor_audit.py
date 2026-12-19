import unittest

from anchor_audit import reconstruct_read


class ReadAuditTests(unittest.TestCase):
    def test_suffix_requires_utf16_boundary_and_known_shape(self):
        body = 'alpha\n𐐀beta'
        original = dict(lines=2, start=1, heat='90', map=[1, 2])
        footer = '\n\n[Showing lines 1-2 of 4. Use file.ts:3- to continue. Read local://7.log for full output]'
        def audit(suffix, size):
            return reconstruct_read(original, body + suffix, body.split('\n'), size)
        good = audit(footer, len(body)+1)
        self.assertTrue(good.suffix)
        self.assertEqual(good.confidence, 'complete')
        self.assertFalse(audit(footer, len(body)).anchors)
        self.assertFalse(audit('\n\n[arbitrary content]', len(body)+1).anchors)
        self.assertFalse(audit(footer+'\ntrailing', len(body)+1).anchors)

    def test_absolute_and_relative_offsets_preserve_candidate_ordinals(self):
        for coords, mode in [([1, [2, 3], 4], 'relative'), ([11, [12, 13], 14], 'absolute')]:
            orig = dict(start=11, lines=4, heat='9-40', map=coords)
            result = reconstruct_read(orig, 'same\ngap\nsame', ['same','hidden','same'], 13)
            self.assertEqual(result.coordinates, mode)
            self.assertEqual(result.anchors, [(0,0),(2,2)])
            self.assertTrue(result.recovered)

    def test_ambiguous_duplicate_has_no_verified_anchor(self):
        orig = dict(start=2, lines=3, heat='904', map=[2])
        self.assertEqual(reconstruct_read(orig, 'same', ['same','same','y'], 4).confidence, 'ambiguous')
        self.assertEqual(reconstruct_read(orig, 'same', ['same','x','y'], 4).coordinates, 'absolute')

    def test_partial_evidence_does_not_include_mismatches(self):
        orig = dict(start=1, lines=3, heat='904', map=[1,2,3])
        result = reconstruct_read(orig, 'a\nwrong\nc', ['a','b','c'], 9)
        self.assertEqual(result.confidence, 'partial')
        self.assertEqual(result.anchors, [(0,0),(2,2)])
        self.assertEqual(result.proposed, 3)
        for invalid in [dict(windows=[]),dict(map=[1,3,2]),dict(map=[1,2,True]),dict(heat='916-', lines=3)]:
            self.assertEqual(reconstruct_read({**orig, **invalid}, 'a\nb\nc', ['a','b','c'], 5).confidence, 'rejected')
