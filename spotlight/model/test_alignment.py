import unittest

from objectives import aligned


class AlignmentTests(unittest.TestCase):
    def test_exact_render_preserves_blank_rows_and_splits_only_at_lf(self):
        self.assertEqual(
            aligned(['left\vcell', 'right'], [0, 1], {
                'text': 'left\vcell\r\n\r\nright\r\n', 'heat': '0-9-',
                'anchors': [[0, 0], [2, 1]],
            }),
            (['left\vcell', '', 'right', ''], [0, 2], True),
        )

    def test_final_newline_need_not_add_a_row_to_recorded_heat(self):
        self.assertEqual(aligned(['head', '', 'tail'], [0, .5, 1], {
            'text': 'head\n\ntail\n', 'heat': '059',
        }), (['head', '', 'tail'], [0, 1, 2], True))

    def test_shaped_render_uses_only_verified_candidate_coordinates(self):
        # Same coordinate scheme as the recorder's rendered range and clipped-row fixture.
        self.assertEqual(
            aligned(['head', 'hidden', 'complete row', 'tail'], [0, .33, .67, 1], {
                'text': 'head\n… [2-3]\nshortened …[+300 chars: line 4]\ntail',
                'heat': '0-369', 'anchors': [[0, 0], [3, 3]],
            }),
            (['head', '', 'hidden', 'complete row', 'tail'], [0, 2, 3, 4], False),
        )

    def test_same_size_render_with_a_gap_is_not_an_exact_original(self):
        self.assertEqual(
            aligned(['head', 'tail'], [0, 1], {
                'text': 'head\n… [2-2]\ntail', 'heat': '0-9', 'anchors': [[0, 0], [2, 1]],
            }),
            (['head', '', 'tail'], [0, 2], False),
        )

    def test_duplicate_text_does_not_hide_contradictory_anchor_coordinates(self):
        for anchors in ([[0, 0], [1, 1]], [[0, 1], [2, 0]], [[0, 0], [0, 1]], [[0, 0], [2, 0]]):
            with self.subTest(anchors=anchors):
                self.assertIsNone(aligned(['same', 'same'], [0, 1], {
                    'text': 'same\nsame\nsame', 'heat': '0-9', 'anchors': anchors,
                }))

    def test_shapes_and_anchor_text_must_match_recorded_evidence(self):
        self.assertIsNone(aligned(['top'], [0, 1], {'heat': '0-9'}))
        self.assertIsNone(aligned(['top', 'bottom'], [0, 1], {
            'text': 'different\n… [2-3]\nbottom', 'heat': '0-9-', 'anchors': [[0, 0]],
        }))
        self.assertIsNone(aligned(['top', 'bottom'], [0, 1], {
            'text': 'top\n… [2-3]\nbottom', 'heat': '0-9-', 'anchors': [[True, 0]],
        }))
