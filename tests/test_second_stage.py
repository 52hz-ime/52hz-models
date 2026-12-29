import unittest
from unittest.mock import patch

from experiments.second_stage import InvalidRepresentation, convert, grammar_for, matches_parts, parts_of, request_for
from experiments.second_stage_probe import references, summarize


class SecondStageTests(unittest.TestCase):
    def test_whole_sentence_boundaries_can_have_multiple_exact_interpretations(self):
        parts = parts_of([{'kind': 'pinyin', 'value': 'women zhoumo qu xian'}])
        self.assertTrue(matches_parts(parts, '我们周末去西安'))
        self.assertTrue(matches_parts(parts, '我们周末去先'))
        self.assertFalse(matches_parts(parts, '我们周末去西安。'))
        self.assertFalse(matches_parts(parts, '我们周末去西安啊'))

    def test_literal_case_numbers_punctuation_and_emoji_are_exact(self):
        parts = parts_of([{'kind': 'pinyin', 'value': 'shishi'},
                          {'kind': 'literal', 'value': 'viterbi'},
                          {'kind': 'pinyin', 'value': 'suanfa'},
                          {'kind': 'unknown', 'value': '🧑🏽‍💻mañana☕️!'}])
        self.assertTrue(matches_parts(parts, '试试viterbi算法🧑🏽‍💻mañana☕️!'))
        self.assertFalse(matches_parts(parts, '试试Viterbi算法🧑🏽‍💻mañana☕️!'))
        self.assertFalse(matches_parts(parts, '试试 viterbi 算法🧑🏽‍💻mañana☕️!'))
        self.assertIn('viterbi', grammar_for(parts))

    def test_exact_transcription_does_not_correct_or_drop_a_reading(self):
        parts = parts_of([{'kind': 'pinyin', 'value': 'wo xiang shishi zhege shu fa ru'}])
        self.assertTrue(matches_parts(parts, '我想试试这个书法入'))
        self.assertFalse(matches_parts(parts, '我想试试这个输入法'))
        self.assertFalse(matches_parts(parts, '我想试试这个书法'))
        with self.assertRaises(InvalidRepresentation):
            parts_of([{'kind': 'pinyin', 'value': 'xisng'}])

    def test_request_uses_only_the_supplied_complete_representation(self):
        segments = [{'kind': 'pinyin', 'value': 'wo xiang'}, {'kind': 'literal', 'value': 'Codex'}]
        parts, payload = request_for(segments)
        self.assertEqual(len(payload['messages']), 12)
        self.assertIn('Codex', payload['messages'][-1]['content'])
        self.assertNotIn('expected', payload['messages'][-1]['content'])
        self.assertTrue(matches_parts(parts, '我想Codex'))

    def test_unknown_content_needs_no_model_and_no_word_list(self):
        with patch('experiments.second_stage.post') as post:
            result = convert('http://local', [{'kind': 'unknown', 'value': 'Zylunex🧑🏽‍💻'}])
        self.assertEqual(result['text'], 'Zylunex🧑🏽‍💻')
        self.assertEqual(result['status'], 'ok')
        post.assert_not_called()

    def test_backend_violation_and_bad_first_stage_input_are_distinguished(self):
        with patch('experiments.second_stage.post', return_value={
                'choices': [{'finish_reason': 'stop', 'message': {'content': '你好。'}}]}):
            result = convert('http://local', [{'kind': 'pinyin', 'value': 'nihao'}])
        self.assertEqual(result['status'], 'backend_failure')
        with patch('experiments.second_stage.post') as post:
            result = convert('http://local', [{'kind': 'pinyin', 'value': 'nihaoxx'}])
        self.assertEqual(result['status'], 'invalid_representation')
        post.assert_not_called()

    def test_reference_types_come_from_annotations_only_in_calibration(self):
        annotation = {'literal_spans': [{'text': 'viterbi'}], 'reference_readings': [{
            'segmentations': [{'tokens': ['shishi', 'viterbi', 'suanfa']}],
            'syllable_control': ['shi', 'shi', 'viterbi', 'suan', 'fa']}]}
        forms = references(annotation)
        self.assertEqual(forms['manual-1'][1], {'kind': 'literal', 'value': 'viterbi'})
        self.assertEqual(forms['syllables'][0], {'kind': 'pinyin', 'value': 'shi'})

    def test_report_distinguishes_first_stage_information_loss_and_second_stage_selection(self):
        records = [
            {'id': 'a', 'base_id': 'a', 'mode': 'automatic', 'passed': False,
             'target_reachable': False, 'conversion': {'status': 'ok', 'ms': 10}},
            {'id': 'b', 'base_id': 'b', 'mode': 'automatic', 'passed': False,
             'target_reachable': True, 'conversion': {'status': 'ok', 'ms': 10}}]
        report = summarize(records)['automatic']
        self.assertEqual(report['reachable_but_failed'], ['b'])
        self.assertEqual(report['target_reachable'], 1)


if __name__ == '__main__':
    unittest.main()
