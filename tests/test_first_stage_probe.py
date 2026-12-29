import unittest

from experiments.first_stage_probe import output_literals, request_for, successful, summary


class FirstStageProbeTests(unittest.TestCase):
    def test_request_contains_only_supplied_representation_and_available_background(self):
        payload = request_for({'context': '背景', 'memory': ['记忆'], 'expected': '私有答案'}, 'wo xiang')
        self.assertEqual(len(payload['messages']), 2)
        content = payload['messages'][-1]['content']
        self.assertIn('wo xiang', content)
        self.assertNotIn('私有答案', content)

    def test_literal_check_distinguishes_input_preservation_from_model_output(self):
        annotation = {'literal_spans': [{'text': 'viterbi'}]}
        self.assertEqual(output_literals({'action': 'commit', 'candidates': ['试试viterbi算法']}, annotation), [])
        self.assertEqual(output_literals({'action': 'commit', 'candidates': ['试试Viterbi算法']}, annotation), ['viterbi'])
        self.assertIsNone(output_literals({'error': 'offline'}, annotation))

    def test_grouped_score_and_paired_weights_account_for_unequal_variant_counts(self):
        records = []
        for mode, results in [('raw', [('a', 'a', True), ('b1', 'b', False), ('b2', 'b', True)]),
                              ('manual-1', [('a', 'a', False), ('b1', 'b', True), ('b2', 'b', True)])]:
            for case_id, base_id, passed in results:
                records.append({'id': case_id, 'base_id': base_id, 'mode': mode, 'passed': passed,
                                'response': {'action': 'commit'}, 'ms': 10, 'usage': {},
                                'diagnostic': {'literal_missing': [], 'reading_distance': 0}})
        report = summary(records)
        self.assertEqual(report['raw']['task_success'], 0.75)
        self.assertEqual(report['manual-1']['task_success'], 0.5)
        self.assertEqual(report['manual-1']['fixed_weight'], 0.25)
        self.assertEqual(report['manual-1']['regressed_weight'], 0.5)
        self.assertEqual(report['manual-1']['delta'], -0.25)

    def test_focus_spacing_is_normalized_for_the_existing_ambiguity_annotation(self):
        annotation = {'expected': {'action': 'ask', 'focus': 'kaihu', 'options': ['开会', '开户']}}
        self.assertTrue(successful(annotation, {'action': 'ask', 'focus': 'kai hu', 'options': ['开户', '开会']}))


if __name__ == '__main__':
    unittest.main()
