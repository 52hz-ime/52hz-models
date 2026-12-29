import math
import unittest
from unittest.mock import patch

from experiments.first_stage_eval import evaluate, summarize


class FirstStageIndependentTests(unittest.TestCase):
    def test_teacher_forcing_uses_frozen_prompt_and_keeps_target_out_of_input(self):
        with patch('experiments.first_stage_eval.CanonicalScorer') as scorer:
            scorer.return_value.score.return_value = {'tokens': [1, 2], 'lm_score': -3.0}
            result = evaluate('http://local', {'context': '', 'memory': []},
                              [{'kind': 'pinyin', 'value': 'ni hao'}], '你好')
        self.assertTrue(result['reachable'])
        self.assertAlmostEqual(result['mean_logprob'], -1)
        self.assertAlmostEqual(result['independent_score'], math.exp(-1))
        scorer.return_value.score.assert_called_once_with('你好')
        self.assertNotIn('你好', scorer.call_args.kwargs['messages'][-1]['content'])

    def test_unreachable_output_can_be_scored_but_gets_zero_combined_score(self):
        with patch('experiments.first_stage_eval.CanonicalScorer') as scorer:
            scorer.return_value.score.return_value = {'tokens': [1, 2], 'lm_score': -1.0}
            result = evaluate('http://local', {}, [{'kind': 'pinyin', 'value': 'ni hao na'}], '你好')
        self.assertFalse(result['reachable'])
        self.assertEqual(result['independent_score'], 0)
        self.assertLess(result['mean_logprob'], 0)

    def test_invalid_representation_and_model_failure_have_distinct_statuses(self):
        invalid = evaluate('http://local', {}, [{'kind': 'pinyin', 'value': 'xx'}], '你好')
        self.assertEqual(invalid['status'], 'invalid_representation')
        with patch('experiments.first_stage_eval.CanonicalScorer', side_effect=OSError('offline')):
            unavailable = evaluate('http://local', {}, [{'kind': 'pinyin', 'value': 'nihao'}], '你好')
        self.assertEqual(unavailable['status'], 'scoring_unavailable')
        self.assertIsNone(unavailable['independent_score'])

    def test_base_weighting_and_unavailable_scores_are_explicit(self):
        rows = []
        for case_id, base_id, value in [('a', 'a', 1.0), ('b1', 'b', 0.0), ('b2', 'b', 1.0)]:
            rows.append({'id': case_id, 'base_id': base_id, 'mode': 'probe', 'conversion_passed': False,
                         'evaluation': {'status': 'ok', 'reachable': bool(value), 'independent_score': value, 'ms': 1}})
        self.assertEqual(summarize(rows)['probe']['independent_score'], 0.75)
        rows[0]['evaluation'].update(status='scoring_unavailable', independent_score=None)
        self.assertIsNone(summarize(rows)['probe']['independent_score'])


if __name__ == '__main__':
    unittest.main()
