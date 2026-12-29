import unittest

from experiments.v2_probe import report_for


class V2ProbeTests(unittest.TestCase):
    def test_unmeasured_metrics_are_omitted(self):
        row = {'id': 'one', 'base_id': 'one', 'coverage': True}
        self.assertEqual(report_for([row], True, False), {'inputs': 1, 'base_cases': 1, 'covered': 1})
        row.update(passed=False, trace={'ms': 10, 'forward_calls': 2, 'model_generation_calls': 0, 'limited': True})
        result = report_for([row], False, False)
        self.assertEqual(result['failed_ids'], ['one'])
        self.assertNotIn('conversion_passed', result)
        self.assertNotIn('target_reachable', result)

    def test_variants_share_one_vote_and_unavailable_scores_are_explicit(self):
        row = {'id': 'a', 'base_id': 'a', 'coverage': True, 'mode': 'v2', 'passed': True,
               'trace': {'ms': 10, 'forward_calls': 1, 'model_generation_calls': 0, 'limited': False},
               'conversion': {'model_called': True}, 'conversion_passed': True,
               'evaluation': {'reachable': True, 'status': 'ok', 'independent_score': 1, 'ms': 1}}
        variant = dict(row, id='a2', passed=False, conversion_passed=False,
                       evaluation={'reachable': False, 'status': 'invalid_representation', 'independent_score': 0, 'ms': 0},
                       conversion={})
        rows = [row, variant, dict(row, id='b', base_id='b')]
        report = report_for(rows, False, True)
        self.assertEqual(report['success'], 0.75)
        self.assertEqual(report['stage_one']['independent_score'], 0.75)
        self.assertEqual(report['conversion_model_calls'], 2)
        variant['evaluation'].update(status='scoring_unavailable', independent_score=None)
        stage_one = report_for(rows, False, True)['stage_one']
        self.assertIsNone(stage_one['independent_score'])
        self.assertEqual(stage_one['scoring_unavailable_ids'], ['a2'])
