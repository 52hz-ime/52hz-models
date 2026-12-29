import unittest
from unittest.mock import patch

from experiments.first_stage_rank import choose, language_messages, literal_hints


class FirstStageRankTests(unittest.TestCase):
    def test_language_probability_is_conditioned_on_available_background(self):
        messages = language_messages({'keys': 'private-keys', 'context': '背景', 'memory': ['词汇'], 'expected': 'gold'})
        self.assertIn('背景', messages[-1]['content'])
        self.assertNotIn('private-keys', str(messages))
        self.assertNotIn('gold', str(messages))

    def test_non_pinyin_in_a_model_pinyin_field_gets_an_open_literal_alternative(self):
        proposal = {'segments': [{'kind': 'pinyin', 'value': 'shi shi viterbi suan fa'},
                                 {'kind': 'literal', 'value': 'PR-239'}]}
        self.assertEqual(literal_hints(proposal), ['viterbi', 'PR-239'])
        self.assertEqual(literal_hints({'segments': None}), [])

    def test_whole_sentence_score_can_outweigh_the_local_prior_and_preserve_edits(self):
        candidates = [
            {'segments': [{'kind': 'pinyin', 'value': 'sou duo', 'edit_cost': 0}], 'cost': 1},
            {'segments': [{'kind': 'pinyin', 'value': 'sou suo', 'edit_cost': 1.2}], 'cost': 10}]
        with patch('experiments.first_stage_rank.convert', side_effect=[
                {'status': 'ok', 'text': '搜多'}, {'status': 'ok', 'text': '搜索'}]), \
                patch('experiments.first_stage_rank.CanonicalScorer') as scorer:
            scorer.return_value.score.side_effect = [{'lm_score': -20}, {'lm_score': -5}]
            result = choose('http://local', {}, candidates)
        self.assertEqual(result['winner']['index'], 1)
        self.assertAlmostEqual(result['winner']['score'], -7.4)

    def test_backend_failure_is_recorded_and_does_not_gain_a_fake_score(self):
        with patch('experiments.first_stage_rank.convert', return_value={'status': 'backend_failure'}), \
                patch('experiments.first_stage_rank.CanonicalScorer'):
            result = choose('http://local', {}, [{'segments': [], 'cost': 0}])
        self.assertIsNone(result['winner'])
        self.assertNotIn('score', result['ranked'][0])

    def test_unread_candidate_probability_makes_the_comparison_incomplete(self):
        candidates = [{'segments': [], 'cost': 0}, {'segments': [], 'cost': 1}]
        with patch('experiments.first_stage_rank.convert', side_effect=[
                {'status': 'ok', 'text': '音乐会'}, {'status': 'ok', 'text': '应约会'}]), \
                patch('experiments.first_stage_rank.CanonicalScorer') as scorer:
            scorer.return_value.score.side_effect = [ValueError('outside readable probabilities'), {'lm_score': -30}]
            result = choose('http://local', {}, candidates)
        self.assertIsNone(result['winner'])
        self.assertEqual(result['unavailable_scores'], [0])


if __name__ == '__main__':
    unittest.main()
