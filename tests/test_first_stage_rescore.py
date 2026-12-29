import unittest
from unittest.mock import patch

from experiments.first_stage_rescore import CanonicalScorer


class CanonicalScorerTests(unittest.TestCase):
    def test_explicit_messages_allow_evaluating_a_frozen_transcription_prompt(self):
        def post(endpoint, path, payload):
            if path == '/apply-template':
                self.assertEqual(payload['messages'], [{'role': 'user', 'content': 'wo xiang'}])
                return {'prompt': 'background'}
            return {'tokens': [0]}

        with patch('experiments.first_stage_rescore.post', side_effect=post):
            scorer = CanonicalScorer('http://local', {}, [], messages=[{'role': 'user', 'content': 'wo xiang'}])
        self.assertEqual(scorer.prompt, [0])

    def test_uses_tokenizer_path_and_reuses_shared_prefix_distributions(self):
        calls = []
        requests = []

        def post(endpoint, path, payload):
            requests.append((path, payload))
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0] if payload['content'] == 'background' else [1, 2]}
            prefix = tuple(payload['prompt'][1:])
            token = 1 if not prefix else 2
            return {'completion_probabilities': [{'id': 99, 'bytes': [], 'logprob': -0.3,
                     'top_logprobs': [{'id': token, 'logprob': -0.1}]}]}

        with patch('experiments.first_stage_rescore.post', side_effect=post):
            scorer = CanonicalScorer('http://local', {'keys': 'kafei', 'context': '', 'memory': []}, calls)
            first = scorer.score('咖啡')
            second = scorer.score('咖啡')
        self.assertEqual(first['tokens'], [1, 2])
        self.assertEqual(first, second)
        self.assertAlmostEqual(first['lm_score'], -0.5)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(payload.get('n_predict') == 1 for path, payload in requests if path == '/completion'))

    def test_low_ranked_token_widens_the_distribution(self):
        calls = []

        def post(endpoint, path, payload):
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0] if payload['content'] == 'background' else [2]}
            alternatives = [{'id': 1, 'logprob': -0.1}, {'id': 2, 'logprob': -1.0}][:payload['n_probs']]
            return {'completion_probabilities': [{'id': 99, 'bytes': [], 'logprob': -0.2, 'top_logprobs': alternatives}]}

        with patch('experiments.first_stage_rescore.post', side_effect=post):
            scorer = CanonicalScorer('http://local', {'keys': 'ni', 'context': '', 'memory': []}, calls, initial_top_k=1)
            result = scorer.score('你')
        self.assertAlmostEqual(result['lm_score'], -1.2)
        self.assertIn(4, [call['n_probs'] for call in calls])


if __name__ == '__main__':
    unittest.main()
