import unittest
from unittest.mock import patch

from experiments.first_stage_feedback import align_segments, normalize_segments, run_case
from structured_input import ReadingLexicon


class FirstStageFeedbackTests(unittest.TestCase):
    def test_reasonable_internal_pinyin_spaces_and_user_separators_are_accepted(self):
        segments = normalize_segments('woxiang viterbi', [
            {'raw': 'woxiang', 'value': 'wo xiang', 'kind': 'pinyin'},
            {'raw': ' ', 'value': ' ', 'kind': 'literal'},
            {'raw': 'viterbi', 'value': 'viterbi', 'kind': 'literal'}])
        self.assertEqual([segment['value'] for segment in segments], ['wo xiang', 'viterbi'])
        self.assertEqual(segments[0]['edit_cost'], 0)
        self.assertEqual(segments[1]['start'], 8)

    def test_foreign_letters_and_emoji_are_retained_as_unknown(self):
        value = 'mañana🧑🏽‍💻'
        segments = normalize_segments(value, [{'raw': value, 'value': value, 'kind': 'unknown'}])
        self.assertEqual(segments[0]['value'], value)

    def test_source_corruption_still_fails(self):
        with self.assertRaises(ValueError):
            normalize_segments('xisng', [{'raw': 'xiang', 'value': 'xiang', 'kind': 'pinyin'}])

    def test_deterministic_alignment_restores_the_source_copy_and_keeps_the_proposed_value(self):
        segments = align_segments('woxisng', [
            {'raw': 'wo', 'value': 'wo', 'kind': 'pinyin'},
            {'raw': 'xiang', 'value': 'xiang', 'kind': 'pinyin'}])
        self.assertEqual(''.join(segment['raw'] for segment in segments), 'woxisng')
        self.assertEqual(segments[-1]['value'], 'xiang')
        self.assertEqual(segments[-1]['edit_cost'], 1)

    def test_alignment_preserves_unknown_words_and_combined_emoji_exactly(self):
        values = [('woxisng', 'woxiang', 'pinyin'), ('mañana', 'mañana', 'unknown'),
                  ('🧑🏽‍💻☕️', '🧑🏽‍💻☕️', 'literal')]
        segments = align_segments('woxisng mañana🧑🏽‍💻☕️', [
            {'raw': value, 'value': value, 'kind': kind} for raw, value, kind in values])
        self.assertEqual([segment['value'] for segment in segments], ['woxiang', 'mañana', '🧑🏽‍💻☕️'])

    def test_source_alignment_budget_cannot_rewrite_a_literal(self):
        with self.assertRaises(ValueError):
            align_segments('Viterbi', [{'raw': 'viterbi', 'value': 'viterbi', 'kind': 'literal'}])
        with self.assertRaises(ValueError):
            align_segments('woxisng', [{'raw': 'wo', 'value': 'wo', 'kind': 'pinyin'}], max_source_edits=1)

    def test_raw_winner_survives_a_valid_but_worse_reinterpretation(self):
        row = {'keys': 'nihao', 'context': '', 'memory': []}
        raw = {'action': 'commit', 'candidates': ['你好']}
        proposal = {'segments': [{'raw': 'nihao', 'value': 'nihao', 'kind': 'pinyin'}]}
        alternative = {'action': 'commit', 'candidates': ['拟好']}
        responses = iter([raw, proposal, alternative])

        def complete(endpoint, request, calls):
            calls.append({'usage': {}, 'ms': 0})
            return next(responses)

        with patch('experiments.first_stage_feedback.complete', side_effect=complete), \
                patch('experiments.first_stage_feedback.score_text', side_effect=[-0.1, -5.0]):
            result = run_case('http://local', row, ReadingLexicon())
        self.assertEqual(result['response'], raw)
        self.assertEqual(result['winner_sources'], ['raw'])

    def test_source_failure_is_sent_back_for_another_proposal(self):
        row = {'keys': 'nihao', 'context': '', 'memory': []}
        raw = {'action': 'commit', 'candidates': ['你好']}
        bad = {'segments': [{'raw': 'ni', 'value': 'ni', 'kind': 'pinyin'}]}
        good = {'segments': [{'raw': 'nihao', 'value': 'ni hao', 'kind': 'pinyin'}]}
        responses = iter([raw, bad, good, raw])
        requests = []

        def complete(endpoint, request, calls):
            requests.append(request)
            calls.append({'usage': {}, 'ms': 0})
            return next(responses)

        with patch('experiments.first_stage_feedback.complete', side_effect=complete), \
                patch('experiments.first_stage_feedback.score_text', return_value=-0.1):
            result = run_case('http://local', row, ReadingLexicon())
        self.assertEqual(len(result['attempts']), 2)
        self.assertIn('previous_attempt', requests[2]['messages'][-1]['content'])
        self.assertIsNone(result['attempts'][1]['proposal_error'])
        self.assertEqual(len(result['candidates']), 1)

    def test_repeated_proposal_reuses_the_full_sentence_and_stops(self):
        row = {'keys': 'nihaozzz', 'context': '', 'memory': []}
        raw = {'action': 'commit', 'candidates': ['你好']}
        proposal = {'segments': [{'raw': 'nihaozzz', 'value': 'nihao', 'kind': 'pinyin'}]}
        responses = iter([raw, proposal, raw, proposal])

        def complete(endpoint, request, calls):
            calls.append({'usage': {}, 'ms': 0})
            return next(responses)

        with patch('experiments.first_stage_feedback.complete', side_effect=complete), \
                patch('experiments.first_stage_feedback.score_text', return_value=-0.1):
            result = run_case('http://local', row, ReadingLexicon())
        self.assertEqual(len(result['calls']), 4)
        self.assertTrue(result['attempts'][-1]['repeated'])
        self.assertEqual(len(result['candidates']), 1)


if __name__ == '__main__':
    unittest.main()
