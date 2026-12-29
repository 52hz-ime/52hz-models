import unittest

from experiments.first_stage_candidates import lexical_support, proposal_request, typed_request, validate_segments
from structured_input import ReadingLexicon


class FirstStageCandidateTests(unittest.TestCase):
    def test_source_spans_preserve_grouping_and_emoji_sequences(self):
        keys = 'wo ai 🧑🏽‍💻'
        segments = validate_segments(keys, [
            {'raw': 'wo', 'value': 'wo', 'kind': 'pinyin'},
            {'raw': 'ai', 'value': 'ai', 'kind': 'pinyin'},
            {'raw': '🧑🏽‍💻', 'value': '🧑🏽‍💻', 'kind': 'literal'}])
        self.assertEqual([keys[item['start']:item['end']] for item in segments], ['wo', 'ai', '🧑🏽‍💻'])

    def test_unknown_name_foreign_word_and_spelling_remain_expressible(self):
        for value in ('zylunex', 'mañana', '日本語', '李昕', '🙃'):
            with self.subTest(value=value):
                segments = validate_segments(value, [{'raw': value, 'value': value, 'kind': 'unknown'}])
                support = lexical_support(segments, ReadingLexicon())
                self.assertEqual(support[0]['weight'], 0)

    def test_frequencies_have_bounded_support_and_unseen_pinyin_remains_valid(self):
        segments = validate_segments('changshi', [{'raw': 'changshi', 'value': 'changshi', 'kind': 'pinyin'}])
        lexicon = ReadingLexicon([{'word': '尝试', 'keys': 'changshi', 'count': 100}])
        self.assertGreater(lexical_support(segments, lexicon)[0]['weight'], 0)
        self.assertLess(lexical_support(segments, lexicon)[0]['weight'], 1)
        self.assertEqual(lexical_support(segments, ReadingLexicon())[0]['weight'], 0)

    def test_coverage_and_literal_corruption_are_reported(self):
        for segments in ([], [{'raw': 'ni', 'value': 'ni', 'kind': 'pinyin'}],
                         [{'raw': 'nihao', 'value': '你好', 'kind': 'literal'}]):
            with self.subTest(segments=segments), self.assertRaises(ValueError):
                validate_segments('nihao', segments)

    def test_pinyin_edits_are_recorded_and_typed_request_keeps_full_sentence(self):
        segments = validate_segments('xisng Codex', [
            {'raw': 'xisng', 'value': 'xiang', 'kind': 'pinyin'},
            {'raw': 'Codex', 'value': 'Codex', 'kind': 'literal'}])
        self.assertEqual(segments[0]['edit_cost'], 1)
        row = {'keys': 'xisng Codex', 'context': '', 'memory': [], 'expected': 'private'}
        request = typed_request(row, segments)
        self.assertNotIn('private', request['messages'][-1]['content'])
        self.assertIn('Codex', request['messages'][-1]['content'])
        self.assertNotIn('private', proposal_request(row)['messages'][-1]['content'])


if __name__ == '__main__':
    unittest.main()
