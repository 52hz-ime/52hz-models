import json
import unittest

from experiments.first_stage_search import Lexicon, choose_request, key_variants, search


class FirstStageSearchTests(unittest.TestCase):
    def test_explicit_error_operations_include_legal_accent_and_word_internal_edits(self):
        self.assertEqual(key_variants('mingtina')['mingtian'][1], 'swap')
        self.assertEqual(key_variants('zengzai')['zhengzai'][1], 'accent')
        self.assertEqual(key_variants('souduo')['sousuo'][1], 'neighbor')
        self.assertEqual(key_variants('ahao')['hao'][1], 'extra')

    def test_syllable_blocks_are_kept_in_input_order(self):
        self.assertNotIn('rufa', key_variants('faru'))
        self.assertNotIn('shurufa', key_variants('shufaru'))
        self.assertFalse(any(operation == 'syllable_swap'
                             for cost, operation in key_variants('shufaru').values()))
        self.assertEqual(key_variants('mingtina')['mingtian'][1], 'swap')

    def test_source_coverage_and_unknown_path_exist_even_without_a_lexicon(self):
        keys = 'zylunex🧑🏽‍💻'
        candidates = search(keys, Lexicon([]), beam=4)
        self.assertTrue(candidates)
        self.assertEqual(candidates[-1]['spelling'], keys)
        for candidate in candidates:
            self.assertEqual(''.join(segment['raw'] for segment in candidate['segments']), keys)
            self.assertTrue(all(segment['start'] < segment['end'] for segment in candidate['segments']))

    def test_dictionary_weight_can_propose_corrected_phrases(self):
        lexicon = Lexicon([{'word': '明天', 'keys': 'mingtian', 'count': 10000},
                           {'word': '再见', 'keys': 'zaijian', 'count': 10000},
                           {'word': '我们', 'keys': 'women', 'count': 10000}])
        candidates = search('womenmingtinazaijian', lexicon, beam=16)
        self.assertIn('womenmingtianzaijian', [candidate['spelling'] for candidate in candidates])
        correct = next(candidate for candidate in candidates if candidate['spelling'] == 'womenmingtianzaijian')
        self.assertEqual(correct['errors'], 1)

    def test_selector_receives_candidates_and_available_background_without_target(self):
        candidates = search('nihao', Lexicon([]), beam=2)
        row = {'keys': 'nihao', 'context': '', 'memory': [], 'expected': '你好'}
        request = choose_request(row, candidates)
        content = json.loads(request['messages'][-1]['content'])
        self.assertNotIn('expected', content)
        self.assertEqual(content['keys'], 'nihao')

    def test_available_terms_and_literal_hints_are_candidates_without_rewriting(self):
        lexicon = Lexicon([{'word': '试试', 'keys': 'shishi', 'count': 10000},
                           {'word': '算法', 'keys': 'suanfa', 'count': 10000}])
        candidates = search('shishiviterbisuanfa', lexicon, literal_hints=['viterbi'], beam=16)
        self.assertTrue(any(any(segment['value'] == 'viterbi' and segment['kind'] == 'literal'
                                for segment in candidate['segments']) for candidate in candidates))
        candidates = search('shishiZylunex', lexicon, context='试用 Zylunex', beam=16)
        self.assertTrue(any(any(segment['value'] == 'Zylunex' and segment['kind'] == 'literal'
                                for segment in candidate['segments']) for candidate in candidates))


if __name__ == '__main__':
    unittest.main()
