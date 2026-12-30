import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from infer import predict
from structured_input import Alignment, InputGraph, ReadingLexicon, constraints_for, readings_for
from structured_search import Hypothesis, LanguageModel, Settings, decoded_piece, enqueue, extensions, search, structured, take_hypothesis


USER_SEARCH_CASE = next(json.loads(line) for line in
                        (Path(__file__).parent / 'fixtures' / 'ime_cases.jsonl').read_text(encoding='utf-8').splitlines()
                        if json.loads(line)['id'] == '015')


class FakeModel:
    """Raw probabilities whose tokenization and background are controlled by the test."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def __call__(self, path, payload):
        self.calls.append((path, payload))
        if path == '/apply-template':
            return {'prompt': 'background'}
        if path == '/tokenize':
            return {'tokens': [0]}
        if path == '/v1/chat/completions':
            return {'choices': [{'message': {'content': '你好'}}]}
        prefix = tuple(payload['prompt'][1:])
        if payload['n_predict'] > 1:
            text = json.loads(payload['grammar'].split(' ::= ', 1)[1])
            tokens = []
            remaining = text
            while remaining:
                choice = next(((number, piece, score) for number, piece, score in self.rows.get(prefix, [])
                               if isinstance(piece, str) and remaining.startswith(piece)), None)
                if choice is None:
                    choice = (1000 + ord(remaining[0]), remaining[0], -10.0)
                number, piece, score = choice
                tokens.append({'id': number, 'bytes': list(piece.encode()), 'logprob': score})
                remaining = remaining[len(piece):]
                prefix += (number,)
            tokens.append({'id': 99, 'bytes': [], 'logprob': -0.1})
            return {'content': text, 'stop_type': 'eos', 'completion_probabilities': tokens}
        rows = self.rows.get(prefix, [(99, b'', -0.1)])[:payload['n_probs']]
        alternatives = [{'id': number, 'bytes': list(piece if isinstance(piece, bytes) else piece.encode()), 'logprob': score}
                        for number, piece, score in rows]
        return {'completion_probabilities': [{'id': 99, 'bytes': [], 'logprob': -0.1, 'top_logprobs': alternatives}]}


class InputGraphTests(unittest.TestCase):
    def completed(self, keys, text, **kwargs):
        graph = InputGraph(keys, **kwargs)
        return graph.complete(graph.advance(graph.initial(), text), len(text))

    def test_valid_pinyin_retains_a_missing_key_explanation(self):
        self.assertEqual(min(item.cost for item in self.completed('mingtiankaihu', '明天开户')), 0)
        self.assertEqual(min(item.cost for item in self.completed('mingtiankaihu', '明天开会')), 1)

    def test_user_confirmed_joint_search_sentence_is_reachable_with_two_errors(self):
        case = USER_SEARCH_CASE
        matches = self.completed(case['request']['keys'], case['expected']['text'])
        self.assertTrue(matches)
        best = min(matches, key=lambda item: item.cost)
        self.assertEqual(best.errors, 2)
        self.assertAlmostEqual(best.cost, 2.3)
        changed = [edge for edge in best.path if edge['cost']]
        self.assertEqual([(edge['start'], edge['end'], edge['text'], edge['reading'], edge['operation'])
                          for edge in changed], [(20, 23, '索', 'suo', 'neighbor'), (34, 38, '好', 'hao', 'extra')])
        self.assertEqual([case['request']['keys'][edge['start']:edge['end']] for edge in changed], ['duo', 'ahao'])

    def test_truncated_final_syllable_uses_the_same_graph_as_actual_search(self):
        matches = self.completed('mingtiank', '明天开')
        self.assertTrue(matches)
        self.assertEqual(min(matches, key=lambda item: item.cost).path[-1]['operation'], 'truncate')
        self.assertIn('kai', dict((reading, cost) for reading, cost, _ in readings_for('k', True)))
        self.assertNotIn('kai', dict((reading, cost) for reading, cost, _ in readings_for('k', False)))

    def test_different_device_error_types_have_different_costs(self):
        matches = {reading: (cost, operation) for reading, cost, operation in readings_for('xisng', False)}
        self.assertEqual(matches['xiang'][1], 'neighbor')
        self.assertEqual(dict((reading, operation) for reading, _, operation in readings_for('tina', False))['tian'], 'swap')
        self.assertEqual(dict((reading, operation) for reading, _, operation in readings_for('shang', False))['shan'], 'accent')

    def test_literal_paths_preserve_case_digits_and_punctuation(self):
        self.assertTrue(self.completed('woaiiPhone15!', '我爱iPhone15!'))
        self.assertTrue(self.completed('woairap', '我爱rap', context='rap 音乐'))
        self.assertFalse(self.completed('nihao', 'nihao'))
        self.assertFalse(self.completed('nihao!', '你好！'))

    def test_skipped_keys_and_error_budget_are_explicit(self):
        matches = self.completed('nihaoz', '你好')
        self.assertTrue(matches)
        self.assertEqual(min(state.errors for state in matches), 1)
        self.assertFalse(self.completed('nihaozzz', '你好', max_errors=4))

    def test_positional_locks_distinguish_repeated_input(self):
        fields = {'keys': 'lixinlixin', 'selected_spans': [{'start': 5, 'end': 10, 'text': '李鑫'}]}
        locks = constraints_for(fields)
        self.assertTrue(self.completed(fields['keys'], '李欣李鑫', locks=locks))
        self.assertFalse(self.completed(fields['keys'], '李鑫李欣', locks=locks))
        with self.assertRaisesRegex(ValueError, 'selected_spans'):
            constraints_for({'keys': 'lixinlixin', 'selected': {'lixin': '李欣'}})

    def test_unique_legacy_locks_stay_usable(self):
        fields = {'keys': 'mingtiankaihu', 'selected': {'kaihu': '开会'}}
        self.assertTrue(self.completed(fields['keys'], '明天开会', locks=constraints_for(fields)))
        self.assertFalse(self.completed(fields['keys'], '明天开户', locks=constraints_for(fields)))

    def test_malformed_spans_report_a_validation_error(self):
        for locks in ([{}], [{'start': '0', 'end': 3, 'text': '你'}], ['bad'], None):
            with self.subTest(locks=locks), self.assertRaises(ValueError):
                constraints_for({'keys': 'nihao', 'selected_spans': locks})

    def test_partial_tokens_must_start_a_character_reachable_from_the_input(self):
        graph = InputGraph('mingtian')
        self.assertFalse(graph.accepts_partial(graph.initial(), bytes([240, 159])))
        self.assertTrue(graph.accepts_partial(graph.initial(), '明'.encode()[:1]))

    def test_rare_character_reading_has_a_prior_penalty(self):
        graph = InputGraph('lianhe')
        rare = graph.rescore_readings(graph.advance(graph.initial(), '零和'), '零和')
        common = graph.rescore_readings(graph.advance(graph.initial(), '联合'), '联合')
        self.assertGreater(min(state.cost + state.reading_cost for state in rare),
                           min(state.cost + state.reading_cost for state in common))

    def test_phrase_suffix_updates_an_earlier_polyphonic_reading(self):
        graph = InputGraph('yinle')
        states = graph.rescore_readings(graph.advance(graph.initial(), '音'), '音')
        states = graph.rescore_readings(graph.advance(states, '乐'), '音乐')
        complete = graph.complete(states, 2)
        self.assertTrue(complete)
        self.assertGreater(min(state.reading_cost for state in complete), 0)
        proper = InputGraph('yinyue')
        states = proper.rescore_readings(proper.advance(proper.initial(), '音乐'), '音乐')
        self.assertEqual(min(state.reading_cost for state in proper.complete(states, 2)), 0)

    def test_word_candidates_allow_neighbor_errors_and_keep_character_fallback(self):
        lexicon = ReadingLexicon([{'word': '搜索', 'keys': 'sousuo', 'count': 100}])
        graph = InputGraph('souduo', lexicon=lexicon)
        self.assertIn('搜索', graph.word_options(0))
        self.assertTrue(graph.complete(graph.advance(graph.initial(), '搜索'), 2))
        self.assertTrue(graph.advance(graph.initial(), '搜'))


class StructuredSearchTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, IME_LEXICON='', IME_STRUCTURED_WORDS='0')
        environment.start()
        self.addCleanup(environment.stop)

    def test_each_input_position_retains_its_own_beam(self):
        graph = InputGraph('mingtian')
        agenda, events = {}, []
        for token, text in [(1, '明'), (2, '明天')]:
            states = graph.advance(graph.initial(), text)
            enqueue(agenda, Hypothesis((token,), text, b'', -0.1, states, 0), graph, Settings(beam=1), events)
        self.assertTrue(any(item.text == '明' for item in agenda[4]))
        self.assertTrue(any(item.text == '明天' for item in agenda[8]))

    def test_token_prefix_is_expanded_once_with_all_retained_input_positions(self):
        graph = InputGraph('mingtian')
        agenda, events = {}, []
        states = graph.advance(graph.initial(), '明')
        enqueue(agenda, Hypothesis((1,), '明', b'', -0.1, states, 0), graph, Settings(), events)
        positions = set(agenda)
        self.assertGreater(len(positions), 1)
        hypothesis = take_hypothesis(agenda, graph, Settings())
        self.assertEqual({state.position for state in hypothesis.alignments}, positions)
        self.assertEqual(agenda, {})

    def test_best_first_expansion_accounts_for_input_cost_and_can_advance_a_long_prefix(self):
        graph = InputGraph('mingtian')
        agenda = {2: [Hypothesis((1,), '名', b'', -0.1, [Alignment(position=2, cost=2)], -4.1)],
                  8: [Hypothesis((2,), '明天', b'', -0.5, [Alignment(position=8)], -0.5)]}
        hypothesis = take_hypothesis(agenda, graph, Settings())
        self.assertEqual(hypothesis.text, '明天')
        self.assertEqual(set(agenda), {2})

    def test_small_call_budget_reaches_the_best_long_prefix_before_shorter_distractors(self):
        model = FakeModel({(): [(1, '明天', -0.1), (2, '名', -0.4)],
                           (1,): [(3, '开会', -0.1)]})
        candidates, trace = search(model, {'keys': 'mingtiankaihui'}, Settings(max_calls=3, words=0))
        self.assertEqual(candidates[0]['text'], '明天开会')
        self.assertLessEqual(trace['model_calls'], 3)

    def test_extensions_use_the_cost_at_each_input_position_before_beam_pruning(self):
        graph = InputGraph('nihao')
        states = {'你': [Alignment(position=2), Alignment(position=3, cost=2)],
                  '好': [Alignment(position=3)]}
        model = FakeModel({(): [(1, '你', -0.1), (2, '好', -1.0)]})
        with patch.object(graph, 'advance', side_effect=lambda previous, text: states[text]), \
                patch.object(graph, 'rescore_readings', side_effect=lambda matches, text: matches):
            options = extensions(LanguageModel(model, {'keys': 'nihao'}, Settings()),
                                 graph, Hypothesis((), '', b'', 0, graph.initial(), 0), Settings(beam=1))
        agenda, events = {}, []
        for branch in options:
            enqueue(agenda, branch, graph, Settings(beam=1), events)
        self.assertEqual(agenda[2][0].text, '你')
        self.assertEqual(agenda[3][0].text, '好')

    def test_complete_proposal_is_scored_and_survives_budget_exhaustion(self):
        model = FakeModel({(): [(1, '你好', -0.1)]})
        candidates, trace = search(model, {'keys': 'nihao'}, Settings(max_calls=1, words=0),
                                   propose=lambda fields: {'candidates': ['你好']})
        self.assertEqual(candidates[0]['text'], '你好')
        self.assertEqual(candidates[0]['source'], 'hint')
        self.assertTrue(trace['proposal']['accepted'])
        self.assertTrue(trace['limited'])

    def test_unreachable_proposal_is_rejected(self):
        model = FakeModel({(): [(1, '你好', -0.1)]})
        candidates, trace = search(model, {'keys': 'nihao'}, Settings(words=0),
                                   propose=lambda fields: {'candidates': ['完全无关的长句']})
        self.assertEqual(candidates[0]['text'], '你好')
        self.assertFalse(trace['proposal']['accepted'])

    def test_overgenerated_character_in_proposal_is_repaired_through_input_graph(self):
        model = FakeModel({(): [(1, '你好', -0.1)]})
        candidates, trace = search(model, {'keys': 'nihao'}, Settings(max_calls=1, words=0),
                                   propose=lambda fields: {'candidates': ['你好多']})
        self.assertEqual(candidates[0]['text'], '你好')
        self.assertFalse(trace['proposal']['reachable'])
        self.assertIn('你好', trace['proposal']['repairs'])
        self.assertTrue(trace['proposal']['accepted'])

    def test_reported_long_input_repairs_overgeneration_without_algorithm_context(self):
        for context in ('', '项目进度还没对齐，得把大家叫到一起。'):
            with self.subTest(context=context):
                model = FakeModel({})
                fields = {**USER_SEARCH_CASE['request'], 'context': context}
                candidates, trace = search(model, fields, Settings(max_calls=4, words=0),
                    propose=lambda fields: {'candidates': ['我来试试联合搜索多算法好不好用']})
                self.assertIn(USER_SEARCH_CASE['expected']['text'], [item['text'] for item in candidates])
                self.assertIn(USER_SEARCH_CASE['expected']['text'], trace['proposal']['repairs'])
    def test_user_confirmed_sentence_survives_search_with_controlled_model_probabilities(self):
        pieces = ['我来', '试试', '联合', '搜索', '算法', '好不好用']
        rows, prefix = {}, ()
        for number, piece in enumerate(pieces, 1):
            rows[prefix] = [(number, piece, -0.1)]
            prefix += (number,)
        model = FakeModel(rows)
        candidates, trace = search(model, USER_SEARCH_CASE['request'], Settings())
        self.assertEqual(candidates[0]['text'], USER_SEARCH_CASE['expected']['text'])
        self.assertEqual(candidates[0]['errors'], 2)
        self.assertFalse(trace['limited'])

    def test_context_probability_can_outweigh_a_missing_key(self):
        model = FakeModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1), (3, '开户', -6.0)]})
        candidates, trace = search(model, {'keys': 'mingtiankaihu', 'context': '项目进度'}, Settings())
        self.assertEqual([item['text'] for item in candidates], ['明天开会', '明天开户'])
        self.assertEqual(candidates[0]['input_cost'], 1)
        background = model.calls[0][1]['messages']
        self.assertIn('mingtiankaihu', background[-1]['content'])
        self.assertFalse(trace['limited'])

    def test_search_widens_top_k_to_find_a_low_ranked_valid_token(self):
        model = FakeModel({(): [(1, '不相关', -0.1), (2, '你好', -2.0), (3, '拟好', -3.0)]})
        candidates, _ = search(model, {'keys': 'nihao'}, Settings(probabilities=1))
        self.assertEqual(candidates[0]['text'], '你好')
        counts = [payload['n_probs'] for path, payload in model.calls if path == '/completion']
        self.assertIn(4, counts)

    def test_partial_utf8_tokens_survive_until_the_character_is_complete(self):
        data = '你'.encode()
        model = FakeModel({(): [(1, data[:1], -0.1)], (1,): [(2, data[1:], -0.1)]})
        candidates, _ = search(model, {'keys': 'ni'}, Settings())
        self.assertEqual(candidates[0]['text'], '你')
        self.assertEqual(decoded_piece(b'', bytes([255])), None)

    def test_token_prefix_is_kept_as_ids_and_duplicate_text_keeps_the_best_path(self):
        model = FakeModel({(): [(1, '你好', -0.2), (2, '你', -0.5)], (2,): [(3, '好', -0.5)]})
        candidates, _ = search(model, {'keys': 'nihao'}, Settings())
        self.assertEqual(candidates[0]['tokens'], [1])
        self.assertEqual(len([item for item in candidates if item['text'] == '你好']), 1)

    def test_progress_pruning_retains_a_long_token_against_a_short_prefix(self):
        model = FakeModel({(): [(1, '明', -0.1), (2, '明天', -0.2)],
                           (1,): [(3, '天', -0.1)], (2,): [(4, '开会', -0.1)]})
        candidates, _ = search(model, {'keys': 'mingtiankaihu'}, Settings(beam=2))
        self.assertIn('明天开会', [item['text'] for item in candidates])

    def test_budget_exhaustion_reports_an_incomplete_search(self):
        model = FakeModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1)]})
        candidates, trace = search(model, {'keys': 'mingtiankaihu'}, Settings(max_calls=1))
        self.assertEqual(candidates, [])
        self.assertTrue(trace['limited'])

    def test_more_options_are_derived_from_alignment(self):
        model = FakeModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1), (3, '开户', -6.0)]})
        reply = structured(model, {'keys': 'mingtiankaihu', 'focus': 'kaihu',
                                   'selected': {'kaihu': '开会'}}, ('ask',))
        self.assertEqual(reply['action'], 'ask')
        self.assertEqual(reply['options'], ['开会', '开户'])

    def test_normal_inference_entrypoint_uses_structured_search_for_preview_and_commit(self):
        for event, action in [('type', 'preview'), ('space', 'commit')]:
            model = FakeModel({(): [(1, '你好', -0.1)]})
            def response(request, timeout):
                path = request.full_url.replace('http://localhost', '')
                return io.BytesIO(json.dumps(model(path, json.loads(request.data))).encode())
            with patch.dict(os.environ, IME_DECODER='structured'), patch('infer.urlopen', side_effect=response):
                reply = predict('http://localhost', {'id': 'case', 'keys': 'nihao', 'event': event})
            self.assertEqual(reply['id'], 'case')
            self.assertEqual(reply['action'], action)
            self.assertEqual(reply['candidates'][0], '你好')


if __name__ == '__main__':
    unittest.main()
