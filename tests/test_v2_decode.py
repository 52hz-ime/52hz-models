import unittest

from experiments.first_stage_search import key_variants
from syllables import ACCENT, SYLLABLES, accent_partners
from tests.test_structured import FakeModel
from v2_decode import Config, ForwardModel, Hypothesis, decode, enqueue, pop_best
from structured_input import Alignment
from v2_input import V2InputGraph
from v2_vocab import Vocabulary


class TokenModel(FakeModel):
    def __call__(self, path, payload):
        if path == '/tokenize' and payload.get('add_special') is False:
            remaining, prefix = payload['content'], ()
            while remaining:
                found = next(((token_id, piece) for token_id, piece, score in self.rows.get(prefix, [])
                              if isinstance(piece, str) and remaining.startswith(piece)), None)
                if found is None:
                    raise ValueError('test tokenizer has no path')
                token_id, piece = found
                prefix += (token_id,)
                remaining = remaining[len(piece):]
            self.calls.append((path, payload))
            return {'tokens': list(prefix)}
        return super().__call__(path, payload)


class V2InputTests(unittest.TestCase):
    def test_grouping_preserves_source_coordinates_and_boundary_evidence(self):
        graph = V2InputGraph('ming tian')
        states = graph.advance(graph.initial(), '明天')
        endings = graph.complete(states, 2)
        self.assertTrue(endings)
        best = min(endings, key=graph.penalty)
        segments = graph.segments(best)
        self.assertEqual([segment['raw'] for segment in segments], ['ming', 'tian'])
        self.assertEqual([(segment['start'], segment['end']) for segment in segments], [(0, 4), (5, 9)])
        self.assertEqual(graph.penalty(best), 0)

    def test_unknown_english_can_start_inside_a_pinyin_run(self):
        graph = V2InputGraph('shishiviterbisuanfa')
        states = graph.advance(graph.initial(), '试试viterbi算法')
        best = min(graph.complete(states, 6), key=graph.penalty)
        segments = graph.segments(best)
        self.assertIn({'kind': 'literal', 'value': 'viterbi'},
                      [{key: item[key] for key in ('kind', 'value')} for item in segments])
        self.assertEqual(''.join(segment['raw'] for segment in segments), graph.original)

    def test_punctuation_and_combined_emoji_are_literal(self):
        graph = V2InputGraph('nihao，🧑🏽‍💻☕️')
        self.assertTrue(graph.complete(graph.advance(graph.initial(), '你好，🧑🏽‍💻☕️'), 2))
        self.assertFalse(graph.complete(graph.advance(graph.initial(), '你好,🧑🏽‍💻☕️'), 2))
        self.assertFalse(graph.complete(graph.advance(graph.initial(), '你好。'), 2))

    def test_local_edits_preserve_alternative_readings(self):
        for keys, text in [('mingtina', '明天'), ('zengzai', '正在'), ('souduo', '搜索')]:
            graph = V2InputGraph(keys)
            self.assertTrue(graph.complete(graph.advance(graph.initial(), text), len(text)), (keys, text))

    def test_incremental_costs_equal_full_path_recomputation_after_reading_updates(self):
        for keys, text in [('woxisng changshiyixia，viterbi', '我想尝试一下，viterbi'),
                           ('yinyuehui jie shu', '音乐会结束'),
                           ('shishi Zylunex 🧑🏽‍💻', '试试Zylunex🧑🏽‍💻'),
                           ('souduo', '搜索')]:
            graph = V2InputGraph(keys)
            states = graph.initial()
            for index, char in enumerate(text, 1):
                states = graph.rescore_readings(graph.advance(states, char), text[:index])
                self.assertTrue(states, (keys, index))
                for state in states:
                    plain = Alignment(state.position, state.errors, state.cost, state.literal_tail,
                                      state.progress, state.path, state.reading_cost)
                    self.assertEqual(graph.penalty(state), graph.penalty(plain))

    def test_flat_initial_uses_the_same_accent_cost_as_vocabulary_retrieval(self):
        for keys, text, reading in [('zeng', '正', 'zheng'), ('can', '产', 'chan'), ('si', '是', 'shi'),
                                    ('tin', '天', 'tian')]:
            graph = V2InputGraph(keys)
            paths = graph.complete(graph.advance(graph.initial(), text), 1)
            best = min(paths, key=graph.penalty)
            self.assertEqual(best.errors, 1)
            self.assertEqual((best.cost, best.path[0]['operation']), key_variants(keys)[reading])

    def test_every_forward_accent_pair_agrees_with_retrieval(self):
        for typed in sorted(SYLLABLES):
            for reading in accent_partners(typed):
                with self.subTest(typed=typed, reading=reading):
                    graph = V2InputGraph(typed)
                    end, cost, operation = next(move for move in graph.moves[0][reading] if move[0] == len(typed))
                    path = graph.transition(graph.initial()[0], end, '字', reading, cost, operation)
                    self.assertEqual(key_variants(typed)[reading], (ACCENT, 'accent'))
                    self.assertEqual((path.cost, path.path[-1]['operation']), (ACCENT, 'accent'))

    def test_user_separated_foreign_group_remains_a_weighted_literal_alternative(self):
        graph = V2InputGraph('mingtianjian mañana')
        copied = graph.complete(graph.advance(graph.initial(), '明天见mañana'), 3)
        edited = graph.complete(graph.advance(graph.initial(), '明天见ñana'), 3)
        self.assertTrue(copied)
        self.assertTrue(edited)
        self.assertLess(min(map(graph.penalty, copied)), min(map(graph.penalty, edited)))

    def test_type_cost_only_applies_to_the_user_delimited_word(self):
        self.assertFalse(V2InputGraph(' qingCodexkan ').literal_evidence)
        graph = V2InputGraph(' qing  Codex kan ')
        self.assertEqual(graph.literal_evidence, set(range(4, 9)))
        self.assertEqual(graph.groups[4], 'Codex')

    def test_remaining_character_bound_rejects_only_impossible_error_counts(self):
        graph = V2InputGraph('yigehenyoucaihuaderen，')
        states = graph.advance(graph.initial(), '个人有才华的人')
        over_budget = [state for state in states if state.position == len(graph.keys) - 1 and state.errors == 3]
        self.assertTrue(over_budget)
        self.assertTrue(all(not graph.can_complete(state) for state in over_budget))
        for text in ('一个很有才华的人，', '个人有才华的人，'):
            endings = graph.complete(graph.advance(graph.initial(), text), len(text) - 1)
            self.assertEqual(bool(endings), text.startswith('一个'))
        longer = V2InputGraph('mingtianwoqushanghaikanyigehenjiubujianlepengyou')
        state = Alignment(position=0, errors=3)
        self.assertTrue(longer.can_complete(state))

    def test_queue_filters_a_prefix_that_cannot_pass_the_final_error_limit(self):
        graph = V2InputGraph('nihao，')
        state = Alignment(position=5, errors=3)
        hypothesis = Hypothesis((1,), '你好', b'', -0.1, [state], 0)
        agenda = {}
        enqueue(agenda, hypothesis, graph, Config(prune_infeasible=True))
        self.assertEqual(agenda, {})
        self.assertEqual(graph.infeasible_pruned, 1)
        unfiltered = V2InputGraph('nihao，')
        enqueue(agenda, hypothesis, unfiltered, Config())
        self.assertTrue(agenda)
        self.assertNotIn('maximum_suffix_chars', unfiltered.__dict__)

    def test_schedule_keeps_input_cost_outside_language_length_average(self):
        graph = V2InputGraph('zhemangmangrenhai')
        clean = Hypothesis((1,), '这', b'', -7.0, [Alignment(position=3)], -7.0)
        noisy = Hypothesis((2,), '茫茫', b'', -11.0, [Alignment(position=11, cost=3.3)], -17.6)
        agenda = {(3, 'pinyin'): {(1,): clean}, (11, 'pinyin'): {(2,): noisy}}
        self.assertEqual(pop_best(agenda, graph, Config()).text, '这')

    def test_position_beam_preserves_a_low_error_interpretation(self):
        graph = V2InputGraph('tai')
        agenda = {}
        for token, score, errors in [(1, -0.1, 1), (2, -0.2, 1), (3, -5.0, 0)]:
            state = Alignment(position=3, errors=errors, cost=errors)
            enqueue(agenda, Hypothesis((token,), '太', b'', score, [state], 0), graph, Config(beam=2))
        self.assertIn((3,), agenda[3, 'pinyin'])

    def test_expansion_cache_preserves_paths_through_reading_rescore(self):
        graph = V2InputGraph('women mingtian')
        states = graph.initial()
        expected = graph.advance(states, '我们明天')
        graph.begin_expansion()
        first = graph.advance(states, '我们明天')
        second = graph.advance(states, '我们明天')
        self.assertEqual(first, expected)
        self.assertIs(first, second)
        before = [dict(edge) for edge in first[0].path]
        graph.rescore_readings(first, '我们明天')
        self.assertEqual(list(first[0].path), before)
        graph.begin_expansion()
        self.assertEqual(graph.advance_cache, {})
        self.assertEqual(graph.closure_cache, {})
        self.assertEqual(graph.advance(states, '我们明天'), expected)

    def test_partial_utf8_tokens_can_be_scored_from_the_raw_distribution(self):
        def post(path, payload):
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0]}
            options = [{'id': 2, 'bytes': [65], 'logprob': -0.1}]
            if payload['n_probs'] > 2:
                options.append({'id': 1, 'bytes': [240, 159], 'logprob': -12})
            return {'completion_probabilities': [{'id': 99, 'bytes': [], 'logprob': -3, 'top_logprobs': options}]}
        model = ForwardModel(post, '', [], Config(top_k=1))
        model.token_bytes = [b'', bytes([240, 159]), b'A']
        result = model.token_scores((), [1])
        self.assertEqual(result[0]['logprob'], -12)
        self.assertEqual(model.token_scores((), [1]), result)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(len(model.distribution(())['top_logprobs']), 1)


class V2SearchTests(unittest.TestCase):
    def test_lookahead_budget_is_local_and_normal_expansion_can_continue(self):
        model = TokenModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1)]})
        forward = ForwardModel(model, '', [], Config(max_calls=16, lookahead_fraction=0.125))
        self.assertIsNone(forward.score_lookahead('明天开会'))
        self.assertEqual(forward.lookahead_units, 2)
        self.assertIsNone(forward.lookahead_limit)
        self.assertTrue(forward.distribution((1, 2)))
        self.assertEqual(forward.lookahead_skipped, 1)

    def test_batched_scores_share_a_request_and_preserve_legacy_scoring_budget(self):
        calls = []

        def post(path, payload):
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0]}
            calls.append(payload)
            selected = payload.get('score_ids', [])
            return {'raw_scores': True, 'score_cache_hit': bool(selected),
                    'completion_probabilities': [{'id': 99, 'bytes': [], 'logprob': -1,
                        'top_logprobs': [{'id': 0, 'bytes': [65], 'logprob': -0.1}],
                        'selected_logprobs': [{'id': i, 'bytes': [65 + i], 'logprob': -i} for i in selected]}]}

        model = ForwardModel(post, '', [], Config(raw_scores=True, max_calls=3))
        model.token_bytes = [b'A', b'B', b'C']
        result = model.token_scores((), [0, 1, 2])
        self.assertEqual([r['logprob'] for r in result], [-0.1, -1, -2])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]['score_ids'], [1, 2])
        self.assertEqual(model.score_units, 3)
        self.assertEqual(model.model_evaluations, 1)
        self.assertEqual(model.token_scores((), [1, 2]), result[1:])
        self.assertEqual(len(calls), 2)

    def test_targeted_scoring_preserves_unmasked_probability_and_requested_token_identity(self):
        def post(path, payload):
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0]}
            self.assertEqual(payload['n_predict'], 1)
            self.assertFalse(payload['post_sampling_probs'])
            self.assertEqual(payload['logit_bias'], [[1, 100]])
            return {'completion_probabilities': [{'id': 1, 'bytes': list('音乐会'.encode()), 'logprob': -15.9}]}
        model = ForwardModel(post, '', [], Config())
        model.token_bytes = [b'', '音乐会'.encode()]
        self.assertEqual(model.targeted_score((), 1)['logprob'], -15.9)
        self.assertEqual(len(model.calls), 1)

    def test_targeted_scoring_rejects_backend_substitution(self):
        def post(path, payload):
            if path == '/apply-template':
                return {'prompt': 'background'}
            if path == '/tokenize':
                return {'tokens': [0]}
            return {'completion_probabilities': [{'id': 2, 'bytes': [65], 'logprob': -1}]}
        model = ForwardModel(post, '', [], Config())
        model.token_bytes = [b'', b'B']
        with self.assertRaises(ValueError):
            model.targeted_score((), 1)

    def test_search_owns_decoding_and_never_uses_chat_generation(self):
        model = TokenModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1), (3, '开户', -6)]})
        result = decode(model, {'keys': 'mingtian kaihu', 'context': '项目进度'}, Config(max_calls=16))
        self.assertEqual(result['candidates'][0]['text'], '明天开会')
        self.assertTrue(all(item['canonical'] for item in result['candidates']))
        self.assertTrue(result['segments'])
        self.assertEqual(result['trace']['model_generation_calls'], 0)
        self.assertTrue(all(path in ('/apply-template', '/tokenize', '/completion') for path, payload in model.calls))
        self.assertTrue(all(payload['n_predict'] == 1 for path, payload in model.calls if path == '/completion'))

    def test_completion_preserves_open_word_tokens(self):
        model = TokenModel({(): [(1, '试试', -0.1)], (1,): [(2, 'v', -0.1)],
                           (1, 2): [(3, 'iter', -0.1)], (1, 2, 3): [(4, 'bi', -0.1)]})
        result = decode(model, {'keys': 'shishiviterbi'}, Config(beam=2, max_calls=16))
        self.assertEqual(result['candidates'][0]['text'], '试试viterbi')
        self.assertIn('viterbi', [item['value'] for item in result['segments']])

    def test_budget_exhaustion_has_explicit_result(self):
        result = decode(FakeModel({(): [(1, '明天', -0.1)]}), {'keys': 'mingtiankaihui'}, Config(max_calls=1))
        self.assertTrue(result['trace']['limited'])
        self.assertEqual(result['candidates'], [])
        self.assertEqual(result['trace']['search_stop'], 'forward_budget')
        self.assertEqual(result['trace']['completed_before_rescore'], 0)
        self.assertFalse(result['trace']['rescore_budget_hit'])

    def test_completed_frontier_is_scored_after_step_budget_is_reached(self):
        model = TokenModel({(): [(1, '明天', -0.1)], (1,): [(2, '开会', -0.1)]})
        result = decode(model, {'keys': 'mingtiankaihui'}, Config(max_calls=16, max_steps=2))
        self.assertEqual(result['candidates'][0]['text'], '明天开会')
        self.assertTrue(result['candidates'][0]['canonical'])
        self.assertEqual(result['trace']['search_stop'], 'step_budget')
        self.assertGreater(result['trace']['recovered_completions'], 0)

    def test_a_required_digit_outside_top_k_can_complete_the_sentence(self):
        model = TokenModel({(): [(1, '请把', -0.3)], (1,): [(2, '我', -0.1), (3, '3', -20.0)]})

        def post(path, payload):
            if 'logit_bias' in payload:
                self.assertEqual(payload['prompt'], [0, 1])
                self.assertEqual(payload['logit_bias'], [[3, 100]])
                return {'completion_probabilities': [{'id': 3, 'bytes': [51], 'logprob': -20.0}]}
            return model(path, payload)

        vocab = Vocabulary([b'', '请把'.encode(), '我'.encode(), b'3'])
        result = decode(post, {'keys': 'qingba3'}, Config(top_k=1), vocabulary=vocab)
        self.assertEqual(result['candidates'][0]['text'], '请把3')
        self.assertAlmostEqual(result['candidates'][0]['lm_score'], -20.3)
        self.assertEqual(result['segments'][-1]['kind'], 'literal')

    def test_bad_budgets_and_empty_input_are_rejected(self):
        for config in ({'beam': 0}, {'errors': -1}, {'input_weight': float('nan')}, {'prune_infeasible': 1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                Config(**config)
        with self.assertRaises(ValueError):
            decode(FakeModel({}), {'keys': '  '})


if __name__ == '__main__':
    unittest.main()
