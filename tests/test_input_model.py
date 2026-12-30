import unittest

from experiments.v3_metrics import correction_spans, reachable
from input_model import InputModel
from tests.test_v2_decode import TokenModel
from v2_decode import Config, Hypothesis, decode, priority
from v2_input import V2InputGraph
from v2_vocab import Vocabulary


def channel():
    return InputModel({'version': 'im-v1', 'operations': {'exact': 2000, 'neighbor': 25, 'extra': 5},
                       'counts': {'dian': {'dian': 1000, 'diqn': 25}, 'shei': {'shei': 1000, 'sheei': 5}}})


class InputModelTests(unittest.TestCase):
    def test_observed_confusions_and_unseen_neighbors_use_different_odds(self):
        model = channel()
        self.assertEqual(model.edit_cost('shei', 'shei', 'exact'), 0)
        seen = model.edit_cost('dian', 'diqn', 'neighbor')
        unseen = model.edit_cost('dian', 'disn', 'neighbor')
        self.assertGreater(seen, 0)
        self.assertLess(seen, unseen)
        self.assertLess(unseen, model.edit_cost('dian', 'dixn', 'substitute'))

    def test_recall_only_preserves_v2_costs_and_works_with_shared_vocabulary(self):
        vocab = Vocabulary(['谁'.encode(), '电'.encode(), '丢'.encode(), '地'.encode()])
        for raw, expected in [('shwi', '谁'), ('diqn', '电')]:
            graph = V2InputGraph(raw)
            before = graph.advance(graph.initial(), expected)
            graph.use_input_model(channel(), True, 0)
            self.assertEqual(before, graph.advance(graph.initial(), expected))
            self.assertEqual(vocab.candidates(graph, graph.initial(), 1)[0][1], expected)

    def test_channel_scores_skips_and_preserves_literal_paths(self):
        model = channel()
        graph = V2InputGraph('diqn 🧑🏽‍💻')
        graph.use_input_model(model, False, 0.4)
        states = graph.complete(graph.advance(graph.initial(), '电🧑🏽‍💻'), 1)
        best = min(states, key=graph.penalty)
        self.assertEqual(best.errors, 1)
        self.assertAlmostEqual(best.cost, 0.4 * model.edit_cost('dian', 'diqn', 'neighbor'))
        skipped = next(state for state in graph.closure(graph.initial()) if state.position == 1)
        self.assertEqual(skipped.cost, 0.4 * model.skip_cost)

    def test_decoder_uses_channel_in_final_score(self):
        post = TokenModel({(): [(1, '电', -0.1)]})
        config = Config(im_scale=0.4)
        with self.assertRaises(ValueError):
            decode(post, {'keys': 'diqn'}, config)
        model = channel()
        result = decode(post, {'keys': 'diqn'}, config, input_model=model)
        best = result['candidates'][0]
        self.assertAlmostEqual(best['score'], best['lm_score'] + best['eos_score']
                               - 0.8 * model.edit_cost('dian', 'diqn', 'neighbor'))
        self.assertEqual(result['trace']['model_generation_calls'], 0)

    def test_future_edits_change_only_scheduling(self):
        graph = V2InputGraph('dian diqn')
        graph.use_input_model(channel(), True, 0.4)
        states = [s for s in graph.advance(graph.initial(), '电') if s.position == 4 and not s.errors]
        prefix = Hypothesis((1,), '电', b'', -2.0, states, -2.0)
        with_suffix = priority(prefix, graph, Config(im_recall=True, im_scale=0.4))
        without_suffix = priority(prefix, graph, Config(im_scale=0.4))
        self.assertLess(with_suffix, without_suffix)
        self.assertEqual(graph.remaining_edits[-1], 0)
        self.assertEqual(graph.penalty(states[0]), 0)

    def test_rare_edit_has_bounded_scheduling_cost_but_full_channel_penalty(self):
        graph = V2InputGraph('shwi')
        graph.use_input_model(channel(), True, 0.6)
        states = graph.complete(graph.advance(graph.initial(), '谁'), 1)
        prefix = Hypothesis((1,), '谁', b'', -2.0, states, -2.0)
        value, position = priority(prefix, graph, Config(im_recall=True, im_scale=0.6))
        self.assertEqual(position, 4)
        self.assertAlmostEqual(value, -2 / 4 - 0.25 * 2 * 1.2)
        self.assertGreater(min(map(graph.penalty, states)), 1.2)

    def test_schedule_distinguishes_neighbor_accent_and_distant_substitution(self):
        for raw, text, cap in [('diqn', '电', 1.2), ('zeng', '正', 0.6), ('ce', '热', 2.4)]:
            graph = V2InputGraph(raw)
            graph.use_input_model(channel(), True, 0.58)
            states = graph.complete(graph.advance(graph.initial(), text), 1)
            best = min(states, key=graph.penalty)
            self.assertEqual(best.scheduled_edits, cap)
            self.assertGreater(best.cost, cap)

    def test_disabled_model_keeps_the_v2_search_path(self):
        row = {'keys': 'diqn'}
        config = Config()
        results = [decode(TokenModel({(): [(1, '电', -0.1)]}), row, config, input_model=model)
                   for model in (None, channel())]
        self.assertEqual(results[0]['candidates'], results[1]['candidates'])
        self.assertEqual(results[0]['trace']['events'], results[1]['trace']['events'])
        self.assertIsNone(results[1]['trace']['im_proposals'])

    def test_metrics_adjust_later_spans_after_insert_and_exclude_boundary_swap(self):
        reference = {'syllable_control': ['ming', 'tian', 'jian', 'dian'], 'noise_ops': [
            {'start': 3, 'end': 5, 'reference': 'gt', 'typed': 'tg'},
            {'start': 8, 'end': 9, 'reference': 'j', 'typed': 'jj'},
            {'start': 14, 'end': 15, 'reference': 'a', 'typed': 'q'}]}
        self.assertEqual(list(correction_spans(reference)), [(8, 13, 'jian'), (13, 17, 'dian')])
        candidate = {'segments': [{'kind': 'pinyin', 'value': 'dianshitai'}]}
        self.assertTrue(reachable(candidate, '电视台'))
        self.assertFalse(reachable(candidate, '电视机'))
