import struct
import tempfile
import unittest
from pathlib import Path

from v2_input import V2InputGraph
from v2_vocab import Vocabulary, gguf_tokens


class V2VocabularyTests(unittest.TestCase):
    def test_byte_encoded_vocabulary_preserves_partial_utf8_and_literal_tokens(self):
        def string(value):
            data = value.encode()
            return struct.pack('<Q', len(data)) + data
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'small.gguf'
            data = b'GGUF' + struct.pack('<IQQ', 3, 0, 2)
            data += string('tokenizer.ggml.model') + struct.pack('<I', 8) + string('gpt2')
            data += string('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 3)
            data += string('viterbi') + string('ä½ł') + string('ä')
            path.write_bytes(data)
            self.assertEqual(gguf_tokens(path), [b'viterbi', '你'.encode(), b'\xe4'])

    def test_index_proposes_model_words_and_open_english_without_generation(self):
        vocab = Vocabulary(['音乐会'.encode(), '音乐'.encode(), b'viterbi', '搜索'.encode()])
        graph = V2InputGraph('yinyuehui')
        self.assertIn((0, '音乐会'), vocab.candidates(graph, graph.initial(), 16))
        graph = V2InputGraph('viterbi')
        self.assertIn((2, 'viterbi'), vocab.candidates(graph, graph.initial(), 16))
        graph = V2InputGraph('souduo')
        self.assertIn((3, '搜索'), vocab.candidates(graph, graph.initial(), 16))

    def test_unsupported_or_truncated_metadata_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.gguf'
            path.write_bytes(b'GGUF')
            with self.assertRaises(ValueError):
                gguf_tokens(path)

    def test_copy_lookahead_uses_user_boundary_and_known_suffix(self):
        vocab = Vocabulary([b'v', b'iter', b'bi', '算法'.encode()])
        graph = V2InputGraph('shishiviterbi suanfa')
        states = graph.advance(graph.initial(), '试试')
        self.assertIn('viterbi', vocab.literal_spans(graph, states))
        graph = V2InputGraph('shishiviterbisuanfa')
        states = graph.advance(graph.initial(), '试试')
        self.assertIn('viterbi', vocab.literal_spans(graph, states))

    def test_latin_candidates_keep_single_letter_and_longer_subword_paths(self):
        vocab = Vocabulary([b'v', b'vi', b'vit', '女'.encode()])
        graph = V2InputGraph('viterbi')
        options = vocab.candidates(graph, graph.initial(), 6)
        self.assertIn((0, 'v'), options)
        self.assertIn((2, 'vit'), options)

    def test_heteronym_and_corrected_word_candidates_survive_exact_short_matches(self):
        vocab = Vocabulary(['谁'.encode(), '是'.encode(), '时'.encode(),
                            '地'.encode(), '第'.encode(), '的'.encode(), '大'.encode(),
                            '电'.encode(), '电视'.encode(), '电视台'.encode()])
        graph = V2InputGraph('shwide')
        self.assertIn((0, '谁'), vocab.candidates(graph, graph.initial(), 6))
        graph = V2InputGraph('diqnshitaijiande')
        self.assertIn((9, '电视台'), vocab.candidates(graph, graph.initial(), 6))

    def test_input_expansion_requests_only_symbols_present_at_current_positions(self):
        vocab = Vocabulary([b'3', b'.', '，'.encode(), b'7', '请把'.encode()])
        graph = V2InputGraph('qingba3.14，')
        for prefix, expected in [('请把', (0, '3')), ('请把3', (1, '.')), ('请把3.14', (2, '，'))]:
            states = graph.advance(graph.initial(), prefix)
            self.assertEqual(vocab.candidates(graph, states, 1), [expected])

    def test_grouping_projects_model_tokens_without_losing_source_operations(self):
        vocab = Vocabulary(['我们'.encode(), '明天'.encode()])
        graph = V2InputGraph('women mingtina')
        endings = graph.complete(graph.advance(graph.initial(), '我们明天'), 4)
        segments = graph.segments(min(endings, key=graph.penalty))
        grouped = vocab.group_segments(segments, [0, 1])
        self.assertEqual([segment['value'] for segment in grouped], ['women', 'mingtian'])
        self.assertEqual([segment['raw'] for segment in grouped], ['women', 'mingtina'])
        self.assertEqual(sum(len(segment['operations']) for segment in grouped),
                         sum(len(segment['operations']) for segment in segments))

    def test_user_boundary_preserves_unknown_mixed_case_foreign_word_and_emoji_tail(self):
        vocab = Vocabulary(['试试'.encode(), b'Z', b'yl', b'un', b'ex'])
        for keys, prefix, literal in [('shishi Zylunex', '试试', 'Zylunex'),
                                      ('shishi Zylunex suanfa', '试试', 'Zylunex'),
                                      ('shishi 🧑🏽‍💻☕️ suanfa', '试试', '🧑🏽‍💻☕️'),
                                      ('mingtianjian mañana', '明天见', 'mañana'),
                                      ('woxiangxiuxi 🧑🏽‍💻☕️', '我想休息', '🧑🏽‍💻☕️')]:
            graph = V2InputGraph(keys)
            states = graph.advance(graph.initial(), prefix)
            self.assertIn(literal, vocab.literal_spans(graph, states))


if __name__ == '__main__':
    unittest.main()
