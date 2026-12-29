"""Check the consistency of the open-ended first-stage reference annotations."""

import json
import unittest
from pathlib import Path

from pinyin import to_keys


FIXTURES = Path(__file__).parent / 'fixtures'
DATASET = FIXTURES / 'first_stage_v1'


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class FirstStageCaseTests(unittest.TestCase):
    def setUp(self):
        self.inputs = rows(DATASET / 'inputs.jsonl')
        self.annotations = rows(DATASET / 'annotations.jsonl')

    def test_inputs_contain_only_available_information_and_cover_all_base_cases(self):
        expected_ids = {row['id'] for row in rows(FIXTURES / 'algorithm_cases_v1.jsonl')}
        input_ids = [row['id'] for row in self.inputs]
        annotation_ids = [row['id'] for row in self.annotations]
        self.assertEqual(len(input_ids), 24)
        self.assertEqual(len(set(input_ids)), len(input_ids))
        self.assertEqual(input_ids, annotation_ids)
        self.assertEqual({row['base_id'] for row in self.annotations}, expected_ids)
        for row in self.inputs:
            with self.subTest(case=row['id']):
                self.assertEqual(set(row), {'id', 'keys', 'context', 'memory'})
                self.assertIsInstance(row['keys'], str)
                self.assertTrue(row['keys'])
                self.assertIsInstance(row['context'], str)
                self.assertIsInstance(row['memory'], list)
                self.assertTrue(all(isinstance(item, str) for item in row['memory']))

    def test_original_inputs_and_expected_behaviors_follow_the_base_cases(self):
        bases = {row['id']: row for row in rows(FIXTURES / 'algorithm_cases_v1.jsonl')}
        inputs = {row['id']: row for row in self.inputs}
        for annotation in self.annotations:
            base = bases[annotation['base_id']]
            with self.subTest(case=annotation['id']):
                self.assertEqual(annotation['expected'], base['expected'])
                self.assertEqual(annotation['annotation_status'], 'assistant_draft')
                if annotation['input_variant'] == 'original':
                    for field in ('keys', 'context', 'memory'):
                        self.assertEqual(inputs[annotation['id']][field], base['request'][field])

    def test_reference_segmentations_and_syllable_controls_preserve_each_reading(self):
        for annotation in self.annotations:
            for reading in annotation['reference_readings']:
                with self.subTest(case=annotation['id'], reading=reading['id']):
                    reference = reading['reference_keys']
                    self.assertEqual(reference, to_keys(reading['text']))
                    examples = reading['segmentations']
                    self.assertTrue(examples)
                    self.assertEqual(len({example['id'] for example in examples}), len(examples))
                    for tokens in [example['tokens'] for example in examples] + [reading['syllable_control']]:
                        self.assertTrue(all(isinstance(token, str) and token for token in tokens))
                        self.assertEqual(''.join(tokens), reference)
                        for span in annotation['literal_spans']:
                            self.assertIn(span['text'], tokens)
                    if annotation['expected']['action'] == 'commit':
                        self.assertEqual(reading['text'], annotation['expected']['text'])

    def test_noise_annotations_reproduce_the_observed_letters(self):
        inputs = {row['id']: row for row in self.inputs}
        for annotation in self.annotations:
            for reading in annotation['reference_readings']:
                with self.subTest(case=annotation['id'], reading=reading['id']):
                    reference = reading['reference_keys']
                    end = 0
                    for operation in sorted(reading['noise_ops'], key=lambda item: item['start']):
                        self.assertLessEqual(end, operation['start'])
                        self.assertLess(operation['start'], operation['end'])
                        self.assertEqual(reference[operation['start']:operation['end']], operation['reference'])
                        end = operation['end']
                    observed = reference
                    for operation in sorted(reading['noise_ops'], key=lambda item: item['start'], reverse=True):
                        observed = observed[:operation['start']] + operation['typed'] + observed[operation['end']:]
                    self.assertEqual(observed, inputs[annotation['id']]['keys'].replace(' ', ''))

    def test_literal_spans_refer_to_exact_raw_input_positions(self):
        inputs = {row['id']: row for row in self.inputs}
        for annotation in self.annotations:
            keys = inputs[annotation['id']]['keys']
            end = 0
            for span in annotation['literal_spans']:
                with self.subTest(case=annotation['id'], span=span):
                    self.assertLessEqual(end, span['start'])
                    self.assertLess(span['start'], span['end'])
                    self.assertEqual(keys[span['start']:span['end']], span['text'])
                    end = span['end']

    def test_ambiguity_and_grouping_controls_remain_explicit(self):
        ambiguous = next(row for row in self.annotations if row['id'] == 'algorithm-018')
        self.assertEqual({reading['text'] for reading in ambiguous['reference_readings']}, {'明天开户', '明天开会'})
        group = [row for row in self.annotations if row['base_id'] == 'algorithm-021']
        self.assertEqual({row['input_variant'] for row in group}, {'original', 'grouped', 'joined', 'neighbor'})
        self.assertEqual(len(group), 4)

    def test_syllable_reordering_is_marked_outside_the_current_scope(self):
        base = next(row for row in rows(FIXTURES / 'algorithm_cases_v1.jsonl') if row['id'] == 'algorithm-012')
        annotation = next(row for row in self.annotations if row['id'] == 'algorithm-012')
        self.assertEqual(base['scope'], annotation['scope'])
        self.assertEqual(annotation['scope']['status'], 'out_of_scope')


if __name__ == '__main__':
    unittest.main()
