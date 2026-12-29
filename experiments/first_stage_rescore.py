"""Rescore saved sentence pools along canonical tokenizer paths."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_feedback import SCORE_SYSTEM
from experiments.first_stage_probe import DATASET, diagnose, output_literals, post, read_rows, successful, summary


class CanonicalScorer:
    def __init__(self, endpoint, row, calls, initial_top_k=256, max_top_k=16384, messages=None):
        self.endpoint = endpoint
        self.calls = calls
        self.initial_top_k = initial_top_k
        self.max_top_k = max_top_k
        self.distributions = {}
        if messages is None:
            messages = [{'role': 'system', 'content': SCORE_SYSTEM},
                        {'role': 'user', 'content': json.dumps({key: row[key] for key in ('keys', 'context', 'memory')}, ensure_ascii=False)}]
        formatted = post(endpoint, '/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        self.prompt = post(endpoint, '/tokenize', {'content': formatted['prompt'], 'add_special': True, 'parse_special': True})['tokens']

    def distribution(self, prefix, count):
        previous = self.distributions.get(prefix)
        if previous and previous[0] >= count:
            return previous[1]
        payload = {'prompt': self.prompt + list(prefix), 'n_predict': 1, 'n_probs': count,
                   'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
                   'samplers': [], 'repeat_penalty': 1.0, 'grammar': 'root ::= ""'}
        started = perf_counter()
        packet = post(self.endpoint, '/completion', payload)
        rows = packet.get('completion_probabilities', [])
        if (len(rows) != 1 or rows[0].get('bytes') or
                not math.isfinite(rows[0].get('logprob', float('nan'))) or rows[0]['logprob'] > 0):
            raise ValueError('invalid unmasked token distribution')
        row = rows[0]
        self.distributions[prefix] = count, row
        self.calls.append({'prefix': list(prefix), 'n_probs': count,
                           'ms': round((perf_counter() - started) * 1000)})
        return row

    def score(self, text):
        tokens = post(self.endpoint, '/tokenize', {'content': text, 'add_special': False, 'parse_special': False})['tokens']
        prefix, logprobs = (), []
        for token_id in tokens:
            count = self.initial_top_k
            found = None
            while count <= self.max_top_k:
                distribution = self.distribution(prefix, count)
                found = next((item for item in distribution.get('top_logprobs', []) if item['id'] == token_id), None)
                if found is not None:
                    break
                if len(distribution.get('top_logprobs', [])) < count:
                    break
                count *= 4
            if found is None:
                raise ValueError(f'canonical token {token_id} missing from available top probabilities')
            logprob = found.get('logprob', float('nan'))
            if not math.isfinite(logprob) or logprob > 0:
                raise ValueError('invalid token probability')
            logprobs.append(logprob)
            prefix += (token_id,)
        eos = self.distribution(prefix, self.initial_top_k)
        return {'text': text, 'tokens': tokens, 'token_logprobs': logprobs,
                'eos_id': eos['id'], 'eos_logprob': eos['logprob'],
                'lm_score': sum(logprobs) + eos['logprob']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('responses', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--input-weight', type=float, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.input_weight) or args.input_weight < 0:
        parser.error('--input-weight must be finite and nonnegative')
    inputs = {row['id']: row for row in read_rows(args.dataset / 'inputs.jsonl')}
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    saved = read_rows(args.responses)
    baselines = {row['id']: row for row in saved if row['mode'] == 'raw'}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'source': str(args.responses), 'source_sha256': hashlib.sha256(args.responses.read_bytes()).hexdigest(),
                'model': post(args.endpoint, '/props'), 'score_system': SCORE_SYSTEM,
                'token_path': 'tokenizer', 'input_weight': args.input_weight,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for source in saved:
            if source['mode'] == 'raw':
                continue
            row, annotation = inputs[source['id']], annotations[source['id']]
            started = perf_counter()
            calls = []
            scorer = CanonicalScorer(args.endpoint, row, calls)
            candidates = []
            for candidate in source['candidates']:
                try:
                    score = scorer.score(candidate['text'])
                    candidates.append({**candidate, **score,
                                       'score': score['lm_score'] - args.input_weight * candidate['input_cost']})
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    candidates.append({**candidate, 'score': None, 'canonical_error': str(error)})
            valid = [candidate for candidate in candidates if candidate['score'] is not None]
            winner = max(valid, key=lambda candidate: candidate['score']) if valid else None
            reply = winner['response'] if winner else baselines[row['id']]['response']
            attempt = winner.get('attempt') if winner else None
            keys = ' '.join(segment['value'] for segment in attempt['segments']) if attempt else row['keys']
            score_ms = round((perf_counter() - started) * 1000)
            old_score_ms = sum(call['ms'] for call in source['calls'] if call.get('stage') == 'common_text_score')
            baseline = baselines[row['id']]
            record = {**source, 'mode': 'canonical', 'response': reply, 'keys': keys,
                      'candidates': candidates, 'canonical_calls': calls, 'score_ms': score_ms,
                      'winner_sources': winner['sources'] if winner else ['raw'],
                      'ms': source['ms'] - old_score_ms + score_ms,
                      'timing_method': 'saved_generation_plus_current_rescoring',
                      'passed': successful(annotation, reply), 'diagnostic': diagnose(keys, annotation),
                      'output_literal_missing': output_literals(reply, annotation)}
            records.extend([baseline, record])
            print(json.dumps(baseline, ensure_ascii=False), file=handle, flush=True)
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], record['passed'], score_ms, len(calls), reply, flush=True)
    report = summary(records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
