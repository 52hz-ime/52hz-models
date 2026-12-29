"""Evaluate saved first-stage sequences against gold without decoding a predicted text."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_probe import DATASET, diagnose, post, read_rows
from experiments.first_stage_rescore import CanonicalScorer
from experiments.second_stage import VERSION, InvalidRepresentation, matches_parts, request_for


def evaluate(endpoint, row, segments, target):
    """Gold is used only here, after first-stage candidate creation."""
    started = perf_counter()
    representation = ' '.join(segment.get('value', '') for segment in segments)
    calls = []
    try:
        parts, request = request_for(segments, row.get('context', ''), row.get('memory', []))
    except (InvalidRepresentation, TypeError, AttributeError) as error:
        return {'reachable': False, 'status': 'invalid_representation', 'error': str(error),
                'independent_score': 0.0, 'ms': round((perf_counter() - started) * 1000), 'calls': calls}
    reachable = matches_parts(parts, target)
    result = {'reachable': reachable, 'representation': representation, 'messages': request['messages']}
    try:
        scorer = CanonicalScorer(endpoint, {}, calls, messages=request['messages'])
        scores = scorer.score(target)
        mean_logprob = scores['lm_score'] / (len(scores['tokens']) + 1)
        result.update(status='ok', **scores, mean_logprob=mean_logprob,
                      geometric_probability=math.exp(mean_logprob),
                      independent_score=math.exp(mean_logprob) if reachable else 0.0)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result.update(status='scoring_unavailable', error=str(error), independent_score=None)
    return {**result, 'calls': calls, 'ms': round((perf_counter() - started) * 1000)}


def summarize(records):
    modes = defaultdict(list)
    for row in records:
        modes[row['mode']].append(row)
    report = {}
    for mode, rows in modes.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row['base_id']].append(row)
        reachability = statistics.mean(statistics.mean(int(row['evaluation']['reachable']) for row in group)
                                       for group in groups.values())
        unavailable = [row['id'] for row in rows if row['evaluation']['status'] == 'scoring_unavailable']
        score = None
        if not unavailable:
            score = statistics.mean(statistics.mean(row['evaluation']['independent_score'] for row in group)
                                    for group in groups.values())
        paired = [row for row in rows if row.get('conversion_passed') is not None]
        report[mode] = {'inputs': len(rows), 'base_cases': len(groups), 'reachable_fraction': reachability,
                        'independent_score': score, 'scoring_unavailable_ids': unavailable,
                        'unreachable_ids': [row['id'] for row in rows if not row['evaluation']['reachable']],
                        'reachable_but_conversion_failed': [row['id'] for row in paired if row['evaluation']['reachable'] and not row['conversion_passed']],
                        'median_ms': statistics.median(row['evaluation']['ms'] for row in rows)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='JSONL with id, base_id, mode and complete segments')
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    args = parser.parse_args()
    inputs = {row['id']: row for row in read_rows(args.dataset / 'inputs.jsonl')}
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    saved = [row for row in read_rows(args.source)
             if annotations[row['id']].get('scope', {}).get('status') != 'out_of_scope']
    if not saved:
        parser.error('empty source')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'backend': VERSION, 'source': str(args.source),
                'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
                'model': post(args.endpoint, '/props'), 'target_use': 'offline_teacher_forcing_only',
                'probabilities': 'unmasked_canonical_tokens_with_eos',
                'excluded_scope': 'out_of_scope',
                'source_fingerprints': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (Path(__file__), ROOT / 'experiments/first_stage_rescore.py', ROOT / 'experiments/second_stage.py')},
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for source in saved:
            row, annotation = inputs[source['id']], annotations[source['id']]
            if annotation['expected']['action'] != 'commit':
                raise ValueError('independent v1 requires an annotated target text')
            result = evaluate(args.endpoint, row, source['segments'], annotation['expected']['text'])
            value = ' '.join(segment['value'] for segment in source['segments'])
            record = {'id': source['id'], 'base_id': annotation['base_id'], 'mode': source['mode'],
                      'segments': source['segments'], 'evaluation': result, 'diagnostic': diagnose(value, annotation),
                      'conversion_passed': source.get('passed')}
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(record['id'], record['mode'], result['reachable'], result.get('mean_logprob'), result['independent_score'], flush=True)
    report = summarize(records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
