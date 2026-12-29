"""Rank weighted input interpretations using whole-sentence language evidence."""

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

from experiments.first_stage_eval import evaluate
from experiments.first_stage_probe import DATASET, post, read_rows
from experiments.first_stage_rescore import CanonicalScorer
from experiments.first_stage_candidates import complete
from experiments.first_stage_revision import proposal_request
from experiments.first_stage_search import Lexicon, search
from experiments.second_stage import VERSION, InvalidRepresentation, convert, pinyin_moves


LANGUAGE_SYSTEM = '你在续写中文文本。根据上文和参考记忆，写出自然、完整的一句话。保留必要的英文、数字和符号。只输出正文。'


def language_messages(row):
    return [{'role': 'system', 'content': LANGUAGE_SYSTEM},
            {'role': 'user', 'content': json.dumps({'context': row.get('context', ''),
                                                    'memory': row.get('memory', [])}, ensure_ascii=False)}]


def literal_hints(proposal):
    """Keep explicit literals and ambiguous non-pinyin fragments as searchable alternatives."""
    values = []
    segments = proposal.get('segments', [])
    if not isinstance(segments, list):
        return values
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get('value'), str):
            continue
        value = segment['value']
        if segment.get('kind') in ('literal', 'unknown'):
            values.append(value)
        elif segment.get('kind') == 'pinyin':
            for fragment in value.split():
                try:
                    pinyin_moves(fragment)
                except InvalidRepresentation:
                    values.append(fragment)
    return list(dict.fromkeys(values))


def choose(endpoint, row, candidates, pool=12, input_weight=2.0):
    """Selection receives available input only. Evaluation gold is handled by the caller."""
    started = perf_counter()
    calls, texts, ranked = [], {}, []
    scorer = CanonicalScorer(endpoint, {}, calls, max_top_k=262144, messages=language_messages(row))
    for index, candidate in enumerate(candidates[:pool]):
        conversion = convert(endpoint, candidate['segments'], row.get('context', ''), row.get('memory', []))
        record = {'index': index, 'candidate': candidate, 'conversion': conversion}
        if conversion['status'] == 'ok':
            text = conversion['text']
            if text not in texts:
                try:
                    texts[text] = scorer.score(text)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    texts[text] = {'error': str(error)}
            scores = texts[text]
            edit_cost = sum(segment['edit_cost'] for segment in candidate['segments'])
            record.update(scores=scores, edit_cost=edit_cost)
            if 'lm_score' in scores:
                record['score'] = scores['lm_score'] - input_weight * edit_cost
        ranked.append(record)
    valid = [record for record in ranked if 'score' in record]
    unavailable = [record['index'] for record in ranked if record.get('scores', {}).get('error')]
    winner = max(valid, key=lambda record: record['score']) if valid and not unavailable else None
    return {'winner': winner, 'ranked': ranked, 'probability_calls': calls, 'unavailable_scores': unavailable,
            'ms': round((perf_counter() - started) * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lexicon', required=True, type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--beam', type=int, default=128)
    parser.add_argument('--pool', type=int, default=12)
    parser.add_argument('--input-weight', type=float, default=2.0)
    args = parser.parse_args()
    if args.beam < 1 or args.pool < 1 or not math.isfinite(args.input_weight) or args.input_weight < 0:
        parser.error('budgets must be positive and input weight finite and nonnegative')
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    lexicon = Lexicon(read_rows(args.lexicon))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'model': post(args.endpoint, '/props'), 'backend': VERSION,
                'language_system': LANGUAGE_SYSTEM, 'input_weight': args.input_weight,
                'maximum_probability_count': 262144, 'literal_hint_source': 'model_proposal_and_available_background',
                'beam': args.beam, 'pool': args.pool, 'lexicon_sha256': hashlib.sha256(args.lexicon.read_bytes()).hexdigest(),
                'target_use': 'post_selection_evaluation_only',
                'source_sha256': {name: hashlib.sha256((ROOT / 'experiments' / name).read_bytes()).hexdigest()
                                  for name in ('first_stage_rank.py', 'first_stage_search.py', 'first_stage_rescore.py',
                                               'first_stage_revision.py', 'second_stage.py')},
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            if ((args.ids and row['id'] not in args.ids)
                    or annotations[row['id']].get('scope', {}).get('status') == 'out_of_scope'
                    or row['id'] in ('algorithm-017', 'algorithm-018', 'algorithm-019')):
                continue
            started = perf_counter()
            proposal_calls = []
            proposal = complete(args.endpoint, proposal_request(row), proposal_calls)
            hints = literal_hints(proposal)
            candidates = search(row['keys'], lexicon, args.beam, literal_hints=hints,
                                context=row['context'], memory=row['memory'])
            search_ms = round((perf_counter() - started) * 1000)
            selection = choose(args.endpoint, row, candidates, args.pool, args.input_weight)
            elapsed_ms = round((perf_counter() - started) * 1000)
            winner = selection['winner']
            # Target text is first used after candidate selection is complete.
            annotation = annotations[row['id']]
            segments = winner['candidate']['segments'] if winner else []
            assessment = evaluate(args.endpoint, row, segments, annotation['expected']['text'])
            passed = bool(winner) and winner['conversion']['text'] == annotation['expected']['text']
            record = {'id': row['id'], 'base_id': annotation['base_id'], 'mode': 'context-language-rank',
                      'segments': segments, 'selection': selection, 'search_ms': search_ms,
                      'proposal_calls': proposal_calls, 'literal_hints': hints,
                      'algorithm_ms': elapsed_ms, 'evaluation': assessment, 'passed': passed}
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], passed, assessment['reachable'], elapsed_ms,
                  winner['index'] if winner else None, winner['conversion'].get('text') if winner else None, flush=True)
    if not records:
        raise ValueError('no selected cases')
    groups = defaultdict(list)
    for row in records:
        groups[row['base_id']].append(row)
    unavailable = [row['id'] for row in records if row['evaluation']['independent_score'] is None]
    independent_score = None
    if not unavailable:
        independent_score = statistics.mean(statistics.mean(row['evaluation']['independent_score'] for row in group)
                                             for group in groups.values())
    report = {'inputs': len(records), 'base_cases': len(groups), 'passed': sum(row['passed'] for row in records),
              'success': statistics.mean(statistics.mean(int(row['passed']) for row in group) for group in groups.values()),
              'independent_score': independent_score, 'scoring_unavailable_ids': unavailable,
              'reachable': sum(row['evaluation']['reachable'] for row in records),
              'failed_ids': [row['id'] for row in records if not row['passed']],
              'median_algorithm_ms': statistics.median(row['algorithm_ms'] for row in records)}
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
