"""Run V2 decoding, then evaluate its saved stage-one representation."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_eval import evaluate
from experiments.first_stage_probe import DATASET, post, read_rows
from experiments.second_stage import convert
from pinyin import CJK
from structured_input import ReadingLexicon
from v2_decode import Config, decode
from v2_input import V2InputGraph
from v2_vocab import Vocabulary, gguf_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--lexicon', default='')
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--beam', type=int, default=4)
    parser.add_argument('--top-k', type=int, default=1024)
    parser.add_argument('--max-calls', type=int, default=128)
    parser.add_argument('--max-steps', type=int, default=256)
    parser.add_argument('--input-tokens', type=int, default=6)
    parser.add_argument('--input-weight', type=float, default=2)
    parser.add_argument('--copy-weight', type=float, default=1)
    parser.add_argument('--raw-schedule', action='store_true')
    parser.add_argument('--gguf', default='')
    parser.add_argument('--coverage-only', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    config = Config(beam=args.beam, top_k=args.top_k, max_calls=args.max_calls,
                    input_weight=args.input_weight, copy_weight=args.copy_weight,
                    progress_schedule=not args.raw_schedule, max_steps=args.max_steps, input_tokens=args.input_tokens)
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    lexicon = ReadingLexicon.load(args.lexicon)
    vocabulary = Vocabulary(gguf_tokens(args.gguf), args.lexicon) if args.gguf else None
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'config': config.__dict__, 'model': post(args.endpoint, '/props') if not args.coverage_only else None,
                'lexicon': args.lexicon, 'target_use': 'post_decode_evaluation_only',
                'vocabulary_gguf': args.gguf,
                'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in ('v2_decode.py', 'v2_input.py', 'v2_vocab.py', 'structured_input.py')},
                'lexicon_sha256': hashlib.sha256(Path(args.lexicon).read_bytes()).hexdigest() if args.lexicon else None,
                'excluded_base_ids': ['algorithm-012', 'algorithm-017', 'algorithm-018', 'algorithm-019'],
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            if ((args.ids and row['id'] not in args.ids) or annotation.get('scope', {}).get('status') == 'out_of_scope'
                    or row['id'] in ('algorithm-017', 'algorithm-018', 'algorithm-019')):
                continue
            def forward(path, payload):
                if path not in ('/apply-template', '/tokenize', '/completion'):
                    raise ValueError('V2 decoder attempted a non-forward model call')
                return post(args.endpoint, path, payload)
            result = decode(forward, row, config, lexicon, vocabulary) if not args.coverage_only else {}
            # Evaluation targets first enter the algorithm after decoding has completed.
            target = annotation['expected']['text']
            graph = V2InputGraph(row['keys'], row['context'], row['memory'], config.errors, lexicon)
            endings = graph.complete(graph.advance(graph.initial(), target), len(CJK.findall(target)))
            record = {'id': row['id'], 'base_id': annotation['base_id'], 'mode': 'v2', **result,
                      'coverage': bool(endings),
                      'passed': bool(result.get('candidates')) and result['candidates'][0]['text'] == target}
            if args.evaluate and result.get('segments'):
                record['evaluation'] = evaluate(args.endpoint, row, result['segments'], target)
                record['conversion'] = convert(args.endpoint, result['segments'], row['context'], row['memory'])
                record['conversion_passed'] = record['conversion'].get('text') == target
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], 'coverage', record['coverage'], 'passed', record['passed'],
                  result.get('trace', {}).get('ms'), result.get('trace', {}).get('forward_calls'),
                  [item['text'] for item in result.get('candidates', [])[:2]], flush=True)
    groups = defaultdict(list)
    for row in records:
        groups[row['base_id']].append(row)
    report = {'inputs': len(records), 'base_cases': len(groups), 'covered': sum(row['coverage'] for row in records),
              'passed': sum(row['passed'] for row in records),
              'success': statistics.mean(statistics.mean(int(row['passed']) for row in group) for group in groups.values()) if groups else None,
              'failed_ids': [row['id'] for row in records if not row['passed']]}
    if not args.coverage_only and records:
        report.update(median_ms=statistics.median(row['trace']['ms'] for row in records),
                      median_forward_calls=statistics.median(row['trace']['forward_calls'] for row in records),
                      limited_ids=[row['id'] for row in records if row['trace']['limited']],
                      target_reachable=sum(row.get('evaluation', {}).get('reachable', False) for row in records),
                      conversion_passed=sum(row.get('conversion_passed', False) for row in records),
                      model_generation_calls=sum(row['trace']['model_generation_calls'] for row in records))
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
