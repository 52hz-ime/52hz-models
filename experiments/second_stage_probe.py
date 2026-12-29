"""Calibrate the fixed transcription backend independently of first-stage correction."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_probe import DATASET, post, read_rows
from experiments.second_stage import EXAMPLES, SYSTEM, VERSION, InvalidRepresentation, convert, matches_parts, parts_of


def references(annotation):
    reading = annotation['reference_readings'][0]
    literals = {span['text'] for span in annotation['literal_spans']}
    examples = reading['segmentations']
    forms = {'manual-1': examples[0]['tokens'], 'manual-2': examples[-1]['tokens'],
             'syllables': reading['syllable_control']}
    return {name: [{'kind': 'literal' if token in literals else 'pinyin', 'value': token} for token in tokens]
            for name, tokens in forms.items()}


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['mode']].append(row)
    result = {}
    for mode, rows in groups.items():
        bases = defaultdict(list)
        for row in rows:
            bases[row['base_id']].append(int(row['passed']))
        result[mode] = {
            'inputs': len(rows), 'base_cases': len(bases), 'passed': sum(row['passed'] for row in rows),
            'success': statistics.mean(statistics.mean(values) for values in bases.values()),
            'target_reachable': sum(row['target_reachable'] for row in rows),
            'status': dict(Counter(row['conversion']['status'] for row in rows)),
            'failed_ids': [row['id'] for row in rows if not row['passed']],
            'reachable_but_failed': [row['id'] for row in rows if row['target_reachable'] and not row['passed']],
            'median_ms': statistics.median(row['conversion']['ms'] for row in rows)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--source', type=Path, help='saved automatic first-stage attempts')
    parser.add_argument('--exclude', nargs='*', default=['algorithm-017', 'algorithm-018', 'algorithm-019'])
    args = parser.parse_args()
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    automatic = {}
    if args.source:
        automatic = {row['id']: row for row in read_rows(args.source) if row.get('attempts')}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'backend': VERSION, 'system': SYSTEM, 'examples': EXAMPLES,
                'temperature': 0, 'seed': 52, 'max_tokens': 256,
                'model': post(args.endpoint, '/props'),
                'excluded_base_ids': args.exclude, 'source': str(args.source) if args.source else None,
                'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest() if args.source else None,
                'reference_role': 'manual conversion calibration using evaluation annotations',
                'automatic_role': 'frozen first automatic proposal without annotation input',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'backend_sha256': hashlib.sha256((ROOT / 'experiments/second_stage.py').read_bytes()).hexdigest(),
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            if (annotation['base_id'] in args.exclude or annotation['expected']['action'] != 'commit'
                    or annotation.get('scope', {}).get('status') == 'out_of_scope'):
                continue
            forms = references(annotation)
            if row['id'] in automatic:
                forms['automatic'] = automatic[row['id']]['attempts'][0]['segments']
            for mode, segments in forms.items():
                try:
                    reachable = matches_parts(parts_of(segments), annotation['expected']['text'])
                except InvalidRepresentation:
                    reachable = False
                conversion = convert(args.endpoint, segments, row['context'], row['memory'])
                passed = conversion['status'] == 'ok' and conversion.get('text') == annotation['expected']['text']
                record = {'id': row['id'], 'base_id': annotation['base_id'], 'mode': mode, 'segments': segments,
                          'target_reachable': reachable, 'passed': passed, 'conversion': conversion}
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                print(row['id'], mode, conversion['status'], passed, conversion['ms'], conversion.get('text', conversion.get('error')), flush=True)
    report = summarize(records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
