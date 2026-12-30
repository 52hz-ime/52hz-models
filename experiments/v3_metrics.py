"""Measure overcorrections and reading recall on saved, evaluated V2 or V3 runs."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_eval import summarize
from experiments.first_stage_probe import read_rows
from experiments.second_stage import InvalidRepresentation, matches_parts, parts_of


def correction_spans(reference):
    """Map one within-syllable edit to its observed span, accounting for earlier edits."""
    edits = reference['noise_ops']
    start = 0
    for reading in reference['syllable_control']:
        end = start + len(reading)
        local = [op for op in edits if start <= op['start'] and op['end'] <= end]
        shift = sum(len(op['typed']) - len(op['reference']) for op in edits if op['end'] <= start)
        delta = sum(len(op['typed']) - len(op['reference']) for op in local)
        if len(local) == 1 and end + delta > start:
            yield start + shift, end + shift + delta, reading
        start = end


def reachable(candidate, text):
    try:
        return matches_parts(parts_of(candidate['segments']), text)
    except InvalidRepresentation:
        return False


def measure(rows, annotations):
    metrics = Counter()
    for row in rows:
        annotation = annotations[row['id']]
        target = annotation['expected']['text']
        candidates = row['candidates']
        evaluation = row['evaluation']
        metrics['inputs'] += 1
        metrics['passed'] += row['passed']
        metrics['reachable'] += evaluation['reachable']
        metrics['top3'] += any(reachable(c, target) for c in candidates[:3])
        metrics['converted'] += row['conversion_passed']
        metrics['empty'] += not candidates
        metrics['generation_calls'] += row['trace']['model_generation_calls']
        if 'reference_readings' not in annotation:
            continue
        ref = annotation['reference_readings'][0]
        errors = len(ref['noise_ops'])
        category = 'noisy' if errors else 'clean'
        metrics[category] += 1
        metrics[category + '_reachable'] += evaluation['reachable']
        metrics[category + '_empty'] += not candidates
        metrics[category + '_excess_edits_unreachable'] += int(
            bool(candidates) and candidates[0]['errors'] > errors and not evaluation['reachable'])
        proposals = row['trace'].get('im_proposals')
        if proposals is not None:
            metrics['edits'] += errors
            for start, end, reading in correction_spans(ref):
                metrics['local_edits'] += 1
                proposed = [(stop, value) for _, stop, value in proposals[start]]
                metrics['proposal_top1'] += (end, reading) in proposed[:1]
                metrics['proposal_top3'] += (end, reading) in proposed[:3]
    stage_one = summarize(rows)[rows[0]['mode']]
    return dict(metrics, independent_score=stage_one['independent_score'],
                median_ms=statistics.median(row['trace']['ms'] for row in rows),
                median_forward_calls=statistics.median(row['trace']['forward_calls'] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    args = parser.parse_args()
    path = args.dataset / 'annotations.jsonl'
    annotations = {row['id']: row for row in read_rows(path)}
    runs = {}
    for run in args.runs:
        manifest = json.loads((run / 'manifest.json').read_text())
        for name, digest in manifest['dataset_sha256'].items():
            if hashlib.sha256((args.dataset / name).read_bytes()).hexdigest() != digest:
                parser.error(f'dataset mismatch for {run}')
        rows = read_rows(run / 'responses.jsonl')
        if len(rows) != json.loads((run / 'summary.json').read_text())['inputs']:
            parser.error(f'incomplete run {run}')
        runs[run] = {row['id']: row for row in rows}
        if len(runs[run]) != len(rows):
            parser.error(f'duplicate IDs in {run}')
    common = sorted(set.intersection(*(set(rows) for rows in runs.values())))
    if not common:
        parser.error('runs have no shared inputs')
    print(json.dumps({'ids': common, 'results': {str(run): measure([rows[i] for i in common], annotations)
                                               for run, rows in runs.items()}}, indent=2))


if __name__ == '__main__':
    main()
