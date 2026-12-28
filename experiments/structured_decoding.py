"""Replay blind requests or measure coverage with the actual structured input graph."""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer import predict  # noqa: E402
from pinyin import CJK  # noqa: E402
from structured_input import InputGraph  # noqa: E402
from tests.benchmark_cases import label, read_rows, requests  # noqa: E402


def coverage(cases, max_errors):
    groups = defaultdict(lambda: {'covered': 0, 'cases': 0})
    for case in cases:
        graph = InputGraph(case['keys'], case.get('context', ''), max_errors=max_errors)
        alignments = graph.advance(graph.initial(), case['text'])
        complete = graph.complete(alignments, len(CJK.findall(case['text'])))
        group = groups[label(case)]
        group['covered'] += bool(complete)
        group['cases'] += 1
    return {'covered': sum(group['covered'] for group in groups.values()), 'cases': len(cases),
            'max_errors': max_errors, 'groups': dict(groups)}


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8089')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--coverage-only', action='store_true')
    parser.add_argument('--max-errors', type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.max_errors < 0:
        parser.error('--max-errors must be nonnegative')
    cases = list(read_rows(args.cases))[:args.limit]
    if not cases:
        parser.error('cases must contain at least one input')
    args.output.mkdir(parents=True, exist_ok=False)
    # Gold text remains in local scoring data. Model requests come from the blind exporter.
    write_rows(args.output / 'cases.jsonl', cases)
    blind = list(requests(args.cases))[:args.limit]
    write_rows(args.output / 'requests.jsonl', blind)
    summary = {'coverage': coverage(cases, args.max_errors)}
    if not args.coverage_only:
        os.environ['IME_STRUCTURED_ERRORS'] = str(args.max_errors)
        timings = defaultdict(list)
        counts = defaultdict(lambda: {'correct': 0, 'in_pool': 0, 'errors': 0, 'limited': 0})
        with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
            for case, request in zip(cases, blind):
                for mode in ('hint', 'structured'):
                    os.environ['IME_DECODER'] = mode
                    started = perf_counter()
                    reply = predict(args.endpoint, request)
                    elapsed = round((perf_counter() - started) * 1000)
                    candidates = reply.get('candidates', [])
                    counts[mode]['correct'] += candidates[:1] == [case['text']]
                    counts[mode]['in_pool'] += case['text'] in candidates
                    counts[mode]['errors'] += 'error' in reply
                    counts[mode]['limited'] += reply.get('search', {}).get('limited', False)
                    timings[mode].append(elapsed)
                    record = {'mode': mode, 'expected': case['text'], 'ms': elapsed, 'response': reply}
                    print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                    print(f"{request['id']} {mode} {elapsed} ms {candidates[:1]}", flush=True)
        for mode, values in timings.items():
            summary[mode] = {**counts[mode], 'cases': len(values), 'median_ms': statistics.median(values),
                             'max_ms': max(values)}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
