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
from structured_search import LanguageModel, Settings  # noqa: E402
from tests.benchmark_cases import label, read_rows, requests  # noqa: E402
from urllib.request import Request, urlopen  # noqa: E402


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


def diagnose(case, request, reply, endpoint):
    """Score gold only after inference, with separate requests and accounting."""
    trace = reply.get('search', {})
    settings = Settings.environment()
    graph = InputGraph(request['keys'], request.get('context', ''), max_errors=settings.errors)
    states = graph.rescore_readings(graph.advance(graph.initial(), case['text']), case['text'])
    complete = graph.complete(states, len(CJK.findall(case['text'])))
    result = {'reachable': bool(complete), 'in_pool': case['text'] in trace.get('pool', [])}
    if not complete:
        return result
    first_pruned = next(({'position': event['position'], 'prefix': prefix, 'kept': event.get('kept', [])}
                         for event in trace.get('events', []) for prefix in event.get('pruned', [])
                         if prefix and case['text'].startswith(prefix)), None)
    expanded = [event['expanded'] for event in trace.get('events', [])
                if event.get('expanded') is not None and case['text'].startswith(event['expanded'])]
    result.update(first_pruned_prefix=first_pruned, longest_expanded_prefix=max(expanded, key=len, default=''))

    def post(path, payload):
        message = Request(endpoint.rstrip('/') + path, data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with urlopen(message, timeout=120) as response:
            return json.load(response)

    model = LanguageModel(post, request, settings)
    _, lm_score, eos = model.score_text((), case['text'])
    alignment = min(complete, key=lambda state: state.cost + state.reading_cost)
    result['reference_score'] = lm_score + eos - settings.input_weight * (alignment.cost + alignment.reading_cost)
    result['winner_score'] = trace.get('candidates', [{}])[0].get('score') if trace.get('candidates') else None
    result['diagnostic_calls'] = model.calls
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8089')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--coverage-only', action='store_true')
    parser.add_argument('--max-errors', type=int, default=4)
    parser.add_argument('--diagnose', action='store_true', help='score references after blind inference')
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
                    if args.diagnose and mode == 'structured':
                        record['diagnostic'] = diagnose(case, request, reply, args.endpoint)
                    print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                    print(f"{request['id']} {mode} {elapsed} ms {candidates[:1]}", flush=True)
        for mode, values in timings.items():
            summary[mode] = {**counts[mode], 'cases': len(values), 'median_ms': statistics.median(values),
                             'max_ms': max(values)}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
