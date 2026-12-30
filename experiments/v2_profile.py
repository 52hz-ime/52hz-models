"""Profile frozen V2 decoding, raw-probability HTTP calls and local replay costs."""

import argparse
import cProfile
import gzip
import hashlib
import json
import pstats
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


class Measurements:
    def __init__(self):
        self.stack = []
        self.totals = defaultdict(lambda: {'calls': 0, 'inclusive_ms': 0.0, 'exclusive_ms': 0.0})
        self.active = False

    @contextmanager
    def scope(self, name):
        if not self.active:
            yield
            return
        frame = {'name': name, 'children': 0.0}
        self.stack.append(frame)
        started = perf_counter()
        try:
            yield
        finally:
            elapsed = (perf_counter() - started) * 1000
            self.stack.pop()
            item = self.totals[name]
            item['calls'] += 1
            item['inclusive_ms'] += elapsed
            item['exclusive_ms'] += elapsed - frame['children']
            if self.stack:
                self.stack[-1]['children'] += elapsed

    def wrap(self, owner, name):
        original = getattr(owner, name)
        label = owner.__name__ + '.' + name

        @wraps(original)
        def measured(*args, **kwargs):
            with self.scope(label):
                return original(*args, **kwargs)

        setattr(owner, name, measured)


class HTTPTrace:
    def __init__(self, endpoint, measurements):
        self.endpoint = endpoint
        self.measurements = measurements
        self.calls = []
        self.packets = []

    def post(self, path, payload):
        with self.measurements.scope('HTTP'):
            started = perf_counter()
            data = json.dumps(payload).encode()
            encoded = perf_counter()
            request = Request(self.endpoint.rstrip('/') + path, data=data,
                              headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=120) as response:
                headers = perf_counter()
                content = response.read()
            received = perf_counter()
            packet = json.loads(content)
            finished = perf_counter()
            kind = path
            if path == '/completion':
                kind = 'targeted' if 'logit_bias' in payload else 'distribution'
            self.calls.append({
                'kind': kind, 'path': path, 'ms': (finished - started) * 1000,
                'encode_ms': (encoded - started) * 1000,
                'headers_ms': (headers - encoded) * 1000,
                'read_ms': (received - headers) * 1000,
                'json_ms': (finished - received) * 1000,
                'request_bytes': len(data), 'response_bytes': len(content),
                'prefix': payload.get('prompt'), 'n_probs': payload.get('n_probs'),
                'target': payload.get('logit_bias'), 'timings': packet.get('timings'),
                'scopes': [frame['name'] for frame in self.measurements.stack[:-1]]})
            self.packets.append({'path': path, 'payload': payload, 'packet': packet})
            return packet


def network_summary(calls):
    groups = defaultdict(list)
    for call in calls:
        groups[call['kind']].append(call)
    result = {}
    for kind, items in groups.items():
        timings = [item['timings'] for item in items if item['timings']]
        result[kind] = {
            'calls': len(items), 'total_ms': sum(item['ms'] for item in items),
            'median_ms': statistics.median(item['ms'] for item in items),
            'headers_ms': sum(item['headers_ms'] for item in items),
            'read_ms': sum(item['read_ms'] for item in items),
            'json_ms': sum(item['json_ms'] for item in items),
            'response_bytes': sum(item['response_bytes'] for item in items),
            'server_prompt_ms': sum(item.get('prompt_ms', 0) for item in timings),
            'server_predicted_ms': sum(item.get('predicted_ms', 0) for item in timings),
            'server_prompt_tokens': sum(item.get('prompt_n', 0) for item in timings),
            'server_cache_tokens': sum(item.get('cache_n', 0) for item in timings)}
    completions = [call for call in calls if call['path'] == '/completion']
    prefix_counts = Counter(tuple(call['prefix']) for call in completions)
    return {'by_kind': result, 'unique_prefixes': len(prefix_counts),
            'same_prefix_requests': len(completions) - len(prefix_counts),
            'requests_per_prefix': dict(sorted(Counter(prefix_counts.values()).items()))}


def replay_profile(row, result, packets, decode, config, lexicon, vocabulary, output):
    cursor = 0

    def replay(path, payload):
        nonlocal cursor
        saved = packets[cursor]
        if (path, payload) != (saved['path'], saved['payload']):
            raise ValueError(f'request sequence changed at call {cursor}')
        cursor += 1
        return saved['packet']

    profiler = cProfile.Profile()
    replayed = profiler.runcall(decode, replay, row, config, lexicon, vocabulary)
    fields = ('text', 'tokens', 'score')
    compact = lambda r: [{key: item[key] for key in fields} for item in r['candidates']]
    if cursor != len(packets) or compact(replayed) != compact(result):
        raise ValueError('offline replay changed candidate scores or request count')
    profiler.dump_stats(str(output.with_suffix('.pstats')))
    stats = pstats.Stats(profiler)
    records = []
    for (file, line, name), (primitive, calls, self_time, cumulative, _) in stats.stats.items():
        records.append({'function': f'{file}:{line}:{name}', 'calls': calls,
                        'self_ms': self_time * 1000, 'cumulative_ms': cumulative * 1000})
    return {'wall_profiled_ms': stats.total_tt * 1000,
            'cache_state': 'warm_after_live_decode', 'requests_verified': cursor,
            'by_self': sorted(records, key=lambda item: -item['self_ms'])[:35],
            'by_cumulative': sorted(records, key=lambda item: -item['cumulative_ms'])[:35]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, default=ROOT)
    parser.add_argument('--gguf', type=Path, required=True)
    parser.add_argument('--lexicon', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    from structured_input import ReadingLexicon
    from v2_decode import Config, ForwardModel, decode
    from v2_input import V2InputGraph
    from v2_vocab import Vocabulary, gguf_tokens

    args.output.mkdir(parents=True, exist_ok=False)
    config = Config(beam=3, top_k=2048, max_calls=256, max_steps=768)
    started = perf_counter()
    lexicon = ReadingLexicon.load(str(args.lexicon))
    lexicon_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    tokens = gguf_tokens(args.gguf)
    gguf_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    vocabulary = Vocabulary(tokens, str(args.lexicon))
    vocab_ms = (perf_counter() - started) * 1000
    inputs = {row['id']: row for row in map(json.loads, (args.dataset / 'inputs.jsonl').open())}
    manifest = {'config': config.__dict__, 'source_root': str(args.source_root),
                'ids': args.ids, 'dataset': str(args.dataset),
                'source_sha256': {name: hashlib.sha256((args.source_root / name).read_bytes()).hexdigest()
                                  for name in ('v2_decode.py', 'v2_input.py', 'v2_vocab.py')},
                'init_ms': {'lexicon': lexicon_ms, 'gguf_tokens': gguf_ms, 'vocabulary': vocab_ms}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    measurements = Measurements()
    for owner, names in ((V2InputGraph, ('__init__', 'advance', 'rescore_readings', 'complete')),
                         (Vocabulary, ('candidates', 'literal_spans')),
                         (ForwardModel, ('__init__', 'score_text'))):
        for name in names:
            measurements.wrap(owner, name)
    summaries = []
    for identifier in args.ids:
        measurements.totals.clear()
        client = HTTPTrace(args.endpoint, measurements)
        measurements.active = True
        with measurements.scope('decode'):
            result = decode(client.post, inputs[identifier], config, lexicon, vocabulary)
        measurements.active = False
        timings = {name: dict(values) for name, values in measurements.totals.items()}
        summary = {'id': identifier, 'decode_ms': timings['decode']['inclusive_ms'],
                   'stages': timings, 'network': network_summary(client.calls)}
        (args.output / (identifier + '.json')).write_text(json.dumps(
            {'summary': summary, 'http': client.calls, 'result': result}, ensure_ascii=False, indent=2))
        with gzip.open(args.output / (identifier + '.http.json.gz'), 'wt', encoding='utf-8') as stream:
            json.dump(client.packets, stream, ensure_ascii=False)
        local = replay_profile(inputs[identifier], result, client.packets, decode, config, lexicon, vocabulary,
                               args.output / identifier)
        (args.output / (identifier + '.local.json')).write_text(json.dumps(local, ensure_ascii=False, indent=2))
        summary['local_replay_ms'] = local['wall_profiled_ms']
        summaries.append(summary)
        (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(identifier, round(summary['decode_ms']), summary['network'], flush=True)


if __name__ == '__main__':
    main()
