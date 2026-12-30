"""Regress decoder changes against captured model packets with exact request verification."""

import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from structured_input import ReadingLexicon
from v2_decode import Config, decode
from v2_vocab import Vocabulary, gguf_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packets', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--lexicon', required=True)
    parser.add_argument('--gguf', required=True)
    parser.add_argument('--ids', nargs='+', required=True)
    parser.add_argument('--repeat', type=int, default=4)
    args = parser.parse_args()
    if args.repeat < 2 or args.output.exists():
        parser.error('repeat must be at least 2 and output must be a new file')
    with (args.dataset / 'inputs.jsonl').open() as handle:
        inputs = {row['id']: row for row in map(json.loads, handle)}
    lexicon = ReadingLexicon.load(args.lexicon)
    vocabulary = Vocabulary(gguf_tokens(args.gguf), args.lexicon)
    reports = []
    for identifier in args.ids:
        with gzip.open(args.packets / (identifier + '.http.json.gz'), 'rt') as handle:
            packets = json.load(handle)
        expected = json.loads((args.packets / (identifier + '.json')).read_text())['result']
        config = Config(**expected['trace']['config'])
        samples = []
        for _ in range(args.repeat):
            cursor = 0

            def post(path, payload):
                nonlocal cursor
                saved = packets[cursor]
                if (path, payload) != (saved['path'], saved['payload']):
                    raise ValueError(f'{identifier} changed model request {cursor}')
                cursor += 1
                return saved['packet']

            started = perf_counter()
            result = decode(post, inputs[identifier], config, lexicon, vocabulary)
            samples.append((perf_counter() - started) * 1000)
            if (cursor != len(packets) or result['candidates'] != expected['candidates'] or
                    result['segments'] != expected['segments'] or
                    result['trace']['events'] != expected['trace']['events']):
                raise ValueError(f'{identifier} changed candidates, scores, segments or expansion events')
        report = {'id': identifier, 'samples_ms': samples, 'warm_median_ms': statistics.median(samples[1:]),
                  'requests': len(packets), 'exact_match': True}
        reports.append(report)
        print(json.dumps(report), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(reports, handle, indent=2)


if __name__ == '__main__':
    main()
