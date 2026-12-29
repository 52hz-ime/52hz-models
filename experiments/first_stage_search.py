"""Weighted pinyin paths with local key edits and accent alternatives."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_candidates import complete
from experiments.first_stage_eval import evaluate
from experiments.first_stage_probe import DATASET, post, read_rows
from experiments.second_stage import InvalidRepresentation, convert, matches_parts, parts_of
from pinyin import to_keys
from syllables import ACCENT, DUPLICATE, EXTRA, MISSING, NEIGHBOR, NEIGHBORS, SWAPPED, SYLLABLES, accent_partners


SELECT_SYSTEM = '''你比较输入法第一阶段的整句拼音解释。根据原始按键、背景和整个句子的自然含义，选择最可能的候选编号。
候选保留了合法拼音原样解释，也包括少量漏键、多键、相邻键、平翘舌/鼻音混用和相邻字母交换的恢复。
每个解释都要通读整句，优先忠实于用户表达，同时判断词语能否组成合理完整的话。局部恰好能拼读也可能是误触。词频和机械代价只是先验。
姓名、专有名词、新词、外语与 emoji 均可出现，未知片段可以按原样解释。不要仅因词表没有而否定候选。
返回 choice，填提供的编号。'''


class Lexicon:
    def __init__(self, rows):
        counts = defaultdict(int)
        for row in rows:
            word = row['word']
            key = row.get('keys') or to_keys(word)
            if re.fullmatch('[a-z]+', key):
                counts[key] += row['count']
        self.counts = dict(counts)
        self.total = sum(counts.values()) + len(counts)
        self.longest = max(map(len, counts), default=6)

    def cost(self, value):
        count = self.counts.get(value, 0)
        return -math.log((count + 1) / max(1, self.total))


@lru_cache(maxsize=65536)
def key_variants(typed):
    variants = {typed: (0.0, 'exact')}

    def add(value, cost, operation):
        if value and (value not in variants or cost < variants[value][0]):
            variants[value] = cost, operation

    for index, char in enumerate(typed):
        repeated = (index > 0 and char == typed[index - 1]) or (index + 1 < len(typed) and char == typed[index + 1])
        add(typed[:index] + typed[index + 1:], DUPLICATE if repeated else EXTRA, 'duplicate' if repeated else 'extra')
        for neighbor in NEIGHBORS.get(char, ()):
            add(typed[:index] + neighbor + typed[index + 1:], NEIGHBOR, 'neighbor')
        if index + 1 < len(typed) and char != typed[index + 1]:
            add(typed[:index] + typed[index + 1] + char + typed[index + 2:], SWAPPED, 'swap')
    for index in range(len(typed) + 1):
        for char in 'abcdefghijklmnopqrstuvwxyz':
            add(typed[:index] + char + typed[index:], MISSING, 'missing')
    for split in range(1, len(typed)):
        left, right = typed[:split], typed[split:]
        if left in SYLLABLES and right in SYLLABLES:
            for partner in accent_partners(left):
                add(partner + right, ACCENT, 'accent')
            for partner in accent_partners(right):
                add(left + partner, ACCENT, 'accent')
    if typed in SYLLABLES:
        for partner in accent_partners(typed):
            add(partner, ACCENT, 'accent')
    return variants


def edges_for(keys, start, lexicon):
    edges = []
    for end in range(start + 1, min(len(keys), start + lexicon.longest + 1) + 1):
        typed = keys[start:end]
        if re.fullmatch('[a-z]+', typed) is None:
            break
        for value, (edit_cost, operation) in key_variants(typed).items():
            if value in lexicon.counts or value in SYLLABLES:
                edges.append({'start': start, 'end': end, 'raw': typed, 'value': value, 'kind': 'pinyin',
                              'edit_cost': edit_cost, 'operation': operation, 'prior_cost': lexicon.cost(value)})
    return edges


def search(keys, lexicon, beam=64, max_errors=4, input_weight=4.0, literal_hints=(), context='', memory=()):
    """Local priors propose monotone paths using character edits and accent alternatives."""
    compact = keys.replace(' ', '')
    literal_words = set(re.findall(r'[A-Za-z][A-Za-z0-9_.-]*', context + ' ' + ' '.join(memory)))
    literal_words.update(value for value in literal_hints if isinstance(value, str) and value)
    literal_edges = defaultdict(list)
    for value in sorted(literal_words):
        for match in re.finditer('(?=' + re.escape(value) + ')', compact):
            start = match.start()
            literal_edges[start].append({'start': start, 'end': start + len(value), 'raw': value,
                                          'value': value, 'kind': 'literal', 'edit_cost': 0.0,
                                          'operation': 'literal_hint', 'prior_cost': 1.0})
    agenda = {0: [{'segments': [], 'cost': 0.0, 'errors': 0, 'spelling': ''}]}
    for start in range(len(compact)):
        prefixes = agenda.pop(start, [])
        if not prefixes:
            continue
        edges = edges_for(compact, start, lexicon) + literal_edges.get(start, [])
        if not ('a' <= compact[start] <= 'z'):
            match = re.match('[^a-z]+', compact[start:])
            end = start + len(match.group())
            edges.append({'start': start, 'end': end, 'raw': compact[start:end], 'value': compact[start:end],
                          'kind': 'literal', 'edit_cost': 0.0, 'operation': 'literal', 'prior_cost': 0.0})
        # Every raw suffix has a finite unchanged path, including unknown lowercase words.
        match = re.match('[a-z]+', compact[start:])
        if match:
            end = start + len(match.group())
            edges.append({'start': start, 'end': end, 'raw': compact[start:end], 'value': compact[start:end],
                          'kind': 'unknown', 'edit_cost': 0.0, 'operation': 'unknown',
                          'prior_cost': 5.0 + 3.0 * len(match.group())})
        for edge in edges:
            bucket = agenda.setdefault(edge['end'], [])
            for prefix in prefixes:
                errors = prefix['errors'] + int(edge['edit_cost'] > 0)
                if errors > max_errors:
                    continue
                branch = {'segments': prefix['segments'] + [edge],
                          'cost': prefix['cost'] + edge['prior_cost'] + input_weight * edge['edit_cost'],
                          'errors': errors, 'spelling': prefix['spelling'] + edge['value']}
                bucket.append(branch)
            best = {}
            for branch in bucket:
                signature = (branch['spelling'], branch['errors'],
                             tuple((segment['start'], segment['end'], segment['kind'])
                                   for segment in branch['segments'] if segment['kind'] != 'pinyin'))
                if signature not in best or branch['cost'] < best[signature]['cost']:
                    best[signature] = branch
            agenda[edge['end']] = sorted(best.values(), key=lambda branch: (branch['cost'], branch['spelling']))[:beam]
    completed = agenda.get(len(compact), [])
    raw = {'segments': [{'start': 0, 'end': len(compact), 'raw': compact, 'value': compact,
                         'kind': 'unknown', 'edit_cost': 0.0, 'operation': 'raw', 'prior_cost': 0.0}],
           'cost': 5.0 + 3.0 * len(compact), 'errors': 0, 'spelling': compact}
    # Retain the original input independently of pruning, including completely unseen words.
    return completed + [raw]


def choose_request(row, candidates):
    content = {key: row[key] for key in ('keys', 'context', 'memory')}
    content['candidates'] = [{'id': str(index), 'sequence': ' '.join(segment['value'] for segment in candidate['segments']),
                              'cost': round(candidate['cost'], 3),
                              'edits': [{key: segment[key] for key in ('raw', 'value', 'operation')}
                                        for segment in candidate['segments'] if segment['edit_cost']]}
                             for index, candidate in enumerate(candidates)]
    schema = {'type': 'object', 'properties': {'choice': {'type': 'string', 'enum': [str(index) for index in range(len(candidates))]}},
              'required': ['choice'], 'additionalProperties': False}
    return {'model': '52hz-qwen', 'temperature': 0, 'seed': 52, 'max_tokens': 16,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'first_stage_choice', 'schema': schema}},
            'messages': [{'role': 'system', 'content': SELECT_SYSTEM},
                         {'role': 'user', 'content': json.dumps(content, ensure_ascii=False)}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lexicon', required=True, type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--beam', type=int, default=64)
    parser.add_argument('--pool', type=int, default=16)
    parser.add_argument('--coverage-only', action='store_true')
    args = parser.parse_args()
    if args.beam < 1 or args.pool < 2:
        parser.error('--beam must be positive and --pool must be at least 2')
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    lexicon = Lexicon(read_rows(args.lexicon))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'system': SELECT_SYSTEM, 'lexicon': str(args.lexicon), 'beam': args.beam, 'pool': args.pool,
                'input_weight': 4.0, 'max_errors': 4, 'lexicon_sha256': hashlib.sha256(args.lexicon.read_bytes()).hexdigest(),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'target_use': 'evaluation_after_search_and_choice_only'}
    if not args.coverage_only:
        manifest['model'] = post(args.endpoint, '/props')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            if ((args.ids and row['id'] not in args.ids)
                    or annotations[row['id']].get('scope', {}).get('status') == 'out_of_scope'
                    or row['id'] in ('algorithm-017', 'algorithm-018', 'algorithm-019')):
                continue
            started = perf_counter()
            candidates = search(row['keys'], lexicon, args.beam)
            search_ms = round((perf_counter() - started) * 1000)
            offered = candidates[:args.pool - 1] + [candidates[-1]]
            # Scoring annotations are first read after search has fixed its complete pool.
            annotation = annotations[row['id']]
            ranks = []
            for index, candidate in enumerate(candidates):
                try:
                    reachable = matches_parts(parts_of(candidate['segments']), annotation['expected']['text'])
                except InvalidRepresentation:
                    reachable = False
                if reachable:
                    ranks.append(index)
            record = {'id': row['id'], 'base_id': annotation['base_id'], 'candidates': candidates,
                      'offered': offered, 'target_ranks': ranks, 'search_ms': search_ms}
            if not args.coverage_only and offered:
                calls = []
                choice = complete(args.endpoint, choose_request(row, offered), calls)
                selected = next((candidate for index, candidate in enumerate(offered) if str(index) == choice.get('choice')), offered[0])
                conversion = convert(args.endpoint, selected['segments'], row['context'], row['memory'])
                assessment = evaluate(args.endpoint, row, selected['segments'], annotation['expected']['text'])
                record.update(mode='weighted-search', segments=selected['segments'], calls=calls, choice=choice,
                              conversion=conversion, evaluation=assessment,
                              passed=conversion['status'] == 'ok' and conversion.get('text') == annotation['expected']['text'])
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], 'rank', ranks[:3], 'ms', search_ms, 'top',
                  [' '.join(segment['value'] for segment in candidate['segments']) for candidate in candidates[:4]],
                  record.get('choice'), record.get('passed'), flush=True)


if __name__ == '__main__':
    main()
