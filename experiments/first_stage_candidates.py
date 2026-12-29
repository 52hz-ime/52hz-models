"""Propose open-vocabulary, typed first-stage segments and probe whole-sentence conversion."""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_probe import (DATASET, SYSTEM, diagnose, output_literals, post,
                                           read_rows, request_for, successful, summary)
from structured_input import ReadingLexicon
from verify import distance


PROPOSE = '''你整理拼音输入，为后续模型提供完整句子的中间片段序列。
把 keys 中的拼音切成易理解的词或短语，必要时可以使用音节。用户空格提供边界线索。识别英文、其他语言、数字、型号、标点和 emoji，原样保留其拼写和大小写。人名、专有名词、新词和词表外片段均可出现。
每个 segment 包含 raw、value、kind。忽略 keys 中的 ASCII 分隔空格后，所有 raw 依次连接必须精确等于输入，覆盖每个字符。raw 是原始输入片段。
kind 为 pinyin 时，value 是该片段的合理拼音，可以保守修复漏键、重复、相邻键和交换，不得改写含义。value 使用无空格的小写拼音。kind 为 literal 时，value 与 raw 完全一致。无法确定的原始片段可以标 unknown，value 与 raw 完全一致，交给整句理解。
context 和 memory 帮助判断，不属于待转换输入。不要输出目标中文译文。保留有实际依据的原始拼写，避免把不熟悉的外语和姓名强行改成常见拼音。'''
TYPED_SYSTEM = SYSTEM + '''
segments 是整句的中间表示，value 为实际内容，kind 表示 pinyin、literal 或 unknown。literal 的内容逐字原样保留。unknown 保留开放解释，结合整句理解。segments 之间是表示边界，中文和字面内容的拼接保持输入的实际表达，避免添加展示用空格。'''
SEGMENT_SCHEMA = {
    'type': 'object', 'properties': {'segments': {
        'type': 'array', 'minItems': 1, 'maxItems': 128,
        'items': {'type': 'object', 'properties': {
            'raw': {'type': 'string', 'minLength': 1},
            'value': {'type': 'string', 'minLength': 1},
            'kind': {'type': 'string', 'enum': ['pinyin', 'literal', 'unknown']}},
            'required': ['raw', 'value', 'kind'], 'additionalProperties': False}}},
    'required': ['segments'], 'additionalProperties': False}


def proposal_request(row, feedback=None):
    content = {key: row[key] for key in ('keys', 'context', 'memory')}
    if feedback:
        content['previous_attempt'] = feedback
    return {'model': '52hz-qwen', 'temperature': 0, 'seed': 52, 'max_tokens': 2048,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'first_stage', 'schema': SEGMENT_SCHEMA}},
            'messages': [{'role': 'system', 'content': PROPOSE},
                         {'role': 'user', 'content': json.dumps(content, ensure_ascii=False)}]}


def validate_segments(keys, segments):
    """Keep source coverage and literal copying explicit, while allowing unseen content."""
    compact = keys.replace(' ', '')
    positions = [index for index, char in enumerate(keys) if char != ' ']
    if not isinstance(segments, list) or not segments:
        raise ValueError('missing segments')
    cursor = 0
    result = []
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) != {'raw', 'value', 'kind'}:
            raise ValueError('invalid segment fields')
        raw, value, kind = segment['raw'], segment['value'], segment['kind']
        if not isinstance(raw, str) or not raw or not isinstance(value, str) or not value:
            raise ValueError('empty or invalid segment')
        if not compact.startswith(raw, cursor):
            raise ValueError('segment does not match the original input position')
        end = cursor + len(raw)
        if kind in ('literal', 'unknown'):
            if value != raw:
                raise ValueError('literal and unknown segments must preserve their source text')
        elif kind != 'pinyin' or re.fullmatch('[a-z]+', value) is None or re.fullmatch('[a-z]+', raw) is None:
            raise ValueError('invalid pinyin segment')
        result.append({**segment, 'start': positions[cursor], 'end': positions[end - 1] + 1,
                       'edit_cost': distance(raw, value)})
        cursor = end
    if cursor != len(compact):
        raise ValueError('segments do not cover the complete input')
    return result


def lexical_support(segments, lexicon):
    """A bounded, diagnostic prior. Missing words retain finite support."""
    support = []
    for segment in segments:
        rows = lexicon.by_keys.get(segment['value'], ()) if segment['kind'] == 'pinyin' else ()
        count = sum(count for _, count in rows)
        support.append({'value': segment['value'], 'count': count,
                        'weight': math.log1p(count) / (1 + math.log1p(count)),
                        'known': bool(rows)})
    return support


def typed_request(row, segments):
    payload = request_for(row, ' '.join(segment['value'] for segment in segments))
    payload['messages'][0]['content'] = TYPED_SYSTEM
    content = {'segments': [{'value': segment['value'], 'kind': segment['kind']} for segment in segments],
               'context': row['context'], 'memory': row['memory']}
    payload['messages'][-1]['content'] = json.dumps(content, ensure_ascii=False)
    return payload


def complete(endpoint, request, calls):
    started = perf_counter()
    try:
        packet = post(endpoint, '/v1/chat/completions', request)
        response = json.loads(packet['choices'][0]['message']['content'])
        if not isinstance(response, dict):
            raise ValueError('expected JSON object')
        usage = packet.get('usage', {})
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        response, usage = {'error': str(error)}, {}
    calls.append({'request': request, 'response': response, 'usage': usage,
                  'ms': round((perf_counter() - started) * 1000)})
    return response


def run_case(endpoint, row, lexicon):
    calls = []
    started = perf_counter()
    proposal = complete(endpoint, proposal_request(row), calls)
    try:
        segments = validate_segments(row['keys'], proposal.get('segments'))
        error = None
    except ValueError as failure:
        segments, error = [], str(failure)
    first_ms = round((perf_counter() - started) * 1000)
    keys = ' '.join(segment['value'] for segment in segments) if segments else row['keys']
    response = complete(endpoint, typed_request(row, segments) if segments else request_for(row, keys), calls)
    return {'keys': keys, 'segments': segments, 'proposal_error': error,
            'lexical_support': lexical_support(segments, lexicon), 'first_stage_ms': first_ms,
            'ms': round((perf_counter() - started) * 1000), 'response': response,
            'usage': calls[-1]['usage'], 'calls': calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--lexicon', default='')
    args = parser.parse_args()
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    baseline = {row['id']: row for row in read_rows(args.baseline) if row['mode'] == 'raw'}
    args.output.mkdir(parents=True, exist_ok=False)
    lexicon = ReadingLexicon.load(args.lexicon)
    manifest = {'model': post(args.endpoint, '/props'), 'proposal_system': PROPOSE,
                'second_stage_system': TYPED_SYSTEM, 'lexicon': args.lexicon,
                'baseline': str(args.baseline), 'seed': 52, 'temperature': 0,
                'literal_space_support': 'ASCII spaces are pinyin separators in this dataset'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            result = run_case(args.endpoint, row, lexicon)
            record = {**result, 'id': row['id'], 'base_id': annotation['base_id'], 'mode': 'typed',
                      'passed': successful(annotation, result['response']),
                      'diagnostic': diagnose(result['keys'], annotation),
                      'output_literal_missing': output_literals(result['response'], annotation)}
            records.extend([baseline[row['id']], record])
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], record['passed'], record['ms'], record['proposal_error'], result['keys'], result['response'], flush=True)
    report = summary(records)
    report['typed']['invalid_proposals'] = [row['id'] for row in records if row['mode'] == 'typed' and row['proposal_error']]
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
