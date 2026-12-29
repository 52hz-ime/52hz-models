"""Compare complete-sentence representations with a fixed second-stage model."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer import output_schema  # noqa: E402
from tests.benchmark_cases import character_errors  # noqa: E402
from tests.ime_cases import matches  # noqa: E402


SYSTEM = '''你是中文拼音输入法。将用户提供的完整句子转换为要上屏的全文。
keys 包含连续或分隔的拼音，也可能有英文、数字、其他语言和 emoji。空格用于提示拼音分段，片段可能是词、短语或音节；中文输出自行组织完整句子。
保留英文大小写、数字、型号、标点和 emoji。允许合理的按键错误、拼音错漏和音节交换。忠实转换输入，不概括，不回复聊天，不添加输入没有表达的内容。
context 是之前的文字，memory 是参考记忆，它们帮助判断当前输入，不属于待转换内容。
意图明确时返回 commit，candidates 首项为整句。存在结合背景仍然无法区分的实质歧义时返回 ask，只问一处，options 给局部文字，focus 给 keys 中对应的拼音片段，可以去掉分隔空格。'''
DATASET = ROOT / 'tests' / 'fixtures' / 'first_stage_v1'


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def representations(row, annotation):
    reading = annotation['reference_readings'][0]
    examples = reading['segmentations']
    return {'raw': row['keys'],
            'manual-1': ' '.join(examples[0]['tokens']),
            'manual-2': ' '.join(examples[-1]['tokens']),
            'syllables': ' '.join(reading['syllable_control'])}


def request_for(row, keys):
    return {'model': '52hz-qwen', 'temperature': 0, 'seed': 52, 'max_tokens': 256,
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'second_stage', 'schema': output_schema(('commit', 'ask'))}},
            'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': json.dumps({
                             'keys': keys, 'context': row['context'], 'memory': row['memory']}, ensure_ascii=False)}]}


def post(endpoint, path, payload=None):
    request = Request(endpoint.rstrip('/') + path,
                      data=json.dumps(payload).encode() if payload is not None else None,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def diagnose(keys, annotation):
    combined = keys.replace(' ', '')
    distance = min(character_errors(reading['reference_keys'], combined) / max(1, len(reading['reference_keys']))
                   for reading in annotation['reference_readings'])
    cursor = 0
    missing = []
    for span in annotation['literal_spans']:
        start = combined.find(span['text'], cursor)
        if start < 0:
            missing.append(span['text'])
        else:
            cursor = start + len(span['text'])
    return {'reading_distance': distance, 'literal_missing': missing}


def output_literals(reply, annotation):
    candidates = reply.get('candidates')
    if reply.get('action') != 'commit' or not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], str):
        return None
    cursor = 0
    missing = []
    for span in annotation['literal_spans']:
        start = candidates[0].find(span['text'], cursor)
        if start < 0:
            missing.append(span['text'])
        else:
            cursor = start + len(span['text'])
    return missing


def successful(annotation, reply):
    normalized = dict(reply)
    if isinstance(normalized.get('focus'), str):
        normalized['focus'] = normalized['focus'].replace(' ', '')
    return matches(annotation['expected'], normalized)


def summary(records):
    by_mode = defaultdict(list)
    baseline = {row['id']: row for row in records if row['mode'] == 'raw'}
    for row in records:
        by_mode[row['mode']].append(row)
    result = {}
    for mode, rows in by_mode.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row['base_id']].append(int(row['passed']))
        weights = {row['id']: 1 / (len(groups) * len(groups[row['base_id']])) for row in rows}
        timings = sorted(row['ms'] for row in rows)
        result[mode] = {
            'inputs': len(rows), 'base_cases': len(groups), 'passed': sum(row['passed'] for row in rows),
            'task_success': statistics.mean(statistics.mean(group) for group in groups.values()),
            'correct_commits': sum(row['passed'] and row['response'].get('action') == 'commit' for row in rows),
            'correct_asks': sum(row['passed'] and row['response'].get('action') == 'ask' for row in rows),
            'fixed_ids': [row['id'] for row in rows if row['passed'] and not baseline[row['id']]['passed']],
            'regressed_ids': [row['id'] for row in rows if not row['passed'] and baseline[row['id']]['passed']],
            'fixed_weight': sum(weights[row['id']] for row in rows if row['passed'] and not baseline[row['id']]['passed']),
            'regressed_weight': sum(weights[row['id']] for row in rows if not row['passed'] and baseline[row['id']]['passed']),
            'literal_failures': [row['id'] for row in rows if row['diagnostic']['literal_missing']],
            'output_literal_failures': [row['id'] for row in rows if row.get('output_literal_missing')],
            'median_reading_distance': statistics.median(row['diagnostic']['reading_distance'] for row in rows),
            'median_ms': statistics.median(timings), 'p95_ms': timings[math.ceil(0.95 * len(timings)) - 1],
            'median_prompt_tokens': statistics.median(row['usage'].get('prompt_tokens', 0) for row in rows)}
        completion_tokens = [row['usage']['completion_tokens'] for row in rows if 'completion_tokens' in row['usage']]
        result[mode]['median_completion_tokens'] = statistics.median(completion_tokens) if completion_tokens else None
    raw = result.get('raw', {}).get('task_success', 0)
    for values in result.values():
        values['delta'] = values['task_success'] - raw
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    args = parser.parse_args()
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    args.output.mkdir(parents=True, exist_ok=False)
    props = post(args.endpoint, '/props')
    manifest = {'endpoint': args.endpoint, 'model_path': props.get('model_path'),
                'backend': props.get('build_info'), 'slots': props.get('total_slots'),
                'system': SYSTEM, 'temperature': 0, 'seed': 52, 'max_tokens': 256,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            for mode, keys in representations(row, annotation).items():
                request = request_for(row, keys)
                started = perf_counter()
                usage = {}
                try:
                    packet = post(args.endpoint, '/v1/chat/completions', request)
                    usage = packet.get('usage', {})
                    reply = json.loads(packet['choices'][0]['message']['content'])
                    if not isinstance(reply, dict):
                        raise ValueError('expected response object')
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    reply = {'error': str(error)}
                record = {'id': row['id'], 'base_id': annotation['base_id'], 'mode': mode, 'keys': keys,
                          'request': request, 'response': reply, 'usage': usage,
                          'ms': round((perf_counter() - started) * 1000),
                          'passed': successful(annotation, reply), 'diagnostic': diagnose(keys, annotation),
                          'output_literal_missing': output_literals(reply, annotation)}
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                print(row['id'], mode, record['passed'], record['ms'], reply, flush=True)
    report = summary(records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
