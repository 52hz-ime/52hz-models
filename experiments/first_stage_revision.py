"""Propose sentence-level corrections, with source-copy bookkeeping outside the model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_candidates import complete
from experiments.first_stage_eval import evaluate, summarize
from experiments.first_stage_probe import DATASET, post, read_rows
from experiments.second_stage import convert


SYSTEM = '''你负责输入法的第一阶段，输出完整句子的已整理拼音和字面片段，后续转写器只会按你给的读音转写。
先通读整个输入，判断用户最可能表达的整句话，再整理拼音、切分和类型。片段采用容易理解的词或短语，必要时使用音节。
输入可能包含漏键、多键、重复、相邻键误触、相邻字母交换、平翘舌或前后鼻音混用。音节保持输入顺序。合法拼音也可能是错误，不因某个局部能读就停止检查。结合全句比较原样与纠错后的解释。
多个片段边界可能由误触造成。局部纠错应一起考虑，避免补全一个片段后留下重复字母或额外音节。按键多出的孤立字母可以作为多按解释，不能只为用完字母而加入无依据的语气词。
value 是纠错后的拼音，允许音节空格，kind=pinyin。标点、数字、型号、英文、其他语言和 emoji 使用 literal 并精确保留。人名、新词和词表外内容仍可表达，无法解释的原文可标 unknown 原样保留。
只输出整句 segments。无需复制原始片段或计算位置，运行时会单独对齐。context 与 memory 仅供参考，不是输出内容。'''
SCHEMA = {'type': 'object', 'properties': {'segments': {
    'type': 'array', 'minItems': 1, 'maxItems': 128,
    'items': {'type': 'object', 'properties': {
        'kind': {'type': 'string', 'enum': ['pinyin', 'literal', 'unknown']},
        'value': {'type': 'string', 'minLength': 1}},
        'required': ['kind', 'value'], 'additionalProperties': False}}},
    'required': ['segments'], 'additionalProperties': False}


def proposal_request(row):
    return {'model': '52hz-qwen', 'temperature': 0, 'seed': 52, 'max_tokens': 1536,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'first_stage', 'schema': SCHEMA}},
            'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': json.dumps({key: row[key] for key in ('keys', 'context', 'memory')}, ensure_ascii=False)}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--ids', nargs='*')
    args = parser.parse_args()
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'model': post(args.endpoint, '/props'), 'system': SYSTEM, 'schema': SCHEMA,
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'target_use': 'evaluation_after_proposal_only', 'temperature': 0, 'seed': 52}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            if ((args.ids and row['id'] not in args.ids)
                    or annotation.get('scope', {}).get('status') == 'out_of_scope'
                    or annotation['base_id'] in ('algorithm-017', 'algorithm-018', 'algorithm-019')):
                continue
            calls = []
            started = perf_counter()
            proposal = complete(args.endpoint, proposal_request(row), calls)
            proposal_ms = round((perf_counter() - started) * 1000)
            segments = proposal.get('segments', [])
            conversion = convert(args.endpoint, segments, row['context'], row['memory'])
            assessment = evaluate(args.endpoint, row, segments, annotation['expected']['text'])
            passed = conversion['status'] == 'ok' and conversion.get('text') == annotation['expected']['text']
            record = {'id': row['id'], 'base_id': annotation['base_id'], 'mode': 'revision', 'segments': segments,
                      'calls': calls, 'proposal_ms': proposal_ms, 'conversion': conversion,
                      'evaluation': assessment, 'passed': passed, 'conversion_passed': passed}
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
            print(row['id'], passed, assessment['reachable'], proposal_ms,
                  [segment['value'] for segment in segments], conversion.get('text', conversion.get('error')), flush=True)
    if not records:
        raise ValueError('no selected input cases')
    report = summarize(records)
    report['revision']['passed'] = sum(row['passed'] for row in records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
