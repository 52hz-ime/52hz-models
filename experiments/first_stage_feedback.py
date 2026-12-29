"""Revise first-stage proposals using source checks and complete-sentence feedback."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.first_stage_candidates import (PROPOSE, TYPED_SYSTEM, complete, lexical_support,
                                                proposal_request, typed_request, validate_segments)
from experiments.first_stage_probe import (DATASET, diagnose, output_literals, post, read_rows,
                                           request_for, successful, summary)
from structured_input import ReadingLexicon
from verify import align, distance, summary as alignment_summary


FEEDBACK = '''本轮可参考 previous_attempt 的原始提议、输入覆盖检查和全文转换结果。
修正错误的来源片段。允许一个 pinyin value 内包含多个空格分隔的拼音单元，raw 仍需精确覆盖原始字母。
结合整句重新检查可疑的切分、错漏键和类型。若先前结果错误，将修订落实到拼音片段与字面类型。不要把下游文本中没有按键依据的改写当作目标。'''
SCORE_SYSTEM = '''你是输入法，根据当前按键和背景转换全文。忠实于按键表达，保持原始英文、其他语言、数字、标点和 emoji，修复合理按键错误。只输出最终正文，避免添加内容、标点和展示空格。'''


def normalize_segments(keys, segments):
    if not isinstance(segments, list):
        raise ValueError('missing segments')
    normalized = []
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get('raw'), str) or not isinstance(segment.get('value'), str):
            raise ValueError('invalid segment')
        raw, value = segment['raw'], segment['value']
        if raw and not raw.replace(' ', '') and not value.replace(' ', ''):
            continue
        raw = raw.replace(' ', '')
        if segment.get('kind') == 'pinyin':
            if re.fullmatch('[a-z]+(?: +[a-z]+)*', value) is None:
                raise ValueError('invalid pinyin characters')
            value = ' '.join(value.split())
        normalized.append({**segment, 'raw': raw, 'value': value})
    checked = validate_segments(keys, [{**segment, 'value': segment['value'].replace(' ', '')}
                                       if segment.get('kind') == 'pinyin' else segment for segment in normalized])
    return [{**checked_segment, 'value': segment['value']} for checked_segment, segment in zip(checked, normalized)]


def align_segments(keys, segments, max_source_edits=4):
    """Recover contiguous source spans when the proposal copied its raw fields inaccurately."""
    try:
        return normalize_segments(keys, segments)
    except ValueError:
        pass
    if not isinstance(segments, list) or not segments:
        raise ValueError('missing segments')
    compact = keys.replace(' ', '')
    hints = []
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) != {'raw', 'value', 'kind'}:
            raise ValueError('invalid segment fields')
        raw, value = segment['raw'], segment['value']
        if not isinstance(raw, str) or not raw or not isinstance(value, str) or not value:
            raise ValueError('invalid segment text')
        if not raw.replace(' ', '') and not value.replace(' ', ''):
            continue
        raw = raw.replace(' ', '')
        kind = segment['kind']
        if kind == 'pinyin':
            if re.fullmatch('[a-z]+', raw) is None or re.fullmatch('[a-z]+(?: +[a-z]+)*', value) is None:
                raise ValueError('invalid pinyin characters')
        elif kind not in ('literal', 'unknown') or raw != value:
            raise ValueError('invalid literal or unknown segment')
        hints.append({**segment, 'raw': raw})
    states = {0: (0, [])}
    for hint in hints:
        following = {}
        for start, (cost, path) in states.items():
            remaining = max_source_edits - cost
            ends = range(max(start + 1, start + len(hint['raw']) - remaining),
                         min(len(compact), start + len(hint['raw']) + remaining) + 1)
            for end in ends:
                raw = compact[start:end]
                if hint['kind'] == 'pinyin':
                    if re.fullmatch('[a-z]+', raw) is None:
                        continue
                    added = distance(hint['raw'], raw)
                else:
                    if raw != hint['value']:
                        continue
                    added = 0
                total = cost + added
                if total <= max_source_edits and (end not in following or total < following[end][0]):
                    following[end] = (total, path + [{**hint, 'raw': raw}])
        states = following
    if len(compact) not in states:
        raise ValueError('cannot align the proposal within the source-copy budget')
    return normalize_segments(keys, states[len(compact)][1])


def check_text(row, reply):
    candidates = reply.get('candidates')
    if reply.get('action') != 'commit' or not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], str):
        return None
    return align(row['keys'].replace(' ', ''), candidates[0])


def score_text(endpoint, row, text, calls):
    """Use one raw-input prompt for every candidate, including EOS and unmasked probabilities."""
    started = perf_counter()
    messages = [{'role': 'system', 'content': SCORE_SYSTEM},
                {'role': 'user', 'content': json.dumps({key: row[key] for key in ('keys', 'context', 'memory')}, ensure_ascii=False)}]
    try:
        formatted = post(endpoint, '/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        request = {'prompt': formatted['prompt'], 'n_predict': max(32, len(text.encode('utf-8')) * 2 + 4),
                   'n_probs': 1, 'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
                   'samplers': [], 'repeat_penalty': 1.0, 'grammar': 'root ::= ' + json.dumps(text, ensure_ascii=False)}
        packet = post(endpoint, '/completion', request)
        probabilities = packet.get('completion_probabilities', [])
        if (packet.get('content') != text or packet.get('stop_type') != 'eos' or not probabilities
                or probabilities[-1].get('bytes') or any(not math.isfinite(token.get('logprob', float('nan')))
                or token['logprob'] > 0 for token in probabilities)
                or b''.join(bytes(token['bytes']) for token in probabilities[:-1]) != text.encode('utf-8')):
            raise ValueError('invalid forced-text probabilities')
        value = sum(token['logprob'] for token in probabilities)
        record = {'text': text, 'lm_score': value,
                  'tokens': [token['id'] for token in probabilities], 'token_logprobs': [token['logprob'] for token in probabilities]}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        value, record = None, {'text': text, 'error': str(error)}
    calls.append({'stage': 'common_text_score', **record, 'ms': round((perf_counter() - started) * 1000)})
    return value


def run_case(endpoint, row, lexicon, input_weight=2.0, source_alignment=False, max_rounds=2):
    calls, attempts = [], []
    started = perf_counter()
    baseline_request = request_for(row, row['keys'])
    baseline_request['messages'][0]['content'] = TYPED_SYSTEM
    raw = complete(endpoint, baseline_request, calls)
    raw_ms = round((perf_counter() - started) * 1000)
    raw_usage = calls[-1]['usage']
    feedback = None
    seen = {}
    for round_number in range(max_rounds):
        request = proposal_request(row, feedback)
        if round_number:
            request['messages'][0]['content'] = PROPOSE + FEEDBACK
        proposal = complete(endpoint, request, calls)
        try:
            segments = (align_segments if source_alignment else normalize_segments)(row['keys'], proposal.get('segments'))
            error = None
        except ValueError as failure:
            segments, error = [], str(failure)
        signature = json.dumps([(segment['value'], segment['kind']) for segment in segments], ensure_ascii=False)
        repeated = bool(segments) and signature in seen
        reply = None
        if repeated:
            reply = seen[signature]
        elif segments:
            reply = complete(endpoint, typed_request(row, segments), calls)
        if segments:
            seen[signature] = reply
        report = check_text(row, reply) if reply else None
        attempt = {'round': round_number + 1, 'proposal': proposal, 'proposal_error': error,
                   'segments': segments, 'response': reply, 'lexical_support': lexical_support(segments, lexicon),
                   'alignment': alignment_summary(report) if report else None, 'repeated': repeated}
        attempts.append(attempt)
        if repeated:
            break
        if not error and report and report['consistent'] and not report['doubts'] and not report['skipped']:
            break
        feedback = {'proposal': proposal, 'coverage_error': error, 'converted': reply,
                    'input_alignment': report}
    candidates = {}
    offers = [('raw', raw, None)] + [(f'round-{attempt["round"]}', attempt['response'], attempt) for attempt in attempts]
    for source, reply, attempt in offers:
        report = check_text(row, reply) if reply else None
        if report is None:
            continue
        text = reply['candidates'][0]
        candidates.setdefault(text, {'text': text, 'response': reply, 'sources': [], 'input_cost': report['cost'],
                                     'consistent': report['consistent'], 'attempt': attempt})['sources'].append(source)
    for candidate in candidates.values():
        lm_score = score_text(endpoint, row, candidate['text'], calls)
        candidate['lm_score'] = lm_score
        candidate['score'] = lm_score - input_weight * candidate['input_cost'] if lm_score is not None else None
    scored = [candidate for candidate in candidates.values() if candidate['score'] is not None]
    winner = max(scored, key=lambda candidate: candidate['score']) if scored else None
    response = winner['response'] if winner else raw
    attempt = winner['attempt'] if winner else None
    keys = ' '.join(segment['value'] for segment in attempt['segments']) if attempt else row['keys']
    return {'response': response, 'keys': keys, 'attempts': attempts, 'candidates': list(candidates.values()),
            'winner_sources': winner['sources'] if winner else ['raw'], 'calls': calls,
            'ms': round((perf_counter() - started) * 1000),
            'usage': {'prompt_tokens': sum(call.get('usage', {}).get('prompt_tokens', 0) for call in calls),
                      'completion_tokens': sum(call.get('usage', {}).get('completion_tokens', 0) for call in calls)},
            'baseline': {'response': raw, 'ms': raw_ms, 'usage': raw_usage}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--lexicon', default='')
    parser.add_argument('--input-weight', type=float, default=2.0)
    parser.add_argument('--source-alignment', action='store_true')
    parser.add_argument('--max-rounds', type=int, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.input_weight) or args.input_weight < 0:
        parser.error('--input-weight must be finite and nonnegative')
    if args.max_rounds < 1:
        parser.error('--max-rounds must be positive')
    inputs = read_rows(args.dataset / 'inputs.jsonl')
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'model': post(args.endpoint, '/props'), 'proposal_system': PROPOSE, 'feedback_system': FEEDBACK,
                'second_stage_system': TYPED_SYSTEM, 'score_system': SCORE_SYSTEM, 'input_weight': args.input_weight,
                'lexicon': args.lexicon, 'lexicon_role': 'diagnostic', 'max_proposal_rounds': args.max_rounds,
                'source_alignment': args.source_alignment,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'dataset_sha256': {name: hashlib.sha256((args.dataset / name).read_bytes()).hexdigest()
                                   for name in ('inputs.jsonl', 'annotations.jsonl')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    lexicon = ReadingLexicon.load(args.lexicon)
    records = []
    with (args.output / 'responses.jsonl').open('w', encoding='utf-8') as handle:
        for row in inputs:
            annotation = annotations[row['id']]
            result = run_case(args.endpoint, row, lexicon, args.input_weight, args.source_alignment, args.max_rounds)
            baseline = result.pop('baseline')
            for mode, value, keys in [('raw', baseline, row['keys']), ('feedback', result, result['keys'])]:
                record = {**value, 'id': row['id'], 'base_id': annotation['base_id'], 'mode': mode, 'keys': keys,
                          'passed': successful(annotation, value['response']), 'diagnostic': diagnose(keys, annotation),
                          'output_literal_missing': output_literals(value['response'], annotation)}
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), file=handle, flush=True)
                print(row['id'], mode, record['passed'], record['ms'], value['response'], flush=True)
    report = summary(records)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
