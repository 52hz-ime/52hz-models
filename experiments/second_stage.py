"""Fixed whole-sentence transcription backend for first-stage experiments."""

import json
import re
from functools import lru_cache
from time import perf_counter

from experiments.constrained_decoding import READERS
from experiments.first_stage_probe import post
from pinyin import units_of
from syllables import LONGEST, SYLLABLES


VERSION = 'strict-transcription-v2'
SYSTEM = '''你是拼音转写器，将完整句子的 segments 转成正文。
pinyin 是已经整理好的无声调拼音，按给定读音选择汉字，每个读音都要对应，不自行修正拼音、交换音节或改写句子。片段可以包含一个音节、词或短语，结合完整句子选字。
literal 和 unknown 按 value 逐字原样复制，保持英文大小写、数字、其他语言、emoji 和标点。片段边界只表示输入的组织方式，拼接正文时不添加分隔空格。
只输出正文。保留输入标点，不补充标点和内容。context 与 memory 只帮助选字，不属于待转换内容。'''
EXAMPLES = (
    ('今天晚上吃饭。', ''),
    ('明天9点开总结会', '会议安排：'),
    ('我在火车站', '车票订好了。'),
    ('我要买一个iPhone15', ''),
    ('这个问题我们明天再讨论吧', ''),
)


class InvalidRepresentation(ValueError):
    pass


@lru_cache(maxsize=4096)
def pinyin_moves(value):
    """Keep every exact syllable boundary that can reach the end of one fragment."""
    if re.fullmatch('[a-z]+', value) is None:
        raise InvalidRepresentation('pinyin 片段必须由小写拼音字母组成。')
    alive = {len(value)}
    moves = {}
    for start in range(len(value) - 1, -1, -1):
        choices = []
        for end in range(start + 1, min(len(value), start + LONGEST) + 1):
            reading = value[start:end]
            if end in alive and reading in SYLLABLES and reading in READERS:
                choices.append((end, reading))
        if choices:
            moves[start] = tuple(choices)
            alive.add(start)
    if 0 not in alive:
        raise InvalidRepresentation(f'pinyin 片段无法按精确读音切分：{value}')
    return moves


def parts_of(segments):
    if not isinstance(segments, list) or not segments:
        raise InvalidRepresentation('需要完整句子的非空片段序列。')
    parts = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise InvalidRepresentation('无效的中间片段。')
        kind, value = segment.get('kind'), segment.get('value')
        if not isinstance(value, str) or not value:
            raise InvalidRepresentation('中间片段内容必须为非空文本。')
        if kind == 'pinyin':
            words = value.split()
            if not words:
                raise InvalidRepresentation('拼音片段为空。')
            for word in words:
                pinyin_moves(word)
                parts.append(('pinyin', word))
        elif kind in ('literal', 'unknown'):
            parts.append((kind, value))
        else:
            raise InvalidRepresentation('未知的中间片段类型。')
    return parts


def grammar_for(parts):
    roots, rules, readings = [], [], set()
    for index, (kind, value) in enumerate(parts):
        if kind != 'pinyin':
            roots.append(json.dumps(value, ensure_ascii=False))
            continue
        roots.append(f'p{index}n0')
        for start, choices in sorted(pinyin_moves(value).items()):
            alternatives = []
            for end, reading in choices:
                readings.add(reading)
                following = f' p{index}n{end}' if end < len(value) else ''
                alternatives.append(f'r{reading}' + following)
            rules.append(f'p{index}n{start} ::= ' + ' | '.join(alternatives))
    # READERS contains CJK characters, so these classes need no metacharacter escaping.
    rules.extend(f'r{reading} ::= [' + ''.join(sorted(set(READERS[reading]))) + ']'
                 for reading in sorted(readings))
    return chr(10).join(['root ::= ' + ' '.join(roots), *rules])


def matches_parts(parts, text):
    """Validate the exact input language independently of the model's grammar handling."""
    offsets = {0}
    for kind, value in parts:
        if kind != 'pinyin':
            offsets = {offset + len(value) for offset in offsets if text.startswith(value, offset)}
            continue
        positions = {0: offsets}
        for start, choices in sorted(pinyin_moves(value).items()):
            for offset in positions.get(start, ()):
                if offset >= len(text):
                    continue
                for end, reading in choices:
                    if text[offset] in READERS[reading]:
                        positions.setdefault(end, set()).add(offset + 1)
        offsets = positions.get(len(value), set())
    return len(text) in offsets


def request_for(segments, context='', memory=()):
    parts = parts_of(segments)
    examples = []
    for text, background in EXAMPLES:
        values = [{'kind': 'pinyin' if chinese else 'literal', 'value': readings[0]}
                  for char, readings, chinese in units_of(text)]
        examples.extend([{'role': 'user', 'content': user_content(values, background, ())},
                         {'role': 'assistant', 'content': text}])
    payload = {'model': '52hz-qwen', 'temperature': 0, 'seed': 52, 'max_tokens': 256,
               'grammar': grammar_for(parts),
               'messages': [{'role': 'system', 'content': SYSTEM}, *examples,
                            {'role': 'user', 'content': user_content(segments, context, memory)}]}
    return parts, payload


def user_content(segments, context, memory):
    lines = [f'上文：{context}'] if context else []
    lines.extend(f'记忆：{item}' for item in memory)
    lines.append('整句：' + ' '.join(segment['value'] for segment in segments))
    literals = [segment['value'] for segment in segments if segment['kind'] in ('literal', 'unknown')]
    lines.append('原样片段：' + json.dumps(literals, ensure_ascii=False))
    return chr(10).join(lines)


def convert(endpoint, segments, context='', memory=()):
    started = perf_counter()
    try:
        parts, request = request_for(segments, context, memory)
    except InvalidRepresentation as error:
        return {'backend': VERSION, 'status': 'invalid_representation', 'error': str(error),
                'ms': round((perf_counter() - started) * 1000)}
    if all(kind != 'pinyin' for kind, value in parts):
        text = ''.join(value for kind, value in parts)
        return {'backend': VERSION, 'status': 'ok', 'text': text, 'verified': True, 'usage': {},
                'model_called': False, 'ms': round((perf_counter() - started) * 1000)}
    result = {'backend': VERSION, 'request': request, 'model_called': True}
    try:
        packet = post(endpoint, '/v1/chat/completions', request)
        choice = packet['choices'][0]
        text = choice['message']['content']
        result.update(text=text, usage=packet.get('usage', {}), finish_reason=choice.get('finish_reason'))
        if choice.get('finish_reason') != 'stop' or not isinstance(text, str) or not matches_parts(parts, text):
            result.update(status='backend_failure', verified=False, error='第二阶段输出未满足输入读音和字面内容契约。')
        else:
            result.update(status='ok', verified=True)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result.update(status='backend_failure', verified=False, error=str(error))
    return {**result, 'ms': round((perf_counter() - started) * 1000)}
