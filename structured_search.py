"""Token beam search combining raw llama.cpp probabilities and input alignment costs."""

import json
import math
import os
from dataclasses import dataclass
from time import perf_counter

from pinyin import CJK
from structured_input import InputGraph, constraints_for


@dataclass(frozen=True)
class Settings:
    beam: int = 4
    errors: int = 4
    input_weight: float = 4.0
    probabilities: int = 256
    max_calls: int = 128
    max_steps: int = 128

    @classmethod
    def environment(cls):
        values = {name: convert(os.environ.get('IME_STRUCTURED_' + name.upper(), default))
                  for name, default, convert in (
                      ('beam', 4, int), ('errors', 4, int), ('input_weight', 4.0, float),
                      ('probabilities', 256, int), ('max_calls', 128, int), ('max_steps', 128, int))}
        if any(values[name] < 1 for name in ('beam', 'probabilities', 'max_calls', 'max_steps')) or values['errors'] < 0:
            raise ValueError('结构化解码的搜索预算必须为正数，错误预算可以为零。')
        if not math.isfinite(values['input_weight']) or values['input_weight'] < 0:
            raise ValueError('IME_STRUCTURED_INPUT_WEIGHT 必须是有限的非负数。')
        return cls(**values)


class SearchLimit(Exception):
    pass


class LanguageModel:
    def __init__(self, post, fields, settings):
        self.post, self.settings, self.calls = post, settings, 0
        self.last_scores = None
        # Keys stay exclusively in the input model to avoid counting them twice.
        background = {'context': fields.get('context', ''), 'memory': fields.get('memory', [])}
        messages = [{'role': 'system', 'content': '根据背景续写用户正在写的一句话。只输出下一句话的正文，保留英文、数字和符号。'},
                    {'role': 'user', 'content': json.dumps(background, ensure_ascii=False)}]
        formatted = post('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        self.prompt = post('/tokenize', {'content': formatted['prompt'], 'add_special': True, 'parse_special': True})['tokens']

    def completion(self, tokens, probabilities):
        if self.last_scores is not None:
            previous_tokens, previous_count, previous_row = self.last_scores
            if tokens == previous_tokens and probabilities <= previous_count:
                return previous_row
        if self.calls >= self.settings.max_calls:
            raise SearchLimit()
        self.calls += 1
        payload = {'prompt': self.prompt + list(tokens), 'n_predict': 1, 'n_probs': probabilities,
                   'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
                   'samplers': [], 'repeat_penalty': 1.0, 'grammar': 'root ::= ""'}
        # Sampling EOS avoids server-side buffering of an incomplete UTF-8 output token.
        # top_logprobs remain the unmodified distribution when post_sampling_probs is false.
        packet = self.post('/completion', payload)
        rows = packet.get('completion_probabilities', [])
        if (len(rows) != 1 or rows[0].get('bytes') or
                not math.isfinite(rows[0].get('logprob', float('nan'))) or rows[0]['logprob'] > 0):
            raise ValueError('llama.cpp 没有返回单步 Token 的原始 log probability。')
        self.last_scores = (tokens, probabilities, rows[0])
        return rows[0]


@dataclass
class Hypothesis:
    tokens: tuple
    text: str
    pending: bytes
    lm_score: float
    alignments: list
    score: float


def decoded_piece(pending, data):
    """A token can end partway through a UTF-8 character."""
    combined = pending + bytes(data)
    try:
        return combined.decode('utf-8'), b''
    except UnicodeDecodeError as error:
        if error.reason == 'unexpected end of data':
            return combined[:error.start].decode('utf-8'), combined[error.start:]
        return None


def extensions(model, graph, hypothesis, settings):
    """Increase top-k until omitted raw probabilities cannot enter this parent's beam."""
    count, seen, following = settings.probabilities, set(), []
    minimum_cost = min(state.cost for state in hypothesis.alignments)
    while True:
        row = model.completion(hypothesis.tokens, count)
        alternatives = row.get('top_logprobs', [])
        if not alternatives:
            raise ValueError('llama.cpp 没有返回 top_logprobs。')
        for token in alternatives:
            if token['id'] in seen:
                continue
            seen.add(token['id'])
            logprob = token['logprob']
            if not math.isfinite(logprob) or logprob > 0:
                raise ValueError('Token log probability 必须是有限的非正数。')
            upper = hypothesis.lm_score + logprob - settings.input_weight * minimum_cost
            if len(following) >= settings.beam and upper < following[-1].score:
                return following
            if not token.get('bytes'):
                continue
            piece = decoded_piece(hypothesis.pending, token['bytes'])
            if piece is None:
                continue
            text, pending = piece
            alignments = graph.advance(hypothesis.alignments, text)
            if not alignments or not graph.accepts_partial(alignments, pending):
                continue
            score = hypothesis.lm_score + logprob - settings.input_weight * min(state.cost for state in alignments)
            following.append(Hypothesis(hypothesis.tokens + (token['id'],), hypothesis.text + text,
                                        pending, hypothesis.lm_score + logprob, alignments, score))
            following.sort(key=lambda item: (-item.score, item.tokens))
            del following[settings.beam:]
        if len(alternatives) < count:
            return following
        count *= 4


def search(post, fields, settings):
    started = perf_counter()
    locks = constraints_for(fields)
    graph = InputGraph(fields['keys'], fields.get('context', ''), fields.get('memory', []), locks, settings.errors)
    model = LanguageModel(post, fields, settings)
    beam = [Hypothesis((), '', b'', 0.0, graph.initial(), 0.0)]
    completed, limited, steps = {}, False, 0
    try:
        for steps in range(1, settings.max_steps + 1):
            following = []
            for hypothesis in beam:
                syllables = len(CJK.findall(hypothesis.text))
                endings = graph.complete(hypothesis.alignments, syllables) if not hypothesis.pending and hypothesis.text else []
                if endings:
                    alignment = min(endings, key=lambda state: state.cost)
                    end_token = model.completion(hypothesis.tokens, settings.probabilities)
                    score = hypothesis.lm_score + end_token['logprob'] - settings.input_weight * alignment.cost
                    result = {'text': hypothesis.text, 'score': score, 'lm_score': hypothesis.lm_score,
                              'eos_score': end_token['logprob'], 'input_cost': alignment.cost,
                              'errors': alignment.errors, 'tokens': list(hypothesis.tokens),
                              'alignment': list(alignment.path)}
                    if result['text'] not in completed or score > completed[result['text']]['score']:
                        completed[result['text']] = result
                active = [state for state in hypothesis.alignments if state.position < len(graph.keys)]
                if active:
                    hypothesis.alignments = active
                    following.extend(extensions(model, graph, hypothesis, settings))
            # Compare progress across variable-length model tokens during pruning.
            # Final candidates retain the unnormalized joint score.
            following.sort(key=lambda item: (
                -item.score / max(1, max(state.position for state in item.alignments)), item.tokens))
            beam = following[:settings.beam]
            if not beam:
                break
        else:
            limited = bool(beam)
    except SearchLimit:
        limited = True
    candidates = sorted(completed.values(), key=lambda item: (-item['score'], item['text']))[:settings.beam]
    trace = {'method': 'structured', 'pool': [item['text'] for item in candidates], 'candidates': candidates,
             'model_calls': model.calls, 'steps': steps, 'limited': limited,
             'beam': settings.beam, 'max_errors': settings.errors, 'input_weight': settings.input_weight,
             'alignment_aggregation': 'best_path', 'token_aggregation': 'best_path',
             'pruning': 'token_beam_with_input_progress', 'confidence_calibrated': False,
             'ms': round((perf_counter() - started) * 1000)}
    return candidates, trace


def structured(post, fields, actions):
    """Use the existing preview/commit contract, with an explicitly uncalibrated ranking."""
    if actions == ('ask',):
        fields = dict(fields)
        focus = fields.get('focus', '')
        fields['selected'] = {part: text for part, text in fields.get('selected', {}).items() if part != focus}
        if focus and fields['keys'].count(focus) == 1:
            start = fields['keys'].index(focus)
            fields['selected_spans'] = [lock for lock in fields.get('selected_spans', [])
                                       if (lock['start'], lock['end']) != (start, start + len(focus))]
    candidates, trace = search(post, fields, Settings.environment())
    if not candidates:
        return {'error': '搜索预算内没有找到完整的输入解释。', 'search': trace}
    if actions == ('ask',):
        focus = fields.get('focus', '')
        if not focus or fields['keys'].count(focus) != 1:
            return {'error': 'More 需要唯一的原始输入片段。', 'search': trace}
        start, end = fields['keys'].index(focus), fields['keys'].index(focus) + len(focus)
        options = []
        for candidate in candidates:
            path = candidate['alignment']
            if any(edge['start'] < start < edge['end'] or edge['start'] < end < edge['end'] for edge in path):
                continue
            text = ''.join(edge['text'] for edge in path if start <= edge['start'] and edge['end'] <= end)
            if text and text not in options:
                options.append(text)
        if len(options) < 2:
            return {'error': '搜索预算内没有足够的局部选项。', 'search': trace}
        return {'action': 'ask', 'focus': focus, 'options': options[:4], 'search': trace}
    action = 'preview' if 'preview' in actions else 'commit'
    return {'action': action, 'candidates': [item['text'] for item in candidates[:4]], 'search': trace}
