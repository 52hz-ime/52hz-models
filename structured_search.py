"""Token beam search combining raw llama.cpp probabilities and input alignment costs."""

import json
import math
import os
from dataclasses import dataclass
from time import perf_counter

from pinyin import CJK
from structured_input import InputGraph, constraints_for


def alignment_cost(state):
    return state.cost + state.reading_cost


@dataclass(frozen=True)
class Settings:
    beam: int = 4
    errors: int = 4
    input_weight: float = 2.0
    probabilities: int = 256
    max_calls: int = 128
    max_steps: int = 128
    conditioned: int = 1
    words: int = 2
    retain: int = 1

    @classmethod
    def environment(cls):
        values = {name: convert(os.environ.get('IME_STRUCTURED_' + name.upper(), default))
                  for name, default, convert in (
                      ('beam', 4, int), ('errors', 4, int), ('input_weight', 2.0, float),
                      ('probabilities', 256, int), ('max_calls', 128, int), ('max_steps', 128, int),
                      ('conditioned', 1, int), ('words', 2, int), ('retain', 1, int))}
        if any(values[name] < 1 for name in ('beam', 'probabilities', 'max_calls', 'max_steps')) or values['errors'] < 0:
            raise ValueError('结构化解码的搜索预算必须为正数，错误预算可以为零。')
        if not math.isfinite(values['input_weight']) or values['input_weight'] < 0:
            raise ValueError('IME_STRUCTURED_INPUT_WEIGHT 必须是有限的非负数。')
        if values['conditioned'] not in (0, 1) or values['words'] < 0:
            raise ValueError('CONDITIONED 必须是 0 或 1，WORDS 必须为非负数。')
        if not 1 <= values['retain'] <= values['beam']:
            raise ValueError('RETAIN 必须介于 1 和 BEAM 之间。')
        return cls(**values)


class SearchLimit(Exception):
    pass


class LanguageModel:
    def __init__(self, post, fields, settings):
        self.post, self.settings, self.calls = post, settings, 0
        self.scores = {}
        self.text_scores = {}
        self.reserved = 0
        background = {'context': fields.get('context', ''), 'memory': fields.get('memory', [])}
        messages = [{'role': 'system', 'content': '根据背景续写用户正在写的一句话。只输出下一句话的正文，保留英文、数字和符号。'},
                    {'role': 'user', 'content': json.dumps(background, ensure_ascii=False)}]
        if settings.conditioned:
            from infer import hint_messages
            messages = hint_messages(fields)
        formatted = post('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        self.prompt = post('/tokenize', {'content': formatted['prompt'], 'add_special': True, 'parse_special': True})['tokens']

    def completion(self, tokens, probabilities):
        if tokens in self.scores:
            previous_count, previous_row = self.scores[tokens]
            if probabilities <= previous_count:
                return previous_row
        if self.calls >= self.settings.max_calls - self.reserved:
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
        self.scores[tokens] = (probabilities, rows[0])
        return rows[0]

    def score_text(self, tokens, text):
        """Force a literal continuation and retain probabilities before the grammar mask."""
        if (tokens, text) in self.text_scores:
            return self.text_scores[tokens, text]
        if self.calls >= self.settings.max_calls - self.reserved:
            raise SearchLimit()
        self.calls += 1
        payload = {'prompt': self.prompt + list(tokens), 'n_predict': max(32, len(text.encode('utf-8')) * 2 + 4),
                   'n_probs': 1, 'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
                   'samplers': [], 'repeat_penalty': 1.0,
                   'grammar': 'root ::= ' + json.dumps(text, ensure_ascii=False)}
        packet = self.post('/completion', payload)
        rows = packet.get('completion_probabilities', [])
        if packet.get('content') != text or packet.get('stop_type') != 'eos' or not rows:
            raise ValueError('llama.cpp 没有完成指定文本的原始概率评分。')
        if rows[-1].get('bytes') or any(not math.isfinite(row.get('logprob', float('nan'))) or row['logprob'] > 0 for row in rows):
            raise ValueError('文本评分缺少 EOS 或有效的原始 log probability。')
        if b''.join(bytes(row['bytes']) for row in rows[:-1]) != text.encode('utf-8'):
            raise ValueError('文本评分的 Token 字节与指定文本不一致。')
        result = tuple(row['id'] for row in rows[:-1]), sum(row['logprob'] for row in rows[:-1]), rows[-1]['logprob']
        self.text_scores[tokens, text] = result
        return result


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
    """Retain token alternatives at each reachable input position within adaptive top-k."""
    count, seen, following = settings.probabilities, set(), []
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
            if not token.get('bytes'):
                continue
            piece = decoded_piece(hypothesis.pending, token['bytes'])
            if piece is None:
                continue
            text, pending = piece
            alignments = graph.advance(hypothesis.alignments, text)
            if not alignments or not graph.accepts_partial(alignments, pending):
                continue
            alignments = graph.rescore_readings(alignments, hypothesis.text + text)
            score = hypothesis.lm_score + logprob - settings.input_weight * min(map(alignment_cost, alignments))
            following.append(Hypothesis(hypothesis.tokens + (token['id'],), hypothesis.text + text,
                                        pending, hypothesis.lm_score + logprob, alignments, score))
        if len(following) >= settings.beam or len(alternatives) < count:
            break
        count *= 4
    # enqueue scores each input position using only the alignments at that position.
    # A cheaper alignment elsewhere must not evict a better prefix from this beam.
    return following


def candidate_record(hypothesis, alignment, eos_score, settings, source):
    return {'text': hypothesis.text,
            'score': hypothesis.lm_score + eos_score - settings.input_weight * alignment_cost(alignment),
            'lm_score': hypothesis.lm_score, 'eos_score': eos_score, 'input_cost': alignment.cost,
            'reading_cost': alignment.reading_cost, 'errors': alignment.errors,
            'tokens': list(hypothesis.tokens), 'alignment': list(alignment.path), 'source': source}


def keep_candidate(completed, result):
    if result['text'] not in completed or result['score'] > completed[result['text']]['score']:
        completed[result['text']] = result


def enqueue(agenda, hypothesis, graph, settings, events):
    """Retain independent token prefixes at each consumed-input position."""
    groups = {}
    for state in hypothesis.alignments:
        groups.setdefault(state.position, []).append(state)
    for position, alignments in groups.items():
        score = hypothesis.lm_score - settings.input_weight * min(map(alignment_cost, alignments))
        branch = Hypothesis(hypothesis.tokens, hypothesis.text, hypothesis.pending, hypothesis.lm_score, alignments, score)
        bucket = agenda.setdefault(position, [])
        existing = next((item for item in bucket if item.tokens == branch.tokens), None)
        if existing is not None:
            existing.alignments = graph.merge(existing.alignments + branch.alignments)
            existing.score = existing.lm_score - settings.input_weight * min(map(alignment_cost, existing.alignments))
        else:
            bucket.append(branch)
        bucket.sort(key=lambda item: (-item.score, item.tokens))
        removed = bucket[settings.beam:]
        del bucket[settings.beam:]
        if removed:
            events.append({'position': position, 'offered': hypothesis.text,
                           'kept': [item.text for item in bucket], 'pruned': [item.text for item in removed]})


def take_hypothesis(agenda, graph, settings):
    """Expand the most promising token prefix with all of its retained alignments."""
    best = min((item for bucket in agenda.values() for item in bucket),
               key=lambda item: (-(item.lm_score - settings.input_weight * min(state.cost for state in item.alignments)),
                                 -max(state.position for state in item.alignments), item.tokens))
    states = []
    for position, bucket in list(agenda.items()):
        states.extend(state for item in bucket if item.tokens == best.tokens for state in item.alignments)
        remaining = [item for item in bucket if item.tokens != best.tokens]
        if remaining:
            agenda[position] = remaining
        else:
            del agenda[position]
    alignments = graph.merge(states)
    score = best.lm_score - settings.input_weight * min(map(alignment_cost, alignments))
    return Hypothesis(best.tokens, best.text, best.pending, best.lm_score, alignments, score)


def search(post, fields, settings, propose=None):
    started = perf_counter()
    locks = constraints_for(fields)
    graph = InputGraph(fields['keys'], fields.get('context', ''), fields.get('memory', []), locks, settings.errors)
    model = LanguageModel(post, fields, settings)
    agenda = {0: [Hypothesis((), '', b'', 0.0, graph.initial(), 0.0)]}
    completed, limited, steps, events = {}, False, 0, []
    proposal_trace = {'requested': propose is not None, 'accepted': False}
    bound_pruned = 0
    if propose is not None:
        proposal = propose(fields)
        texts = proposal.get('candidates', [])
        if texts:
            text = texts[0]
            states = graph.rescore_readings(graph.advance(graph.initial(), text), text)
            endings = graph.complete(states, len(CJK.findall(text)))
            proposal_trace.update(text=text, reachable=bool(endings))
            proposals = [(text, endings)] if endings else []
            if not endings:
                # Recover a one-character overgeneration without weakening input constraints.
                repairs = {}
                for index, char in enumerate(text):
                    if not CJK.fullmatch(char):
                        continue
                    revised = text[:index] + text[index + 1:]
                    states = graph.rescore_readings(graph.advance(graph.initial(), revised), revised)
                    complete = graph.complete(states, len(CJK.findall(revised)))
                    if complete:
                        repairs[revised] = complete
                proposals = sorted(repairs.items(), key=lambda item: (
                    min(map(alignment_cost, item[1])), item[0]))[:settings.beam]
                proposal_trace['repairs'] = [item[0] for item in proposals]
            for revised, endings in proposals:
                tokens, lm_score, eos = model.score_text((), revised)
                hypothesis = Hypothesis(tokens, revised, b'', lm_score, endings, 0)
                keep_candidate(completed, candidate_record(hypothesis, min(endings, key=alignment_cost), eos, settings, 'hint'))
                proposal_trace['accepted'] = True
        elif proposal.get('error'):
            proposal_trace['error'] = proposal['error']
    model.reserved = min(settings.beam, settings.max_calls // 4)
    try:
        while agenda and steps < settings.max_steps:
            steps += 1
            hypothesis = take_hypothesis(agenda, graph, settings)
            position = min(state.position for state in hypothesis.alignments)
            syllables = len(CJK.findall(hypothesis.text))
            endings = graph.complete(hypothesis.alignments, syllables) if not hypothesis.pending and hypothesis.text else []
            if endings:
                alignment = min(endings, key=alignment_cost)
                end_token = model.completion(hypothesis.tokens, settings.probabilities)
                keep_candidate(completed, candidate_record(hypothesis, alignment, end_token['logprob'], settings, 'beam'))
            # Future log probabilities and edit costs can only lower this bound.
            upper_bound = hypothesis.lm_score - settings.input_weight * min(state.cost for state in hypothesis.alignments)
            scores = sorted((item['score'] for item in completed.values()), reverse=True)
            incumbent = scores[settings.retain - 1] if len(scores) >= settings.retain else -math.inf
            if upper_bound < incumbent:
                bound_pruned += 1
                events.append({'position': position, 'pruned': [hypothesis.text],
                               'reason': 'score_bound', 'upper_bound': upper_bound, 'threshold': incumbent})
                continue
            active = [state for state in hypothesis.alignments if state.position < len(graph.keys)]
            if active:
                hypothesis.alignments = active
                options = extensions(model, graph, hypothesis, settings)
                words = {}
                if settings.words and not hypothesis.pending:
                    positions = dict.fromkeys(state.position for state in sorted(active, key=alignment_cost))
                    for start in positions:
                        words.update(dict.fromkeys(graph.word_options(start, settings.words)))
                        if len(words) >= settings.words:
                            break
                for word in list(words)[:settings.words]:
                    states = graph.advance(hypothesis.alignments, word)
                    if not states:
                        continue
                    tokens, word_score, eos = model.score_text(hypothesis.tokens, word)
                    text = hypothesis.text + word
                    states = graph.rescore_readings(states, text)
                    branch = Hypothesis(hypothesis.tokens + tokens, text, b'', hypothesis.lm_score + word_score,
                                        states, 0)
                    options.append(branch)
                    endings = graph.complete(states, len(CJK.findall(text)))
                    if endings:
                        keep_candidate(completed, candidate_record(branch, min(endings, key=alignment_cost), eos, settings, 'word'))
                events.append({'position': position, 'expanded': hypothesis.text,
                               'extensions': [item.text for item in options]})
                for branch in options:
                    enqueue(agenda, branch, graph, settings, events)
        limited = bool(agenda)
    except SearchLimit:
        limited = True
    model.reserved = 0
    # Compare complete texts using one scoring entry point, independent of discovery tokenization.
    finalists = sorted(completed.values(), key=lambda item: (-item['score'], item['text']))[:settings.beam]
    for result in finalists:
        try:
            tokens, lm_score, eos = model.score_text((), result['text'])
        except SearchLimit:
            limited = True
            break
        result.update(tokens=list(tokens), lm_score=lm_score, eos_score=eos,
                      score=lm_score + eos - settings.input_weight * (result['input_cost'] + result['reading_cost']))
    candidates = sorted(finalists, key=lambda item: (-item['score'], item['text']))
    trace = {'method': 'structured', 'pool': [item['text'] for item in candidates], 'candidates': candidates,
             'model_calls': model.calls, 'steps': steps, 'limited': limited,
             'beam': settings.beam, 'max_errors': settings.errors, 'input_weight': settings.input_weight,
             'alignment_aggregation': 'best_path', 'token_aggregation': 'best_path',
             'pruning': 'best_first_position_beam', 'confidence_calibrated': False,
             'conditioned_on_keys': bool(settings.conditioned), 'word_expansions': settings.words,
             'proposal': proposal_trace, 'events': events, 'bound_pruned': bound_pruned,
             'retain': settings.retain,
             'initial_top_k': settings.probabilities, 'candidate_expansion': 'adaptive_top_k',
             'ms': round((perf_counter() - started) * 1000)}
    return candidates, trace


def structured(post, fields, actions, propose=None):
    """Use the existing preview/commit contract, with an explicitly uncalibrated ranking."""
    if actions == ('ask',):
        fields = dict(fields)
        focus = fields.get('focus', '')
        fields['selected'] = {part: text for part, text in fields.get('selected', {}).items() if part != focus}
        if focus and fields['keys'].count(focus) == 1:
            start = fields['keys'].index(focus)
            fields['selected_spans'] = [lock for lock in fields.get('selected_spans', [])
                                       if (lock['start'], lock['end']) != (start, start + len(focus))]
    settings = Settings.environment()
    if actions == ('ask',):
        from dataclasses import replace
        settings = replace(settings, retain=settings.beam)
    candidates, trace = search(post, fields, settings, propose)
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
