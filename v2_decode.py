"""Algorithm-owned V2 decoding using raw next-token probabilities only."""

import json
import math
from dataclasses import dataclass
from time import perf_counter

from pinyin import CJK
from structured_search import decoded_piece
from v2_input import V2InputGraph


LANGUAGE_SYSTEM = '你在续写中文文本。根据上文和参考记忆，写出自然、完整的一句话。保留必要的英文、数字和符号。只输出正文。'


@dataclass(frozen=True)
class Config:
    beam: int = 4
    errors: int = 4
    input_weight: float = 2.0
    copy_weight: float = 1.0
    boundary_weight: float = 0.3
    top_k: int = 1024
    max_calls: int = 128
    max_steps: int = 256
    progress_schedule: bool = True

    def __post_init__(self):
        for name in ('beam', 'top_k', 'max_calls', 'max_steps'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.errors) is not int or self.errors < 0:
            raise ValueError('errors must be a nonnegative integer')
        if any(not math.isfinite(value) or value < 0 for value in
               (self.input_weight, self.copy_weight, self.boundary_weight)):
            raise ValueError('weights must be finite and nonnegative')


class BudgetExceeded(Exception):
    pass


class ForwardModel:
    def __init__(self, post, context, memory, config):
        self.post = post
        self.config = config
        self.calls = []
        self.cache = {}
        self.reserved = 0
        messages = [{'role': 'system', 'content': LANGUAGE_SYSTEM},
                    {'role': 'user', 'content': json.dumps({'context': context, 'memory': memory}, ensure_ascii=False)}]
        formatted = post('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        self.prompt = post('/tokenize', {'content': formatted['prompt'], 'add_special': True, 'parse_special': True})['tokens']

    def distribution(self, prefix, count=None):
        count = count or self.config.top_k
        if prefix in self.cache and self.cache[prefix][0] >= count:
            return self.cache[prefix][1]
        if len(self.calls) >= self.config.max_calls - self.reserved:
            raise BudgetExceeded()
        started = perf_counter()
        packet = self.post('/completion', {
            'prompt': self.prompt + list(prefix), 'n_predict': 1, 'n_probs': count,
            'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
            'samplers': [], 'repeat_penalty': 1.0, 'grammar': 'root ::= ""'})
        rows = packet.get('completion_probabilities', [])
        if (len(rows) != 1 or rows[0].get('bytes') or
                not math.isfinite(rows[0].get('logprob', float('nan'))) or rows[0]['logprob'] > 0):
            raise ValueError('backend must return raw next-token probabilities and EOS')
        self.calls.append({'prefix': list(prefix), 'top_k': count, 'ms': round((perf_counter() - started) * 1000)})
        self.cache[prefix] = count, rows[0]
        return rows[0]

    def score_text(self, text):
        tokens = self.post('/tokenize', {'content': text, 'add_special': False, 'parse_special': False})['tokens']
        prefix, total = (), 0.0
        for token_id in tokens:
            count, found = self.config.top_k, None
            while count <= 262144:
                row = self.distribution(prefix, count)
                found = next((item for item in row.get('top_logprobs', []) if item['id'] == token_id), None)
                if found is not None or len(row.get('top_logprobs', [])) < count:
                    break
                count = min(262144, count * 4) if count < 262144 else 262145
            if found is None:
                raise ValueError(f'canonical Token {token_id} probability unavailable')
            total += found['logprob']
            prefix += (token_id,)
        return tokens, total, self.distribution(prefix)['logprob']


@dataclass
class Hypothesis:
    tokens: tuple
    text: str
    pending: bytes
    lm_score: float
    states: list
    score: float


def enqueue(agenda, hypothesis, graph, config):
    groups = {}
    for state in hypothesis.states:
        groups.setdefault(state.position, []).append(state)
    for position, states in groups.items():
        branch = Hypothesis(hypothesis.tokens, hypothesis.text, hypothesis.pending, hypothesis.lm_score,
                            states, hypothesis.lm_score - config.input_weight * min(map(graph.penalty, states)))
        bucket = agenda.setdefault(position, {})
        existing = bucket.get(branch.tokens)
        if existing:
            branch.states = graph.merge(existing.states + states)
            branch.score = branch.lm_score - config.input_weight * min(map(graph.penalty, branch.states))
        bucket[branch.tokens] = branch
        agenda[position] = dict(sorted(bucket.items(), key=lambda item: (-item[1].score, item[0]))[:config.beam])


def pop_best(agenda, graph, config):
    def priority(item):
        position = max(state.position for state in item.states)
        value = item.score / max(1, position) if config.progress_schedule else item.score
        return value, position
    best = max((item for bucket in agenda.values() for item in bucket.values()),
               key=priority)
    states = []
    for position, bucket in list(agenda.items()):
        found = bucket.pop(best.tokens, None)
        if found:
            states.extend(found.states)
        if not bucket:
            del agenda[position]
    best.states = graph.merge(states)
    best.score = best.lm_score - config.input_weight * min(map(graph.penalty, best.states))
    return best


def decode(post, row, config=None, lexicon=None):
    config = config or Config()
    if not isinstance(row.get('keys'), str) or not row['keys'].strip():
        raise ValueError('keys must contain non-space input')
    started = perf_counter()
    graph = V2InputGraph(row['keys'], row.get('context', ''), row.get('memory', []),
                         config.errors, lexicon, config.copy_weight, config.boundary_weight)
    model = ForwardModel(post, row.get('context', ''), row.get('memory', []), config)
    agenda = {0: {(): Hypothesis((), '', b'', 0.0, graph.initial(), 0.0)}}
    completed, events = {}, []
    steps, limited, bound_pruned = 0, False, 0
    model.reserved = min(32, config.max_calls // 4)
    try:
        while agenda and steps < config.max_steps:
            hypothesis = pop_best(agenda, graph, config)
            steps += 1
            # Reading priors can improve after a phrase suffix. Other penalties are monotone.
            upper_bound = hypothesis.lm_score - config.input_weight * min(
                graph.penalty(state) - state.reading_cost for state in hypothesis.states)
            threshold = max((item['score'] for item in completed.values()), default=-math.inf)
            if upper_bound < threshold:
                bound_pruned += 1
                continue
            row_scores = model.distribution(hypothesis.tokens)
            if hypothesis.text and not hypothesis.pending:
                endings = graph.complete(hypothesis.states, len(CJK.findall(hypothesis.text)))
                if endings:
                    alignment = min(endings, key=graph.penalty)
                    record = {'text': hypothesis.text, 'tokens': list(hypothesis.tokens),
                              'score': hypothesis.lm_score + row_scores['logprob'] - config.input_weight * graph.penalty(alignment),
                              'lm_score': hypothesis.lm_score, 'eos_score': row_scores['logprob'],
                              'input_cost': alignment.cost, 'reading_cost': alignment.reading_cost,
                              'penalty': graph.penalty(alignment), 'errors': alignment.errors,
                              'segments': graph.segments(alignment), 'alignment': list(alignment.path)}
                    if hypothesis.text not in completed or record['score'] > completed[hypothesis.text]['score']:
                        completed[hypothesis.text] = record
            active = [state for state in hypothesis.states if state.position < len(graph.keys)]
            if not active:
                continue
            following = []
            for token in row_scores.get('top_logprobs', []):
                if not token.get('bytes'):
                    continue
                logprob = token.get('logprob', float('nan'))
                if not math.isfinite(logprob) or logprob > 0:
                    raise ValueError('invalid raw token probability')
                piece = decoded_piece(hypothesis.pending, token['bytes'])
                if piece is None:
                    continue
                text, pending = piece
                states = graph.advance(active, text)
                if not states or not graph.accepts_partial(states, pending):
                    continue
                states = graph.rescore_readings(states, hypothesis.text + text)
                following.append(Hypothesis(hypothesis.tokens + (token['id'],), hypothesis.text + text, pending,
                                            hypothesis.lm_score + logprob, states, 0.0))
            events.append({'text': hypothesis.text, 'positions': sorted({state.position for state in active}),
                           'extensions': len(following)})
            for branch in following:
                enqueue(agenda, branch, graph, config)
        limited = bool(agenda)
    except BudgetExceeded:
        limited = True
    model.reserved = 0
    candidates = sorted(completed.values(), key=lambda item: (-item['score'], item['text']))[:config.beam]
    for candidate in candidates:
        try:
            tokens, lm_score, eos_score = model.score_text(candidate['text'])
            candidate.update(tokens=tokens, lm_score=lm_score, eos_score=eos_score,
                             score=lm_score + eos_score - config.input_weight * candidate['penalty'], canonical=True)
        except BudgetExceeded:
            candidate['canonical'] = False
            limited = True
            break
    candidates.sort(key=lambda item: (-item['score'], item['text']))
    return {'segments': candidates[0]['segments'] if candidates else [], 'candidates': candidates,
            'trace': {'model_generation_calls': 0, 'forward_calls': len(model.calls), 'forward': model.calls,
                      'steps': steps, 'limited': limited, 'events': events, 'token_paths': 'search',
                      'bound_pruned': bound_pruned, 'schedule': 'input_progress' if config.progress_schedule else 'raw_score',
                      'ms': round((perf_counter() - started) * 1000), 'config': config.__dict__}}
