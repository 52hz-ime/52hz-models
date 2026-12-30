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
    input_tokens: int = 6
    prune_infeasible: bool = False
    raw_scores: bool = False
    schedule_cost_weight: float = 0.25
    lookahead_fraction: float = 0.25
    im_recall: bool = False
    im_scale: float = 0.0

    def __post_init__(self):
        if type(self.im_recall) is not bool:
            raise ValueError('im_recall must be boolean')
        if type(self.prune_infeasible) is not bool:
            raise ValueError('prune_infeasible must be boolean')
        if type(self.raw_scores) is not bool:
            raise ValueError('raw_scores must be boolean')
        for name in ('beam', 'top_k', 'max_calls', 'max_steps', 'input_tokens'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.errors) is not int or self.errors < 0:
            raise ValueError('errors must be a nonnegative integer')
        if any(not math.isfinite(value) or value < 0 for value in
               (self.input_weight, self.copy_weight, self.boundary_weight, self.schedule_cost_weight, self.im_scale)):
            raise ValueError('weights must be finite and nonnegative')
        if not math.isfinite(self.lookahead_fraction) or not 0 <= self.lookahead_fraction <= 1:
            raise ValueError('lookahead_fraction must be between zero and one')


class BudgetExceeded(Exception):
    pass


class LookaheadLimit(Exception):
    pass


class ForwardModel:
    def __init__(self, post, context, memory, config):
        self.post = post
        self.config = config
        self.calls = []
        self.score_units = 0
        self.model_evaluations = 0
        self.cache = {}
        self.reserved = 0
        self.lookahead_limit = None
        self.lookahead_units = 0
        self.lookahead_skipped = 0
        self.selected_scores = {}
        self.token_bytes = None
        self.text_scores = {}
        messages = [{'role': 'system', 'content': LANGUAGE_SYSTEM},
                    {'role': 'user', 'content': json.dumps({'context': context, 'memory': memory}, ensure_ascii=False)}]
        formatted = post('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        self.prompt = post('/tokenize', {'content': formatted['prompt'], 'add_special': True, 'parse_special': True})['tokens']

    def targeted_score(self, prefix, token_id):
        if self.lookahead_limit is not None and self.score_units >= self.lookahead_limit:
            raise LookaheadLimit()
        if self.score_units >= self.config.max_calls - self.reserved:
            raise BudgetExceeded()
        if self.token_bytes is None:
            raise ValueError('token vocabulary is required for targeted scoring')
        data = self.token_bytes[token_id]
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError as error:
            raise ValueError('targeted scoring requires a complete UTF-8 token') from error
        started = perf_counter()
        packet = self.post('/completion', {
            'prompt': self.prompt + list(prefix), 'n_predict': 1, 'n_probs': 1,
            'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
            'samplers': [], 'repeat_penalty': 1.0,
            'grammar': 'root ::= ' + json.dumps(text, ensure_ascii=False), 'logit_bias': [[token_id, 100]]})
        rows = packet.get('completion_probabilities', [])
        if (len(rows) != 1 or rows[0].get('id') != token_id or bytes(rows[0].get('bytes', [])) != data
                or not math.isfinite(rows[0].get('logprob', float('nan'))) or rows[0]['logprob'] > 0):
            raise ValueError('backend did not expose the requested unmasked token probability')
        self.calls.append({'prefix': list(prefix), 'target_token': token_id,
                           'ms': round((perf_counter() - started) * 1000)})
        self.score_units += 1
        self.model_evaluations += 1
        self.selected_scores[prefix, token_id] = rows[0]
        return rows[0]

    def distribution(self, prefix, count=None, *, cache=True):
        count = count or self.config.top_k
        if prefix in self.cache and self.cache[prefix][0] >= count:
            return self.cache[prefix][1]
        if self.lookahead_limit is not None and self.score_units >= self.lookahead_limit:
            raise LookaheadLimit()
        if self.score_units >= self.config.max_calls - self.reserved:
            raise BudgetExceeded()
        started = perf_counter()
        payload = {
            'prompt': self.prompt + list(prefix), 'n_predict': 1, 'n_probs': count,
            'temperature': -1, 'post_sampling_probs': False, 'cache_prompt': True,
            'samplers': [], 'repeat_penalty': 1.0, 'grammar': 'root ::= ""'}
        if self.config.raw_scores:
            payload['raw_scores'] = True
        packet = self.post('/completion', payload)
        if self.config.raw_scores and packet.get('raw_scores') is not True:
            raise ValueError('backend does not provide raw_scores')
        rows = packet.get('completion_probabilities', [])
        if (len(rows) != 1 or rows[0].get('bytes') or
                not math.isfinite(rows[0].get('logprob', float('nan'))) or rows[0]['logprob'] > 0):
            raise ValueError('backend must return raw next-token probabilities and EOS')
        entry = {'prefix': list(prefix), 'top_k': count, 'ms': round((perf_counter() - started) * 1000)}
        if self.config.raw_scores:
            entry['cache_hit'] = packet['score_cache_hit']
        self.calls.append(entry)
        self.score_units += 1
        self.model_evaluations += not packet.get('score_cache_hit', False)
        if cache:
            self.cache[prefix] = count, rows[0]
        return rows[0]

    def token_scores(self, prefix, token_ids):
        row = self.distribution(prefix)
        scores = {item['id']: item for item in row.get('top_logprobs', [])}
        missing = set(token_ids) - scores.keys()
        if self.config.raw_scores:
            requested = sorted(token_id for token_id in missing if (prefix, token_id) not in self.selected_scores)
            if requested:
                available = self.config.max_calls - self.reserved - self.score_units
                if available <= 0:
                    raise BudgetExceeded()
                if self.lookahead_limit is not None:
                    available = min(available, self.lookahead_limit - self.score_units)
                    if available <= 0:
                        raise LookaheadLimit()
                selected = requested[:available]
                started = perf_counter()
                packet = self.post('/completion', {
                    'prompt': self.prompt + list(prefix), 'n_predict': 1, 'n_probs': 0,
                    'raw_scores': True, 'score_ids': selected, 'cache_prompt': True,
                    'temperature': -1, 'samplers': [], 'post_sampling_probs': False})
                if packet.get('raw_scores') is not True:
                    raise ValueError('backend does not provide raw_scores')
                rows = packet['completion_probabilities'][0]['selected_logprobs']
                if [item['id'] for item in rows] != selected:
                    raise ValueError('backend returned different score_ids')
                for item in rows:
                    if (bytes(item['bytes']) != self.token_bytes[item['id']] or
                            not math.isfinite(item['logprob']) or item['logprob'] > 0):
                        raise ValueError('invalid requested token probability')
                    self.selected_scores[prefix, item['id']] = item
                self.score_units += len(selected)
                self.model_evaluations += not packet['score_cache_hit']
                self.calls.append({'prefix': list(prefix), 'target_tokens': selected,
                                   'cache_hit': packet['score_cache_hit'],
                                   'ms': round((perf_counter() - started) * 1000)})
                if len(selected) < len(requested):
                    if self.lookahead_limit is not None and self.score_units >= self.lookahead_limit:
                        raise LookaheadLimit()
                    raise BudgetExceeded()
            return [scores.get(token_id) or self.selected_scores.get((prefix, token_id)) for token_id in token_ids]
        raw_ids = set()
        for token_id in sorted(missing):
            if (prefix, token_id) in self.selected_scores:
                continue
            try:
                self.token_bytes[token_id].decode('utf-8')
            except UnicodeDecodeError:
                raw_ids.add(token_id)
            else:
                self.targeted_score(prefix, token_id)
        if raw_ids:
            # Byte fragments cannot be requested with a Unicode grammar. Keep only
            # the requested entries so the fallback never widens the search Top-k.
            full = self.distribution(prefix, len(self.token_bytes), cache=False)
            for item in full.get('top_logprobs', []):
                if item['id'] in raw_ids:
                    self.selected_scores[prefix, item['id']] = item
                    raw_ids.remove(item['id'])
            if raw_ids:
                raise ValueError(f'raw byte Token probabilities unavailable for {sorted(raw_ids)}')
        return [scores.get(token_id) or self.selected_scores.get((prefix, token_id)) for token_id in token_ids]

    def score_lookahead(self, text):
        remaining = int(self.config.max_calls * self.config.lookahead_fraction) - self.lookahead_units
        before = self.score_units
        self.lookahead_limit = self.score_units + max(0, remaining)
        try:
            return self.score_text(text)
        except LookaheadLimit:
            self.lookahead_skipped += 1
            return None
        finally:
            self.lookahead_units += self.score_units - before
            self.lookahead_limit = None

    def score_text(self, text):
        if text in self.text_scores:
            return self.text_scores[text]
        tokens = self.post('/tokenize', {'content': text, 'add_special': False, 'parse_special': False})['tokens']
        prefix, total = (), 0.0
        for token_id in tokens:
            if self.token_bytes is not None:
                found = self.token_scores(prefix, [token_id])[0]
                total += found['logprob']
                prefix += (token_id,)
                continue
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
        result = tokens, total, self.distribution(prefix)['logprob']
        self.text_scores[text] = result
        return result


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
        if config.prune_infeasible and not graph.can_complete(state):
            graph.infeasible_pruned += 1
            continue
        groups.setdefault(state.position, []).append(state)
    for position, states in groups.items():
        branch = Hypothesis(hypothesis.tokens, hypothesis.text, hypothesis.pending, hypothesis.lm_score,
                            states, hypothesis.lm_score - config.input_weight * min(map(graph.penalty, states)))
        copying = any(state.path and state.path[-1]['operation'] == 'literal'
                      and state.path[-1]['text'].isascii() and state.path[-1]['text'].isalpha() for state in states)
        bucket_key = position, 'copy' if copying else 'pinyin'
        bucket = agenda.setdefault(bucket_key, {})
        existing = bucket.get(branch.tokens)
        if existing:
            branch.states = graph.merge(existing.states + states)
            branch.score = branch.lm_score - config.input_weight * min(map(graph.penalty, branch.states))
        bucket[branch.tokens] = branch
        ordered = sorted(bucket.items(), key=lambda item: (-item[1].score, item[0]))
        # Preserve one low-edit interpretation at each position even when its
        # current language prefix is less common than a noisy alternative.
        low_error = min(bucket.items(), key=lambda item: (
            min(state.errors for state in item[1].states),
            min(map(graph.penalty, item[1].states)), -item[1].score, item[0]))
        retained = dict(ordered[:config.beam])
        if low_error[0] not in retained:
            retained.pop(next(reversed(retained)))
            retained[low_error[0]] = low_error[1]
        agenda[bucket_key] = retained


def priority(item, graph, config):
    position = max(state.position for state in item.states)
    if not config.progress_schedule:
        return item.score, position
    if config.im_recall and config.im_scale:
        # Limit how far a single rare edit can delay an otherwise fluent prefix.
        # Full channel costs still apply to Beam selection and final ranking.
        cost = min(graph.penalty(state) - state.cost + state.scheduled_edits
                   for state in item.states)
        cost += 0.3 * graph.remaining_edits[position]
    else:
        cost = min(map(graph.penalty, item.states))
    value = item.lm_score / max(1, position) - config.schedule_cost_weight * config.input_weight * cost
    return value, position


def pop_best(agenda, graph, config):
    best = max((item for bucket in agenda.values() for item in bucket.values()),
               key=lambda item: priority(item, graph, config))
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


def record_completion(completed, graph, config, endings, text, tokens, lm_score, eos, *, canonical=False):
    alignment = min(endings, key=graph.penalty)
    penalty = graph.penalty(alignment)
    score = lm_score + eos - config.input_weight * penalty
    if text in completed and completed[text]['score'] >= score:
        return
    completed[text] = {
        'text': text, 'tokens': list(tokens), 'lm_score': lm_score, 'eos_score': eos,
        'score': score, 'input_cost': alignment.cost, 'reading_cost': alignment.reading_cost,
        'penalty': penalty, 'errors': alignment.errors, 'segments': graph.segments(alignment),
        'alignment': list(alignment.path), 'canonical': canonical}


def decode(post, row, config=None, lexicon=None, vocabulary=None, input_model=None):
    config = config or Config()
    if not isinstance(row.get('keys'), str) or not row['keys'].strip():
        raise ValueError('keys must contain non-space input')
    started = perf_counter()
    graph = V2InputGraph(row['keys'], row.get('context', ''), row.get('memory', []),
                         config.errors, lexicon, config.copy_weight, config.boundary_weight)
    if config.im_recall or config.im_scale:
        if input_model is None or (config.im_recall and vocabulary is None):
            raise ValueError('IM requires a trained model and recall requires a vocabulary')
        graph.use_input_model(input_model, config.im_recall, config.im_scale)
    model = ForwardModel(post, row.get('context', ''), row.get('memory', []), config)
    if vocabulary is not None:
        model.token_bytes = vocabulary.tokens
    agenda = {0: {(): Hypothesis((), '', b'', 0.0, graph.initial(), 0.0)}}
    completed, events = {}, []
    steps, limited, bound_pruned = 0, False, 0
    search_stop = 'agenda_exhausted'
    following = []
    hypothesis = None
    model.reserved = min(32, config.max_calls // 4)
    try:
        while agenda and steps < config.max_steps:
            following = []
            graph.begin_expansion()
            hypothesis = pop_best(agenda, graph, config)
            steps += 1
            # Reading priors can improve after a phrase suffix. Other penalties are monotone.
            upper_bound = hypothesis.lm_score - config.input_weight * min(
                graph.penalty(state) - state.reading_cost for state in hypothesis.states)
            threshold = max((item['score'] for item in completed.values() if not item.get('canonical')),
                            default=-math.inf)
            # A different canonical tokenization can improve a completed path's score.
            at_end = config.im_scale and any(state.position == len(graph.keys) for state in hypothesis.states)
            if upper_bound < threshold and not at_end:
                bound_pruned += 1
                continue
            row_scores = model.distribution(hypothesis.tokens)
            if hypothesis.text and not hypothesis.pending:
                endings = graph.complete(hypothesis.states, len(CJK.findall(hypothesis.text)))
                if endings:
                    record_completion(completed, graph, config, endings, hypothesis.text, hypothesis.tokens,
                                      hypothesis.lm_score, row_scores['logprob'])
            active = [state for state in hypothesis.states if state.position < len(graph.keys)]
            if not active:
                continue
            following = []
            if vocabulary is not None and not hypothesis.pending:
                for value in vocabulary.literal_spans(graph, active):
                    states = graph.advance(active, value)
                    if not states:
                        continue
                    text = hypothesis.text + value
                    scored = model.score_lookahead(text)
                    if scored is None:
                        continue
                    canonical, lm_score, eos = scored
                    states = graph.rescore_readings(states, text)
                    following.append(Hypothesis(tuple(canonical), text, b'', lm_score, states, 0.0))
                    direct_endings = graph.complete(states, len(CJK.findall(text)))
                    if direct_endings:
                        record_completion(completed, graph, config, direct_endings, text, canonical, lm_score, eos,
                                          canonical=True)
                    # Complete a short dictionary suffix in the same lookahead window, so a low
                    # probability English prefix can receive its following Chinese evidence.
                    suffixes = {word for state in states if state.position < len(graph.keys) and not state.literal_tail
                                for word, token_id in vocabulary.by_keys.get(graph.keys[state.position:], ())[:2]}
                    for suffix in sorted(suffixes):
                        endings = graph.advance(states, suffix)
                        full_text = text + suffix
                        endings = graph.rescore_readings(endings, full_text)
                        endings = graph.complete(endings, len(CJK.findall(full_text)))
                        if not endings:
                            continue
                        scored = model.score_lookahead(full_text)
                        if scored is not None:
                            record_completion(completed, graph, config, endings, full_text, *scored, canonical=True)
            tokens = list(row_scores.get('top_logprobs', []))
            if vocabulary is not None and not hypothesis.pending:
                additions = vocabulary.candidates(graph, active, config.input_tokens)
                wanted = [token_id for token_id, text in additions]
                tokens.extend(token for token in model.token_scores(hypothesis.tokens, wanted) if token is not None)
            seen = set()
            for token in tokens:
                if token['id'] in seen:
                    continue
                seen.add(token['id'])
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
        if limited:
            search_stop = 'step_budget'
    except BudgetExceeded:
        limited = True
        search_stop = 'forward_budget'
    model.reserved = 0
    recovered = 0
    # A model query can exhaust the budget after earlier extensions have already
    # completed. Retain them and finish queued full paths with the reserved budget.
    for branch in following:
        enqueue(agenda, branch, graph, config)
    frontier = [item for bucket in agenda.values() for item in bucket.values()]
    if hypothesis is not None:
        frontier.append(hypothesis)
    for item in frontier:
        if item.pending or not item.text:
            continue
        endings = graph.complete(item.states, len(CJK.findall(item.text)))
        if not endings or item.text in completed:
            continue
        record_completion(completed, graph, config, endings, item.text, item.tokens, item.lm_score, 0.0)
        recovered += 1
    candidates = sorted(completed.values(), key=lambda item: (-item['score'], item['text']))[:config.beam]
    finalists_before_rescore = len(candidates)
    scored_candidates = []
    rescore_budget_hit = False
    for candidate in candidates:
        try:
            tokens, lm_score, eos_score = model.score_text(candidate['text'])
            candidate.update(tokens=tokens, lm_score=lm_score, eos_score=eos_score,
                             score=lm_score + eos_score - config.input_weight * candidate['penalty'], canonical=True)
            scored_candidates.append(candidate)
        except BudgetExceeded:
            limited = True
            rescore_budget_hit = True
            break
    # All returned candidates use the same canonical scoring entry point.
    # Canonical lookahead candidates were already scored before budget exhaustion.
    for candidate in candidates:
        if candidate.get('canonical') and candidate not in scored_candidates:
            scored_candidates.append(candidate)
    candidates = sorted(scored_candidates, key=lambda item: (-item['score'], item['text']))
    if vocabulary is not None:
        for candidate in candidates:
            candidate['segments'] = vocabulary.group_segments(candidate['segments'], candidate['tokens'])
    return {'segments': candidates[0]['segments'] if candidates else [], 'candidates': candidates,
            'trace': {'model_generation_calls': 0, 'forward_calls': len(model.calls), 'forward': model.calls,
                      'im_proposals': getattr(graph, 'proposals', None),
                      'im_remaining_edits': getattr(graph, 'remaining_edits', None),
                      'score_units': model.score_units,
                      'model_evaluations': model.model_evaluations,
                      'steps': steps, 'limited': limited, 'events': events, 'token_paths': 'canonical_finalists',
                      'bound_pruned': bound_pruned, 'schedule': 'language_progress_with_input_cost' if config.progress_schedule else 'raw_score',
                      'search_stop': search_stop, 'infeasible_pruned': graph.infeasible_pruned,
                      'completed_before_rescore': len(completed), 'finalists_before_rescore': finalists_before_rescore,
                      'rescore_budget_hit': rescore_budget_hit,
                      'recovered_completions': recovered,
                      'lookahead_score_units': model.lookahead_units, 'lookahead_skipped': model.lookahead_skipped,
                      'vocabulary_index': vocabulary is not None,
                      'vocabulary_sha256': vocabulary.fingerprint if vocabulary is not None else None,
                      'ms': round((perf_counter() - started) * 1000), 'config': config.__dict__}}
