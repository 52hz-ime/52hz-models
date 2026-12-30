"""Structure V3: a smoothed keystroke channel and suffix-aware reading proposals."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from syllables import NEIGHBORS, SYLLABLES, accent_partners


class InputModel:
    def __init__(self, data):
        if data['version'] != 'im-v1':
            raise ValueError('unsupported input model version')
        self.counts = data['counts']
        operations = data['operations']
        if not self.counts or not operations.get('exact'):
            raise ValueError('input model requires exact syllable observations')
        for counts in [operations, *self.counts.values()]:
            if not all(type(count) is int and count > 0 for count in counts.values()):
                raise ValueError('input model counts must be positive integers')
        self.total = sum(operations.values())
        self.rates = {op: count / self.total for op, count in operations.items()}
        self.surprise = {reading: math.log((self.total + len(SYLLABLES)) /
                                           (1 + sum(self.counts.get(reading, {}).values())))
                         for reading in SYLLABLES}
        self.skip_cost = -math.log(self.rates.get('extra', 0.001) / 26)

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        model = cls(json.loads(raw))
        model.sha256 = hashlib.sha256(raw).hexdigest()
        return model

    @lru_cache(maxsize=65536)
    def edit_cost(self, reading, typed, operation):
        """Log odds against an exact key span, with 100 global pseudo-observations."""
        if reading == typed:
            return 0.0
        length = len(reading)
        choices = length
        if operation == 'swap':
            choices = length - 1
        elif operation == 'accent':
            choices = len(accent_partners(reading))
        elif operation == 'neighbor':
            choices = sum(len(NEIGHBORS[key]) for key in reading)
        elif operation == 'extra':
            choices = (length + 1) * 26
        elif operation == 'substitute':
            choices = length * 25
        elif operation == 'truncate':
            operation = 'missing'
            choices = length ** (length - len(typed))
        prior = self.rates.get(operation, 0.001) / max(1, choices)
        observations = self.counts.get(reading, {})
        correct = observations.get(reading, 0) + 100 * self.rates['exact']
        edited = observations.get(typed, 0) + 100 * prior
        return max(0.1, math.log(correct / edited))

    def proposals(self, graph):
        """Rank alternative first syllables using the best segmentation of the remaining keys."""
        length = len(graph.keys)
        suffix = [0.0] * (length + 1)
        remaining_edits = [0.0] * (length + 1)
        proposals = [[] for _ in graph.keys]
        for start in reversed(range(length)):
            ranked = []
            for reading, moves in graph.moves[start].items():
                for end, _, operation in moves:
                    typed = graph.keys[start:end]
                    cost = self.edit_cost(reading, typed, operation)
                    crossed = graph.boundary_counts[end] - graph.boundary_counts[start + 1]
                    score = cost + 0.65 * self.surprise[reading] + crossed * graph.boundary_weight + suffix[end]
                    ranked.append((score, end, reading, cost))
            # An unknown or non-pinyin run can continue through a literal fallback.
            suffix[start] = suffix[start + 1] + (7.0 if ranked else 0.0)
            remaining_edits[start] = remaining_edits[start + 1]
            if ranked:
                top = sorted(ranked)[:3]
                proposals[start] = [(score, end, reading) for score, end, reading, _ in top]
                score, end, _, cost = top[0]
                if score < suffix[start]:
                    suffix[start] = score
                    remaining_edits[start] = cost + remaining_edits[end]
        return proposals, remaining_edits


def proposed_tokens(graph, states, by_keys):
    """Prefer the longest indexed prefix along each suggested continuation."""
    ranked = {}
    for state in states:
        start = state.position
        if state.literal_tail or start == len(graph.keys):
            continue
        choices = graph.proposals[start]
        for score, end, reading in choices:
            key = reading
            match = by_keys.get(key)
            for _ in range(2):
                if end == len(graph.keys) or not graph.proposals[end]:
                    break
                _, end, next_reading = graph.proposals[end][0]
                key += next_reading
                match = by_keys.get(key) or match
            if match:
                text, token_id = match[0]
                rank = (graph.penalty(state) + score - choices[0][0], text)
                if token_id not in ranked or rank < ranked[token_id]:
                    ranked[token_id] = rank
    return sorted(ranked, key=ranked.get)
