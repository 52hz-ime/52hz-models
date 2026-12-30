"""Position-preserving, open-vocabulary input alignment for V2 search."""

import re
from dataclasses import replace
from functools import cached_property

from pinyin import CJK
from structured_input import InputGraph
from syllables import ACCENT, SYLLABLES, accent_partners
from verify import FLOOR, SHARE


class V2InputGraph(InputGraph):
    def __init__(self, keys, context='', memory=(), max_errors=4, lexicon=None, copy_weight=1.0, boundary_weight=0.3):
        self.original = keys
        self.positions = [index for index, char in enumerate(keys) if char != ' ']
        compact = ''.join(keys[index] for index in self.positions)
        super().__init__(compact, context, memory, max_errors=max_errors, lexicon=lexicon)
        self.copy_weight = copy_weight
        self.boundary_weight = boundary_weight
        self.boundaries = {index for index in range(1, len(self.positions))
                           if self.positions[index] > self.positions[index - 1] + 1}
        # A user-separated alphabetic group with case or foreign-letter evidence has a
        # strong literal interpretation. Alternatives remain available at finite cost.
        self.literal_evidence = set()
        self.groups = {}
        start = 0
        for end in [*sorted(self.boundaries), len(compact)]:
            value = compact[start:end]
            if self.boundaries:
                self.groups[start] = value
            start = end
        for start, value in self.groups.items():
            if (value.isalpha() and not any(CJK.fullmatch(char) for char in value)
                    and (any(char.isupper() for char in value) or not value.isascii())):
                self.literal_evidence.update(range(start, start + len(value)))
        self.words = {}
        self.infeasible_pruned = 0
        for start in range(len(compact)):
            if compact[start].isascii() and compact[start].isalpha():
                end = start
                while end < len(compact) and compact[end].isascii() and compact[end].isalnum():
                    end += 1
                self.words[start] = [compact[start:stop] for stop in range(start + 1, end + 1)]

    @cached_property
    def maximum_suffix_chars(self):
        maximum = [[0] * (self.max_errors + 1) for _ in range(len(self.keys) + 1)]
        for start in range(len(self.keys) - 1, -1, -1):
            endings = {(end, int(cost > 0)) for options in self.moves[start].values()
                       for end, cost, _ in options}
            for remaining_errors in range(self.max_errors + 1):
                # Unconstrained copying overestimates forced literal tails and skipped
                # keys. The bound therefore admits every supported continuation.
                literal = int(bool(CJK.fullmatch(self.keys[start])))
                maximum[start][remaining_errors] = max(
                    [literal + maximum[start + 1][remaining_errors]]
                    + [1 + maximum[end][remaining_errors - errors]
                       for end, errors in endings if errors <= remaining_errors])
        return maximum

    def can_complete(self, state):
        remaining_errors = self.max_errors - state.errors
        emitted = sum(bool(CJK.fullmatch(edge['text'])) for edge in state.path)
        maximum = emitted + self.maximum_suffix_chars[state.position][remaining_errors]
        return state.errors <= max(FLOOR, int(SHARE * maximum + 0.5))

    def transition(self, state, end, text, reading, cost, operation, tail=''):
        # The base graph checks from the reading side. Also check the typed
        # side used for vocabulary retrieval, e.g. zeng -> zheng and ng -> n.
        if operation in ('missing', 'extra'):
            typed = self.keys[state.position:end]
            if typed in SYLLABLES and reading in accent_partners(typed):
                operation, cost = 'accent', ACCENT
        following = super().transition(state, end, text, reading, cost, operation, tail)
        if following is None:
            return None
        crossed = sum(state.position < boundary < end for boundary in self.boundaries)
        type_cost = 0.0
        if operation != 'literal':
            type_cost = 4.0 * sum(index in self.literal_evidence for index in range(state.position, end))
        edges = list(following.path)
        edges[-1] = {**edges[-1], 'boundary_cost': crossed * self.boundary_weight, 'type_cost': type_cost}
        return replace(following, path=tuple(edges))

    def penalty(self, state):
        copy_cost, in_word = 0.0, False
        for edge in state.path:
            copying = edge['operation'] == 'literal' and re.fullmatch('[a-z]', edge['text']) is not None
            if copying:
                copy_cost += self.copy_weight * (0.1 if in_word else 1.5)
            in_word = copying
        boundary_cost = sum(edge.get('boundary_cost', 0) for edge in state.path)
        type_cost = sum(edge.get('type_cost', 0) for edge in state.path)
        return state.cost + state.reading_cost + copy_cost + boundary_cost + type_cost

    def merge(self, states):
        best = {}
        for state in states:
            if state is None:
                continue
            key = (state.position, state.errors, state.literal_tail, state.progress,
                   tuple((edge['start'], edge['end']) for edge in state.path if edge['operation'] == 'literal'))
            if key not in best or self.penalty(state) < self.penalty(best[key]):
                best[key] = state
        return list(best.values())

    def segments(self, state):
        result = []
        leading = []
        for edge in state.path:
            start, end = edge['start'], edge['end']
            if not edge['text']:
                if result:
                    result[-1]['end'] = self.positions[end - 1] + 1
                    result[-1]['operations'].append(dict(edge))
                else:
                    leading.append(dict(edge))
                continue
            kind = 'pinyin' if CJK.fullmatch(edge['text']) and edge['operation'] != 'literal' else 'literal'
            item = {'start': self.positions[start], 'end': self.positions[end - 1] + 1,
                    'value': edge['reading'] if kind == 'pinyin' else edge['text'],
                    'kind': kind, 'operations': leading + [dict(edge)], 'text': edge['text']}
            leading = []
            if (result and result[-1]['kind'] == kind == 'literal' and start not in self.boundaries
                    and result[-1]['end'] == item['start']):
                result[-1]['value'] += item['value']
                result[-1]['text'] += item['text']
                result[-1]['end'] = item['end']
                result[-1]['operations'].extend(item['operations'])
            else:
                result.append(item)
        if result:
            result[0]['start'] = self.positions[0]
        for item in result:
            item['raw'] = self.original[item['start']:item['end']]
        return result
