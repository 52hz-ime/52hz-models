"""Weighted, monotone alignment of output text to noisy keystrokes."""

import re
import json
import os
from dataclasses import dataclass, replace
from functools import lru_cache

from pypinyin.contrib.tone_convert import to_normal
from pypinyin.pinyin_dict import pinyin_dict

from pinyin import CJK, to_keys, units_of
from syllables import (ACCENT, DUPLICATE, EXTRA, LONGEST, MISSING, NEIGHBOR,
                       NEIGHBORS, SWAPPED, SYLLABLES, accent_partners)
from verify import FLOOR, SHARE


@lru_cache(maxsize=1)
def encoded_readers():
    table = {}
    for code, tones in pinyin_dict.items():
        char = chr(code)
        if CJK.fullmatch(char):
            for tone in tones.split(','):
                table.setdefault(to_normal(tone), set()).add(char.encode('utf-8'))
    return table


@lru_cache(maxsize=65536)
def readings_for(typed, final):
    """Keep exact readings alongside every one-edit and final-prefix explanation."""
    matches = []
    for reading in sorted(SYLLABLES):
        operation, cost = '', 0.0
        if reading == typed:
            operation = 'exact'
        elif typed in accent_partners(reading):
            operation, cost = 'accent', ACCENT
        elif len(reading) == len(typed) + 1 and any(
                reading[:index] + reading[index + 1:] == typed for index in range(len(reading))):
            operation, cost = 'missing', MISSING
        elif len(typed) == len(reading) + 1:
            removed = [index for index in range(len(typed)) if typed[:index] + typed[index + 1:] == reading]
            if removed:
                repeated = any((index > 0 and typed[index] == typed[index - 1]) or
                               (index + 1 < len(typed) and typed[index] == typed[index + 1]) for index in removed)
                operation, cost = ('duplicate', DUPLICATE) if repeated else ('extra', EXTRA)
        elif len(reading) == len(typed):
            different = [index for index, pair in enumerate(zip(reading, typed)) if pair[0] != pair[1]]
            if len(different) == 1:
                index = different[0]
                adjacent = typed[index] in NEIGHBORS.get(reading[index], ())
                operation, cost = ('neighbor', NEIGHBOR) if adjacent else ('substitute', 2.4)
            elif len(different) == 2:
                left, right = different
                if right == left + 1 and reading[left] == typed[right] and reading[right] == typed[left]:
                    operation, cost = 'swap', SWAPPED
        if not operation and final and reading.startswith(typed):
            operation, cost = 'truncate', MISSING + 0.15 * (len(reading) - len(typed) - 1)
        if operation:
            matches.append((reading, cost, operation))
    return tuple(matches)


@dataclass(frozen=True)
class Alignment:
    position: int = 0
    errors: int = 0
    cost: float = 0.0
    literal_tail: str = ''
    progress: tuple = ()
    path: tuple = ()
    reading_cost: float = 0.0


class ReadingLexicon:
    """Corpus words indexed by their phrase-aware pinyin, with a character fallback."""

    def __init__(self, rows=()):
        self.by_keys = {}
        for row in rows:
            word = row['word']
            if len(word) >= 2 and CJK.fullmatch(word[0]) and row.get('keys'):
                self.by_keys.setdefault(row['keys'], []).append((word, row.get('count', 1)))

    @classmethod
    @lru_cache(maxsize=4)
    def load(cls, path):
        if not path or not os.path.isfile(path):
            return cls()
        with open(path, encoding='utf-8') as handle:
            return cls(json.loads(line) for line in handle)


def constraints_for(fields):
    """Translate legacy unique substrings or explicit spans into positional locks."""
    keys = fields['keys']
    locks = fields.get('selected_spans', [])
    if not isinstance(locks, list) or not all(isinstance(lock, dict) for lock in locks):
        raise ValueError('selected_spans 必须是输入区间列表。')
    locks = list(locks)
    for part, text in fields.get('selected', {}).items():
        positions = [match.start() for match in re.finditer('(?=' + re.escape(part) + ')', keys)]
        if len(positions) != 1:
            raise ValueError('重复的已选按键需要使用 selected_spans 指定 start、end 和 text。')
        locks.append({'start': positions[0], 'end': positions[0] + len(part), 'text': text})
    if any(type(lock.get('start')) is not int or type(lock.get('end')) is not int for lock in locks):
        raise ValueError('selected_spans 的 start 和 end 必须是整数。')
    locks.sort(key=lambda lock: lock['start'])
    previous_end = 0
    for lock in locks:
        if (type(lock.get('start')) is not int or type(lock.get('end')) is not int or
                not previous_end <= lock['start'] < lock['end'] <= len(keys) or
                not isinstance(lock.get('text'), str) or not lock['text']):
            raise ValueError('selected_spans 必须是互不重叠的有效输入区间及非空译文。')
        previous_end = lock['end']
    return locks


class InputGraph:
    def __init__(self, keys, context='', memory=(), locks=(), max_errors=4, lexicon=None):
        self.keys = keys
        self.locks = locks
        self.max_errors = max_errors
        self.lexicon = lexicon or ReadingLexicon.load(os.environ.get('IME_LEXICON', ''))
        self.local_words = {}
        for run in re.findall(CJK.pattern + '+', context + ' ' + ' '.join(memory)):
            for start in range(len(run)):
                for size in range(2, min(6, len(run) - start) + 1):
                    word = run[start:start + size]
                    self.local_words.setdefault(to_keys(word), []).append((word, 1))
        self.word_cache = {}
        self.moves = []
        for start in range(len(keys)):
            options = {}
            for end in range(start + 1, min(len(keys), start + LONGEST + 1) + 1):
                typed = keys[start:end]
                if not all('a' <= char <= 'z' for char in typed):
                    break
                for reading, cost, operation in readings_for(typed, end == len(keys)):
                    options.setdefault(reading, []).append((end, cost, operation))
            self.moves.append(options)
        self.words = {}
        # Lowercase English is permitted when it occurs in available context or memory.
        known = set(re.findall(r'[A-Za-z][A-Za-z0-9_-]*', context + ' ' + ' '.join(memory)))
        for start in range(len(keys)):
            match = re.match(r'[a-z]{0,2}[A-Z][A-Za-z0-9]*|[a-z]+[0-9]+', keys[start:])
            if match:
                known.add(match.group())
        for word in sorted(known):
            for match in re.finditer('(?=' + re.escape(word) + ')', keys):
                self.words.setdefault(match.start(), []).append(word)

    def initial(self):
        return [Alignment(progress=(0,) * len(self.locks))]

    def word_options(self, start, limit=2):
        if start not in self.word_cache:
            found = {}
            for first, moves in self.moves[start].items():
                for middle, first_cost, _ in moves:
                    if middle == len(self.keys):
                        continue
                    for second, endings in self.moves[middle].items():
                        key = first + second
                        words = self.lexicon.by_keys.get(key, ()) or self.local_words.get(key, ())
                        for end, second_cost, _ in endings:
                            for word, count in words:
                                value = (first_cost + second_cost, -count, word, end)
                                if word not in found or value < found[word]:
                                    found[word] = value
            self.word_cache[start] = sorted(found.values())
        return [word for _, _, word, _ in self.word_cache[start][:limit]]

    def rescore_readings(self, states, text):
        """Revisit earlier character readings when a new suffix completes a phrase."""
        units = units_of(text)
        rescored = []
        for state in states:
            index, penalty = 0, 0.0
            path = []
            for edge in state.path:
                reading_cost = 0.0
                if edge['text']:
                    primary = units[index][1][0] if index < len(units) else edge['reading']
                    if CJK.fullmatch(edge['text']) and edge['reading'] != primary:
                        reading_cost = 1.5
                    index += 1
                penalty += reading_cost
                path.append({**edge, 'reading_cost': reading_cost})
            rescored.append(replace(state, reading_cost=penalty, path=tuple(path)))
        return rescored

    def transition(self, state, end, text, reading, cost, operation, tail=''):
        errors = state.errors + (cost > 0)
        if errors > self.max_errors:
            return None
        progress = list(state.progress)
        for index, lock in enumerate(self.locks):
            if state.position < lock['end'] and end > lock['start']:
                if state.position < lock['start'] or end > lock['end']:
                    return None
                if text:
                    if progress[index] >= len(lock['text']) or text != lock['text'][progress[index]]:
                        return None
                    progress[index] += 1
                if end == lock['end'] and progress[index] != len(lock['text']):
                    return None
        edge = {'start': state.position, 'end': end, 'text': text, 'reading': reading,
                'operation': operation, 'cost': cost}
        return Alignment(end, errors, state.cost + cost, tail, tuple(progress), state.path + (edge,))

    @staticmethod
    def merge(states):
        best = {}
        for state in states:
            if state is None:
                continue
            key = (state.position, state.errors, state.literal_tail, state.progress)
            if key not in best or state.cost < best[key].cost:
                best[key] = state
        return list(best.values())

    def closure(self, states):
        """An unclaimed lowercase key is an input insertion with no output."""
        pending, closed = list(states), []
        for state in pending:
            closed.append(state)
            if (not state.literal_tail and state.position < len(self.keys) and
                    'a' <= self.keys[state.position] <= 'z' and state.errors < self.max_errors):
                skipped = self.transition(state, state.position + 1, '', '', EXTRA, 'skip')
                if skipped is not None:
                    pending.append(skipped)
        return self.merge(closed)

    def advance(self, states, text):
        for char in text:
            following = []
            units = units_of(char) if CJK.fullmatch(char) else ()
            readings = units[0][1] if units else ()
            for state in self.closure(states):
                start = state.position
                if start == len(self.keys):
                    continue
                if state.literal_tail:
                    if char == state.literal_tail[0]:
                        following.append(self.transition(state, start + 1, char, char, 0, 'literal', state.literal_tail[1:]))
                    continue
                for reading in readings:
                    for end, cost, operation in self.moves[start].get(reading, ()):
                        following.append(self.transition(state, end, char, reading, cost, operation))
                if char == self.keys[start] and not ('a' <= char <= 'z'):
                    following.append(self.transition(state, start + 1, char, char, 0, 'literal'))
                for word in self.words.get(start, ()):
                    if char == word[0]:
                        following.append(self.transition(state, start + 1, char, char, 0, 'literal', word[1:]))
            states = self.merge(following)
            if not states:
                break
        return states

    def accepts_partial(self, states, pending):
        if not pending:
            return True
        readers = encoded_readers()
        for state in self.closure(states):
            start = state.position
            if start == len(self.keys):
                continue
            if state.literal_tail:
                if state.literal_tail[0].encode('utf-8').startswith(pending):
                    return True
                continue
            if self.keys[start].encode('utf-8').startswith(pending):
                return True
            if any(char.startswith(pending) for reading in self.moves[start] for char in readers.get(reading, ())):
                return True
        return False

    def complete(self, states, syllables):
        allowed = max(FLOOR, int(SHARE * syllables + 0.5))
        return [state for state in self.closure(states) if state.position == len(self.keys) and
                not state.literal_tail and state.errors <= allowed and
                all(progress == len(lock['text']) for progress, lock in zip(state.progress, self.locks))]
