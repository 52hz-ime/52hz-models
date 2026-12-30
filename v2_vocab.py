"""Read GGUF tokenizer metadata and build pinyin/literal candidate indexes."""

import json
import hashlib
import struct
from collections import defaultdict
from pathlib import Path

from input_model import proposed_tokens
from pinyin import CJK, to_keys, units_of
from experiments.first_stage_search import key_variants
from experiments.second_stage import InvalidRepresentation, pinyin_moves


SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def scalar(handle, kind):
    size = struct.calcsize('<' + kind)
    value = handle.read(size)
    if len(value) != size:
        raise ValueError('truncated GGUF metadata')
    return struct.unpack('<' + kind, value)[0]


def string(handle):
    size = scalar(handle, 'Q')
    value = handle.read(size)
    if len(value) != size:
        raise ValueError('truncated GGUF string')
    return value.decode('utf-8')


def skip(handle, kind):
    if kind == 8:
        handle.seek(scalar(handle, 'Q'), 1)
    elif kind == 9:
        subtype, count = scalar(handle, 'I'), scalar(handle, 'Q')
        if subtype in SIZES:
            handle.seek(count * SIZES[subtype], 1)
        else:
            for _ in range(count):
                skip(handle, subtype)
    elif kind in SIZES:
        handle.seek(SIZES[kind], 1)
    else:
        raise ValueError(f'unknown GGUF metadata type {kind}')


def gguf_tokens(path):
    """Read metadata only. Tensor weights are not loaded into Python memory."""
    with Path(path).open('rb') as handle:
        if handle.read(4) != b'GGUF' or scalar(handle, 'I') not in (2, 3):
            raise ValueError('unsupported GGUF header')
        scalar(handle, 'Q')
        count = scalar(handle, 'Q')
        tokenizer = None
        tokens = None
        for _ in range(count):
            key, kind = string(handle), scalar(handle, 'I')
            if key == 'tokenizer.ggml.model' and kind == 8:
                tokenizer = string(handle)
            elif key == 'tokenizer.ggml.tokens' and kind == 9:
                subtype, length = scalar(handle, 'I'), scalar(handle, 'Q')
                if subtype != 8:
                    raise ValueError('token vocabulary must be a string array')
                tokens = [string(handle) for _ in range(length)]
            else:
                skip(handle, kind)
    if tokenizer != 'gpt2' or tokens is None:
        raise ValueError('V2 vocabulary reader currently supports GPT-2 byte encoded GGUF tokenizers')
    base = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = base[:]
    extra = 0
    for byte in range(256):
        if byte not in base:
            base.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    reverse = {chr(codepoint): byte for byte, codepoint in zip(base, codepoints)}
    result = []
    for value in tokens:
        try:
            result.append(bytes(reverse[char] for char in value))
        except KeyError:
            result.append(b'')
    return result


class Vocabulary:
    def __init__(self, tokens, lexicon_path=''):
        self.tokens = tokens
        digest = hashlib.sha256()
        for data in tokens:
            digest.update(struct.pack('<Q', len(data)))
            digest.update(data)
        self.fingerprint = digest.hexdigest()
        self.by_keys = defaultdict(list)
        self.words = defaultdict(set)
        self.symbols = {}
        self.counts = {}
        if lexicon_path and Path(lexicon_path).is_file():
            with Path(lexicon_path).open(encoding='utf-8') as handle:
                for line in handle:
                    row = json.loads(line)
                    self.counts[row['word']] = row['count']
        for token_id, data in enumerate(tokens):
            try:
                text = data.decode('utf-8')
            except UnicodeDecodeError:
                continue
            if text and all(CJK.fullmatch(char) for char in text):
                self.by_keys[to_keys(text)].append((text, token_id))
                if len(text) == 1:
                    for reading in units_of(text)[0][1]:
                        if reading != to_keys(text):
                            self.by_keys[reading].append((text, token_id))
            elif text and text.isascii() and text.isalpha():
                self.words[text[:1]].add((text, token_id))
            elif len(text) == 1 and text.isprintable() and not text.isalpha():
                self.symbols[text] = token_id
        for key, values in self.by_keys.items():
            values.sort(key=lambda item: (-self.counts.get(item[0], 0), len(item[0]), item[0]))
        self.input_cache = {}

    def at_position(self, graph, start):
        cache_key = (graph.keys, start)
        if cache_key in self.input_cache:
            return self.input_cache[cache_key]
        found = {}
        for end in range(start + 1, min(len(graph.keys), start + 16) + 1):
            typed = graph.keys[start:end]
            if not typed.isascii() or not typed.islower() or not typed.isalpha():
                break
            for key, (cost, operation) in key_variants(typed).items():
                for text, token_id in self.by_keys.get(key, ())[:2]:
                    rank = (cost, -self.counts.get(text, 0), text)
                    signature = end, token_id
                    if signature not in found or rank < found[signature]:
                        found[signature] = rank
        # Keep coverage at different input lengths, including multi-character model tokens.
        by_end = defaultdict(list)
        for (end, token_id), rank in found.items():
            by_end[end].append((rank, token_id))
        retained = []
        for values in by_end.values():
            levels = defaultdict(list)
            for rank, token_id in values:
                levels[rank[0]].append((rank, token_id))
            for candidates in levels.values():
                retained.extend(sorted(candidates)[:2])
        self.input_cache[cache_key] = retained
        return retained

    def candidates(self, graph, states, limit=8):
        """Input-driven model Token candidates complement probability-driven expansion."""
        found, literals = {}, {}
        for state in sorted(states, key=graph.penalty):
            start = state.position
            if start >= len(graph.keys):
                continue
            for rank, token_id in self.at_position(graph, start):
                adjusted = (rank[0] + graph.penalty(state), rank[1], rank[2], rank[0])
                if token_id not in found or adjusted < found[token_id]:
                    found[token_id] = adjusted
            for text, token_id in self.words.get(graph.keys[start], ()):
                if graph.keys.startswith(text, start):
                    rank = (graph.penalty(state), -len(text), text)
                    if token_id not in literals or rank < literals[token_id]:
                        literals[token_id] = rank
        ordered = sorted(found.items(), key=lambda item: item[1])
        # Word length diversity prevents a common short reading from hiding a longer exact token.
        exact = [(token_id, rank) for token_id, rank in ordered if rank[0] == ordered[0][1][0]] if ordered else []
        longest = sorted(exact, key=lambda item: (-len(item[1][2]), item[1]))[:2]
        # Give corrected longer spans and edit levels their own retrieval slots.
        # Exact short syllables must not consume every input-driven candidate.
        correction_groups = defaultdict(list)
        for token_id, rank in ordered:
            if rank[3] > 0:
                correction_groups[rank[3]].append((token_id, rank))
        corrections = []
        for cost, values in sorted(correction_groups.items()):
            corrections.extend(sorted(values, key=lambda item: (-len(item[1][2]), item[1]))[:1])
        corrections.sort(key=lambda item: (len(item[1][2]) < 2, item[1][0], -len(item[1][2]), item[1]))
        selected = dict(longest[:1])
        for token_id, rank in corrections:
            if len(selected) < max(1, limit - 2):
                selected[token_id] = rank
        for token_id, rank in ordered:
            if len(selected) >= limit:
                break
            selected[token_id] = rank
        result = [(token_id, rank[2]) for token_id, rank in selected.items()]
        if hasattr(graph, 'proposals'):
            # Share the same Chinese quota with the statistical channel.
            proposed = proposed_tokens(graph, states, self.by_keys)[:min(2, limit)]
            keep = list(dict.fromkeys(proposed + list(selected)))[:limit]
            result = [(token_id, self.tokens[token_id].decode()) for token_id in keep]
        ordered_literals = sorted(literals.items(), key=lambda item: item[1])
        shortest = sorted(ordered_literals, key=lambda item: (item[1][0], len(item[1][2]), item[1]))[:1]
        for token_id, rank in dict(ordered_literals[:2] + shortest).items():
            result.append((token_id, rank[2]))
        # A required digit or punctuation mark can fall outside the model Top-k.
        # Ask for its original probability at each reachable input position.
        symbols = {graph.keys[state.position] for state in states if state.position < len(graph.keys)}
        result.extend((self.symbols[char], char) for char in sorted(symbols) if char in self.symbols)
        return result

    def literal_spans(self, graph, states, limit=2):
        found = {}
        ordered_states = sorted(states, key=graph.penalty)
        minimum = graph.penalty(ordered_states[0]) if ordered_states else 0.0
        for state in ordered_states:
            if graph.penalty(state) > minimum:
                continue
            start = state.position
            if start >= len(graph.keys) or state.literal_tail:
                continue
            run = ''
            for char in graph.keys[start:]:
                if not char.isalpha() or CJK.fullmatch(char):
                    break
                run += char
            group = graph.groups.get(start)
            if group and (start in graph.literal_evidence or (not group[0].isascii() and not CJK.fullmatch(group[0]))):
                found[group] = (graph.penalty(state), -float('inf'), False, -len(group))
            if len(run) < 2:
                continue
            try:
                pinyin_moves(run)
                continue
            except InvalidRepresentation:
                pass
            for size in range(2, min(24, len(run)) + 1):
                end = start + size
                suffix = graph.keys[end:]
                at_boundary = end in graph.boundaries or end == len(graph.keys) or not graph.keys[end].isalpha()
                suffix_count = max((max(1, self.counts.get(text, 0)) for length in range(3, min(12, len(suffix)) + 1)
                                    for text, token_id in self.by_keys.get(suffix[:length], ())), default=0)
                if not at_boundary and not suffix_count:
                    continue
                value = run[:size]
                rank = (graph.penalty(state), -suffix_count, not at_boundary, -size)
                if value not in found or rank < found[value]:
                    found[value] = rank
        return [value for value, rank in sorted(found.items(), key=lambda item: item[1])[:limit]]

    def group_segments(self, segments, token_ids):
        boundaries, length = set(), 0
        for token_id in token_ids:
            length += len(self.tokens[token_id])
            boundaries.add(length)
        result, offset = [], 0
        for segment in segments:
            item = {**segment, 'operations': list(segment['operations'])}
            if (result and item['kind'] == result[-1]['kind'] == 'pinyin'
                    and offset not in boundaries and result[-1]['end'] == item['start']):
                result[-1]['value'] += item['value']
                result[-1]['text'] += item['text']
                result[-1]['raw'] += item['raw']
                result[-1]['end'] = item['end']
                result[-1]['operations'].extend(item['operations'])
            else:
                result.append(item)
            offset += len(item['text'].encode('utf-8'))
        return result
