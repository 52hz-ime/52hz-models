"""Observe empty V2 decodes without changing search decisions or passing targets to the decoder."""

import argparse
import gzip
import hashlib
import inspect
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import v2_decode as search
from experiments.first_stage_probe import post, read_rows
from pinyin import CJK, units_of
from structured_input import ReadingLexicon
from v2_vocab import Vocabulary, gguf_tokens
from verify import FLOOR, SHARE


class Observer:
    def __init__(self, target):
        self.target = target
        self.units = units_of(target)
        self.events = []
        self.model = None
        self.graph = None
        self.probe_graph = None
        self.scopes = []
        self.score_text_calls = []
        self.stop = None
        self.offered = 0
        self.completed_rejected = {}

    def supports_reading(self, state):
        index = 0
        for edge in state.path:
            if not edge['text']:
                continue
            if index >= len(self.units):
                return False
            text, readings, chinese = self.units[index]
            if edge['operation'] == 'literal':
                if edge['text'] != text:
                    return False
            elif not chinese or edge['reading'] not in readings:
                return False
            index += 1
        return True

    def describe(self, hypothesis, reach=False):
        graph = self.graph
        states = hypothesis.states
        row = {'text': hypothesis.text, 'pending': list(hypothesis.pending),
               'tokens': list(hypothesis.tokens), 'lm_score': hypothesis.lm_score,
               'positions': sorted({state.position for state in states}),
               'errors': sorted({state.errors for state in states}),
               'penalty': min(map(graph.penalty, states)),
               'exact_prefix': self.target.startswith(hypothesis.text),
               'reading_prefix': any(self.supports_reading(state) for state in states)}
        if reach and not hypothesis.pending and row['reading_prefix']:
            compatible = [state for state in states if self.supports_reading(state)]
            endings = self.probe_graph.advance(compatible, self.target[len(hypothesis.text):])
            row['target_completable'] = bool(self.probe_graph.complete(endings, len(CJK.findall(self.target))))
        if reach and not hypothesis.pending:
            endings = self.probe_graph.complete(states, len(CJK.findall(hypothesis.text)))
            row['valid_complete'] = bool(endings)
        return row

    def record_stop(self):
        if self.stop is not None:
            return
        frame = inspect.currentframe()
        while frame and frame.f_code is not search.decode.__code__:
            frame = frame.f_back
        if frame is None:
            return
        data = frame.f_locals
        agenda = [item for bucket in data['agenda'].values() for item in bucket.values()]
        unique = {}
        for item in agenda:
            if item.tokens not in unique:
                unique[item.tokens] = search.Hypothesis(item.tokens, item.text, item.pending, item.lm_score, [], item.score)
            unique[item.tokens].states.extend(item.states)
        for item in unique.values():
            item.states = self.graph.merge(item.states)
        queued = [self.describe(item, True) for item in unique.values()]
        # A failure in the loop's first distribution call still has the preceding
        # iteration's local following list. Those branches were already enqueued.
        extensions = data.get('following', []) if self.scopes[0]['method'] != 'distribution' else []
        partial = [self.describe(item, True) for item in extensions]
        self.stop = {'scopes': list(self.scopes), 'score_units': self.model.score_units,
                     'current': self.describe(data['hypothesis'], True),
                     'queued_prefixes': len(unique),
                     'queued_valid_completions': [item for item in queued if item.get('valid_complete')],
                     'queued_target_paths': [item for item in queued if item.get('target_completable')],
                     'uncommitted_extensions': len(partial),
                     'uncommitted_valid_completions': [item for item in partial if item.get('valid_complete')],
                     'uncommitted_target_paths': [item for item in partial if item.get('target_completable')],
                     'completed_count': len(data['completed'])}

    def install(self, stack):
        original_init = search.ForwardModel.__init__
        original_pop = search.pop_best
        original_enqueue = search.enqueue
        original_complete = search.V2InputGraph.complete

        def initialize(model, *args, **kwargs):
            original_init(model, *args, **kwargs)
            self.model = model

        def take(agenda, graph, config):
            self.graph = graph
            if self.probe_graph is None:
                self.probe_graph = search.V2InputGraph(
                    graph.original, max_errors=graph.max_errors, lexicon=graph.lexicon,
                    copy_weight=graph.copy_weight, boundary_weight=graph.boundary_weight)

            def priority(item):
                position = max(state.position for state in item.states)
                value = (item.lm_score / max(1, position)
                         - config.schedule_cost_weight * config.input_weight * min(map(graph.penalty, item.states)))
                return (value if config.progress_schedule else item.score), position

            ordered = sorted((item for bucket in agenda.values() for item in bucket.values()),
                             key=priority, reverse=True)
            selected = ordered[0]
            queued_exact = None
            for rank, item in enumerate(ordered, 1):
                if item.pending or not self.target.startswith(item.text):
                    continue
                detail = self.describe(item, True)
                if detail.get('target_completable'):
                    queued_exact = {'rank': rank, 'priority': priority(item)[0],
                                    'joint_score': item.score, **detail}
                    break
            selection = {'priority': priority(selected)[0], 'position': priority(selected)[1],
                         'joint_score': selected.score,
                         'best_queued_exact': queued_exact}
            hypothesis = original_pop(agenda, graph, config)
            self.events.append({'kind': 'pop', 'units': self.model.score_units,
                                'selection': selection,
                                **self.describe(hypothesis, True)})
            return hypothesis

        def enqueue(agenda, hypothesis, graph, config):
            self.offered += 1
            description = self.describe(hypothesis)
            relevant = description['reading_prefix'] or description['exact_prefix']
            previous = {}
            for bucket in agenda.values():
                for item in bucket.values():
                    if self.target.startswith(item.text) and item.tokens != hypothesis.tokens:
                        previous[item.tokens] = item
            original_enqueue(agenda, hypothesis, graph, config)
            retained = {item.tokens for bucket in agenda.values() for item in bucket.values()}
            if relevant:
                positions = []
                for (position, kind), bucket in agenda.items():
                    if position not in description['positions']:
                        continue
                    positions.append({'position': position, 'kind': kind,
                                      'kept': hypothesis.tokens in bucket,
                                      'leaders': [{'text': item.text, 'score': item.score,
                                                   'errors': sorted({state.errors for state in item.states})}
                                                  for item in bucket.values()]})
                self.events.append({'kind': 'offer', 'units': self.model.score_units,
                                    'kept': hypothesis.tokens in retained, 'buckets': positions,
                                    **self.describe(hypothesis, True)})
            for tokens, item in previous.items():
                if tokens not in retained:
                    self.events.append({'kind': 'evict', 'units': self.model.score_units,
                                        'by': hypothesis.text, **self.describe(item, True)})

        def complete(graph, states, syllables):
            result = original_complete(graph, states, syllables)
            if graph is self.graph:
                allowed = max(FLOOR, int(SHARE * syllables + 0.5))
                for state in self.probe_graph.closure(states):
                    if state.position != len(graph.keys) or state.literal_tail or state.errors <= allowed:
                        continue
                    text = ''.join(edge['text'] for edge in state.path)
                    previous = self.completed_rejected.get(text)
                    if previous is not None and (previous['errors'], previous['input_cost']) <= (state.errors, state.cost):
                        continue
                    self.completed_rejected[text] = {'text': text, 'errors': state.errors,
                        'allowed': allowed, 'input_cost': state.cost,
                        'edits': [dict(edge) for edge in state.path if edge['cost']],
                        'units': self.model.score_units}
            return result

        stack.enter_context(patch.object(search.ForwardModel, '__init__', initialize))
        stack.enter_context(patch.object(search, 'pop_best', take))
        stack.enter_context(patch.object(search, 'enqueue', enqueue))
        stack.enter_context(patch.object(search.V2InputGraph, 'complete', complete))
        for method in ('distribution', 'token_scores', 'score_text'):
            original = getattr(search.ForwardModel, method)

            def observed(model, *args, _name=method, _original=original, **kwargs):
                before = model.score_units
                self.scopes.append({'method': _name, 'argument': args[0] if _name == 'score_text' else list(args[0])})
                try:
                    return _original(model, *args, **kwargs)
                except search.BudgetExceeded:
                    self.record_stop()
                    raise
                finally:
                    if _name == 'score_text':
                        self.score_text_calls.append({'text': args[0], 'units_before': before,
                                                      'units_after': model.score_units})
                    self.scopes.pop()

            stack.enter_context(patch.object(search.ForwardModel, method, observed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--lexicon', required=True)
    parser.add_argument('--gguf', required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--max-calls', type=int, default=256)
    parser.add_argument('--replay', type=Path, help='reuse captured responses and verify all search requests')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {row['id']: row for row in read_rows(args.dataset / 'inputs.jsonl')}
    annotations = {row['id']: row for row in read_rows(args.dataset / 'annotations.jsonl')}
    baseline = [row for row in read_rows(args.baseline / 'responses.jsonl') if not row['candidates']]
    lexicon = ReadingLexicon.load(args.lexicon)
    vocabulary = Vocabulary(gguf_tokens(args.gguf), args.lexicon)
    config = search.Config(beam=3, top_k=2048, max_calls=args.max_calls, max_steps=768, raw_scores=True)
    manifest = {'baseline': str(args.baseline), 'ids': [row['id'] for row in baseline],
                'config': config.__dict__, 'target_use': 'observer_only_no_search_changes',
                'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in ('v2_decode.py', 'v2_input.py', 'v2_vocab.py', 'experiments/v2_diagnose.py')}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    summary = []
    for saved in baseline:
        identifier = saved['id']
        target = annotations[identifier]['expected']['text']
        observer = Observer(target)
        packets = []
        captured = None
        if args.replay:
            with gzip.open(args.replay / (identifier + '.http.json.gz'), 'rt') as handle:
                captured = json.load(handle)

        def forward(path, payload):
            if captured is None:
                packet = post(args.endpoint, path, payload)
            else:
                saved_packet = captured[len(packets)]
                if (path, payload) != (saved_packet['path'], saved_packet['payload']):
                    raise ValueError(f'replay diverged for {identifier} at request {len(packets)}')
                packet = saved_packet['packet']
            packets.append({'path': path, 'payload': payload, 'packet': packet})
            return packet

        with ExitStack() as stack:
            observer.install(stack)
            result = search.decode(forward, inputs[identifier], config, lexicon, vocabulary)
        if captured is not None and len(captured) != len(packets):
            raise ValueError(f'replay ended early for {identifier}')
        relevant = [event for event in observer.events if event.get('target_completable')]
        record = {'id': identifier, 'input': inputs[identifier], 'target': target,
                  'config': config.__dict__, 'result': result, 'stop': observer.stop,
                  'observed_events': observer.events,
                  'score_text_calls': observer.score_text_calls,
                  'rejected_completions': list(observer.completed_rejected.values()),
                  'offered_branches': observer.offered,
                  'target_completable_events': len(relevant),
                  'last_target_event': relevant[-1] if relevant else None}
        with gzip.open(args.output / (identifier + '.http.json.gz'), 'wt') as handle:
            json.dump(packets, handle)
        (args.output / (identifier + '.json')).write_text(json.dumps(record, ensure_ascii=False, indent=2))
        item = {'id': identifier, 'candidates': [c['text'] for c in result['candidates']],
                'steps': result['trace']['steps'], 'score_units': result['trace']['score_units'],
                'target_events': len(relevant), 'rejected_completions': len(observer.completed_rejected),
                'stop_stage': observer.stop['scopes'] if observer.stop else None,
                'last_target_event': record['last_target_event']}
        summary.append(item)
        (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(identifier, 'candidates', item['candidates'], 'target_events', len(relevant),
              'rejected', item['rejected_completions'], flush=True)


if __name__ == '__main__':
    main()
