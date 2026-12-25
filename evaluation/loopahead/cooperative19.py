"""Cooperative scheduling for LoopAhead.

The two author drivers keep their own per-request branch graphs. Yield once per
physical recurrent pass and at the optional draft call so that the host can
issue a single cross-request batch. External code owns prefill, timing, the
target readout/sampling, slot offsets and request replacement.
"""
import hashlib
import importlib
import inspect
from pathlib import Path
from functools import lru_cache

PINS = {
    'ouro_schedule': 'da6366e436e7f64064a9c33a08fcd91a4b435f9a0fc0d2dcbe16138e0a0b2cd1',
    'sampling_schedule': 'da21c95b32e0016ac24e5f4953a529c6365eb9cfcf24d270974b06b7c2c15973',
    'policy': '9043048d548e9ab8577c8a33c39c31bcd780bdd47d0e10368d8936edc6cb1498',
    'decoding': '5ec7308f6c5b86745431ad97260f3b17ee3b3a3d24129ea2ed8fbd7ce0fa88ca',
    'admission': 'aae9a94d46cfcefd3fa9a0e263dc22fa2f749cb664620962cebcd039550c371e',
}

def once(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(('unexpected LoopAhead source', a))
    return src.replace(a, b)

class NodeBatch(list):
    """Retain paused branches even on ticks when they have no scheduled rows."""
    def __init__(self, working, active):
        super().__init__(working)
        self.active = tuple(active)

@lru_cache(maxsize=6)
def schedule(depth, sampled, pure=False):
    if depth not in (3, 4):
        raise ValueError(depth)
    mods = {}
    for name, pin in PINS.items():
        mod = importlib.import_module('loopspec.' + name)
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() != pin:
            raise RuntimeError('unknown author revision: ' + name)
        mods[name] = mod
    module, name = (('sampling_schedule', 'generate_nucleus') if sampled
                    else ('ouro_schedule', 'generate_selective'))
    if pure:
        if not sampled:
            raise ValueError('the admission reference is T=1 only')
        name = 'generate_stochastic'
    env = vars(mods[module]).copy()
    src = inspect.getsource(inspect.unwrap(env[name]))
    src = once(src, '@torch.inference_mode()', '')
    if src.count('torch.cuda.synchronize()') != 4:
        raise RuntimeError('unexpected timing boundaries')
    src = src.replace('torch.cuda.synchronize()', 'pass')
    env['_NodeBatch'] = NodeBatch
    src = once(src, 'engine.step(working)', "_response = yield ('step', _NodeBatch(working, active), output)")
    src = once(src, 'engine.readout(readers)', '_response')
    src = once(src, 'for node, token in zip(readers, predictions):',
               'for node, token in zip(readers, predictions, strict=True):')
    src = once(src, 'text=stopper.text(output)', 'text=None')

    expr = '(len(output) - 1)' if sampled else 'count'
    src = once(src, 'tokens_per_second=' + expr + ' / seconds', 'tokens_per_second=None')
    src = once(src, 'stopper = Stopper(engine.tokenizer, until)', 'stopper = engine.stopper')
    if sampled:
        src = once(src, 'else (1, 4)', 'else (1, engine.recurrences)')
        src = once(src, 'logits = engine.prefill(ids, seed) if raven else engine.prefill(ids)[-1]',
                   'assert not raven')
        src = once(src, 'first = int(logits.argmax())', 'first = engine.first')
        if not pure:
            src = once(src, 'runner.propose(parent.prefix, anchor.token, length)',
                       "(yield ('draft', (parent.prefix, anchor.token, length), output))")
    else:
        src = once(src, 'first = int(engine.prefill(input_ids)[-1].argmax())',
                   'first = engine.first')
        src = once(src, 'runner.propose(parent.prefix, anchor.token)',
                   "(yield ('draft', (parent.prefix, anchor.token, 3), output))")

        if depth == 3:
            src = once(src, 'engine.recurrences == 4', 'engine.recurrences == 3')
            src = once(src, 'node.depth in (1, 2, 4)', 'node.depth in (1, 2, 3)')
            src = once(src, 'while root.depth == 4:', 'while root.depth == 3:')
            src = once(src, 'n.depth < 4', 'n.depth < 3')
            src = once(src, '4 - n.depth', '3 - n.depth')
            policy = mods['policy']
            selector = once(inspect.getsource(policy.select_work), 'node.depth < 4', 'node.depth < 3')
            local = vars(policy).copy()
            exec(compile(selector, '<Inkling/LoopAhead select_work>', 'exec'), local)
            env['select_work'] = local['select_work']
    exec(compile(src, '<LoopAhead cooperative ' + name + '>', 'exec'), env)
    return env[name]

def make_request(engine, ids, runner, budget, vocab, policy=None, *, diagnostics=False, probe=False,
                 pure=False):
    """First token comes from target prefill, already sampled for the T=1 path."""
    depth = engine.recurrences
    if tuple(engine.endpoints) != (1, 2, depth) or not ids or budget < 1:
        raise ValueError('invalid request')
    if engine.temperature not in (0, 1):
        raise ValueError('unplanned temperature')
    sampled = engine.temperature != 0
    if pure:
        if not (sampled and not engine.coupled and probe and policy and policy.probe):
            raise ValueError('reference schedule is restricted to admission calibration')
        return schedule(depth, True, True)(engine, ids, None, max_new_tokens=budget,
                                           execution_limit=16, max_active=32,
                                           draft_vocabulary=None, diagnostics=diagnostics)
    if sampled != (policy is not None) or (sampled and (engine.coupled or policy.probe != probe)):
        raise ValueError('sampling requires a matching ValuePolicy')
    if runner is None or vocab is None:
        raise ValueError('missing R1 head or per-request vocabulary')
    options = dict(max_new_tokens=budget, max_active=32, execution_limit=16,
                   draft_vocabulary=vocab, diagnostics=diagnostics)
    if sampled:
        options.update(policy=policy, audit=probe)
    else:
        options.update(threshold=0, path_gate=True, extension_tokens=3,
                       pause_conflicts=True, pause_guard_tokens=2, frontier_rule='nearest')
    return schedule(depth, sampled)(engine, ids, runner, **options)

class Lane:
    """One independent request. Output stays visible when the full window closes."""
    def __init__(self, request):
        self.request = request
        self.result = None
        self.steps = 0
        self.drafts = 0
        self.event = None
        self.advance(None)

    def advance(self, answer):
        if self.result is not None:
            raise RuntimeError('completed request')
        try:
            self.event, self.work, self.output = self.request.send(answer)
        except StopIteration as end:
            self.result = end.value
            for key in list(self.result):
                if key.endswith('_seconds') or key == 'tokens_per_second':
                    del self.result[key]
            self.output = self.result['token_ids']
            self.event, self.work = 'done', None
            if self.steps != self.result['pipeline_steps']:
                raise RuntimeError('step count mismatch')
            return
        if self.event == 'step':
            self.steps += 1
        elif self.event == 'draft':
            self.drafts += 1
        else:
            raise RuntimeError('unknown yield')

def tick(lanes, step_batch, draft_batch):
    """Call once per active-pool tick, then replace completed lanes outside."""
    if not lanes or any(lane.event != 'step' for lane in lanes):
        raise RuntimeError('not a full active pool')
    results = step_batch([(i, lane.work) for i, lane in enumerate(lanes)])
    for lane, response in zip(lanes, results, strict=True):
        lane.advance(response)
    drafting = [(i, lane.work) for i, lane in enumerate(lanes) if lane.event == 'draft']
    if drafting:
        for (i, _), response in zip(drafting, draft_batch(drafting), strict=True):
            lanes[i].advance(response)
    if any(lane.event not in ('step', 'done') for lane in lanes):
        raise RuntimeError('multiple draft calls in one recurrence')
