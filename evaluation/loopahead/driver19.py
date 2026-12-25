import hashlib
import json
import os
from pathlib import Path

from cooperative19 import tick
from fullpool19 import require, run_pool
from request19 import RecurrentBackend

REVISIONS = dict(ouro14='574fa66cb8bf5abdc979642d01cf2b79b16bfab1',
                 ouro26='1ed04250da1a9936042725d302e81c8fa2ab5abd',
                 inkling='ed40e7da625f594fc9c4990f5f66be24873c22d7')
def sha(data):
    return hashlib.sha256(data).hexdigest()

def put(path, value):
    tmp = path.with_suffix(path.suffix + '.writing')
    with tmp.open('x', encoding='utf8') as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))
    tmp.replace(path)

def target_tables(runner, key):
    import torch
    width = runner.model_config.vocab_size
    m = runner.model
    ink = key == 'inkling'
    require(runner.recurrent_stages == (3 if ink else 4), 'incorrect recurrent depth')
    if ink:

        cfg, lp = m.text_config, m.llm.logits_processor
        require(width == cfg.padded_vocab_size == lp.vocab_size == 201024 and
                runner.model_config.token_id_vocab_size == cfg.vocab_size ==
                lp.config.vocab_size == 200058, 'wrong Inkling vocabulary')
        width = cfg.vocab_size
        head = m.llm.lm_head.weight[:width]
        cap = float(m.text_config.final_logit_softcapping)
        require(cap == 30., 'wrong Inkling readout')

        ids = torch.arange(width, device=head.device, dtype=torch.long)
        embed = torch.empty_like(head)
        projection = m.llm.get_input_embeddings()
        for part, dst in zip(ids.split(4096), embed.split(4096), strict=True):
            dst.copy_(projection(part))
    else:
        embed = m.pre_executor.embed_tokens.weight[:width]
        head = m.post_executor.lm_head.weight[:width]
        cap = None
    require(len(embed) == len(head) == width and embed.dtype == head.dtype == torch.bfloat16,
            'target weights truncated or wrong dtype')
    return embed, head, cap

def check_req(req, row, temperature, key):
    p = req.sampling_params
    require(list(req.origin_input_ids) == row['input_ids'] and not req.output_ids and
            not p.ignore_eos and p.max_new_tokens == row['limit'] and
            list(p.stop_strs or ()) == row['stop'], 'changed prompt, stop or token limit')
    require(set(p.stop_token_ids or ()) == ({200006} if key == 'inkling' else set()),
            'wrong extra EOS')
    if temperature:
        require(p.temperature == 1. and p.top_p == .7 and
                (p.top_k == -1 or p.top_k >= 1000000), 'unexpected nucleus settings')
    else:
        require(p.top_k == 1, 'expected greedy SGLang sampling')

def run_prelude(rows, backend):
    """Warm merged graphs and send real completions, outside the timed FIFO.

    Only warm requests drain. A retiring lane never changes another lane's
    graph index or borrows its vocabulary. No fallback to the LoopSpec engine.
    """
    group = [(i, i, r) for i, r in enumerate(rows)]
    handles = backend.prefill(group)
    backend.sync_prefill()
    live = {i: backend.open_lane(i, k, r, h)
            for (i, k, r), h in zip(group, handles, strict=True)}
    steps = drafts = 0
    while live:
        for i in list(live):
            if live[i].event == 'done':
                lane = live.pop(i)
                drafts += lane.drafts
                backend.finish_reason(i, i, rows[i], lane)
        if not live:
            break
        slots = list(live)

        def actual(calls):
            return [(slots[j], x) for j, x in calls]

        tick(list(live.values()), lambda calls: backend.step_batch(actual(calls)),
             lambda calls: backend.draft_batch(actual(calls)))
        steps += 1
    backend.close()
    return dict(steps=steps, drafts=drafts, outputs=[list(x.output_ids) for x in backend.native])

def serve(sock, runner, tokenizer, send, ops):
    import torch
    with torch.inference_mode():
        return _serve(sock, runner, tokenizer, send, ops)

def _serve(sock, runner, tokenizer, send, ops):
    import torch
    from loopspec import drafter
    from head19 import load_final
    from batchgraph import make_pool as R1Pool
    from readout19 import TargetReadout

    env = os.environ
    root, sequence = Path(env['CB_TRACE']), Path(env['LA_SEQUENCE'])
    key, task = env['LA_MODEL'], env['LA_TASK']
    b, temperature = int(env['CB_B']), int(env['LA_T'])
    from loopspec.admission import ValuePolicy
    source = Path(env['LA_FIFO']).read_bytes()
    rows, digest = json.loads(source), sha(source)
    embed, head, cap = target_tables(runner, key)
    model, base = load_final(sequence,key,REVISIONS[key],embed,head)
    policy = None
    if temperature:
        class ScheduleOnly(ValuePolicy):
            def precall_length(self,available,distance):
                return 0
            def choose(self,chain,alternative,distance,available):
                return []
        policy = ScheduleOnly(None)
    capacity = max(len(r['input_ids'])+r['limit'] for r in rows) + 64
    width = runner.model_config.vocab_size
    depth = runner.recurrent_stages
    stop = 200006 if key == 'inkling' else 0
    if key != 'inkling':
        eos = runner.model_config.hf_eos_token_id
        require(stop in ([eos] if isinstance(eos, int) else eos), 'Ouro EOS mismatch')
    pool = R1Pool(model, base, [stop], b, capacity, bool(temperature), softcap=cap)
    readout = TargetReadout(depth, b, capacity, width, temperature, head.device,
                            Path(drafter.__file__).with_name('sampling.py'))
    server = ops.server

    tile = (2 if key == 'inkling' else 8) if temperature == 1 and b == 1 else 80
    if tile < 80:
        normal_width = ops.width
        require(normal_width(tile) == tile, 'fixed recurrent graph missing')
        def paired_width(n):
            require(1 <= n <= tile, 'unplanned graph width')
            return tile
        ops.width = paired_width

    def build(messages, warm, pure=False):
        native = []
        for msg in messages:
            if hasattr(msg, 'unwrap_pickle_fields'):
                msg.unwrap_pickle_fields()
            require(not server._unsupported_options(msg), 'unsupported generation request')
            native.append(server._make_req(msg, runner, tokenizer))

        base_seed = int(digest[:12], 16) + (1 << 49 if warm else 0)
        seeds = range(base_seed, base_seed+len(native))
        back = RecurrentBackend(runner, ops.RecurrentRequest, ops, native, pool, readout,
                                seeds, torch.cuda.synchronize, policy=policy,
                                probe=False, pure=pure)
        back.step_batch.max_rows = tile

        back.step_batch.serial = key == 'inkling' 
        return back


    warm, items = [], []
    while True:
        msg = sock.recv_pyobj()
        if isinstance(msg, server.ShutdownReq):
            return
        if isinstance(msg, server.BatchTokenizedGenerateReqInput):
            messages = list(msg)
        elif isinstance(msg, server.TokenizedGenerateReqInput):
            messages = [msg]
        else:
            continue
        for x in messages:
            if x.rid.startswith('cb-'):
                require(len(warm) == b and x.rid == 'cb-'+str(len(items)), 'FIFO order')
                items.append(x)
            elif x.rid.startswith(server.HEALTH_CHECK_RID_PREFIX):
                back = build([x], True)
                run_prelude([dict(limit=back.native[0].sampling_params.max_new_tokens)], back)
                server._send_output(send, back.native[0])
            else:
                require(len(warm) < b and not items, 'unexpected warmup')
                warm.append(x)
                if len(warm) == b:
                    back = build(warm, True)
                    require(all(len(r.origin_input_ids) >= 64 and r.sampling_params.ignore_eos
                                and r.sampling_params.max_new_tokens == 32
                                for r in back.native), 'inadequate warmup')
                    result = run_prelude([dict(limit=32) for _ in warm], back)
                    require(result['steps'] and all(len(y) == 32 for y in result['outputs']),
                            'unfinished warmup')
                    for req in back.native:
                        server._send_output(send, req)
        if len(items) >= len(rows):
            require(len(items) == len(rows), 'unexpected extra prompts')
            back = build(items, False)
            for req, row in zip(back.native, rows, strict=True):
                check_req(req, row, temperature, key)
            back.sync_decode()
            pool.start_timing()
            metrics = run_pool(rows, b, back)
            require(pool.calls==metrics['draft_calls'] and (temperature or pool.calls>0),'not every proposal used the graph')
            metrics.update(official_graph_calls=pool.calls,graph_parity_checks=pool.checks,packed_runtime=True,graph_class=type(pool).__name__)
            back.close()
            stage=back.step_batch
            require(stage.ticks==metrics['steps'] and stage.core_rows==metrics['branch_loop_evaluations'],'packing audit failed')
            require(stage.launches<=stage.serial_groups and (temperature or stage.linked_rows>0) and stage.serial==(key=='inkling'),'bad packing mode')
            metrics.update(convolution_order=stage.serial,packed_launches=stage.launches,split_launches_same_trace=stage.serial_groups,
                           in_tick_dependents=stage.linked_rows,core_rows=stage.core_rows)
            put(root/'metrics.json', dict(metrics,method='LoopAhead',model=key,temperature=temperature,task=task))
            while True:
                if isinstance(sock.recv_pyobj(), server.ShutdownReq):
                    return
