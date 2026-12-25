"""Cooperative multi-request scheduler for the frozen SGLang recurrent ports, T1 nucleus sampling (same policies as B1)."""
import os,copy,time,json
from pathlib import Path
from types import SimpleNamespace as Box
from collections import Counter
import torch
from . import loopspec_scheduler as server
from ..loopspec.executor import LosslessLoopSpecExecutor as Executor
from ..loopspec.pipeline import PipelineLane
from ..loopspec.metadata import MetadataRow as M
from ..loopspec import cb_policy as policy
K=os.environ['CB_METHOD'];B=int(os.environ['CB_B']);N=int(os.environ['CB_N'])
ROOT=Path(os.environ['CB_TRACE'])
WIDTHS=(1,2,4,8,12,16,24,32,48,64,80)
assert B in (4,8,16,32)
def save(name,body):
    tmp=ROOT/(name+'.tmp');tmp.write_text(json.dumps(body));tmp.replace(ROOT/name)
def width(n):
    return next(x for x in WIDTHS if x>=n)
def direct(q,role,template,n,rows):
    w=width(n)
    z={k:list(v)+([-1] if k in (M.STATE_INPUT,M.STATE_OUTPUT) else [0])*(w-n) for k,v in rows.items()}
    return q._direct_state_role(role,template,w,z)
def decode(q,cs,tokens,role,src=None,dest=None):
    n=len(cs);d=width(n)-n
    if not d:return q._decode(cs,tokens,role,src,dest)
    mgr=q.branch_manager._timeline_manager
    pad=[]
    for _ in range(d):
        c=mgr.fork(cs[0]);c.seq_len=0;c.pending_parent_req_pool_idx=None;pad.append(c)
    out=q._decode(cs+pad,tokens+[0]*d,role,None if src is None else src+[-1]*d,None if dest is None else dest+[-1]*d)
    for c in pad:mgr.release(c)
    return out
def forward(group):
    leader=group[0].ex.request
    for x in group:
        x.c=x.ex._prepare_cycle(x.rows);x.slots=[x.slot*80+i for i in x.c.state_slots]
        assert min(x.c.state_slots)>=0 and max(x.c.state_slots)<80
    step=group[0].ex.schedule.step_size
    def cursors(kind,sel,offset=0):
        cs=[]
        for x in group:
            c=x.c
            ii=sel(c)
            if not ii:continue
            stage=[0]*len(ii) if kind=='pre' else ([c.end_stages[i] for i in ii] if kind=='post' else [s+offset for s in c.start_stages])
            cs.extend(x.ex.request.branch_manager.get_or_create_cursors(kind,stage,[c.branch_ids[i] for i in ii],[c.parent_branch_ids[i] for i in ii]))
        return cs
    pre=[(x,i) for x in group for i in x.c.pre_rows]
    if pre:
        tok=[x.c.token_ids[i] for x,i in pre];dst=[x.slots[i] for x,i in pre]
        if leader.has_pre_attention:
            decode(leader,cursors('pre',lambda c:c.pre_rows),tok,'pre',dest=dst)
        else:
            pos=[x.ex.request.prefill_len+x.rows[i].index for x,i in pre]
            direct(leader,'pre',leader.pre_decode_template,len(tok),{M.POSITION:pos,M.TOKEN:tok,M.STATE_OUTPUT:dst})
    tok=[v for x in group for v in x.c.token_ids];slots=[v for x in group for v in x.slots]
    for off in range(step):
        cc=cursors('core',lambda c:range(len(c.token_ids)),off)
        _,fb=decode(leader,cc,tok,'recurrent',slots,slots)
    post=[x.slots[i] for x in group for i in x.c.endpoints]
    if post:
        n=len(post)
        if leader.has_post_attention:out=decode(leader,cursors('post',lambda c:c.endpoints),[0]*n,'post',src=post)[0]
        else:out=direct(leader,'post',fb,n,{M.STATE_INPUT:post})
        logits=out.next_token_logits[:n]
        assert logits.shape[0]==n

        refs=[(x,i) for x in group for i in x.c.endpoints]
        endpoints={j:x.c.endpoints[i] for j,(x,i) in enumerate(refs)}
        if K=='LoopSpec':
            decision=group[0].ex.decisions
            lanes=[x.rows[i] for x,i in refs]
        else:

            decision=group[0].shared
            new=[]
            for x in group:
                if not x.c.endpoints:continue
                pp=[x.rows[i].index for i in x.c.endpoints]
                end=max(max(pp)+1,x.filled)
                assert min(pp)>=0 and end-min(pp)<=WIN and end-x.filled<=WIN
                new.extend(x.slot*WIN+(p%WIN) for p in range(x.filled,end))
                x.filled=end
            if new:
                ids=torch.tensor(new,dtype=torch.long,device=logits.device)
                z=torch.empty((len(new),logits.shape[-1]),dtype=torch.float32,device=logits.device).exponential_()
                group[0].noise.index_copy_(0,ids,z)
            lanes=[Box(index=x.slot*WIN+x.rows[i].index%WIN,branch=j) for j,(x,i) in enumerate(refs)]
        read=decision.queue(Box(next_token_logits=logits),endpoints,lanes)
    for x in group:
        ex=x.ex;ex._flush_deferred_retention()
        for key,v in [('pipeline_cycles',1),('pre_rows',len(x.c.pre_rows)),('recurrent_rows',len(x.rows)*step),('post_rows',len(x.c.endpoints))]:
            ex.metrics[key]+=v
    for x in group:x.pred={};x.states={}
    if post:
        result=decision.read(lanes,endpoints,read)
        for j,(x,i) in enumerate(refs):
            x.pred[i]=result[j]
            x.states[i]=read.proposal_states.get(j)
            if K=='LoopFill' and endpoints[j]!='final':
                x.ex.decisions.shallow[x.rows[i].branch]=decision.shallow.pop(j)
    for x in group:
        c=x.c
        x.results=[x.ex._make_pipeline_result(lane,c.state_slots[i],c.endpoints.get(i),x.pred.get(i),x.states.get(i)) for i,lane in enumerate(x.rows)]
    return (len(group),len(tok),width(len(tok)),len(post))
def tick(active):
    parts=[];group=[];size=0
    for x in active:
        if x.rows is None:x.rows=next(x.generator)
        assert 0<len(x.rows)<=80
        if size+len(x.rows)>80:
            parts.append(forward(group));group=[];size=0
        group.append(x);size+=len(x.rows)
    parts.append(forward(group))
    for x in active:
        try:
            x.rows=x.generator.send(x.results)
            assert not x.req.finished()
        except StopIteration as done:
            assert x.req.finished() and list(x.req.output_ids)==list(done.value)
        x.results=None
    return tuple(parts)
WIN=64
def start(runner,req,idx,slot,index,bank):
    sp=req.sampling_params
    assert req.origin_input_ids and (sp.top_k==-1 or sp.top_k>=1000000) and sp.top_p==.7 and sp.temperature==1.
    opts=dict(temperature=sp.temperature,top_k=sp.top_k,top_p=sp.top_p)
    r=copy.copy(runner);sched=r.pipeline_schedule
    roots=r.recurrent_stages+int(bool(r.model.attention_layers['pre']))+int(bool(r.model.attention_layers['post']))*len(sched.endpoint_stages)
    r.cb_forks=sched.request_pool_capacity()+22-roots
    pools=r.decode_cuda_graph_runner.cb_pools
    allocator=r.token_to_kv_pool_allocator
    assert getattr(allocator,'page_size',1)==1
    owned=[]
    def alloc(count):
        role=allocator.cb_prefill_role
        pool=pools[role]
        vals=pool.allocate(int(count));pool.allocation_cursor.add_(int(count));owned.append((role,vals))
        return torch.tensor(vals,dtype=torch.int64,device=r.device)
    def stop(ids):
        delta=len(ids)-len(req.output_ids)
        req.output_ids.extend(ids[len(req.output_ids):]);req.update_finish_state(delta)
        return req.finished()
    previous=allocator.alloc;allocator.alloc=alloc
    mx=req.sampling_params.max_new_tokens
    try:ex=Executor(r,req.origin_input_ids,mx,sampling=opts,should_stop=stop)
    finally:allocator.alloc=previous
    assert sum(len(v) for _,v in owned)==roots*len(req.origin_input_ids),(sum(len(v) for _,v in owned),roots,len(req.origin_input_ids))
    for pool in pools.values(): assert pool.allocation_cursor.item()%pool.capacity==pool.ring_head
    x=Box(req=req,idx=idx,slot=slot,ex=ex,owned=owned,rows=None)
    first=ex.first_token()
    if K!='LoopSpec':
        from ..loopspec.position import PositionSamplingPolicy
        pol=ex.position_policy
        assert pol.filled==1
        if not bank:
            z=PositionSamplingPolicy(80,r.device,opts,r.loopspec_categorical_sampler,WIN*B)
            z.capacity=z.filled=WIN*B
            z.position_noise=torch.empty((z.capacity,pol.position_noise.shape[1]),dtype=torch.float32,device=r.device)
            bank.extend([policy.Readout(z) if K=='LoopFill' else z,z.position_noise])
        x.shared,x.noise=bank
        x.filled=1
        x.noise[slot*WIN].copy_(pol.position_noise[0])

    if stop([first]):ex.finish_without_pipeline();return x
    if K=='CopyLoop':gen=policy.continue_chains(first,mx,ex)
    elif K=='LoopSpec':gen=policy.continue_pipelined(first,mx,ex)
    elif K=='WaveFront':gen=policy.continue_wavefront(first,mx,ex)
    elif K=='PLD':gen=policy.pld(first,mx,ex,PipelineLane)
    elif K=='LoopFill':
        ex.decisions=policy.Readout(ex.decisions)
        gen=policy.loopfill(first,mx,ex,PipelineLane,index,record_history=mx>=1024)
    else:raise ValueError(K)
    x.generator=gen
    return x
def run(requests,runner,tokenizer,warm):
    assert len(requests)==(B if warm else N)
    gr=runner.decode_cuda_graph_runner
    runner.req_to_token_pool.clear();runner.token_to_kv_pool_allocator.clear()
    gr.begin_recurrent_request(0)
    rows=[server._make_req(msg,runner,tokenizer) for msg in requests]
    if not warm:
        assert all(a.sampling_params.temperature==1. and a.sampling_params.top_p==.7 and (a.sampling_params.top_k==-1 or a.sampling_params.top_k>=1000000) for a in rows)
    bank=[]
    indexes=[policy.Index() if K=='LoopFill' else None for _ in range(B)]
    active=[None]*B;steps=[];fills=[];hist=Counter();tokens=ns=nxt=0;done=[];stats={}
    def collect(x):
        req=x.req
        assert req.finished()
        for role,vals in x.owned:gr.cb_pools[role].release(vals)
        stats[x.idx]=x.ex.metrics
        done.append((x.idx,list(req.output_ids_through_stop),str(req.finished_reason)))
        active[x.slot]=None
    while len(rows)-len(done)>=B:
        holes=[i for i,v in enumerate(active) if v is None]
        if holes:
            assert nxt+len(holes)<=len(rows)
            torch.cuda.synchronize();t=time.perf_counter_ns();ids=[]
            for slot in holes:
                x=start(runner,rows[nxt],nxt,slot,indexes[slot],bank);ids.append(nxt);nxt+=1
                if x.req.finished():collect(x)
                else:active[slot]=x
            torch.cuda.synchronize();fills.append((time.perf_counter_ns()-t,ids))
            if any(v is None for v in active):continue
        t=time.perf_counter_ns()
        ids=[x.idx for x in active];before=[len(x.req.output_ids) for x in active]
        layout=tick(active)
        delta=[len(x.req.output_ids_through_stop)-v for x,v in zip(active,before)]
        assert min(delta)>=0
        for x in active:
            if x.req.finished():collect(x)
        if any(v is None for v in active):torch.cuda.synchronize()
        elapsed=time.perf_counter_ns()-t
        hist[layout]+=1;tokens+=sum(delta);ns+=elapsed;steps.append((elapsed,ids,delta))
    torch.cuda.synchronize()
    for pool in gr.cb_pools.values(): assert pool.allocation_cursor.item()%pool.capacity==pool.ring_head
    if warm:
        return
    tail=[]
    for x in active:
        if x is not None:
            tail.append((x.idx,list(x.req.output_ids_through_stop),None));stats[x.idx]=x.ex.metrics
    out=sorted(done+tail);assert [i for i,y,z in out]==list(range(nxt))
    assert sum(len(y)-1 for i,y,z in out)==tokens and tokens>0
    assert sum(hist.values())==len(steps) and all(sum(g[0] for g in h)==B for h in hist)
    save('metrics.json',dict(b=B,n=N,admitted=nxt,finished=len(done),partial=len(tail),unstarted=N-nxt,total_decode_slots=B*len(steps),
        steps=len(steps),tokens=tokens,decode_ns=ns,decode_tps=tokens*1e9/ns,committed_per_slot=tokens/(B*len(steps)),
        prefill_rounds=len(fills),prefill_ns=sum(dt for dt,_ in fills),time=time.time()))
@torch.inference_mode()
def serve(sock,runner,tokenizer,send):
    warm=[];items=[]
    while True:
        msg=sock.recv_pyobj()
        if isinstance(msg,server.ShutdownReq):return
        if isinstance(msg,server.BatchTokenizedGenerateReqInput):msgs=list(msg)
        elif isinstance(msg,server.TokenizedGenerateReqInput):msgs=[msg]
        else:continue
        for x in msgs:
            if x.rid.startswith('cb-'):
                assert x.rid=='cb-'+str(len(items)) and not server._unsupported_options(x)
                items.append(x)
            elif x.rid.startswith(server.HEALTH_CHECK_RID_PREFIX):server._run_request(x,runner,tokenizer,send)
            else:
                warm.append(x)
                if len(warm)==B:
                    run(warm,runner,tokenizer,True)
                    for req in warm:server._run_request(req,runner,tokenizer,send)
        if len(items)==N:
            assert len(warm)==B
            run(items,runner,tokenizer,False)
            while True:time.sleep(1)
