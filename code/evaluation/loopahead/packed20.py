"""Batch compatible nodes with the original LoopAhead tree semantics in SGLang.
Each launch allocates one KV slot per row/layer. Every query attends to its stable
prefix plus only its own newly allocated ancestor slots and itself. No cross-row
mapping reads of newly written entries, no extra KV, no changes to attention.
"""
import os

def align(cursors, part, prompt, role):

    roots = {}
    for c,r in zip(cursors,part,strict=True):
        parent = roots.get(c.pending_parent_req_pool_idx)
        if parent is not None:
            oldpos, branch, stage = parent
            if oldpos != c.seq_len or r.parent_branch != branch or r.stage != stage:
                raise RuntimeError(('invalid packed ancestor',role,r,oldpos,c.seq_len))
        roots[c.req_pool_idx]=(c.seq_len,r.branch,r.stage)
        expected = prompt+r.index
        if c.seq_len != expected:
            if parent is None or not c.seq_len < expected <= c.seq_len+15:
                raise RuntimeError(('bad packed position',role,c.seq_len,expected))
            c.seq_len=expected

def plan(cursors):

    seen={}
    sources=[]
    lens=[]
    for i,c in enumerate(cursors):
        row=c.req_pool_idx
        parent=c.pending_parent_req_pool_idx
        if not 0<=row<1<<24 or row in seen:
            raise RuntimeError('bad request mapping')
        last=seen.get(parent)
        if last is None:
            source=row if parent is None else parent
            if not 0<=source<1<<24:
                raise RuntimeError('bad stable source')
            packed=source
            prefix=c.seq_len
        else:
            j,old,prefix,position=last
            diff=i-j
            if diff>15 or position+1!=c.seq_len:
                raise RuntimeError('nonconsecutive parent')
            mask=((old>>24)|1)<<diff
            if mask>65535 or mask.bit_count()+prefix!=c.seq_len:
                raise RuntimeError('invalid packed path')
            packed=(old & 0xffffff) | (mask<<24)
        sources.append(packed)
        lens.append(0 if parent is None else prefix)
        seen[row]=(i,packed,prefix,c.seq_len)
    return sources,lens

def dispatch(timelines,groups,launch,max_rows=80):
    if not 1<=max_rows<=80:raise ValueError('invalid graph width')
    order=[]
    rows=[]
    old_levels={}
    serial=getattr(launch.__self__,'serial',False)
    for i,batch in groups:
        reads=[]
        if timelines[i].lane!=i:raise ValueError('lane')
        for j,r in timelines[i].prepare(batch):
            old_levels[j]=old_levels.get(j,0)+1
            rows.append((j,r))
            if r.readout:reads.append(r.state)
        order.append(reads)
    stage=launch.__self__
    stage.ticks+=1
    stage.serial_groups+=sum((v+max_rows-1)//max_rows for v in old_levels.values())
    stage.linked_rows+=sum(v for j,v in old_levels.items() if j)

    batches=([[r for level,r in rows if level==j] for j in sorted(old_levels)]
             if serial else [[r for j,r in rows]])
    results={}
    for batch in batches:
        for start in range(0,len(batch),max_rows):
            chunk=batch[start:start+max_rows]
            answers=launch(chunk)
            for row,token in zip((r for r in chunk if r.readout),answers,strict=True):
                if row.state in results:raise RuntimeError('duplicate readout')
                results[row.state]=token
    return [[results[k] for k in ids] for ids in order]

BLOCK = """    if block == 0:
        # Decode a path comprising at most 15 earlier nodes plus this row.
        distance = 15 - tl.arange(0, 16)
        path = (encoded >> 24).to(tl.int32)
        take = (((path | 1) >> distance) & 1) != 0
        ancestor = tl.load(out_cache_locs + row - distance, mask=take, other=0).to(tl.int32)
        right = tl.cumsum(take.to(tl.int32), axis=0, reverse=True)
        tl.store(mapping + destination * mapping_stride + position + 1 - right,
                 ancestor, mask=take & (copy_len >= 0))
"""
