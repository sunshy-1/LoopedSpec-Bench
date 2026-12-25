import sys
from . import loopspec_scheduler as server
from ..loopspec.metadata import MetadataRow as M
from ..loopspec.request import RecurrentRequest
WIDTHS=(1,2,4,8,12,16,24,32,48,64,80)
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

def serve(sock, runner, tokenizer, send):
    from driver19 import serve as serve_loopahead
    return serve_loopahead(sock, runner, tokenizer, send, sys.modules[__name__])
