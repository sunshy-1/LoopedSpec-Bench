"""Batch guard and view management for the DDTree kernels."""
from types import SimpleNamespace
from ddtree_device import _Kernels, DeviceTree, _score_head, I,L,K,N
import torch
class Forest:
    def __init__(self,device,b,capacity):
        self.device=device;self.b=b;self.capacity=capacity
        self.invoke=_Kernels(device)
        self._pool_key=None
        self.mask=torch.empty(b*N*capacity,dtype=torch.bool,device=device)
        def buf(n,dtype=I):return torch.empty(n,device=device,dtype=dtype)
        self.prev=buf(b);self.parents=buf(b*N);self.anc=buf(b*N);self.paths=buf(b*N*N)
        self.tokens=buf((b,N),L);self.pos=buf((b*N,),L)
        self.path=buf((b,N),L);self.last=buf(b,L)
    tensor=DeviceTree.tensor
    _bind_pool=DeviceTree._bind_pool
    def propose(self,hidden,head,vocab,mode,seed,prefix,ink,ptable,slots,req):
        b=self.b; assert hidden.shape[:2]==(b,N)
        hidden=hidden[:,1:].reshape(-1,hidden.shape[-1])
        assert hidden.shape[0]==K*b
        scores,ids,z=_score_head(hidden,head,vocab,mode)
        prefix=self.tensor(prefix.to(I).contiguous(),b,I)
        seed=self.tensor(seed.to(L).contiguous(),b,L)
        if ink is None:
            self.mask.fill_(True);lags=lens=self.paths
        else:lags,lens=ink.lags,ink.lengths
        self.invoke('expand',(1,b),32,scores.contiguous(),z.contiguous(),ids.contiguous(),seed,prefix,self.tokens,self.pos,self.parents,
                    self.mask,self.prev,self.capacity,self.paths,lags,lens,int(ink is not None),self.anc)
        if ink is None:return self.tokens,self.pos,self.mask,self
        assert ptable.dtype==I and ptable.stride(1)==1 and ptable.shape[1]>=self.capacity
        assert ink.pages.shape[0]>=b*N and ink.pages.shape[1]==self.capacity
        self.invoke('ink_pages',((self.capacity+255)//256,b*N),256,self.paths,prefix,ptable,
                    self.tensor(slots,b*N,L),self.capacity,ink.pages,self.tensor(req.to(L).contiguous(),b,L),ptable.stride(0),ptable.shape[0])
        return self.tokens,self.pos,self
def propose(worker,draft_hidden,head,vocab,mode,seed,prefix,capacity,ink=None,ptable=None,slots=None,req=None):
    b=prefix.numel();assert 1<=b<=32
    if not hasattr(worker,'_cb_trees'):worker._cb_trees={}
    if b not in worker._cb_trees:worker._cb_trees[b]=Forest(draft_hidden.device,b,int(capacity))
    return worker._cb_trees[b].propose(draft_hidden.reshape(b,N,-1),head,vocab,mode,seed,prefix,ink,ptable,slots,req)
def commit(prediction,candidates,tree,slots,pool,hidden=None):
    b=tree.b
    assert slots.numel()==prediction.numel()==b*N and candidates.data_ptr()==tree.tokens.data_ptr()
    tree.tensor(slots,b*N,L);ptrs,strides,bound=tree._bind_pool(pool)
    pred=tree.tensor(prediction.to(L).contiguous(),b*N,L)
    count=torch.empty(b,dtype=I,device=tree.device)
    out=torch.empty_like(tree.tokens);bonus=torch.empty(b,device=tree.device,dtype=L)
    tree.invoke('follow',(1,b),32,tree.parents,tree.anc,tree.tokens,pred,tree.path,count,out,bonus,tree.last)
    assert hidden is not None and hidden.numel()==b*N*hidden.shape[-1]
    sz=hidden.element_size()*hidden.shape[-1]
    aligned=hidden.is_contiguous() and sz%4==0 and hidden.data_ptr()%4==0
    pitch=sz//4 if aligned else 0
    tree.invoke('compact_kv',(ptrs.numel()+(pitch+255)//256,b),256,ptrs,strides,slots,tree.path,count,ptrs.numel(),bound,hidden if pitch else tree.pos,pitch)
    if not aligned:
        h=hidden.view(b,N,-1);h.copy_(h.gather(1,tree.path.unsqueeze(-1).expand_as(h)))
    return tree,count,out,bonus
