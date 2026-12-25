"""Capture R1 with per-lane dynamic vocabularies, including Inkling's soft cap."""
import torch
from torch.nn import functional as F
from head19 import R1Pool,checked
from graph20 import OfficialGraph

class Many(R1Pool):
    @torch.inference_mode()
    def __init__(self,model,base,stops,batch,capacity,sampled,*,softcap=None):
        super().__init__(model,base,stops,batch,capacity,sampled,softcap=softcap)
        self.features.zero_()
        self.batch=batch
        self.calls=self.checks=0
        self.crosscheck=True
        self.graphs={}
        self.index=torch.zeros((batch,self.window+1),dtype=torch.long,device=self.device)
        self.active_graphs={}
        self.lane_ids=torch.zeros(batch,dtype=torch.long,device=self.device)
        self.holder={}
        self.stream=torch.cuda.Stream()
        def capture(fn):
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(2):fn()
                self.stream.synchronize()
                graph=torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode='thread_local')
                out=fn()
                graph.capture_end()
            torch.cuda.current_stream().wait_stream(self.stream)
            return graph,out
        for n in ((1,2,3) if sampled else (3,)):
            if batch==1:
                self.graphs[n]=capture(lambda:self.forward(n))
                continue
            trial=self.hidden(n,batch)
            self.holder[n]=torch.zeros_like(trial)
            for count in range(1,batch+1):
                self.active_graphs[n,count]=capture(lambda:self.holder[n][:count].copy_(self.hidden(n,count)))
            self.graphs[n]=capture(lambda:self.forward(n))
        torch.cuda.synchronize()

    def hidden(self,n,count):
        ids=self.index[:count]
        x=self.features[ids[:,:-1]][:,:,None,:].expand(-1,-1,3,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return self.model.hidden_states(x,ids[:,-1].contiguous(),n)

    def forward(self,n):
        h=self.hidden(n,1) if self.batch==1 else self.holder[n].index_select(0,self.lane_ids)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            logits=torch.stack([F.linear(h[j],v.projection) for j,v in enumerate(self.vocabs)])
        if self.softcap is not None:
            logits=torch.tanh(logits.float()/self.softcap)*self.softcap
        logits.masked_fill_(~torch.stack([v.valid for v in self.vocabs])[:,None,:],-torch.inf)
        token_ids=torch.stack([v.token_ids for v in self.vocabs])
        if not self.sampled:return token_ids.gather(1,logits.argmax(-1))
        scores=logits.float()
        values,indices=scores.topk(2,dim=-1)
        confidence=(values-scores.logsumexp(-1,keepdim=True)).exp()
        ids=token_ids.gather(1,indices.flatten(1)).view_as(indices)
        return torch.stack((ids.float(),confidence),-1)

    @torch.inference_mode()
    def draft_batch(self,groups):

        bylen={}
        active=set()
        for j,(i,(prefix,anchor,n)) in enumerate(groups):
            keys=prefix[-self.window:]
            checked(0<=i<self.batch and i not in active and n in self.graphs,'bad active lane')
            checked(len(keys)==self.window and self.written[i].issuperset(keys),'invalid R1 history')
            active.add(i)
            bylen.setdefault(n,[]).append((j,i,[i*self.capacity+k for k in keys]+[anchor]))
        answers=[None]*len(groups)
        for n,rows in bylen.items():
            buf=[[0]*(self.window+1)]*self.batch
            slots=[0]*self.batch
            for compact,(_,i,values) in enumerate(rows):
                buf[compact]=values
                slots[i]=compact
            self.index.copy_(torch.tensor(buf,dtype=torch.long,device='cpu'))
            if self.batch>1:
                self.lane_ids.copy_(torch.tensor(slots,dtype=torch.long,device='cpu'))
                self.active_graphs[n,len(rows)][0].replay()
            g,result=self.graphs[n]
            g.replay()
            ans=result.tolist()
            for j,i,_ in rows:
                if self.sampled:
                    z=ans[i]
                    answers[j]=([(int(t[0][0]),t[0][1]) for t in z],(int(z[0][1][0]),z[0][1][1]))
                else:answers[j]=[(int(t),None) for t in ans[i]]
        self.calls+=len(groups)
        if self.crosscheck:
            expected=super().draft_batch(groups)
            checked(expected==answers,('R1 replay mismatch',len(groups),[(i,old,new) for i,(old,new) in enumerate(zip(expected,answers)) if old!=new][:2]))
            self.checks+=len(groups)
        return answers

    def start_timing(self):
        checked((self.sampled or self.checks>0) and self.calls==self.checks,'invalid graph warmup')
        self.crosscheck=False
        self.calls=0

def make_pool(model,base,stops,batch,capacity,sampled,*,softcap=None):
    cls=OfficialGraph if (batch==1 and softcap is None and not sampled) else Many
    return cls(model,base,stops,batch,capacity,sampled,softcap=softcap)
