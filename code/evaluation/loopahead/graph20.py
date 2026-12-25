"""Route greedy Ouro B1 draft requests through the unmodified author CUDA graph."""
from types import SimpleNamespace
import torch
from loopspec import drafter
from head19 import R1Pool,checked

class OfficialGraph(R1Pool):
    @torch.inference_mode()
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        checked(len(self.vocabs)==1 and self.softcap is None and not self.sampled,'greedy Ouro B1 only')
        head=self.vocabs[0]
        self.features.zero_()
        self.bank=SimpleNamespace(features=self.features.unsqueeze(0))
        self.runner=drafter.SelectiveDraftRunner(head,self.bank,3,False,token_ids=head.token_ids)
        self.checks=0
        self.calls=0
        self.crosscheck=True

    @torch.inference_mode()
    def draft_batch(self,groups):
        checked(len(groups)==1,'only one active request')
        slot,(prefix,anchor,n)=groups[0]
        keys=prefix[-self.window:]
        checked(slot==0 and n==3 and len(keys)==self.window and self.written[0].issuperset(keys),'R1 path')
        answer=[self.runner.propose(keys,anchor)]
        self.calls+=1
        if self.crosscheck:
            expected=super().draft_batch(groups)
            checked(answer==expected,('CUDA graph and eager proposals disagree',answer,expected))
            self.checks+=1
        return answer

    def start_timing(self):
        checked(self.checks>0 and self.calls==self.checks,'empty warm check')
        self.crosscheck=False
        self.calls=0
