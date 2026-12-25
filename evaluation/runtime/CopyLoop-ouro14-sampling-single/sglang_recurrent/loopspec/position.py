"""Position-coupled categorical decisions for the unchanged CopyLoop scheduler."""
import torch

from .decisions import DecisionBatch,GreedyDecisionPolicy
from .sampling.distributions import prepare_sampling_probabilities

class PositionSamplingPolicy(GreedyDecisionPolicy):
    """Draw one set of Gumbel variates per position and share it across depths.

    Sampling p(v) with argmax(p(v)/Exp(1)) is the Gumbel-max rule. The
    provisional shallow choice only selects speculative work. The final
    distribution for the committed prefix always selects the committed token.
    """

    def __init__(self,max_rows,device,options,sampler,max_new_tokens,generator=None):
        super().__init__(max_rows,device)
        self.device=torch.device(device)
        self.sampler=sampler
        self.temperature=float(options["temperature"])
        self.top_k=max(0,int(options["top_k"]))
        self.top_p=float(options["top_p"])
        self.generator=generator
        self.capacity=max_new_tokens+max(2,max_rows)
        self.position_noise=None
        self.filled=0
        self.final_rows=0

    def choices(self,post_output,endpoints,lanes):
        logits=post_output.next_token_logits
        positions=[lanes[row].index for row in endpoints]
        hi=max(positions)+1
        if min(positions)<0 or hi>self.capacity:
            raise RuntimeError("CopyLoop sampling position exceeds the request budget")
        if self.position_noise is None:
            self.position_noise=torch.empty((self.capacity,logits.shape[-1]),device=self.device,dtype=torch.float32)
        if hi>self.filled:

            self.position_noise[self.filled:hi].exponential_(generator=self.generator)
            self.filled=hi
        indices=torch.tensor(positions,dtype=torch.int64,device=self.device)
        distribution,_=prepare_sampling_probabilities(
            logits,self.temperature,self.top_k,self.top_p,self.sampler)
        noise=self.position_noise.index_select(0,indices)
        choices=(distribution/noise.clamp_min_(torch.finfo(torch.float32).tiny)).argmax(-1,keepdim=True)
        self.final_rows+=sum(kind=="final" for kind in endpoints.values())
        return choices

    def queue(self,post_output,endpoints,lanes):
        return DecisionBatch(self.readback.stage(self.choices(post_output,endpoints,lanes)))
