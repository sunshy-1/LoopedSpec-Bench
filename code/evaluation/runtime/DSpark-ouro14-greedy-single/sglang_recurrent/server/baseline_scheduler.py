"""Add request-level decode metrics to SGLang's standard scheduler."""

import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from types import ModuleType
from typing import Any

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

from ..integrations.flashinfer import install_linear_backend
from ..integrations.sglang import (
    install_sglang_config_compatibility,
    register_recurrent_models,
    use_recurrent_tokenizer_special_tokens,
)
from .metrics import log_decode_metrics

def _install_generation_metrics(
    scheduler_module: ModuleType,
    tokenizer_hook: Callable[[Any, Any], None] | None = None,
) -> None:
    """Replace the supplied scheduler module's Scheduler class in place.

    The optional hook receives (ModelConfig, tokenizer), where tokenizer may
    be None, and applies compatibility fixes after upstream initialization.
    Model execution remains owned by SGLang; this wrapper adds timing only.
    """

    class GenerationMetricsScheduler(scheduler_module.Scheduler):
        """Keep SGLang scheduling and attach metrics to each request."""

        def init_tokenizer(self) -> None:
            """Initialize the tokenizer, then align recurrent token settings."""
            super().init_tokenizer()
            if tokenizer_hook is not None:
                tokenizer_hook(self.model_config, self.tokenizer)

        @staticmethod
        def _finish_decode_metrics(
            req: Any,
            finished_at: float,
        ) -> None:
            """Log a completed SGLang Req once; timestamps are perf_counter seconds."""

            if req.rid.startswith(HEALTH_CHECK_RID_PREFIX):
                return

            if getattr(req, "_generation_metrics_logged", False):
                return

            started_at = getattr(req, "_generation_decode_started_at", None)
            output_token_count = len(req.output_ids_through_stop)

            if started_at is None or output_token_count <= 1:
                log_decode_metrics(scheduler_module.logger, 0, 0.0)
            else:

                log_decode_metrics(scheduler_module.logger, output_token_count - 1, finished_at - started_at)

            req._generation_metrics_logged = True

        def process_batch_result(self, batch: Any, result: Any) -> None:
            """Time SGLang's result handling without changing its output.

            batch is a ScheduleBatch; result is a GenerationBatchResult or
            EmbeddingBatchResult, matching the upstream dispatch interface.
            Recurrent serving uses generation results.
            """

            requests = tuple(batch.reqs)
            previous_lengths: dict[int, int] = {id(req): len(req.output_ids) for req in requests}

            super().process_batch_result(batch, result)

            now = time.perf_counter()
            for req in requests:
                if (previous_lengths[id(req)] == 0 and len(req.output_ids) >= 1):

                    req._generation_decode_started_at = now
                if req.finished():
                    self._finish_decode_metrics(req, now)

    scheduler_module.Scheduler = GenerationMetricsScheduler

def run_recurrent_scheduler_process(
    server_args: Any,
    port_args: Any,
    gpu_id: int,
    tp_rank: int,
    attn_cp_rank: int,
    moe_dp_rank: int,
    moe_ep_rank: int,
    pp_rank: int,
    dp_rank: int | None,
    pipe_writer: Connection,
) -> None:
    """Initialize recurrent support and run SGLang's baseline scheduler loop.

    server_args and port_args are SGLang ServerArgs and PortArgs. gpu_id
    selects the local device; the rank arguments identify tensor, attention
    context, MoE data/expert, pipeline, and data-parallel workers respectively.
    dp_rank may be None before SGLang configures the process. pipe_writer sends
    initialization information to the parent process.

    Keep argument order identical to SGLang's process target. The upstream
    entry point owns the blocking event loop and shutdown; no value is returned.
    """

    install_linear_backend(device=gpu_id)
    install_sglang_config_compatibility("LoopedRecurrentServingModel")
    register_recurrent_models()
    if server_args.speculative_algorithm == "DFLASH":
        from .ouro_dflash import install_dflash_logical_layers

        install_dflash_logical_layers(server_args.model_path)

    from sglang.srt.managers import scheduler as scheduler_module

    _install_generation_metrics(
        scheduler_module,
        use_recurrent_tokenizer_special_tokens,
    )

    return scheduler_module.run_scheduler_process(
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        attn_cp_rank,
        moe_dp_rank,
        moe_ep_rank,
        pp_rank,
        dp_rank,
        pipe_writer,
    )

_cb_original = _install_generation_metrics
def _install_generation_metrics(scheduler_module,*args,**kwargs):
    _cb_original(scheduler_module,*args,**kwargs)
    import os,json,hashlib,torch
    from pathlib import Path
    root=Path(os.environ['CB_TRACE'])
    b=int(os.environ['CB_B'])
    n=int(os.environ['CB_N'])
    def atomic(name,d):
        t=root/(name+'.tmp');t.write_text(json.dumps(d));t.replace(root/name)
    class TraceScheduler(scheduler_module.Scheduler):
        def _should_delay_dflash_prefill_for_batching(self,*a,**kw):
            return False
        def get_next_batch_to_run(self,*a,**kw):
            if not hasattr(self,'_cb_live') and self.waiting_queue and str(self.waiting_queue[0].rid).startswith('cb-'):
                if len(self.waiting_queue)<n:return None
                rr=[r.rid for r in self.waiting_queue]
                assert rr==['cb-'+str(i) for i in range(n)], (len(rr),rr[:5],rr[-3:])
                assert not self.enable_overlap, 'turn off scheduler overlap'

                assert hasattr(self,'min_free_slots_delayer')
                self.min_free_slots_delayer=None
                self._cb_live={};self._cb_next=0;self._cb_done=[];self._cb_steps=[];self._cb_fills=[]
                self._cb_tok=0;self._cb_ns=0;self._cb_raw=0;self._cb_decode_rows=0
            self._cb_begin=time.perf_counter_ns()
            if hasattr(self,'_cb_live') and len(self._cb_live)<b:
                if not self.running_batch.is_empty():
                    self.running_batch.filter_batch()
                self.running_batch.batch_is_full=False
            return super().get_next_batch_to_run(*a,**kw)
        def process_batch_result(self,batch,result,*a,**kw):
            if not hasattr(self,'_cb_live'):
                return super().process_batch_result(batch,result,*a,**kw)
            rr=tuple(batch.reqs)
            ids=tuple(int(r.rid[3:]) for r in rr)
            live=self._cb_live
            isdecode=batch.forward_mode.is_decode()
            if isdecode:
                assert len(rr)==len(live)==b and set(ids)==live.keys(), ('INCOMPLETE',len(rr),len(live),b,self._cb_next,len(self._cb_done))
            else:
                assert batch.forward_mode.is_extend() and len(live)+len(rr)<=b
                assert ids==tuple(range(self._cb_next,self._cb_next+len(rr))), ('FIFO order',ids,self._cb_next)
                self._cb_next+=len(rr)
            super().process_batch_result(batch,result,*a,**kw)

            if not isdecode:torch.cuda.synchronize()
            dt=time.perf_counter_ns()-self._cb_begin
            lens=[len(r.output_ids_through_stop) for r in rr]
            if isdecode:
                delta=[v-live[k][1] for k,v in zip(ids,lens)]
                assert min(delta)>0 and max(delta)<=16, ('commit',delta)
                self._cb_tok+=sum(delta); self._cb_ns+=dt; self._cb_decode_rows+=b
                self._cb_steps.append((dt,ids,delta))
            else:
                assert all(x==1 for x in lens), ('prefill',lens)
                self._cb_fills.append((dt,ids))
            for k,r,v in zip(ids,rr,lens):
                if r.finished():
                    self._cb_done.append((k,list(r.output_ids_through_stop),str(r.finished_reason)))
                    live.pop(k,None)
                else:live[k]=(r,v)
            count=len(self._cb_steps)
            if n-len(self._cb_done)<b:
                tail=[(k,list(r.output_ids_through_stop),None) for k,(r,v) in live.items()]
                outputs=sorted(self._cb_done+tail)
                assert [k for k,_,_ in outputs]==list(range(self._cb_next))
                assert sum(len(x)-1 for k,x,f in outputs)==self._cb_tok and self._cb_tok>0
                atomic('metrics.json',dict(b=b,n=n,admitted=self._cb_next,finished=len(self._cb_done),partial=len(live),unstarted=n-self._cb_next,
                       total_decode_slots=self._cb_decode_rows,steps=count,tokens=self._cb_tok,decode_ns=self._cb_ns,
                       decode_tps=self._cb_tok*1e9/self._cb_ns,committed_per_slot=self._cb_tok/self._cb_decode_rows,
                       prefill_rounds=len(self._cb_fills),prefill_ns=sum(t for t,_ in self._cb_fills),time=time.time()))

                while True:time.sleep(1)
    scheduler_module.Scheduler=TraceScheduler
