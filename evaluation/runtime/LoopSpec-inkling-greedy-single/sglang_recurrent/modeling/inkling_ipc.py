"""Send author-committed tokens through the Inkling image's SGLang output protocol."""

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.managers.scheduler_components.output_streamer import SchedulerOutputStreamer
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

def create_output_streamer(socket, runner):

    args = runner.server_args
    return SchedulerOutputStreamer(
        send_to_detokenizer=SenderWrapper(socket),
        tree_cache=getattr(runner, "tree_cache", None),
        server_args=args,
        is_generation=True,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        skip_tokenizer_init=args.skip_tokenizer_init,
        enable_hicache_storage=lambda: False,
    )

def send_generation_output(streamer, req):
    if req.to_finish is not None and not req.finished():

        req.finish_outside_step(req.to_finish)
        req.clear_requested_finish()
    if not req.finished() and not req.stream:
        raise RuntimeError("Attempted to send an unfinished non-streaming request")
    streamer.stream_output([req], return_logprob=False)
