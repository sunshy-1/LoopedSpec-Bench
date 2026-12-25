"""Keep the published LoopSpec generation timer on the DDTree SGLang worker."""

import sys

def run_scheduler(*args, **kwargs):
    from sglang.srt.managers import scheduler
    from sglang_recurrent.server.baseline_scheduler import _install_generation_metrics

    _install_generation_metrics(scheduler)
    return scheduler.run_scheduler_process(*args, **kwargs)

if __name__ == "__main__":
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    config = prepare_server_args(sys.argv[1:])
    config.resolve_once()
    launch_server(config, run_scheduler_process_func=run_scheduler)
