def store_readouts(request, pool, endpoints):
    """Call on the launching stream immediately after each mixed post batch.

    The post buffer is in compact endpoint order. The recurrent bank uses
    absolute state rows. Neither includes a request's logical feature slots.
    """
    import torch
    active = [(i, row) for i, row in enumerate(endpoints) if row.stage == 0]
    if not active:
        return
    if request.has_post_attention:
        bank = request.runner.model.la19_post
        indices = [i for i, _ in active]
    else:
        bank = request.runner.decode_cuda_graph_runner.recurrent_hidden_bank
        indices = [row.state for _, row in active]
    idx = torch.tensor(indices, device=bank.device, dtype=torch.long)
    pool.store([row for _, row in active], bank.index_select(0, idx))
