"""Build the local SpecForge configuration from a target profile."""

from common import MODELS


def draft_config(key, method):
    if method not in ("DFlash", "DSpark") or (key, method) == ("inkling", "DSpark"):
        raise ValueError("Inkling uses the bundled DSpark weights. Select a trainable pair.")
    target = MODELS[key]
    ink = key == "inkling"
    spark = method == "DSpark"
    layers = 5 if spark else (4 if ink else 8)
    features = {"target_layer_ids": target["taps"], "mask_token_id": 199998 if ink else 16}
    if spark:
        features.update(
            attention_mode="gqa",
            projector_type="dspark",
            markov_rank=256,
            markov_head_type="vanilla",
            confidence_head_alpha=1.0,
            enable_confidence_head=True,
            confidence_head_with_markov=True,
        )
    return dict(
        model_type="qwen3",
        architectures=[method + "DraftModel"],
        block_size=7 if spark else 16,
        hidden_size=target["width"],
        intermediate_size=6144 if ink else 5632,
        num_target_layers=target["layers"],
        num_hidden_layers=layers,
        layer_types=["full_attention"] * layers,
        num_attention_heads=18 if ink else 16,
        num_key_value_heads=6 if ink else 16,
        head_dim=128,
        attention_bias=False,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        max_position_embeddings=65536,
        rope_theta=1000000.0,
        vocab_size=200058 if ink else 49152,
        bos_token_id=200028 if ink else 0,
        eos_token_id=200006 if ink else 0,
        pad_token_id=199999 if ink else 0,
        dflash_config=features,
    )


def training_config(key, method, run, examples, devices, micro, epochs, interval):
    batch = 512 if method == "DSpark" else 64
    if min(devices, micro, epochs, interval) < 1 or batch % (devices * micro) or examples < batch:
        raise ValueError(f"Use at least {batch} examples and a global microbatch that divides {batch}")
    steps = examples // batch * epochs
    trial = min(interval, steps)
    training = dict(
        strategy=method.lower(),
        num_epochs=epochs,
        max_steps=steps,
        total_steps=steps,
        batch_size=micro,
        accumulation_steps=batch // (devices * micro),
        learning_rate=6e-4,
        warmup_ratio=0.04,
        max_grad_norm=1.0,
        attention_backend="flex_attention",
        save_interval=trial,
        eval_interval=trial,
        max_checkpoints=3,
        log_interval=10,
        num_anchors=512,
        seed=2026111707,
    )
    if method == "DFlash":
        training.update(loss_decay_gamma=7.0, objective_chunk_blocks=32)
    return dict(
        model=dict(
            target_model_path=str(run / "teacher"),
            draft_model_config=str(run / "draft.json"),
            embedding_key="model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            target_backend="sglang",
            torch_dtype="bfloat16",
            trust_remote_code=False,
            use_liger_kernel=False,
        ),
        data=dict(
            hidden_states_path=str(run / "train"),
            eval_hidden_states_path=str(run / "validation"),
            max_length=4096,
            cache_dir=str(run / "cache"),
            dataloader_num_workers=0,
        ),
        training=training,
        run_id=key + "_" + method.lower(),
        output_dir=str(run / "checkpoints"),
        deployment=dict(mode="local_colocated", trainer=dict(nnodes=1, nproc_per_node=devices)),
    )
