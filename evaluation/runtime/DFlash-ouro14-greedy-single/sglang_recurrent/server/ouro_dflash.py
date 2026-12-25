"""Resolve a trained layer index against four Ouro recurrences."""
from pathlib import Path
import json

def install_dflash_logical_layers(model_path):
    from sglang.srt.speculative.dflash_utils import DFlashDraftConfig

    cfg = json.loads((Path(model_path) / "config.json").read_text())
    physical = int(cfg["num_hidden_layers"])
    logical = physical * int(cfg["total_ut_steps"])
    assert cfg["model_type"] == "ouro" and (physical, logical) in ((24, 96),(48, 192))
    original = DFlashDraftConfig.resolve_target_layer_ids

    def resolve(self, *, target_num_layers, draft_num_layers=None):
        if target_num_layers == physical and self.num_target_layers == logical:
            target_num_layers = logical
        return original(self, target_num_layers=target_num_layers, draft_num_layers=draft_num_layers)

    DFlashDraftConfig.resolve_target_layer_ids = resolve
