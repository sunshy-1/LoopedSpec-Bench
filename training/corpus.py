"""Index local token sequences without writing hidden states to disk."""

from pathlib import Path
import json
from common import local


def encode(row):
    ids = row["input_ids"]
    count = row.get("prompt_length", len(ids))
    if "output_ids" in row:
        if count != len(ids):
            raise ValueError("Pass either separate output_ids or a prompt_length boundary")
        ids = ids + row["output_ids"]
    if not 0 < count < len(ids) <= 4096 or any(type(i) != int or i < 0 for i in ids):
        raise ValueError("Expect prompt and response token IDs, at most 4096 tokens in total")
    return ids, count


def index(key, part):
    path = local(f"data/train/{key}/{part}.jsonl")
    offsets = []
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                offsets.append(pos)
    if not offsets:
        raise ValueError(f"Empty {part} split")
    return path, offsets


def attach(key, run, features):
    import torch
    from specforge import launch
    from specforge.runtime.data_plane import feature_store, offline_reader

    splits = {part: index(key, part) for part in ("train", "validation")}
    refs = offline_reader.OfflineManifestReader.read
    load = feature_store.load_feature_file
    shard = launch._shard_offline_refs

    class References:
        def __init__(self, reader, indices):
            self.reader = reader
            self.indices = indices

        def __len__(self):
            return len(self.indices)

    def ref(reader, split, i):
        return reader._ref_for(i, str((run / split / str(i)).resolve()))

    def read(reader, limit=None):
        folder = Path(reader.hidden_states_path).resolve()
        if folder.parent != run.resolve() or folder.name not in splits:
            return refs(reader, limit)
        name = folder.name
        indices = range(len(splits[name][1]))[:limit]
        if name == "train":
            return References(reader, indices)
        return [ref(reader, name, i) for i in indices]

    def distribute(records, **kw):
        if not isinstance(records, References):
            return shard(records, **kw)
        return [ref(records.reader, "train", i) for i in shard(records.indices, **kw)]

    def load_record(path):
        entry = Path(path)
        split = entry.parent.name
        if split not in splits or entry.parent.parent.resolve() != run.resolve():
            return load(path)
        file, offsets = splits[split]
        with file.open("rb") as f:
            f.seek(offsets[int(entry.name)])
            ids, n = encode(json.loads(f.readline()))
        ids = torch.tensor(ids, dtype=torch.long)
        mask = torch.zeros_like(ids)
        mask[n:] = 1
        hidden, last = features(ids)
        return dict(input_ids=ids, loss_mask=mask, hidden_states=hidden, target_last_hidden_states=last)

    offline_reader.OfflineManifestReader.read = read
    launch._shard_offline_refs = distribute
    feature_store.load_feature_file = load_record
    offline_reader.load_feature_file = load_record
