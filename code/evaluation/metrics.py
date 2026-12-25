"""Aggregate committed tokens and elapsed time before computing the ratios."""

from dataclasses import dataclass
from common import MODELS

PIPELINED = {"LoopSpec", "WaveFront", "CopyLoop", "LoopFill", "LoopAhead"}


@dataclass(frozen=True)
class Counts:
    tokens: int
    ns: int
    stages: int
    depth: int

    def __post_init__(self):
        if min(self.tokens, self.ns, self.stages, self.depth) <= 0:
            raise ValueError("No usable decode interval")

    @property
    def length(self):
        return self.tokens * self.depth / self.stages

    def result(self, ar):
        if self.depth != ar.depth or ar.length != 1:
            raise ValueError("Invalid AR reference")
        return self.tokens * ar.ns / (self.ns * ar.tokens), self.length


def batch_counts(key, method, size, data):
    depth = MODELS[key]["depth"]
    if size != data["b"] or data["n"] < size:
        raise ValueError("Unexpected queue size")
    if not (
        0 <= data["finished"] <= data["admitted"] <= data["n"]
        and data["admitted"] - data["finished"] == data["partial"]
        and data["admitted"] + data["unstarted"] == data["n"]
    ):
        raise ValueError("Inconsistent request counts")
    if data["n"] - data["finished"] >= size:
        raise ValueError("The full-batch interval was truncated")
    slots = data["steps"] * size
    if data["total_decode_slots"] != slots:
        raise ValueError("A partial decode step entered the measurement")
    return Counts(
        data["tokens"], data["decode_ns"], slots * (1 if method in PIPELINED else depth), depth
    )


def single_counts(key, method, records):
    depth = MODELS[key]["depth"]
    tokens = ns = stages = 0
    for record in records:
        counters = record.get("metrics", record)
        n = counters["decode_tokens"]
        if n < 0 or ("ids" in record and n != len(record["ids"]) - 1):
            raise ValueError("Wrong number of committed tokens")
        if not n:
            continue
        if method == "AR":
            work = n * depth
        elif method == "LoopSpec":
            first, second = (counters.get(k, 0) for k in ("first_accept", "second_accept"))
            if first + second > n:
                raise ValueError("Invalid accepted token counts")
            work = first + 2 * second + (n - first - second) * depth
        elif method in ("DFlash", "DDTree", "DSpark"):
            meta = record["metadata"]
            work = depth * (
                meta.get("spec_verify_ct") or (meta.get("speculative") or {}).get("spec_verify_ct", 0)
            )
        else:
            field = {
                "PLD": "pld_rounds",
                "WaveFront": "wfd_ticks",
                "LoopFill": "lf_ticks",
                "CopyLoop": "pipeline_cycles",
                "LoopAhead": "steps",
            }[method]
            work = counters[field] * (depth if method == "PLD" else 1)
        if work <= 0 or counters["decode_seconds"] <= 0:
            raise ValueError("Missing method counters")
        stages += work
        ns += round(counters["decode_seconds"] * 1e9)
        tokens += n
    return Counts(tokens, ns, stages, depth)
