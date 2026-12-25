"""Run an isolated SGLang process per model, task, policy and method."""

import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from common import dump, local, read_rows
from evaluation import backend
from evaluation.metrics import batch_counts, single_counts

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def prompts(key, task):
    name = f"data/eval/{key}/{task}.jsonl"
    cap = {
        "GSM8K": 1024,
        "MATH-500": 2048,
        "HumanEval+": 8192 if key == "inkling" else 1024,
        "MBPP+": 1024,
    }[task]
    for idx, row in enumerate(read_rows(local(name))):
        stop = [] if key == "inkling" else row.get("stop", [])
        if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
            raise ValueError(f"Invalid stop list in {name}")
        ids = row["input_ids"]
        if len(ids) + cap + 64 > (16384 if cap == 8192 else 4096):
            raise ValueError(f"Context limit exceeded in {name}")
        yield dict(id=idx, input_ids=ids, stop=stop, limit=cap)


def params(row, temp, ink):
    p = dict(
        temperature=float(temp),
        top_p=0.7 if temp else 1.0,
        top_k=-1 if temp else 1,
        max_new_tokens=row["limit"],
        stop=row["stop"],
        ignore_eos=False,
    )
    if ink:
        p["stop_token_ids"] = [200006]
    return p


def send(url, **query):
    req = urllib.request.Request(
        url + "/generate",
        json.dumps(dict(query, stream=False)).encode(),
        {"Content-Type": "application/json"},
    )
    with HTTP.open(req, timeout=86400) as response:
        return json.load(response)


def wait_ready(proc, url):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("The inference server exited during startup")
        try:
            with HTTP.open(url + "/health", timeout=4) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("Server startup timed out")


def single_request(url, rows, params_list, log, key, method):
    def measure():
        for row, p in zip(rows, params_list, strict=True):
            offset = log.stat().st_size
            res = send(url, input_ids=row["input_ids"], sampling_params=p)
            with log.open("rb") as stream:
                stream.seek(offset)
                for _ in range(100):
                    line = stream.readline()
                    if not line:
                        time.sleep(0.02)
                        continue
                    if b"generation_metrics " in line:
                        stats = json.loads(line.split(b"generation_metrics ", 1)[1])
                        yield dict(
                            metrics=stats, ids=res["output_ids"], metadata=res.get("meta_info", {})
                        )
                        break
                else:
                    raise RuntimeError(f"Missing generation counters for {key} {method}")

    return single_counts(key, method, measure())


def continuous(proc, url, rows, params_list, directory, key, method, batch):
    failures = []

    def post():
        try:
            send(
                url,
                input_ids=[x["input_ids"] for x in rows],
                sampling_params=params_list,
                rid=[f"cb-{i}" for i in range(len(rows))],
            )
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=post, daemon=True)
    thread.start()
    path = directory / "metrics.json"
    start = time.monotonic()
    while not path.exists():
        if proc.poll() is not None or not thread.is_alive() or time.monotonic() - start > 86400:
            raise RuntimeError(f"Incomplete measurement for {key} {method} at batch size {batch}") from (
                failures[0] if failures else None
            )
        time.sleep(0.2)
    data = json.loads(path.read_bytes())
    if data["n"] != len(rows):
        raise ValueError("Incorrect number of submitted requests")
    return batch_counts(key, method, batch, data)


def run(key, task, rows, method, batch, temp, directory):
    directory.mkdir(parents=True)
    if len(rows) < batch:
        raise ValueError("Not enough requests for a full batch")
    if method == "LoopAhead":
        dump(directory / "queue.json", rows)
    folder = backend.prepare(key, method, task, batch, temp, directory)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd, env = backend.command(key, method, task, batch, temp, directory, port, len(rows))
    log = directory / "server.log"
    url = f"http://127.0.0.1:{port}"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            cmd, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        wait_ready(proc, url)
        p = [params(row, temp, key == "inkling") for row in rows]
        pooled = batch > 1 or method in {"LoopAhead", "DSpark"}
        warm = [r["input_ids"][:80] for r in rows if len(r["input_ids"]) >= 64][:batch]
        if len(warm) < batch:
            warm = [r["input_ids"] for r in rows[:batch]]
            if method == "LoopAhead":
                warm = [(seq * 64)[:80] if len(seq) < 64 else seq[:80] for seq in warm]
        send(
            url,
            input_ids=warm if pooled else warm[0],
            sampling_params=dict(
                temperature=float(temp),
                top_p=0.7 if temp else 1.0,
                top_k=-1 if temp else 1,
                max_new_tokens=32,
                ignore_eos=True,
            ),
        )
        if pooled:
            counts = continuous(proc, url, rows, p, directory, key, method, batch)
        else:
            counts = single_request(url, rows, p, log, key, method)
        return counts
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
