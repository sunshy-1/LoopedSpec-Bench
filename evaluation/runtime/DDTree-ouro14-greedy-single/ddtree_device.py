"""B1 / TP1 DDTree overlay. All kernels run on the current PyTorch stream.
The CPU harness supplies a library explicitly. Inference has no CPU fallback.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import torch

I, L = torch.int32, torch.int64
N = 16
K = 15
P = C.c_void_p
NAMES = ("expand", "ink_pages", "follow",
         "compact_kv", "compact_hidden")

def _require(ok, message):
    if not ok:
        raise ValueError(message)

def _check(rc):
    if rc:
        raise RuntimeError(f"DDTree CUDA driver error {rc}")

class _Kernels:
    def __init__(self, dev):
        self.device = dev
        _require(dev.type == "cuda" and dev.index == torch.cuda.current_device()
                 and torch.cuda.get_device_capability(dev) == (9, 0), "Need active SM90 context")
        file = Path(__file__).with_name("tree_sm90.cubin")
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        _require(file.with_suffix(".sha256").read_text().split() ==
                 [sha(file.with_name("tree.cu")), sha(file)], "Rebuild DDTree kernels first")
        lib = self.lib = C.CDLL("libcuda.so.1")
        module = self.module = P()
        _check(lib.cuModuleLoad(C.byref(module), bytes(file)))
        self.fn = {}
        for name in NAMES:
            ptr = P()
            _check(lib.cuModuleGetFunction(C.byref(ptr), module, name.encode()))
            self.fn[name] = ptr
        launch = self.launch = lib.cuLaunchKernel
        launch.argtypes = [P] + [C.c_uint] * 7 + [P, C.POINTER(P), P]
        launch.restype = C.c_int
        self.packets = {}
        self.stream = torch.cuda.current_stream(dev).cuda_stream

    def __call__(self, name, grid, threads, *args):

        if name not in self.packets:
            vals = tuple(P() if isinstance(a, torch.Tensor) else
                         C.c_int() if isinstance(a, int) else C.c_longlong() for a in args)
            params = (P * len(vals))(*(C.addressof(v) for v in vals))
            self.packets[name] = (vals, params)
        vals, params = self.packets[name]
        for slot, arg in zip(vals, args):
            slot.value = (arg.data_ptr() if isinstance(arg, torch.Tensor) else
                          arg if isinstance(arg, int) else arg.value)
        _check(self.launch(self.fn[name], *grid, 1, threads, 1, 1, 0, self.stream, params, None))

class _Path:
    def __init__(self, run, path, count, last):
        self.run, self.path, self.count, self.last = run, path, count, last

    def compact(self, data):
        _require(data.device == self.run.device and data.ndim == 3
                 and data.shape[:2] == (1, N) and data.shape[2] > 0,
                 "Unexpected DFlash hidden tensor")
        pitch, rem = divmod(data.shape[-1] * data.element_size(), 4)

        if rem or not data.is_contiguous() or data.data_ptr() % 4:
            data[0].copy_(data[0].index_select(0, self.path))
        else:
            self.run("compact_hidden", ((pitch+255)//256, 1), 256,
                     data, pitch, self.path, self.count)

def _scores(logits):
    x = logits.float()
    scores, ids = torch.topk(x, k=K, dim=-1)
    return scores, ids, torch.logsumexp(x, dim=-1, keepdim=True)

def _score_head(hidden, head, vocab, mode):
    if mode == "dory":

        logits = head(hidden.to(head.weight.dtype))
    else:
        x = hidden.to(head.weight.dtype) if mode == "inkling" else hidden
        logits = torch.nn.functional.linear(x, head.weight)[:, :vocab]
    return _scores(logits)

class ScoreReplay:
    """Optional graph for deterministic draft work only. No request or sampler state."""
    def __init__(self):
        self.signature = None
        self.graph = None
        self.static = None
        self.warm = 0

    def score(self, hidden, head, vocab, mode):
        if (hidden.device.type!="cuda" or torch.is_grad_enabled()
                or not hidden.is_contiguous() or torch.cuda.is_current_stream_capturing()
                or torch.cuda.current_stream(hidden.device)==torch.cuda.default_stream(hidden.device)):
            return _score_head(hidden, head, vocab, mode)
        scale = getattr(head, "logit_scale", None) if mode=="dory" else None
        sig = (id(head), head.weight.data_ptr(), head.weight.dtype, hidden.device, hidden.shape,
               hidden.dtype, vocab, mode, scale.data_ptr() if scale is not None else None,
               getattr(head, "init_scale", None) if mode=="dory" else None)
        if self.signature is None:
            self.signature = sig
        if sig!=self.signature:

            return _score_head(hidden, head, vocab, mode)
        if self.warm<3:
            self.warm+=1
            return _score_head(hidden, head, vocab, mode)
        if self.graph is None:
            self.static = torch.empty_like(hidden)
            self.head = head
            graph = torch.cuda.CUDAGraph()

            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self.result = _score_head(self.static, head, vocab, mode)
            finally:
                graph.capture_end()
            self.graph = graph
        self.static.copy_(hidden)
        self.graph.replay()
        return self.result

class DeviceTree:
    """One worker, one serial decode stream, immutable KV pool. No scalar readbacks."""
    def __init__(self, device, capacity):
        self.device, self.capacity = device, int(capacity)
        _require(N <= self.capacity <= 2**25, "Unsupported context length")
        self.run = _Kernels(device)
        self.stream = torch.cuda.current_stream(device).cuda_stream
        self.score_replay = ScoreReplay() if os.environ.get("DDTREE_SCORE_GRAPH")=="1" else None
        self._pool_key = None
        self.mask = torch.zeros(N*self.capacity, device=self.device, dtype=torch.bool)
        self.prev = torch.zeros(1, device=self.device, dtype=I)
        self.zero_row = torch.zeros(1, device=self.device, dtype=L)
        self.tokens, self.pos = self.new((1,N), L), self.new(N, L)
        self.parents, self.anc = self.new(N,I), self.new(N,I)
        self.scratch_path = self.new(N,L)
        self.last = self.new(1,L)
        self._handle = _Path(self.run, self.scratch_path, None, self.last)
        self._meta = (self, self.parents)
        self.paths = self.new((N, N), I)
        self.grid = ((self.capacity+255)//256, N)

    def new(self, shape, dtype):
        return torch.empty(shape, device=self.device, dtype=dtype)

    def check_stream(self):
        if self.stream is not None:
            _require(self.device.index == torch.cuda.current_device()
                     and self.stream == torch.cuda.current_stream(self.device).cuda_stream,
                     "DDTree buffers require a single decode stream")

    def tensor(self, data, size, dtype):
        _require(data.numel() == size and data.device == self.device and
                 data.dtype == dtype and data.is_contiguous(), "Unexpected DDTree tensor layout")
        return data

    def from_head(self, hidden, head, vocab, mode, seed, prefix, **extras):
        self.check_stream()
        _require(hidden.device==self.device and hidden.ndim==2 and hidden.shape[0]==K
                 and head.weight.device==self.device and K<=vocab<=head.weight.shape[0]
                 and mode in ("ouro","dory","inkling"), "Bad draft head")
        args = (hidden, head, vocab, mode)
        stats = self.score_replay.score(*args) if self.score_replay else _score_head(*args)
        return self._expand(stats, seed, prefix, **extras)

    def propose(self, logits, seed, prefix, **extras):
        self.check_stream()
        _require(logits.device == self.device and logits.ndim == 2 and
                 logits.shape[0] == K and logits.shape[1] >= K,
                 "Expected [15, vocabulary] logits")
        return self._expand(_scores(logits), seed, prefix, **extras)

    def _expand(self, stats, seed, prefix, *, ink=None, old_pages=None, slots=None, req=None):
        seed = self.tensor(seed, 1, L)
        _require(prefix.dtype in (I, L), "Expected integral sequence length")
        prefix = self.tensor(prefix.to(I), 1, I)
        if ink is None:
            lags = lens = self.paths
        else:
            lags = self.tensor(ink.lags, N*N, I)
            lens = self.tensor(ink.lengths, N, I)

        scores, ids, z = stats
        self.run("expand", (1, 1), 32, scores.contiguous(), z.contiguous(),
                 ids.contiguous(), seed, prefix, self.tokens, self.pos, self.parents,
                 self.mask, self.prev, self.capacity, self.paths, lags, lens,
                 int(ink is not None), self.anc)
        if ink is None:
            return self.tokens, self.pos, self.mask, self._meta
        _require(old_pages.dtype in (I,L) and old_pages.device==self.device and
                 old_pages.ndim==2 and old_pages.shape[1]>=self.capacity and
                 old_pages.stride(1)==1, "Invalid request page table")
        if req is None:
            _require(old_pages.shape[0]==1, "Expected selected page row")
            req = self.zero_row
        else:
            _require(req.dtype in (I,L) and old_pages.dtype==I,
                     "Expected native int32 request page table")
            req = self.tensor(req.to(L), 1, L)
        prev = old_pages.to(I)
        _require(self.capacity<=prev.stride(0)<2**31 and prev.shape[0]<2**31,
                 "Invalid request table stride")
        self.run("ink_pages", self.grid, 256, self.paths, prefix, prev,
                 self.tensor(slots,N,L), self.capacity, self.tensor(ink.pages,N*self.capacity,I),
                 req, prev.stride(0), prev.shape[0])
        return self.tokens, self.pos, self._meta

    def _bind_pool(self, pool):
        full = getattr(pool, "full_kv_pool", pool)
        _require(type(full).__name__ == "MHATokenToKVPool" and full.page_size == 1,
                 "DDTree compact supports standard page-size-1 MHA buffers only")
        ptrs, strides = full.data_ptrs, full.data_strides
        key = (id(full), ptrs.data_ptr(), strides.data_ptr())
        if key != self._pool_key:

            bufs = full.k_buffer + full.v_buffer
            _require(len(bufs) > 0 and len(full.k_buffer) == len(full.v_buffer),
                     "Missing KV tensors")
            self.tensor(ptrs, len(bufs), torch.uint64)
            self.tensor(strides, len(bufs), L)
            for buf in bufs:
                _require(buf.device == self.device and buf.is_contiguous() and buf.ndim >= 2
                         and buf.dtype in (torch.float16, torch.bfloat16)
                         and buf.stride(0) * buf.element_size() % 4 == 0
                         and buf.data_ptr() % 4 == 0, "Unsupported KV layout")
            self._bound = C.c_longlong(min(buf.shape[0] for buf in bufs))
            self._pool_key = key
        return ptrs, strides, self._bound

    def commit(self, prediction, tokens, parents, slots, pool, hidden=None):
        self.check_stream()
        self.tensor(parents, N, I)
        self.tensor(tokens, N, L)
        self.tensor(slots, N, L)
        _require(prediction.dtype in (I, L), "Expected target token IDs")
        pred = self.tensor(prediction.to(L).contiguous(), N, L)
        ptrs, strides, bound = self._bind_pool(pool)

        count = self.new(1,I)
        out, bonus = self.new((1,N),L), self.new(1,L)
        handle = self._handle
        handle.count = count
        self.run("follow", (1,1), 32, parents, self.anc, tokens, pred,
                 handle.path, count, out, bonus, handle.last)
        pitch = 0
        if hidden is not None:
            _require(hidden.device==self.device and hidden.numel()==N*hidden.shape[-1]
                     and hidden.shape[-1]>0, "Invalid target hidden states")
            size = hidden.shape[-1]*hidden.element_size()
            if hidden.is_contiguous() and size%4==0 and hidden.data_ptr()%4==0:
                pitch = size//4
        self.run("compact_kv", (ptrs.numel()+(pitch+255)//256,1), 256,
                 ptrs, strides, slots, handle.path, count, ptrs.numel(), bound,
                 hidden if pitch else self.pos, pitch)
        if hidden is not None and not pitch:
            handle.compact(hidden.view(1,N,-1))
        return handle, count, out, bonus

def engine(worker, logits, capacity):
    if not hasattr(worker, "_device_ddtree_1216"):
        worker._device_ddtree_1216 = DeviceTree(logits.device, capacity)
    impl = worker._device_ddtree_1216
    _require(impl.device == logits.device and impl.capacity == int(capacity), "Worker changed")
    return impl

def commit(prediction, candidates, children, cache_slots, pool, hidden=None):
    impl, parents = children
    return impl.commit(prediction, candidates, parents, cache_slots, pool, hidden)
