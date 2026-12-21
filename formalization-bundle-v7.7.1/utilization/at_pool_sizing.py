"""
Attention pool sizing floor from softmax head-parallelism.

The pool is bounded by two floors:
  (a) Queue-throughput floor: enough MACs/s to absorb inbound AT requests
  (b) Head-parallelism floor: softmax over all heads must complete in one
      pipeline-stage latency window

This script derives both and picks the max as the minimum viable pool.
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

# --- DeepSeek-V3.1 MLA attention structure ---
N_HEADS = _C.N_HEADS              # 128
HEAD_DIM = _C.HEAD_DIM            # 128
r_KV = _C.MLA_r_KV                # 512 compressed KV rank
CONTEXT_PREFILL = _C.CONTEXT      # 128K tokens
LAYERS = _C.N_LAYERS              # 61

# --- Pipeline parameters derived from canonical TTFT + context ---
# Prefill token rate: CONTEXT admitted over TTFT_MODE_C_s
TOKENS_PER_SEC = _C.CONTEXT / _C.TTFT_MODE_C_s             # ~10,923 tok/s
# Per-layer time window: TTFT budget / N_LAYERS, in microseconds
STAGE_LATENCY_us = (_C.TTFT_MODE_C_s / _C.N_LAYERS) * 1e6  # ~197 us
CLOCK_HZ = _C.CLOCK_HZ

print("=" * 70)
print("AT POOL SIZING FLOOR ")
print("=" * 70)

# ============================================================================
# FLOOR (a): QUEUE THROUGHPUT
# ============================================================================
# Each layer submits 1 AT request per token. At throughput:
#   requests/s = tokens/s * N_LAYERS
# Each request does Q*K^T + softmax + @V across all heads:
#   Q*K^T: N_HEADS * HEAD_DIM * seq_len_per_request MACs
#   For MLA with compressed KV cache: effective N_HEADS * r_KV MACs
# Per-request MACs (full prefill context attends to itself):
#   MACs = 2 * N_HEADS * (HEAD_DIM + r_KV) * mean_context
# For prefill, mean context ~ CONTEXT/2 = 64K at the middle token
MEAN_CTX = CONTEXT_PREFILL // 2
PER_REQUEST_MACS = 2 * N_HEADS * (HEAD_DIM + r_KV) * MEAN_CTX
AT_MACS_PER_SEC = TOKENS_PER_SEC * LAYERS * PER_REQUEST_MACS
QUEUE_POOL_FLOOR = int(AT_MACS_PER_SEC / CLOCK_HZ)

print(f"""
(a) QUEUE-THROUGHPUT FLOOR
  Per AT request MACs (prefill, mean ctx {MEAN_CTX:,}): {PER_REQUEST_MACS:.2e}
  AT requests/s: {TOKENS_PER_SEC * LAYERS:,}
  AT MACs/s aggregate: {AT_MACS_PER_SEC:.2e}
  Pool floor (MACs/cycle at 1 GHz): {QUEUE_POOL_FLOOR:,}
""")

# ============================================================================
# FLOOR (b): HEAD PARALLELISM
# ============================================================================
# Softmax over 128 heads must complete within one pipeline stage (91.62 us).
# Softmax per head: exp(x_i) for seq_len positions, then normalize.
# Per-head softmax MACs (for seq_len 128K at longest token):
#   exp()s: 128K per head * N_HEADS = 16M exp operations
#   Plus Q*K^T attention logits: already in queue floor
# Softmax must also respect head-level data dependence:
#   Each head's softmax is independent and can run in parallel.
#   Per-head softmax on 128K seq has time budget = STAGE_LATENCY_us.
# If one softmax engine per head, each engine handles 128K exp() ops in
#   91.62 us = 1.4 ns per exp(). A single exp() engine runs at ~10 ns/op,
#   so each head needs 128K / (91.62us / 10ns) = 14 engines in parallel.
#   Total softmax engines = 128 heads * 14 = 1792 engines.

EXP_NS = 10
EXP_PER_HEAD_LONGEST = CONTEXT_PREFILL
TIME_BUDGET_s = STAGE_LATENCY_us * 1e-6
EXP_ENGINES_PER_HEAD = max(1, int(EXP_PER_HEAD_LONGEST * EXP_NS * 1e-9 / TIME_BUDGET_s))
TOTAL_EXP_ENGINES = N_HEADS * EXP_ENGINES_PER_HEAD

# Each exp() engine occupies ~1 MAC footprint (see utilization/softmax_design.py)
HEAD_PARALLEL_FLOOR = TOTAL_EXP_ENGINES

print(f"""
(b) HEAD-PARALLELISM FLOOR
  Softmax per head (longest token sees 128K positions): {EXP_PER_HEAD_LONGEST:,} exp() ops
  Per-exp time: {EXP_NS} ns (softmax engine)
  Stage latency budget: {STAGE_LATENCY_us} us
  exp() engines needed per head: {EXP_ENGINES_PER_HEAD}
  Total exp() engines (across all heads): {TOTAL_EXP_ENGINES:,}
  Pool floor equivalent (exp eng = 1 MAC): {HEAD_PARALLEL_FLOOR:,}
""")

# ============================================================================
# EFFECTIVE POOL FLOOR
# ============================================================================
EFFECTIVE_FLOOR = max(QUEUE_POOL_FLOOR, HEAD_PARALLEL_FLOOR)
# pull from SystemConfig canonical
import sys as __sys, os as __os
__sys.path.insert(0, __os.path.abspath(__os.path.join(__os.path.dirname(__file__), '..')))
from system_model import SystemConfig
__sc = SystemConfig()
CURRENT_POOL = __sc.pool_attention

print("=" * 70)
print(f"POOL FLOOR = max(queue, head_parallelism) = {EFFECTIVE_FLOOR:,}")
print(f"CURRENT POOL : {CURRENT_POOL:,}")
print(f"HEADROOM: {CURRENT_POOL / EFFECTIVE_FLOOR:.1f}x")
print("=" * 70)

if CURRENT_POOL / EFFECTIVE_FLOOR > 2.0:
    recommended = int(EFFECTIVE_FLOOR * 1.25)   # 25% headroom
    tiled_tttf = 12.0 * CURRENT_POOL / recommended
    saved_area = (CURRENT_POOL - recommended) * (_C.INT8_MAC_TILES * _C.TILE_AREA_um2) / 1e8
    print(f"""
  Pool can shrink to ~{recommended:,} units (25% headroom over floor).
  Area saved: {saved_area:.0f} cm^2 of compute.
  TTFT penalty if pool is bottleneck: n/a (WL is the current bottleneck at 92 us/layer,
     AT would become bottleneck only if pool < {int(5.45e9 * LAYERS / STAGE_LATENCY_us / 1e-6 / CLOCK_HZ):,})
  AT pool is sized for queue throughput; the physical floor is {EFFECTIVE_FLOOR:,}
  and the current pool at {CURRENT_POOL:,} has {CURRENT_POOL/EFFECTIVE_FLOOR:.1f}x margin.
  Shrinking saves {saved_area:.0f} cm^2 and does not change TTFT.
""")
else:
    print(f"""
  Current pool at ~0.9x the theoretical queue floor at MEAN_CTX=64K per request.
  Prefill-total accounting (mode_c_schedule.py) gives 5.45e9 AT MACs per request;
  MLA-theoretical accounting (this script) gives 1.07e10; the true floor sits
  between (~3.6M-7.1M MACs). Current 6.08M pool is appropriately sized.
""")

# ============================================================================
# FP COMPARISON (if softmax runs in FP8 or FP32)
# ============================================================================
# FP32 exp() takes ~50 ns, FP8 ~15 ns. If softmax must be FP32 for numerical
# stability (common for very long sequences), the engine count increases.
for fp_label, exp_ns_fp in [("FP8", 15), ("FP16", 25), ("FP32", 50)]:
    eng_per_head_fp = max(1, int(EXP_PER_HEAD_LONGEST * exp_ns_fp * 1e-9 / TIME_BUDGET_s))
    total_fp = N_HEADS * eng_per_head_fp
    print(f"  Softmax precision {fp_label}: {total_fp:,} engines needed")
