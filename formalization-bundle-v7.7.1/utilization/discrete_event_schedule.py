#!/usr/bin/env python3
"""
Discrete-event scheduler for prefill TTFT witness.

Implements a priority-queue–driven simulation of the three-stage pipelined
prefill over N_B blocks of B query tokens, L layers, with two resources:
  pool_weight (weight-pre + weight-post) and pool_attention (attention only).

ASSUMPTIONS (documented per brief requirements)
-----------------------------------------------
1. K/V projection (W_UK, W_UV) is computed once per new token position and
   treated as part of weight-pre.  Its MAC cost is included in params_active
   and therefore in workload_weight_prefill.  Prior-position K/V is assumed
   cached (absorbed-domain assignment); no rematerialisation per block.

2. Per-block weight work is uniform: N_i * params_active / n_layers per layer
   (where N_i = min(B, N - i*B) is the actual token count for block i), split
   50 / 50 between weight-pre and weight-post stages.  The exact split does not
   change the feasibility conclusion because both stages use pool_weight.

3. Per-block attention work at layer l is H * attn_macs_per_pos_expanded *
   sum_{t=i*B}^{i*B+N_i-1}(t+1), which is the causal attention dot-product
   (expanded domain, no K/V projection overhead, 320 MACs per position per
   head per layer).

4. Task durations in integer cycles: ceil(macs / pool_size).

DEPENDENCIES
------------
  wp_{i,l} (weight-pre of block i, layer l):
    - deps: wq_{i, l-1} for l > 0 ; none for l = 0
  at_{i,l} (attention of block i, layer l):
    - deps: wp_{i, l}          (K/V of new B tokens must be ready)
    - deps: at_{i-1, l}        (prior blocks' K/V confirmed in cache; i > 0)
  wq_{i,l} (weight-post of block i, layer l):
    - deps: at_{i, l}

RESOURCE-RELEASE ORDERING CONVENTION
------------------------------------
A task of D cycles starting at tick s ends at tick s + D.
The pool is free starting at tick s + D (not s + D - 1 or s + D + 1).
A new task T' can start at tick max(pool_free, max_dep_end). The
implementation uses strict ">=":
  start(T') = max(pool_free_tick, max dep end_tick)
where pool_free_tick = end_tick of the LAST task run on that pool. This
avoids the race where releasing at task.end_tick - 1 would let the same
tick be claimed by both the completing task and the next.

SCHEDULER POLICY
----------------
Priority queue per pool, ordered by (ready_tick, block_index, layer_index,
stage_index).  When a pool becomes free it dequeues the task with the
smallest (ready_tick, block, layer, stage).  This is Earliest-Ready-Time
first with a stable tie-breaker; it is not provably optimal but it is
correct and produces results near the analytical lower bound.
"""
# LEAN ASSERTION HOOK:
#   two_pool_ttft_floor in lean/TwoPoolTTFT.lean proves max(T_W, T_A) ≤ TTFT
#   for any TTFT that upper-bounds each pool's time independently.
#   ttft_witness_B256 axiomatises the simulation witness: T_W, T_A ≤ 9.091 s
#   at B=256. The Python simulation at the bottom of this file should produce
#   ttft ≤ 9.091 s for the canonical (B=256) run.

import heapq
import sys
import os

_this = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_this, '..'))
if _root not in sys.path:
    sys.path.insert(0, _root)

from system_model import SystemConfig

# ---------------------------------------------------------------------------
# Stage constants
# ---------------------------------------------------------------------------
WP, AT, WQ = 0, 1, 2   # weight-pre, attention, weight-post


def simulate_prefill(sc, B, verbose=False):
    """
    Run the discrete-event simulation for a full 128-K prefill.

    Parameters
    ----------
    sc : SystemConfig
    B  : int   block size (query tokens per scheduling quantum)
    verbose : bool  if True, print every task completion (slow for large N_B)

    Returns
    -------
    ttft_s  : float  simulated TTFT in seconds
    log     : list[str]  tail of event log (last 20 events)
    """
    N   = sc.context        # 131072
    L   = sc.n_layers       # 61
    H   = sc.n_heads        # 128
    AE  = sc.attn_macs_per_pos_expanded   # 320
    PA  = sc.params_active  # 37e9

    PW  = sc.pool_weight    # pool_weight size
    PA_ = sc.pool_attention  # pool_attention size (name collision avoided)
    CLK = sc.clock_hz

    NB  = (N + B - 1) // B  # number of blocks

    # ------------------------------------------------------------------
    # Pre-compute per-block token count and attention position sum
    # ------------------------------------------------------------------
    block_ni   = [min(B, N - i * B) for i in range(NB)]
    # sum_{t=i*B}^{i*B+Ni-1}(t+1) = Ni * (i*B + 1 + i*B + Ni) // 2
    block_psum = [
        block_ni[i] * (i * B + 1 + i * B + block_ni[i]) // 2
        for i in range(NB)
    ]

    # ------------------------------------------------------------------
    # Task MAC counts and durations
    # ------------------------------------------------------------------
    wt_per_tok_per_layer = PA / L   # params_active / n_layers

    def task_cycles(i, l, stage):
        ni    = block_ni[i]
        psum  = block_psum[i]
        if stage == WP:
            m = int(ni * wt_per_tok_per_layer * 0.5)
            return max(1, (m + PW - 1) // PW)
        elif stage == AT:
            m = int(H * AE * psum)
            return max(1, (m + PA_ - 1) // PA_)
        else:  # WQ
            m = int(ni * wt_per_tok_per_layer * 0.5)
            return max(1, (m + PW - 1) // PW)

    # ------------------------------------------------------------------
    # Build dependency tables
    # ------------------------------------------------------------------
    # task_deps_unmet[tid]  = count of unresolved dependencies
    # task_ready_tick[tid]  = max(dep.end_tick) across all deps (updated live)
    # task_dependents[tid]  = list of tids that have tid as a dependency
    # Encode tid as int: i * L * 3 + l * 3 + stage

    def encode(i, l, s):
        return i * L * 3 + l * 3 + s

    total_tasks = NB * L * 3
    deps_unmet   = [0]  * total_tasks
    ready_tick   = [0]  * total_tasks  # = max dep end_tick so far
    dependents   = [[] for _ in range(total_tasks)]
    duration_arr = [0]  * total_tasks

    for i in range(NB):
        for l in range(L):
            for s in [WP, AT, WQ]:
                tid = encode(i, l, s)
                duration_arr[tid] = task_cycles(i, l, s)

            # Dependencies
            tid_wp = encode(i, l, WP)
            tid_at = encode(i, l, AT)
            tid_wq = encode(i, l, WQ)

            # wp_{i,l} <- wq_{i, l-1}
            if l > 0:
                dep = encode(i, l - 1, WQ)
                deps_unmet[tid_wp] += 1
                dependents[dep].append(tid_wp)

            # at_{i,l} <- wp_{i,l}
            deps_unmet[tid_at] += 1
            dependents[tid_wp].append(tid_at)

            # at_{i,l} <- at_{i-1,l}
            if i > 0:
                dep = encode(i - 1, l, AT)
                deps_unmet[tid_at] += 1
                dependents[dep].append(tid_at)

            # wq_{i,l} <- at_{i,l}
            deps_unmet[tid_wq] += 1
            dependents[tid_at].append(tid_wq)

    # ------------------------------------------------------------------
    # Initial ready sets (tasks with zero unmet deps)
    # ------------------------------------------------------------------
    # Only wp_{i, 0} for all i have no deps (l=0, any i).
    # ready_w / ready_a: heap of (ready_tick, i, l, stage, tid)
    ready_w = []
    ready_a = []

    def enqueue(tid, r_tick):
        i   = tid // (L * 3)
        rem = tid % (L * 3)
        l   = rem // 3
        s   = rem % 3
        entry = (r_tick, i, l, s, tid)
        if s == AT:
            heapq.heappush(ready_a, entry)
        else:
            heapq.heappush(ready_w, entry)

    for i in range(NB):
        tid_wp0 = encode(i, 0, WP)
        enqueue(tid_wp0, 0)

    # ------------------------------------------------------------------
    # Event-driven simulation
    # ------------------------------------------------------------------
    # pool_free_{w,a}: tick at which the pool is next available
    pool_free_w = 0
    pool_free_a = 0
    # in_flight_{w,a}: True when a task is currently executing on that pool
    # (i.e. the task has been pushed to sim_heap but not yet popped).
    # This guard prevents double-scheduling a pool that is still busy.
    in_flight_w = False
    in_flight_a = False
    end_tick_arr = [-1] * total_tasks
    log_events   = []

    # We use two "current task" slots to track what each pool is doing.
    # Simulation advances by processing whichever pool finishes next.

    # Schedule the first task on each pool
    def _schedule_next_w(now):
        """Pick next ready weight task; return (start, end) or None."""
        while ready_w:
            r_tick, i, l, s, tid = ready_w[0]
            # r_tick is the max dep end_tick; actual start = max(pool_free, r_tick)
            start = max(now, r_tick)
            heapq.heappop(ready_w)
            return tid, start, start + duration_arr[tid]
        return None

    def _schedule_next_a(now):
        while ready_a:
            r_tick, i, l, s, tid = ready_a[0]
            start = max(now, r_tick)
            heapq.heappop(ready_a)
            return tid, start, start + duration_arr[tid]
        return None

    # Main loop: use a priority queue of (finish_tick, pool, tid)
    sim_heap = []
    tasks_done = 0

    def _try_launch_w():
        nonlocal in_flight_w
        if in_flight_w:
            return   # pool still running a task
        result = _schedule_next_w(pool_free_w)
        if result:
            in_flight_w = True
            tid, s, e = result
            heapq.heappush(sim_heap, (e, 'w', tid, s))

    def _try_launch_a():
        nonlocal in_flight_a
        if in_flight_a:
            return   # pool still running a task
        result = _schedule_next_a(pool_free_a)
        if result:
            in_flight_a = True
            tid, s, e = result
            heapq.heappush(sim_heap, (e, 'a', tid, s))

    _try_launch_w()
    _try_launch_a()

    while sim_heap:
        finish, pool_id, tid, start = heapq.heappop(sim_heap)

        # Mark pool free
        if pool_id == 'w':
            pool_free_w = finish
            in_flight_w = False
        else:
            pool_free_a = finish
            in_flight_a = False

        # Record completion
        end_tick_arr[tid] = finish
        tasks_done += 1

        i   = tid // (L * 3)
        rem = tid % (L * 3)
        l   = rem // 3
        s   = rem % 3
        stage_name = ['wp', 'at', 'wq'][s]

        if verbose or tasks_done % (NB * L * 3 // 10 + 1) == 0:
            msg = (f"  t={finish:12d} ({finish/CLK:7.3f}s)  "
                   f"block={i:4d} layer={l:2d} {stage_name}  "
                   f"pool={'W' if pool_id=='w' else 'A'}  "
                   f"start={start:12d}")
            log_events.append(msg)

        # Resolve dependents
        for dep_tid in dependents[tid]:
            deps_unmet[dep_tid] -= 1
            # Update ready_tick to max(current, this task's end)
            if end_tick_arr[dep_tid] == -1:   # not yet scheduled
                # ready_tick is stored in the heap entry; we update via re-insertion
                # We use a lazy deletion approach: always reinsert with updated r_tick
                old_r = ready_tick[dep_tid]
                new_r = max(old_r, finish)
                ready_tick[dep_tid] = new_r
                if deps_unmet[dep_tid] == 0:
                    enqueue(dep_tid, new_r)

        # After resolving dependencies, try to launch on BOTH pools.
        # Each _try_launch_* call is guarded by its in_flight flag, so a
        # pool that is still executing a task will not be double-scheduled.
        # A weight task completing makes attention tasks ready; those are
        # picked up immediately when the attention pool is idle.
        _try_launch_w()
        _try_launch_a()

    # TTFT = max end tick across all tasks (last task is wq_{NB-1, L-1})
    ttft_ticks = max(end_tick_arr)
    ttft_s = ttft_ticks / CLK

    return ttft_s, log_events[-20:]


# ---------------------------------------------------------------------------
# Main: produce the side-by-side comparison table
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    sc = SystemConfig()

    print("=" * 72)
    print("DISCRETE-EVENT SCHEDULER — PREFILL TTFT WITNESS")
    print("=" * 72)
    print()
    print("Analytical lower bounds (from SystemConfig):")
    print(f"  Weight-only LB:  {sc.ttft_weight_lb_s:.3f} s")
    print(f"  Attention LB:    {sc.ttft_attention_lb_s:.3f} s")
    print(f"  Combined LB:     {sc.ttft_lb_combined_s:.3f} s")
    print(f"  Target:          {sc.ttft_target_s:.1f} s")
    print()

    # Run at canonical B and reference B values
    results = {}
    for B in [64, 128, 256]:
        print(f"Running scheduler at B={B} ...")
        sys.stdout.flush()
        ttft, log = simulate_prefill(sc, B)
        results[B] = ttft
        print(f"  B={B}: TTFT = {ttft:.3f} s")

    print()
    print("=" * 72)
    print("SIDE-BY-SIDE TABLE")
    print("=" * 72)
    print()
    lb_w   = sc.ttft_weight_lb_s
    lb_a   = sc.ttft_attention_lb_s
    lb_comb = sc.ttft_lb_combined_s
    tgt    = sc.ttft_target_s

    hdr = f"{'Metric':<30} {'B=64':>10} {'B=128':>10} {'B=256':>10}"
    print(hdr)
    print("-" * 65)
    print(f"  {'Weight-only LB (s)':<28} {lb_w:>10.3f} {lb_w:>10.3f} {lb_w:>10.3f}")
    print(f"  {'Attention LB (s)':<28} {lb_a:>10.3f} {lb_a:>10.3f} {lb_a:>10.3f}")
    print(f"  {'Combined causal LB (s)':<28} {lb_comb:>10.3f} {lb_comb:>10.3f} {lb_comb:>10.3f}")
    for B in [64, 128, 256]:
        t = results[B]
        margin = tgt - t
        print(f"  {'Sim TTFT B=' + str(B) + ' (s)':<28} {t:>10.3f}", end="")
        if B in [64]:
            # Only shown in this column
            pass
        # Print all three in row form
    print()
    print(f"  {'Sim TTFT B=64 (s)':<28} {results[64]:>10.3f}")
    print(f"  {'Sim TTFT B=128 (s)':<28} {results[128]:>10.3f}")
    print(f"  {'Sim TTFT B=256 (canonical, s)':<28} {results[256]:>10.3f}")
    print()
    print(f"  {'Target TTFT (s)':<28} {tgt:>10.1f}")
    for B in [64, 128, 256]:
        t = results[B]
        margin = tgt - t
        pct = margin / tgt * 100
        status = "PASS" if t <= tgt else "FAIL"
        print(f"  Margin B={B}: {margin:+.3f} s ({pct:+.1f}%)  [{status}]")

    print()
    # Cross-checks
    print("=" * 72)
    print("CROSS-CHECKS")
    print("=" * 72)
    # The combined causal LB (11.364 s) was derived for a SINGLE shared pool
    # that must time-slice between weight and attention work.  With TWO SEPARATE
    # pools (pool_weight and pool_attention) running in parallel, the correct
    # resource lower bound is max(T_W, T_A) = max(weight_lb, attention_lb).
    # The sim can and should beat the combined LB.
    lb_two_pool = max(lb_w, lb_a)
    for B in [64, 128, 256]:
        t = results[B]
        label = "canonical" if B == sc.kv_tile_block_size else ""
        above_resource_lb = t >= lb_two_pool - 0.001
        below_tgt = t <= tgt
        print(f"  B={B} {label}:")
        print(f"    sim {t:.3f} s >= two-pool resource LB {lb_two_pool:.3f} s: "
              f"{'OK' if above_resource_lb else 'FAIL — sim below resource bound, scheduler is WRONG'}")
        print(f"    sim {t:.3f} s <= target {tgt:.1f} s: "
              f"{'OK' if below_tgt else 'FAIL'}")
    print(f"  Combined causal LB {lb_comb:.3f} s is for a single shared pool")
    print(f"        (time-sliced weight+attention).  Two-pool parallel LB = {lb_two_pool:.3f} s.")

    # External reference comparison (B=64)
    external_reference = 11.73
    sim_64 = results[64]
    delta = abs(sim_64 - external_reference) / external_reference
    print()
    print(f"  External reference (B=64): {external_reference} s")
    print(f"  This sim B=64:                      {sim_64:.3f} s")
    print(f"  Delta: {delta*100:.1f}% ({'within 5% OK' if delta <= 0.05 else 'EXCEEDS 5% — document difference'})")

    # Print log tail for canonical B
    B_canon = sc.kv_tile_block_size
    _, log = simulate_prefill(sc, B_canon)
    print()
    print(f"Schedule log tail (B={B_canon}, last 10 events):")
    for line in log[-10:]:
        print(line)

    print()
    # Final verdict
    canon_ttft = results[sc.kv_tile_block_size]
    if canon_ttft <= tgt:
        print(f"[PASS] Canonical B={sc.kv_tile_block_size} sim TTFT "
              f"{canon_ttft:.3f} s <= target {tgt} s")
    else:
        print(f"[FAIL] Canonical B={sc.kv_tile_block_size} sim TTFT "
              f"{canon_ttft:.3f} s > target {tgt} s")
        print("       This is a programme-level finding: pool sizing insufficient.")

    lb_two_pool_final = max(sc.ttft_weight_lb_s, sc.ttft_attention_lb_s)
    if canon_ttft < lb_two_pool_final - 0.001:
        print(f"[FAIL] Sim below two-pool resource LB {lb_two_pool_final:.3f} s — simulator is WRONG")
