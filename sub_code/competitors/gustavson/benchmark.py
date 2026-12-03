from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from decomposition import classify, fuse_groups, group_remap, plan_swaps
from transpose import (run_gkkleaders, split_into_segments, apply_block,
                       apply_square_block, max_segments_per_cycle, stage_segments,
                       tile_for_budget)

DEVICE = torch.device("cuda")

CANDIDATES = [100, 1_000, 10_000, 100_000, 1_000_000, 5_000_000]
PATIENCE = 2
MIN_DELTA = 0.01
MAX_AUX_ELEMENTS = 2_000_000_000
ALPHA = 0.05


def main():
    shape = json.loads(sys.argv[1])
    perm = json.loads(sys.argv[2])

    groups = fuse_groups(plan_swaps(shape, perm))
    single_pass = classify(shape, perm)["applicable"]

    n_blocks = len(groups)
    if n_blocks == 0:
        print(json.dumps({"shape": shape, "perm": perm, "gv_applicable": True,
                           "gv_n_blocks": 0, "gv_n_square_blocks": 0, "gv_apply_ms": 0.0,
                           "gv_gkk_time_s": 0.0, "gv_n_segments": 0, "gv_aux_bytes": 0,
                           "gv_passes": 0, "gv_n_swaps": 0, "gv_single_pass": True,
                           "gv_correct": True, "gv_target_segments": None, "gv_sweep": []}))
        return

    a = torch.randn(*shape, dtype=torch.float32, device=DEVICE)
    expected = a.permute(*perm).contiguous()
    budget_bytes = int(a.numel() * a.element_size() * ALPHA)

    square_blocks = [g[0] for g in groups if g[0]["square"]]

    dispatch = []
    block_plans = []
    total_gkk_time_s = 0.0
    for group in groups:
        block = group[0]
        if block["square"]:
            dispatch.append(("square", block))
            continue
        Mg, Ng, q, S, lengths, gkk_time_s = run_gkkleaders(block["M"], block["N"])
        total_gkk_time_s += gkk_time_s
        dispatch.append(("gkk", len(block_plans)))
        block_plans.append((block, Mg, Ng, q, S, lengths, group_remap(group)))

    best_ms = float("inf")
    best_target = None
    best_n_segments = None
    best_aux_bytes = None
    best_b = None
    no_improve = 0
    sweep = []

    candidates = CANDIDATES if block_plans else [None]

    for target in candidates:
        segs_per_block = []
        for (block, Mg, Ng, q, S, lengths, rm) in block_plans:
            seg_s, seg_len, seg_pred, cycle_first_index = split_into_segments(
                Ng, q, S, lengths, target, include_fixed=bool(rm["dim"]),
                max_per_cycle=max_segments_per_cycle(block, budget_bytes))
            segs_per_block.append((seg_s, seg_len, seg_pred, cycle_first_index,
                                   stage_segments(seg_s, seg_len, seg_pred)))
        n_segments = sum(len(s[0]) for s in segs_per_block)

        def resident_of(block, seg_s):
            segs, bt = tile_for_budget(block, len(seg_s), budget_bytes)
            return segs * bt * block["W"]
        resident_elements = max(
            (resident_of(block, seg_s)
             for (block, *_), (seg_s, *_) in zip(block_plans, segs_per_block)),
            default=0)
        if resident_elements > MAX_AUX_ELEMENTS and best_b is not None:
            break

        def run_once(dst: torch.Tensor) -> int:
            flat = dst.view(-1)
            aux = 0
            for kind, payload in dispatch:
                if kind == "square":
                    aux = max(aux, apply_square_block(flat, payload))
                    continue
                block, Mg, Ng, q, S, lengths, rm = block_plans[payload]
                seg_s, seg_len, seg_pred, cycle_first_index, staged = segs_per_block[payload]
                aux = max(aux, apply_block(flat, block, seg_s, seg_len, seg_pred,
                                            cycle_first_index, Mg, q, budget_bytes, rm, staged))
            return aux

        warm = a.clone()
        run_once(warm)
        torch.cuda.synchronize()
        del warm
        torch.cuda.empty_cache()

        b = a.clone()
        b_before = (b.data_ptr(), b.untyped_storage().nbytes())
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        aux_bytes = run_once(b)
        e1.record()
        torch.cuda.synchronize()
        elapsed_ms = e0.elapsed_time(e1)
        sweep.append({"target": target, "n_segments": n_segments, "ms": round(elapsed_ms, 3)})

        fits = aux_bytes <= budget_bytes
        best_fits = best_aux_bytes is not None and best_aux_bytes <= budget_bytes
        if best_b is None:
            better = True
        elif fits and not best_fits:
            better = True
        elif fits == best_fits:
            better = (elapsed_ms < best_ms * (1 - MIN_DELTA) if fits
                      else aux_bytes < best_aux_bytes)
        else:
            better = False
        if better:
            best_ms, best_target = elapsed_ms, target
            best_n_segments, best_aux_bytes = n_segments, aux_bytes
            best_b, best_before = b, b_before
            no_improve = 0
        else:
            no_improve += 1
            del b
        if no_improve >= PATIENCE:
            break

    got = best_b.view(-1).reshape([shape[p] for p in perm])
    correct = torch.equal(got, expected)

    print(json.dumps({
        "shape": shape, "perm": perm, "gv_applicable": True, "gv_n_blocks": n_blocks,
        "gv_n_square_blocks": len(square_blocks),
        "gv_passes": len(groups), "gv_n_swaps": sum(len(g) for g in groups),
        "gv_single_pass": single_pass,
        "gv_apply_ms": round(best_ms, 3), "gv_gkk_time_s": round(total_gkk_time_s, 4),
        "gv_target_segments": best_target, "gv_n_segments": best_n_segments,
        "gv_aux_bytes": int(best_aux_bytes), "gv_budget_bytes": budget_bytes,
        "gv_correct": correct, "gv_sweep": sweep,
        "gv_ptr_before": best_before[0], "gv_ptr_after": best_b.data_ptr(),
        "gv_size_before": best_before[1], "gv_size_after": best_b.untyped_storage().nbytes(),
    }))


if __name__ == "__main__":
    main()
