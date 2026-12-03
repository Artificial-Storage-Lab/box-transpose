from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from decomposition import plan_nd
from transpose import transpose_nd

DEVICE = torch.device("cuda")


def main():
    shape = json.loads(sys.argv[1])
    perm = json.loads(sys.argv[2])

    a = torch.randn(*shape, dtype=torch.float32, device=DEVICE)
    expected = a.permute(*perm).contiguous().cpu()

    p = plan_nd(shape, perm)

    buf = a.view(-1).clone()
    del a

    warm = buf.clone()
    transpose_nd(warm, p)
    torch.cuda.synchronize()
    del warm
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(DEVICE)
    ptr_before, size_before = buf.data_ptr(), buf.untyped_storage().nbytes()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    out_buf, cur_shape, aux_bytes, pad_overhead_bytes = transpose_nd(buf, p)
    e1.record()
    torch.cuda.synchronize()
    elapsed_ms = e0.elapsed_time(e1)

    padded = out_buf.view(cur_shape)
    target = p["target_shape"]
    got = padded[tuple(slice(0, s) for s in target)]
    correct = torch.equal(got.cpu(), expected)

    n_bs = sum(1 for s in p["stages"] if s[4] == "bs")
    n_pad = sum(1 for s in p["stages"] if s[4] == "pad")
    n_pttwac = len(p["stages"]) - n_bs - n_pad

    print(json.dumps({
        "shape": shape, "perm": perm,
        "n_swaps": len(p["network"]), "n_stages": len(p["stages"]),
        "n_bs_stages": n_bs, "n_pttwac_stages": n_pttwac, "n_pad_stages": n_pad,
        "gl_apply_ms": round(elapsed_ms, 3),
        "gl_aux_bytes": int(aux_bytes + pad_overhead_bytes),
        "gl_pad_overhead_bytes": int(pad_overhead_bytes),
        "gl_correct": correct,
        "gl_ptr_before": ptr_before, "gl_ptr_after": out_buf.data_ptr(),
        "gl_size_before": size_before, "gl_size_after": out_buf.untyped_storage().nbytes(),
    }))


if __name__ == "__main__":
    main()
