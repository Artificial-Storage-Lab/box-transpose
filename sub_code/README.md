# Box transpose

In-place N-dimensional tensor permutation on NVIDIA GPUs, compared with PyTorch's `.contiguous()` and three published in-place methods (ITTPD, Gustavson, Gómez-Luna).

## Demo

Open `demo.ipynb` in Google Colab, choose a GPU runtime, and run all cells.

## Regenerate the experiments

Needs Linux, an NVIDIA GPU, PyTorch with CUDA, the CUDA toolkit (`nvcc`) and `ninja`.

```
python benchmark.py
```

Runs the 50 cases in `cases.json` with all five methods, writes `results_<gpu>.jsonl`, and prints the mean (median) time per class.

## Files

| File | Contents |
| --- | --- |
| `box.py`, `box.cu` | Planner and in-place GPU kernel |
| `benchmark.py` | Times one case or all of `cases.json` |
| `cases.json` | The 50 benchmark cases |
| `competitors/` | Reconstructions of the three published in-place methods |
| `demo.ipynb` | The Colab demo |
