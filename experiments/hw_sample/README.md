# hw_sample

The same 50 cases on every GPU you can get, with the hardware recorded next to
the numbers.

`raw_data/hw_sample/cases.json` is 50 cases drawn from the 1000-case sweep
(`raw_data/shape_samples/shapes.json`), stratified by D_post class: 13 none,
13 short, 12 medium, 12 long. It is seeded and committed; nothing re-samples it.
Each case keeps its `id` from the 1000, so the two experiments line up.

## Run it

```bash
bash experiments/hw_sample/run.sh                 # optional: --label lab-a
```

It checks the machine (Linux, NVIDIA driver, PyTorch with CUDA, nvcc), writes
`hardware.json`, then runs every case. Each case runs all five methods, timed
and correctness-checked exactly as in the 1000-case sweep (it uses the same
code, `Measurer` in `experiments/shape_samples/bench.py`). About 20 minutes on
an RTX 2070; most of it is the competitors' process start-up.

Output, one folder per run:

```
raw_data/hw_sample/<gpu>[_<label>]_<UTC time>/
    hardware.json    GPU (name, compute capability, memory, SMs, shared memory,
                     L2, clocks, power limit, PCIe), driver, CUDA, torch, nvcc,
                     CPU, RAM, OS, kernel, repo commit, code fingerprints
    results.jsonl    one row per case
```

No hostname, user name or IP is recorded. If a run is interrupted, continue it
with `--resume <folder name>`.

## On another machine

The competitor reconstructions live in `n_dims/`, which is gitignored, so a
plain clone does not have them. Bundle everything into one file instead:

```bash
bash experiments/hw_sample/pack.sh /tmp/bt.tar.gz      # on this machine
# copy /tmp/bt.tar.gz over, then on the other machine:
tar xzf bt.tar.gz && cd box-transpose
bash experiments/hw_sample/run.sh
```

Copy the new `raw_data/hw_sample/<run>/` folder back into this repo. The files
are small and committed (see `.gitignore`). `cd paper && make verify` picks up
every run folder and adds the GPU to the paper's table.

Easiest environment is the repo's `Dockerfile` (NGC PyTorch: torch, CUDA,
nvcc, ninja): `docker build -t bt . && docker run --gpus all -it -v $PWD:/code bt
bash experiments/hw_sample/run.sh`.

The largest case is a 1 GB tensor; a GPU with less than about 6 GB will hit
out-of-memory on some cases. Those are recorded as errors, not dropped.

## On Colab

```bash
python experiments/hw_sample/make_colab.py      # builds experiments/hw_sample/colab.ipynb
```

Open `colab.ipynb` in Colab (or connect your editor to a Colab runtime), pick a
GPU runtime, and **Run all**. The notebook carries the code, the 50 cases and
`n_dims/` embedded, so nothing needs uploading. It checks the GPU, installs,
runs, shows the per-class table and prints the run as one `BT_RUN_ARCHIVE`
line. Save the notebook with its outputs, then on this machine:

```bash
python experiments/hw_sample/import_colab.py experiments/hw_sample/colab.ipynb
cd paper && make verify
```

`colab.ipynb` is gitignored. It embeds `n_dims/`, and after a run it holds
results, which belong in `raw_data/`. Rebuild it after any change to the code.
