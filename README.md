# Intel Arc Pro Training Lab

**Local LLM training on Intel Arc Pro B70, from one PyTorch XPU card to a four-GPU Linux workstation.** Start with a small training step, reproduce a published run, then check whether your workload benefits from more cards. This lab tracks failed paths and upstream fixes as well as throughput.

Maintained by [Byron Miller](https://github.com/supernovae) at [Kybern](https://kybern.dev/). Independent community research, not an Intel product or support channel.

## Start here

| If you want to... | Go to |
| --- | --- |
| Tune a training bottleneck and compare a change | [B70 training optimization skill](skills/intel-arc-training/SKILL.md) · [ABBA analyzer](docs/abba.md) |
| Check BF16, FP8, MXFP8, or INT8 on actual XPU | [B70 precision lab and probe](docs/b70-precision-lab.md) |
| Verify PyTorch can train on a B70 | [Linux and PyTorch XPU quickstart](docs/quickstart.md) |
| Reproduce the 58.9M TinyStories run, or compare 1 and 2 cards | [Training benchmarks and methodology](docs/benchmarks.md) |
| Investigate an XCCL hang, Xe GuC reset, or uneven GPU scaling | [Failure history and upstream tracker](docs/upstream.md) |
| See what was tested in DarkMatter and which findings did not hold up | [Experiment catalog](docs/studies.md) |
| Submit a run or a replication | [Contributing](CONTRIBUTING.md) |
| Discuss hardware, runtime fixes, or independent replication | [Collaboration](COLLABORATION.md) |
| Serve rather than train a model | [Intel Arc Inference Lab](https://github.com/supernovae/intel-arc-inference-lab) |

## What we have measured

- **Four B70s, 300M targets:** the dense baseline sustained **73.5k targets/s** by the recorded wall timer; the full hybrid sustained **38.3k** and ended at lower validation loss on the same target budget. [Verified endpoints, runtime settings and limitations](docs/quad-b70-gate1.md).

- **TinyStories pretraining:** the same 58.9M-parameter BF16 recipe measured **195,000 training tok/s on one B70** and **278,600 tok/s on two**. The two-card run completed 1.55B tokens in **93 minutes**. That's 1.43x for this workload and setup, not a scaling promise. [Recipe, measurements and evaluation](https://kybern.dev/models/tinystories-training/).
- **Four cards, independent jobs:** when a two-cards-per-run TinyStories sweep hit a Xe GuC timeout, the successful campaign used one job per card. That's a useful alternative for sweeps, not a four-card speedup measurement. [Failure and recovery notes](https://kybern.dev/research/lm-head-bottleneck/#how-the-runs-went).
- **Four cards, one job:** we logged a Level Zero IPC / oneCCL hang in an upstream issue and published a minimal collective reproducer. The result depended on the runtime package version and topology. [Intel compute-runtime #1062](https://github.com/intel/compute-runtime/issues/1062).

The [B70 specification](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html) lists 32 GB GDDR6 per card. Four cards offer four separate memory pools; they do not automatically present one 128 GB device.

## How the projects fit

This repo is the hardware-facing guide and benchmark index. [Kybern Model Lab](https://github.com/supernovae/model-lab) is the training engine, and [Kybern Workshop](https://github.com/supernovae/kybern-workshop) holds the recipes, ablations, and experiment records. You do not need either to run the PyTorch smoke check. Results from other training engines are welcome when the workload, settings, outcome, and measurement window are clear.

We keep claims scoped to the tested stack and distinguish aggregate training throughput, elapsed wall time, and model quality. No inference/decode rates, public performance leaderboard, proof of a larger run, or guarantee about compatibility is implied by these measurements.

Machine-readable results live in [benchmarks/](benchmarks/). Run `python3 tools/receipt.py csv` to export them for analysis.
