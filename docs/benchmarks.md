# Intel Arc Pro B70 training benchmarks

Results here are rates from specific runs, not specifications. A number is not comparable just because both columns are called "tokens per second." See [the first-run procedure](quickstart.md) before measuring a new stack.

## Published baseline: 58.9M TinyStories

| Cards | Workload | Training rate | Full-run wall time |
| ---: | --- | ---: | --- |
| 1 | 58.9M TinyStories, BF16, 512-token context | 195,000 tok/s | Not measured |
| 2 | Same config and effective tokens/update | 278,600 tok/s | 93 min |

The [public report and recipe](https://kybern.dev/models/tinystories-training/) give the underlying training setup: 131,072 tokens per update, 11,846 updates, about 1.55B processed tokens over four passes, compiled model blocks and loss. The full run used two B70s; it reached 1.329 nats/token and 0.438 bits/byte on the stated evaluation. These rate figures are rounded observations from the report, not repeated medians. Do not compare nats/token across tokenizers on different processed datasets. The two-card rate is 1.43x the one-card rate; the report measured 0.44 vs 0.32 seconds per update on the two cards and notes that the slower one also drove the desktop. This observation isn't an isolation of display overhead.

- [Pinned recipe](https://github.com/supernovae/kybern-workshop/tree/866a00cd94cb2031b92763a032988b6c4fa24dfb/experiments/tinystories)
- [Model Lab engine snapshot used for the base run](https://github.com/supernovae/model-lab/commit/827a4ef8)
- [Four-card independent-job sweep and troubleshooting record](https://kybern.dev/research/lm-head-bottleneck/#how-the-runs-went)

## DevMind: matched one- vs two-card update

A bounded 4,096-context DevMind test used the same initial weights, optimizer
state, and 131,072 supervised targets across 16 microbatches. The historical
report pins the nightly to `2.16.0.dev20261105+xpu`.

| B70s | One measured update | Valid targets/s |
| ---: | --- | ---: |
| 1 | 6.280 s | 20,873 |
| 2 | 3.849 s, cold weight sync | 34,054 |
| 2 | 3.728 s, preloaded weights | 35,163 |

That is 1.632x or 1.685x relative to the single update, depending on weight
setup. Neither ratio is a whole-training claim. See the [pinned DevMind
report](https://github.com/supernovae/kybern-workshop/blob/83f85f0cde3fd3d5e9239bfe9a5d7a60ca8f9161/experiments/devmind/b70-performance-20261106.md)
and its separate [100M-target resume validation](https://github.com/supernovae/kybern-workshop/pull/66).

## Waymark: four-card ZeRO-2 canary

The [pinned Waymark result](https://github.com/supernovae/kybern-workshop/blob/0024b156b580d458ef94aaa3a0c19dd3ce91a2ef/experiments/waymark/results/2026-11-30-quad-b70.md)
records a 1.49B dense decoder trained from scratch on four B70s (BF16,
compiled FlexAttention, feed-forward recomputation, 2,048 context). It ran
512 updates over 16,777,216 targets at **14.59K optimizer-only targets/s**
and took **23m 17s end to end**. The prior single-card canary used a smaller
model, so this is not a four-to-one speedup comparison.

## Four-card DarkMatter A2: a checkpointed test, not a scaling curve

[Workshop #176](https://github.com/supernovae/kybern-workshop/pull/176) records the 100M, 150M, and 200M-target continuation and matched controls. It verifies checkpoints, makes the full-state resume lineage explicit, and separates validation loss from behavior score. This is evidence that the stated run path completed, not that the sparse model wins at the same compute or wall-clock budget. The companion [experiment catalog](studies.md) records the negative findings.

## How to measure an apples-to-apples run

1. **Define the workload.** Same model/config, tokenizer, input revision and ordering, context length, precision, compilation flags, parallel mode, optimizer, loss mask and applied targets per optimizer update. Say whether you held total batch fixed or increased it with GPU count.
2. **Record the environment.** Device SKU and count, per-device VRAM, PCIe link/topology, host memory, storage, OS kernel, firmware, Level Zero/loaders, oneCCL where used, and PyTorch version/build. Write down desktop sharing, clock/power settings, and whether other jobs were active.
3. **Mark two clocks.** For steady-state throughput, use a specified range after warmup/compile, synchronize at measurement boundaries, and divide counted positions or targets by elapsed seconds. For end-to-end time, include the exact stages you report: initialization, compilation, validation, checkpoint I/O, etc. Do not silently mix data preparation into only one arm. Count packed input positions and supervised targets separately when examples are masked.
4. **Repeat and report spread.** Include repeat count, median (and each trial or dispersion), window length, and why any trial was excluded. An OOM, hang or degraded fallback isn't a zero or a missing data point; label it separately with its logs.
5. **Prove useful work.** Check a finite loss curve and held-out task, verify a checkpoint, and test a real resume. For architecture or curriculum comparisons, report behavior at a matched budget or time to a fixed quality bar, not throughput alone.

Example observation fields:

| Field | Example of what to write |
| --- | --- |
| Scope | Single run on two GPUs; not two concurrent jobs |
| Measurement | Whole host, optimizer steps 100-200, init and eval excluded |
| Unit | Applied training targets/sec; all-token objective |
| Quality | Held-out dataset/revision, loss and task scorer, checkpoint ID |
| Evidence | Config revision, public sanitized receipt, benchmark script revision |
| Status | Measured on our host / independently reproduced / operator report / untested |

A report without its original receipt is useful as an operator note, but not a promoted benchmark. Full private logs, access tokens, dataset copies and weights are not required for a contribution. See [Contributing](../CONTRIBUTING.md).
