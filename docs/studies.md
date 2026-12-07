# B70 training experiment catalog

The hardware-facing record stays here; model declarations, source locks, and scientific receipts remain in [Kybern Workshop](https://github.com/supernovae/kybern-workshop). A test can show the runtime works while its learning hypothesis fails.

| Campaign | What completed or was documented | What it does not show |
| --- | --- | --- |
| [TinyStories base](https://kybern.dev/models/tinystories-training/) | 58.9M decoder pretraining, 1- and 2-card timings, 2-card full run | Cross-model speed ranking or universal scaling |
| [TinyStories LM-head study](https://kybern.dev/research/lm-head-bottleneck/) | Four independent XPU jobs; repeated rank and vocabulary experiments after earlier failures | Four-card synchronous throughput |
| [DevMind hardware tuning](https://github.com/supernovae/kybern-workshop/blob/83f85f0cde3fd3d5e9239bfe9a5d7a60ca8f9161/experiments/devmind/b70-performance-20261106.md) | Scoped single/dual-card performance, runtime selection, and finite checkpoint continuation | Long-run guarantees from a short matched window or 100M canary |
| [DarkMatter full-shape dry run](https://github.com/supernovae/kybern-workshop/pull/145) | Four-card ZeRO-2, compiled blocks and FFN-only recomputation; reported 11,440 tok/s steady during the dry run, 21.97 GiB allocated and 28.18 GiB reserved per card | A completed 60B-class pretrain, or the speed of a finished production workload |
| [Waymark four-card pretrain and retrieval SFT](https://github.com/supernovae/kybern-workshop/pull/155) | Separate 1.49B pretraining, retrieval training, and later paired-evidence experiments with recorded budgets | A controlled one-vs-four-card comparison |
| [DarkMatter A2 boundary pilot](https://github.com/supernovae/kybern-workshop/pull/173), [wider loss](https://github.com/supernovae/kybern-workshop/pull/174), [parent diagnostic](https://github.com/supernovae/kybern-workshop/pull/175) | Two seeds of a 20M-target proximity contrast and checks on the parent | A repeatable comparison rule or a consistently favorable loss direction |
| [DarkMatter A2 positive controls](https://github.com/supernovae/kybern-workshop/pull/176) | Full-state continuation to 100M, 150M and 200M; tested one grouping intervention at a matched budget | Robust held-out comparison behavior or a reason to scale the same curriculum |

## Current tuning decisions

The [DarkMatter A2 tuning matrix](darkmatter-b70-tuning-matrix.md) records the matched 4K baseline, kept and parked optimizations, and the next checks for longer-context training and serving. Its local canaries are not published benchmark receipts.

## Interpret workload measures in context

The DarkMatter dry run sizes total parameters including lookup memory, not dense parameters active on every token. Waymark is a different architecture and budget. TinyStories measures a much smaller decoder; none of those rates should be extrapolated directly to another model. See [benchmark definitions](benchmarks.md).

This catalog is not an all-log dump. Unreviewed owner-only runs, planned experiments, and hardware not tested here belong outside the measured table until a shareable receipt is available.

## Useful reference points

- [PyTorch XPU getting started](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html): supported installation and basic examples.
- [Intel Arc Pro B-Series architecture](https://dgpu-docs.intel.com/overview/architecture/gpu-architecture.html): device family and hardware specs.
- [Intel XPU AI Demos](https://github.com/intel/intel-xpu-ai-demos): Intel-maintained examples; not lab replications.
- [AI Toolkit Z-Image LoRA on Battlemage](https://github.com/AscalonSolutions/ai-toolkit-xpu-battlemage-zimage): an independent B70 training workload, with its own evidence and scope.
