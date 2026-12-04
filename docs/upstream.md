# Intel Arc B70 training failures and upstream tracker

This is a record of observations on specific stacks, not a live device-support matrix. Read the linked upstream thread for its latest status. A passing single-card smoke check does not establish that interprocess GPU communication works.

## Upstream issue: Level Zero IPC / oneCCL hang on four cards

**[intel/compute-runtime #1062 (GSD-14336)](https://github.com/intel/compute-runtime/issues/1062)**, filed by Byron Miller. On the reported four-B70 host, the minimal XCCL all-gather passed at 1 MiB per rank and stalled at 2 MiB per rank on compute-runtime `26.40.40196.8`. On the same machine and rest of the stack, `26.27.39122.14` passed those tests. The original report provides the package versions, bounded reproducer, runtime stacks, and checks that ruled out some alternatives.

The upstream maintainer reported that a driver change exposed a oneCCL issue, with a fix planned for oneCCL 2022.3; the issue was to remain open pending confirmation. This is not a verified fix or a recommendation to globally pin an old package. A follow-up from a separate two-card topology reported different behavior. Keep device count, collective and message size, and complete package set in any comparison. Do not run a known wedging reproducer on a shared workstation with active jobs.

## Upstream issue: compiled projection and loss performance

**[intel/torch-xpu-ops #6019](https://github.com/intel/torch-xpu-ops/issues/6019)**,
filed by Byron Miller, was open with a PT2.17 milestone when this page was
prepared (2026-12-04). It collects supported-stack performance observations
for a 341.9M decoder at context 2,048, including compiled projection/loss,
memory reservation, backward behavior, and a separately observed Xe timeout.
The original examples use private inputs; the issue distinguishes illustrative
code from a validated public reproducer. Do not treat its tuning rows as
single-variable causal estimates, or assume every update rate uses the same
timing boundary. This thread is the reference for current upstream discussion.

## Closed Model Lab tooling records

These tracker links document reported failures and triage; a closed ticket
does not mean every kernel, runtime, or hardware configuration was certified.

| Record | Scope |
| --- | --- |
| [#526](https://github.com/supernovae/model-lab/issues/526) | XCCL stall in a sharded ZeRO-1 Engram configuration |
| [#534](https://github.com/supernovae/model-lab/issues/534) | Four-card ZeRO-1 resume stall; replicated resume worked in the report |
| [#417](https://github.com/supernovae/model-lab/issues/417) | Long-context memory and host spill on a 32 GiB XPU |
| [#354](https://github.com/supernovae/model-lab/issues/354) | Checkpoint, evaluation, and accelerator dead time |

## Field notes: what failed and what worked

| Observation | Narrow conclusion | What to do next |
| --- | --- | --- |
| Xe GuC timeout during a two-GPU TinyStories head-rank sweep | One GPU wedged on that launch; the failed campaign was not treated as a scientific result | Establish single-card stability, capture kernel logs, and try independent jobs if the models fit |
| One-card relaunch still requested a second card | Stale trainer settings, not a second driver failure | Inspect the resolved configuration, not only your edited source fragment |
| A path-valued sweep parameter failed before training | Trainer tooling issue, distinct from a GPU fault | [Model Lab #439](https://github.com/supernovae/model-lab/pull/439) |
| Stable sweep with four independent one-card jobs | This enabled parallel ablations, not four-card synchronous scaling | Use one job per card when throughput per experiment matters more than per-run latency |

These follow the [TinyStories failure and recovery report](https://kybern.dev/research/lm-head-bottleneck/#how-the-runs-went). The [pooling request #441](https://github.com/supernovae/model-lab/issues/441) and [interrupted sweep bookkeeping #442](https://github.com/supernovae/model-lab/issues/442) are linked for historical context; check their current states upstream.

## A practical debugging order

- **Device missing or single-op failure:** check `lspci -nnk`, render-node access, the Python environment, and `torch.xpu.is_available()`. Compare one card at a time. Preserve a known-good stack and avoid mixing package changes.
- **Only compiled execution fails:** reproduce with an equivalent eager run, then add one compiler feature at a time. Capture compile vs runtime failure and the first error.
- **Only distributed execution stalls:** log rank-to-device mapping, message size and collective type. Use a bounded dedicated test, inspect rank progress and kernel messages, and distinguish a userspace stall from an Xe engine reset. A reset can affect other users on the same host.
- **Throughput unexpectedly low:** verify tokens actually processed, then inspect GPU wait, dataloading, compilation warmup, checkpoint I/O and display load. Establish one-card baselines before attributing it to PCIe transfer or peer-to-peer support.

Before sharing diagnostics, redact machine names, account paths, tokens and unrelated process details. Attach a minimal reproducer or point to an existing issue, and provide one known-good and one failing environment if available. Treat reports on a different SKU or OS as leads, not guarantees.
