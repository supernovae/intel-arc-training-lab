# Tune a measured B70 bottleneck with X-Forge

[X-Forge](https://github.com/IntelLabs/X-Forge), formerly Xe-Forge, provides the
Xe2 knowledge base and single-kernel trial tools. Keep them upstream rather
than copying them into this lab. Model Lab supplies the training workload and
training correctness checks; X-Forge is optional and does not run inside the trainer.

## Pick the experiment from a training trace

Start with the [B70 training skill](../skills/intel-arc-training/SKILL.md).
Separate time the GPUs spend computing from time they spend waiting for CPU
preparation, storage, copies, or late ranks. If a host or collective wait
dominates, fix that path first. A device profiler is useful for identifying
work that runs on the GPU, not for explaining every gap between GPU events.

If a GPU op is exposed and costly, capture its source, actual rank-local
shape and strides, dtype, masks and call count. Include tail shapes that take
a different code path. Choose one candidate with a plausible end-to-end payoff:
if **5%** of synchronized step wall time is exposed in the op, making it
**2×** faster can save at most **2.5%** of step time, before integration overhead.

## Run upstream tools in isolation

This recipe is pinned to [the upstream source revision](https://github.com/IntelLabs/X-Forge/tree/c68ead70e6b31cde233f23a96f734afc51953e46).
Use a separate directory and environment on the benchmark machine; never install
over the known-good Model Lab runtime. The Intel extra has its own Torch and
Triton pins. In the disposable checkout’s `pyproject.toml`, add
`explicit = true` to the `pytorch-xpu` and `pytorch-cuda` index entries before
resolving. This keeps ordinary packages on PyPI while Torch and Triton use their
named indexes. Save the index change alongside the lock. Record the installed
versions and retest integrated patches in the unchanged Model Lab stack.

```sh
git clone https://github.com/IntelLabs/X-Forge.git x-forge
cd x-forge
git checkout --detach c68ead70e6b31cde233f23a96f734afc51953e46
export UV_INDEX_STRATEGY=first-index
uv lock   # Initial setup only: this revision does not ship a lockfile.
uv sync --locked --no-dev --extra intel
uv run --no-sync x-forge-skill --help
```

Use upstream [kernel specs](https://github.com/IntelLabs/X-Forge/blob/c68ead70e6b31cde233f23a96f734afc51953e46/docs/KERNEL.md#inputs)
for captured shapes, tolerances, and timing weights. Save the resolved
`uv.lock` with the trial evidence; restore it and skip `uv lock` on a replay. Keep a frozen PyTorch
correctness reference separate from the **warmed compiled** implementation used
as the performance baseline. If a Python wrapper can't reproduce that baseline
cost, don't quote its speed ratio as a Model Lab result.

- **Inspect:** `analyze` for a reference, `validate` for a candidate, and
  `profile` for the candidate or baseline. Use the
  [profiling guide](https://github.com/IntelLabs/X-Forge/blob/c68ead70e6b31cde233f23a96f734afc51953e46/docs/PROFILING.md)
  for unitrace and optional VTune; missing counters are unknown, not zero.
- **Compare:** `benchmark` on one idle B70, then `trial` to keep the candidates
  and negatives. See the [CLI options](https://github.com/IntelLabs/X-Forge/blob/c68ead70e6b31cde233f23a96f734afc51953e46/docs/REFERENCE.md#x-forge-skill-the-tools-agents-call).
  For training candidates, the
  [external validation and benchmark hooks](https://github.com/IntelLabs/X-Forge/blob/c68ead70e6b31cde233f23a96f734afc51953e46/docs/REFERENCE.md#host-integration)
  can call existing Model Lab checks instead of duplicating them. Do not let the
  candidate change those checks or regenerate its input fixtures.
- **Port only a winner:** review the diff in a disposable checkout. Use
  synthetic or public fixtures for any agent-backed tuning, and review the
  endpoint, execute permissions, and trial budget before enabling it. The
  inference-level capture, patch, and prove workflow is not a training gate.

## Decide using the full update

Check forward output, loss and relevant input/parameter gradients with declared
tolerances. Include mask and padding boundaries, and repeated IDs where sparse
state is touched. For optimizer or sparse-state changes, verify touched and
untouched rows, optimizer accumulators, and checkpoint/resume against the
reference. Then run the [existing ABBA comparison](abba.md) with the same
checkpoint, prepared sample/mask order, target budget, topology, and warmup.
Keep synchronized applied targets/s, full segment wall time, peak memory,
held-out loss, and checkpoint behavior separate from device-only timings.

Record the upstream revision, tool and stack versions, shape spec and patch
hashes, exact baseline, regression checks, raw timings, and the keep/reject
decision next to the benchmark. These are ordinary evidence files: no new
Model Lab schema or dependency is required. Never publish credentials, private
corpus samples, or raw logs containing them.

## First B70 tool check

On one Arc Pro B70 with Torch 2.15.0+xpu and Triton XPU 3.9.0, the pinned
`x-forge-skill analyze` and built-in `benchmark` paths ran without an external
agent or credentials. A synthetic 128×128 BF16 matrix multiply checked the
harness: two identical implementations passed exact comparison and were rated
indistinguishable; adding one to the candidate output failed correctness.
This verifies installation and the correctness gate, not a kernel or training
speedup. The first real tuning target still comes from a training trace.
