# Start training on Intel Arc Pro B70 (Linux / PyTorch XPU)

This guide targets native Linux on a workstation. A GPU visible in firmware or desktop graphics is not a training result. Check the device, make a weight update, then validate and resume a small training run before scaling it. Windows and WSL are separate environments; don't infer compatibility from the Linux records.

## 1. Install a compatible stack and record it

Use Intel's [Linux GPU driver documentation](https://dgpu-docs.intel.com/driver/client/overview.html) for your distribution and [PyTorch's XPU setup guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) for a supported wheel. Install into a separate virtual environment. Prefer a coherent stack over copying driver packages from a different distro; the [upstream tracker](upstream.md) gives a concrete example of a version change that broke collectives on one host.

Capture the actual versions rather than just saying "latest":

```bash
uname -r
lspci -nnk | grep -A3 -Ei 'VGA|3D controller|Display controller'
ls -l /dev/dri/renderD*
python -m pip show torch
python -m pip list | grep -Ei 'torch|oneapi|oneccl|triton|intel' || true
```

Record BIOS/firmware, compute-runtime and Level Zero loader versions with your distro's package manager, that the render devices are accessible to your user, the card count and SKU, and whether any of the training GPUs is also driving a display. Save that report with your run; redact host-specific names and serials before sharing.

## 2. Run a small, no-download training smoke

In the environment with a PyTorch XPU wheel, this checks device enumeration, eager BF16 autocast, a backward pass, and a real optimizer step. It is not a throughput benchmark and does not test compilation, checkpoint compatibility, or collectives.

```python
import torch

assert torch.xpu.is_available(), "No XPU devices visible to this PyTorch environment"
print("torch:", torch.__version__, "xpu devices:", torch.xpu.device_count())
for i in range(torch.xpu.device_count()):
    print(i, torch.xpu.get_device_name(i))

device = torch.device("xpu:0")
layer = torch.nn.Linear(128, 128).to(device)
optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
x = torch.randn(32, 128, device=device)
before = layer.weight.detach().clone()

optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
    y = layer(x)
loss = y.float().square().mean()
loss.backward()
optimizer.step()
torch.xpu.synchronize(device)
assert torch.isfinite(loss).item()
assert not torch.equal(before, layer.weight)
print(f"PASS: {y.dtype}, loss = {loss.item():.6f}, weights updated")
```

If the smoke fails, resolve single-device problems first. If eager passes and compiled execution fails, keep a bounded eager baseline and isolate the compile change. Do not jump from device enumeration straight to a long job.

## 3. Run a published model recipe

[TinyStories 58.9M](https://kybern.dev/models/tinystories-training/#build-it-yourself) has a complete recipe including dataset lock, snapshot, tokenizer, and training config. The [Workshop snapshot](https://github.com/supernovae/kybern-workshop/tree/866a00cd94cb2031b92763a032988b6c4fa24dfb/experiments/tinystories) pins those declarations. The published experiment ran on Model Lab `827a4ef8`; the linked instructions are the maintained starting point. Plan for roughly 24 GB of free disk for the full rebuild and a real data download.

After [installing Model Lab](https://github.com/supernovae/model-lab) and registering the local XPU runtime profile, use a writable copy of the recipe. Replace `b70-xpu` with your registered runtime ID. For one-card training, remove secondary device indices from the copied config, per the recipe.

```bash
klab config validate tokenizer.yaml --kind tokenizer
klab inspect base.yaml
klab data lock source.yaml --output source.lock.json
klab data snapshot source.lock.json --output snapshot
klab tokenizer train tokenizer.yaml
klab data prepare base.yaml
klab train base.yaml --runtime b70-xpu --run-id tinystories-base --require-prepared
```

The last command is the full run; for a first accelerator check use a bounded smoke or stop at an early checkpoint supported by your installed CLI. Validate output, then verify a checkpoint and test a bounded resume before treating the setup as ready. CPU-only readers can do the [small companion recipe](https://kybern.dev/models/tinystories-training/#the-same-question-on-a-cpu).

## 4. Scale a single variable at a time

1. Run each card individually. Compare known-good input, loss and throughput, not GPU names alone.
2. Keep model, tokens per optimizer update and candidate data fixed for the first rank-count comparison. Check that every rank sees the intended device.
3. Test the communication backend and representative message sizes separately before a multi-rank model run; do this on an idle machine and bound the timeout. Follow the [upstream tracker](upstream.md) if a collective stops progressing.
4. Check restart behavior, then measure a steady window and a separate end-to-end window. A display-attached card can slow down the whole synchronized step.
5. For ablations or sweeps that fit on one card, compare independent jobs per GPU with sharding one job. Record which one you measured.

See [how to compare and report results](benchmarks.md).
