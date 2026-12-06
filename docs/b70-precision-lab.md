# B70 precision lab: test the implementation, not the dtype label

## Quick probe, one idle Arc Pro B70

Use the [installed XPU interpreter](quickstart.md), verify board placement and
power/cooling, then run both format orders. The tool does not install anything,
change drivers, use checkpoints, fall back to another device, or start training.

```sh
python tools/xpu_precision_probe.py --device 0 > forward.jsonl
python tools/xpu_precision_probe.py --device 0 --reverse > reverse.jsonl
```

Select the card with your existing affinity settings first. Record the physical
card, power limit, loaded runtimes and measured clock/link state with your
receipt. This probe tests synthetic forward GEMMs only. It times prepacked
operands and packing both operands on each call separately. It retains all
samples and compares output with CPU FP32 accumulation over the same decoded
payload, then separately with unquantized BF16. Reversing format order is a
drift check, not a full [ABBA](abba.md) training run: BF16 still runs first.
Probe execution does not identify the kernel instructions from a trace.

### First measurement (December 6, 2026)

One Arc Pro B70 (0xe223), PyTorch `2.15.0+xpu` at
`d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`, oneAPI Unified Runtime Level
Zero V2, reported driver `1.15.39122`, eager execution. Three warmups and nine
synchronized samples in each order. Shape `M=4096, K=1024, N=2752` is a
synthetic MLP-like projection, not a full update.

| Operands | Prepacked median range (ms) | Pack both + GEMM (ms) | Relative L2 vs BF16 |
| --- | ---: | ---: | ---: |
| BF16 | 0.200–0.201 | n/a | reference |
| E4M3 per tensor | 0.331–0.359 | 0.728–0.735 | 3.78% |
| MXFP8, 32-wide E8M0 scales | 0.418–0.432 | 1.073–1.110 | 3.78% |
| Symmetric row-scaled INT8, INT32 accumulator | 0.861–0.862 | 1.342–1.345 | 1.14% |

All quantized paths agreed with their same-pack FP32 oracle to relative L2
below `3e-5` on these fixtures. Neither raw FP8 operator provided a direct
autograd derivative; this doesn't rule out a custom backward. On the
`256 × 1024 × 1024` fixture, prepacked per-tensor FP8 was slightly faster
than BF16 in the two short runs, but lost once both operands were packed.
INT8 includes a separate rescale/output conversion; this is not an upper bound
for fused INT8. No backward throughput, learning, energy, or training-memory
improvement was measured. Keep BF16 for these measured training shapes.

[PyTorch XPU MX dispatch](https://github.com/pytorch/pytorch/pull/181726) and
[its compiler fallback](https://github.com/pytorch/pytorch/pull/187315)
establish software support, not native MX acceleration on Xe2 or a training
win. [Intel Triton's BMG cast investigation](https://github.com/intel/intel-xpu-backend-for-triton/issues/7195)
is a separate hardware/compiler result.

## Xe2-specific experiments, in order

1. **Recover immediately exposed BF16 work first.** Compare fully synchronized
   optimizer updates with the same precision, shapes, data, and initial state.
   A [Model Lab #870](https://github.com/supernovae/model-lab/issues/870) seam
   experiment (Lab `3d03ed9`, Workshop A2 `3ecab8a`, one B70, BF16) found
   compiled 4K local SDPA forward/backward at **3.86–4.28 → 2.69–3.33 ms** and
   32K at **32.85–38.55 → 22.48–22.80 ms**, both measurement orders. Output
   and Q/K/V gradient checks passed and no graph breaks were recorded.
   At 32K, peak incremental allocation rose from ~1.25 to ~2.16 GiB. The
   experiment excludes global attention, the blend, optimizer, collectives,
   and model quality; it does not qualify 32K training. Next: test 4K end to
   end, and constrain the grouped footprint separately at 32K.
2. **Invent a format only for a measured bottleneck.** If useful bytes are
   stalling on NVMe/PCIe, test tile-aligned cold lookup payloads with one
   scale per block and a BF16 escape for outliers or frequently updated rows.
   Compare with the existing scaled payload layout rather than inventing
   another name for it. Measure physical bytes, cache misses, conversion and
   dirty flush time, and causal recall; preserve state on restart. If XMX
   compute itself is limiting, compare an explicitly fused INT8 projection
   with a BF16 residual for outliers, and keep BF16/FP32 gradients and
   optimizer state initially. These are hypotheses, not implemented formats.
3. **Require training evidence for a precision promotion.** Capture the actual
   forward, activation-gradient, weight-gradient, pack/transpose and
   accumulation kernels. Set numeric tolerances against a same-pack oracle
   and measure divergence against BF16 separately. Then compare time and,
   where available, wall joules to the same held-out loss and capability
   checkpoint, with short/long behavior and restart matched.
