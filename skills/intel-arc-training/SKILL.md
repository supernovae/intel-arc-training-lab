---
name: intel-arc-training
description: Profile, benchmark, and tune PyTorch XPU LLM training on Intel Arc Pro B70 (Battlemage Xe2), including BF16 and experimental low precision, single- and multi-GPU PCIe/XCCL, packed targets, sparse memory, and checkpoint/resume. Use to isolate the exposed training bottleneck and validate improvements with matched runs.
---

# Intel Arc Pro B70 training optimization

Optimize **applied training targets per elapsed second at the required quality**. Report a synchronized steady-update window and the actual time to complete a training segment separately. Do not compare inference decode, prefill, an operator's query positions, or packed input positions to supervised training targets.

## 1. Establish the baseline

- Identify the actual PCI IDs, rank-to-card mapping, per-card memory, driver and runtime versions, compiler flags, runtime cache state, power limits, and display/other GPU work. Check PCIe link and collectives **under load**. Four B70s have separate memory pools; a peer-access flag does not measure the real transport.
- Pin code and patch, prepared token stream and sample order, tokenizer, effective context and batch, valid target/mask counts, model and initial checkpoint (including optimizer/RNG state), parallel mode, and validation protocol. Treat each changed variable as a hypothesis. For a scaling test, say whether the global batch is fixed or increased.
- Run the [quickstart](../../docs/quickstart.md), then measure an identical checkpoint through startup, compilation/warmup, steady optimizer updates, evaluation, save, and resume. For a throughput probe, synchronize all ranks around a steady window and use one common elapsed interval, not the average of per-rank rates. Count committed supervised targets once across ranks and keep repeated exposures explicit.
- Preserve cold and steady figures. Record the slowest-rank GPU wait and peak allocations, host RSS, durable storage delays, and actual dtype/backend. Don't assume default kernels, collective routes, or low-precision computation were selected.

## 2. Select the smallest test that could change a decision

| Symptom | Measure first | One candidate if confirmed |
| --- | --- | --- |
| Repeated small GPU launches | Kernel trace and actual rank-local shapes; compare steady compiled vs eager, keeping compilation separate | Batch equivalent local-attention tiles; verify masking and Q/K/V gradients before full updates |
| Low XMX occupancy or a hot output head | Matmul dtype, dimensions, actual kernel, head forward/backward cost and logits peak | Align one tile dimension on production shapes or compare existing chunked loss to an independently checked fused loss |
| Slow multi-card scaling | Per-rank wait, overlap and collective duration at actual message sizes | Coalesce small collectives or move overlap; compare independent jobs as a separate throughput objective |
| Sparse path stalling | Unique looked-up/dirty rows, cache miss and writeback bytes, time exposed to the GPU | Coalesce or prefetch deterministic Engram addresses; measure dynamic PKM independently |
| Precision experiment | Use the [B70 precision probe](../../docs/b70-precision-lab.md) for a forward sanity check, then prove the real forward and backward kernel/dtype, including casting, scaling and fallback | Scope a single matmul/MLP change against tuned BF16; only expand when it improves useful wall throughput |

Use the [inference lab skill](https://github.com/supernovae/intel-arc-inference-lab/tree/main/skills/intel-arc-inference) for Intel inventory, per-rank traffic/occupancy, and profiling techniques, not its inference throughput or quantized kernel assumptions. For training, count reads **and** writes across forward, backward, optimizer, gradients and synchronization. A faster kernel only matters on the exposed critical path. For example, [Model Lab #870](https://github.com/supernovae/model-lab/issues/870) is a local attention forward/backward experiment, not a whole-update or long-context capability measurement.

For a measured GPU kernel bottleneck, use the optional [X-Forge workflow](../../docs/x-forge.md) for Xe2 tuning. Use the training checks below to decide whether to keep a candidate.

## 3. Verify the win and preserve the evidence

- Run **stock → candidate → candidate → stock** from the same state and data, with separate process starts. Save all samples, failures, baseline drift and compile/cache state. Never edit a running job. When cold starts matter, reproduce them deliberately instead of silently clearing or reusing caches.
- An exact optimization must preserve the relevant training outputs and gradients within declared tolerances. Include a known-bad comparator for a new parity test. For changed arithmetic such as FP8, check finite loss/gradients, overflow or saturation, representative held-out loss and capability, then checkpoint/resume parity against the **same** arithmetic mode. Quantized storage or serving support does not prove low-precision training acceleration.
- Use [the ABBA analyzer](../../docs/abba.md) to reject mismatched windows and summarize all four timings. Update the [benchmark catalog](../../docs/benchmarks.md) only after results are reproducible and sanitized. Do not turn a microbenchmark into a full-run forecast, a single loss reading into a stability claim, or a storage-format label into a hardware claim.

This workflow adapts the measurement method, not the kernels or reported numbers, from the [Intel Arc inference skill](https://github.com/supernovae/intel-arc-inference-lab/tree/main/skills/intel-arc-inference).
