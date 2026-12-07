# DarkMatter A2 on four Arc Pro B70s: tuning matrix

Updated 2026-12-07. This page tracks **hardware/runtime decisions** for the A2 pilot. Use the [experiment catalog](studies.md) and [Workshop DarkMatter program](https://github.com/supernovae/kybern-workshop/tree/main/experiments/darkmatter) for model and capability evidence. A candidate here is not a shipped training default.

## Baseline to beat

Four B70s on a Threadripper PRO 9965WX, DDR5 host memory and local NVMe; looped DarkMatter A2 hybrid fast weights, ZeRO-2, BF16, 4,096-token sequences and 131,072 applied targets per optimizer update. The latest exact-attention comparison held fused output-head cross-entropy and batched Engram write-behind fixed in both arms. It used an experimental checkout, not a stock Model Lab release. Each arm completed 64 updates (8,388,608 targets) with six authenticated Engram checkpoints per arm.

| Exact attention backend | Steps 6–64, applied targets/s | CLI wall, seconds | Final validation loss | Peak reserved per card |
| --- | ---: | ---: | ---: | ---: |
| Native global path | 44,398 | 242.85 | 7.28031 | 5.43 GiB |
| Packed full-context FlexAttention | 49,274 | 222.96 | 7.27484 | 5.43 GiB |

Warm rates use total targets divided by summed step time, not a mean of per-step rates. CLI wall includes startup, evaluation and checkpointing. These are matched runtime measurements, not evidence of better model quality, 32K training, or MaxMem throughput. This was a warm compile-cache comparison; an earlier cold 20-step Flex run took 414 seconds versus 97 seconds native. Report cold compile cost separately.

## Decision matrix

| ID | Question / change | Evidence and decision | Next discriminating check |
| --- | --- | --- | --- |
| B70-01 | Can fused output-head cross-entropy recover throughput and VRAM? | **Keep for the pilot.** Approximately 39k → 45k warm targets/s, 8–11% inclusive gain across run orders and ~8.1 → 5.4 GiB reserved in the original comparison. | Keep fixed in later trials; verify parity and headroom again before promoting a new shape. |
| B70-02 | Can batched Engram writes remove the recurring post-flush stall? | **Resolved for the tested 4K bank.** Same four-update cadence, exact nonzero write fixture, and +6.6–7.2% inclusive throughput across the original two orders. The old ~1.2 s penalty did not recur in nine eligible cycles per arm in the 64-step pair; post-flush medians were still ~50–60 ms above ordinary steps. | Keep the writer as the pilot baseline. Separate checkpoint tails from physical cold reads before testing a much larger bank. |
| B70-03 | Does grouping local attention tiles improve training speed? | **Park at 4K.** Operator gains did not transfer reliably to whole updates. | Reopen only on a shape where the trace shows material local-attention time. |
| B70-04 | Can exact global attention run faster without changing visibility? | **Leading 4K pilot candidate.** 44.4k → 49.3k warmed targets/s, +8.9% inclusive throughput in the 64-step reverse-order pair. No sampled VRAM expansion. | Validate on a representative target shape; log compilation, p95 update time and slowest rank separately. |
| B70-05 | Does a 512-token window on the middle reused-K/V pass help? | **Keep full attention as the 4K baseline; track the window.** One B70: 9.26 → 7.07 ms for the three-pass attention forward/backward, with the same peak allocation and checked masked-reference gradients. Four B70s: first pair 48.53k full vs. 48.42k windowed on steps 7–20; 103.65 s vs. 275.79 s inclusive with cold sparse compilation. Warm-cache reverse pair: 48.66k vs. 49.82k (+2.4%) on the same step window and 92.71 s vs. 91.75 s inclusive (+1.1% throughput). All four arms finished 2,621,440 targets and authenticated two Engram checkpoints each. The warm pair reserved 5.43 GiB per card in both modes. This was one pair per run order; the warm gain has not been replicated across orders and the short trial cannot establish quality. | Qualify sparse at longer lengths on both throughput and held-out retrieval before changing the default mask. Outer passes stay global, so the middle window does not eliminate full-history K/V storage. |
| B70-06 | Can the loop deliver a smaller persistent serving KV cache? | **Design opportunity, not enabled.** A2's four physical blocks across three passes reuse four full-history K/V banks rather than twelve independent banks. The current looped serving path recomputes the live prefix instead of maintaining that persistent cache. Windowing the middle pass does not remove the full banks needed by the outer passes. | Build a persistent shared bank plus bounded local state; verify prefill and incremental logits against recomputation, then measure bytes/sequence and decode rate. |
| B70-07 | What stalls remain at the actual bank size? | **Open.** Checkpoint-associated tails remained; the bounded A2 runs did not establish cold-read behavior at MaxMem size. More RAM, I/O bypass or collective tuning is not yet justified by this result. | Attribute p95/p99 latency to checkpoint I/O, real cold reads, host/rank skew or device work. Use nonzero extents and device-read counters to verify the cold test. Try pinned compact transfers, bounded lookahead or cache sizing only against the measured bottleneck. |

## Checkpoint cadence screen

One warm-cache pair, 64 updates per arm, with the full-context Flex path and the same 0.5 GiB Engram cache, model, seed, prepared data, and optimizer. The 24-step arm ran first. Checkpoint manifests were verified at every periodic save and at step 64 in both arms.

| Checkpoint interval | Steps 6–64, targets/s | End-to-end seconds | Warm step p95 | Verified saves after step 0 |
| --- | ---: | ---: | ---: | ---: |
| 12 steps | 48,029 | 229.14 | 2.896 s | 6 |
| 24 steps | 49,163 | 221.10 | 2.753 s | 3 |

The 24-step arm improved inclusive throughput by 3.6% and reduced recorded checkpoint time from 14.68 s to 8.20 s. Both ended at validation loss 7.27484 and 5.43 GiB peak reserved in the sampled steps; validation agreement does not establish byte-identical training state. This trims save overhead but doubles the gap between periodic recovery points. The reverse order reproduced the direction: 48,454 → 49,007 warm targets/s, 228.19 → 222.06 seconds end to end (+2.8% throughput), and 2.867 → 2.791 seconds warm p95. Recorded checkpoint time fell from 14.66 s to 8.21 s. Treat wider spacing as an operational tradeoff, not a default or a fix for the pause itself. Both 0.5 GiB arms logged zero forward reads of initialized Engram rows in the measured step window, so these results do not characterize a bank that spills to storage.

In a trace-only follow-up, periodic saves at steps 24 and 48 spent 1.86–1.91 s synchronously staging Engram before background serialization began. Aligned row reads and gather accounted for 1.65–1.72 s of that stage; packing/writing/hashing took 0.15–0.18 s and payload flush/sync 0.02–0.03 s. Export and host detach were separate (0.22–0.23 s combined), and the background save itself took 1.89–1.96 s. These spans are not additive to wall time when they overlap other work. Optimize the synchronous snapshot read first if keeping the tighter recovery interval matters.

## Forced cold-cache readout

Compared with the 0.5 GiB, 12-step checkpoint control, a 0.125 GiB cache made the same A2 footprint spill. Both arms applied 8,388,608 targets, authenticated six saved Engram snapshots after step 0, and ended at validation loss 7.27484. The small cache also disables the fully resident write-behind path; this is a capacity stress test, not a read-only A/B or a MaxMem forecast.

- Warm rate fell from 48,029 to 6,920 targets/s; warm step p95 rose from 2.90 to 20.51 s; total run wall rose from 229.14 to 1,235.84 s.
- Median Engram prefetch grew from 0.041 to 15.55 s/update, while the measured sparse optimizer went from 0.37 to 0.92 s/update. Forward weight and accumulator reads submitted 118.2 GiB in steps 6–64 on the direct-I/O path versus zero in the control. Sampled whole-device reads rose from 4.74 to 153.99 GiB; those counters also include other I/O and are not a per-phase attribution.

Prioritize avoiding repeated aligned reads without changing table values, update visibility, or cache replacement semantics. An I/O backend change is worthwhile only if it reduces measured prefetch time and improves whole-run throughput.

A 12-update follow-up changed only the CPU gather inside each aligned read. The direct-I/O fixture matched reference bytes and call counts, but training did not accelerate: 6,924 → 6,863 warm targets/s (steps 6–12), and 230.48 → 230.19 s inclusive. Both arms applied 1,572,864 targets, ended at validation loss 10.84489, and authenticated the step-12 Engram snapshot. Park standalone vectorization; it does not eliminate disk requests.

### Same-update block buffer

A first matched 12-update pair kept the 0.125 GiB row cache and write path fixed. The candidate retained up to 40 MiB of 64 KiB blocks in host RAM during forward staging only, invalidating cached data on completed writes. Warm throughput improved from **7,012 to 16,207 targets/s** and median prefetch from **15.37 to 4.54 s**. End-to-end wall was 230.74 versus 136.35 s. Both arms completed 1,572,864 targets with the same validation loss and byte-identical authenticated step-12 Engram row payloads.

The sampled NVMe issued about 78% fewer read requests but read about 2.7× as many bytes overall. The larger units cut the request overhead at the cost of overfetch; this is not yet a bandwidth win or a production recommendation. The reverse repeat reproduced the gain: 7,016 → 16,056 warm targets/s, 229.42 → 134.12 s inclusive, and 15.14 → 4.65 s median prefetch. The four arm payloads had the same step-12 hash.

At the same 40 MiB retained payload cap, the 16 KiB arm reduced sampled device read bytes from 65.87 to 44.68 GiB, but increased requests from 0.77M to 1.32M. Median prefetch went from 4.76 to 8.21 s, warm throughput from 15,639 to 10,917 targets/s, and inclusive wall from 134.28 to 170.10 s. Both payload hashes matched the earlier pairs. Keep 64 KiB as the stronger **spill-path candidate on this workload**. The better size may differ on a larger bank; requests and bytes are both required in the next scale test. No default or hardware change.

### Future storage path: prior art

[MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV/blob/main/DESIGN.md) is a reference for bounded queue ownership, batched requests, and separate submission/completion, not an Intel XPU dependency. The published transport supports CUDA/Ascend and its SSD target takes exclusive controller ownership. On B70, first test the same pattern with regular files and asynchronous host submission to reusable aligned buffers, against the measured 64 KiB host buffer. Engram address planning is deterministic; training weights and row optimizer state are mutable. Payloads must be versioned or invalidated at the update boundary, and checkpoint publication must still prove durability. Evaluate on the spill path only if it reduces exposed GPU wait end to end; no raw device or extra storage copy is required for that comparison.

## A2 Engram placement screen

The first host-then-device comparison kept 4K A2 geometry, the input stream, 131,072 applied targets/update, and configured sparse Adagrad fixed. Each arm applied 4,194,304 targets and its terminal checkpoint passed file verification. Median of per-step rates over steps 7–32 was **48,552 targets/s** with the tiered host path and **59,763 targets/s** with device lookup (+23.1%); this median differs from the summed-step rate reported for earlier tests. Rank-0 peak reserved in the measured window was 5.43 vs 5.23 GiB. The reverse run (device first) repeated **48,595 host vs 60,026 device** median warm targets/s. Warm p95 was 2.76 vs 2.23 s in reverse order (2.76 vs 2.25 s in the first order). The trainer-reported training phase, including its validation/checkpoint work but excluding CLI setup, went from 118.07 to 89.61 s in the first order and 116.37 to 92.53 s in reverse. Terminal validation repeated exactly within each backend in the printed results, including the gap between backends. Both reverse checkpoints passed file verification. The reverse order confirms a runtime gain, not cross-backend numerical parity or production throughput.

**Do not call this numerical placement parity.** Step-zero validation was 11.97245 vs 11.97457 nats, and step 32 was 9.29881 vs 9.31316. The host initializes rows lazily using a deterministic global-row mapping; device initializes from a seeded normal stream. These are different starting weights even at the same run seed. First establish identical logical row and optimizer-state inputs, then compare first lookup/update, restore and bounded warm-trajectory drift with fast kernels enabled. Keep the current default until qualified.

A tiny CPU differential copied exact BF16 host starts to two device tables, then sent both backends the same gradients with repeated and cancelling row IDs. FP32 Adagrad accumulators and untouched rows matched exactly. Updated BF16 weights matched for the zero-offset stream using the same rounding key. Native host rounding uses unified row IDs and stream zero; device uses local row IDs and a per-table stream ID. With distinct native rounding keys, 42–51 touched BF16 elements differed in the sampled cases (maximum absolute difference 0.00024414). That is an explicit rounding-policy difference in the fixture, not an explanation for the size of the A2 validation gap. This CPU test did not exercise XPU collectives, the full forward, or resume. A cross-backend parity check must bind both initializer and rounding identity, in addition to gradient/optimizer state and an explicit tolerance for fast distributed kernels.

## A2 width screen on the device path

At 4K, with the same memory geometry, data and four B70s, 1,024- and 768-wide arms (339M and 282M stored params) each applied 4,194,304 targets. Both orders verified the final checkpoints. First order: **59.98k → 66.97k** warm targets/s, but 768 cold compilation took 318 s on the first update. Warm reverse: **59.79k → 70.71k** warm targets/s (steps 7–32, total targets / summed step time); warm p95 **2.231 → 1.914 s**, first update **9.08 → 8.50 s**, and whole trainer phase **94.84 → 82.49 s**. Rank-0 peak reserved **5.49 → 4.75 GiB**. Terminal validation in the reverse pair was **9.31316 → 9.77358 nats** on the engineering fixture, still during the original LR warmup. This is a real speed gain and an early fixed-target loss tradeoff, not a production recommendation.

## Decision gates

1. **Near term:** use the exact full-context candidate as the 4K comparison point, not the older native or dense headline. Hold batch size, data order, initialization, kernel settings, and write/checkpoint cadence fixed. Report both warm and inclusive rates, ordinary vs. post-flush vs. checkpoint steps, and per-card memory headroom. Avoid using a short sample of allocator readings as a capacity guarantee.
2. **Long-context quality:** score the same held-out examples in **full-trained/full**, **full-trained/window**, and **window-trained/window** modes. Use a common capable parent and equal continuation budgets. Include counterfactual value bindings just inside/outside the proposed window (511/512 tokens) and at longer distances. If the full/full positive control misses the task, the result cannot rank retained capability.
3. **Before a larger run:** verify checkpoint/resume, measured VRAM headroom, cold reads against initialized bank extents, and held-out quality on the intended workload. The 4K A2 result alone does not authorize a 32K or production-size run. Keep rejected tests here so they are not repeated without a new hypothesis.
