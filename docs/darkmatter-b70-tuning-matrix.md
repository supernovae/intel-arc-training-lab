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
| B70-05 | Does a 512-token window on the middle reused-K/V pass help? | **Track, don't promote.** One B70: 9.26 → 7.07 ms for the three-pass attention forward/backward, with the same peak allocation and checked masked-reference gradients. Four B70s: first pair 48.53k full vs. 48.42k windowed on steps 7–20; 103.65 s vs. 275.79 s inclusive with cold sparse compilation. Outer passes stayed global. Both finished 2,621,440 targets and authenticated two checkpoints. | Warm reverse-order pair in progress at this snapshot. If still tied, use full attention at 4K; qualify sparse at longer lengths on both throughput and retrieval before changing the training mask. |
| B70-06 | Can the loop deliver a smaller persistent serving KV cache? | **Design opportunity, not enabled.** A2's four physical blocks across three passes reuse four full-history K/V banks rather than twelve independent banks. The current looped serving path recomputes the live prefix instead of maintaining that persistent cache. Windowing the middle pass does not remove the full banks needed by the outer passes. | Build a persistent shared bank plus bounded local state; verify prefill and incremental logits against recomputation, then measure bytes/sequence and decode rate. |
| B70-07 | What stalls remain at the actual bank size? | **Open.** Checkpoint-associated tails remained; the bounded A2 runs did not establish cold-read behavior at MaxMem size. More RAM, I/O bypass or collective tuning is not yet justified by this result. | Attribute p95/p99 latency to checkpoint I/O, real cold reads, host/rank skew or device work. Use nonzero extents and device-read counters to verify the cold test. Try pinned compact transfers, bounded lookahead or cache sizing only against the measured bottleneck. |

## Decision gates

1. **Near term:** use the exact full-context candidate as the 4K comparison point, not the older native or dense headline. Hold batch size, data order, initialization, kernel settings, and write/checkpoint cadence fixed. Report both warm and inclusive rates, ordinary vs. post-flush vs. checkpoint steps, and per-card memory headroom. Avoid using a short sample of allocator readings as a capacity guarantee.
2. **Long-context quality:** score the same held-out examples in **full-trained/full**, **full-trained/window**, and **window-trained/window** modes. Use a common capable parent and equal continuation budgets. Include counterfactual value bindings just inside/outside the proposed window (511/512 tokens) and at longer distances. If the full/full positive control misses the task, the result cannot rank retained capability.
3. **Before a larger run:** verify checkpoint/resume, measured VRAM headroom, cold reads against initialized bank extents, and held-out quality on the intended workload. The 4K A2 result alone does not authorize a 32K or production-size run. Keep rejected tests here so they are not repeated without a new hypothesis.
