# Four Arc Pro B70s: DarkMatter Gate 1 at 300M targets

A bounded workstation run, not pretraining to convergence or a size-matched
dense-versus-sparse verdict. These are first-party local measurements
backfilled from verified Model Lab checkpoints and saved progress counters
on December 4, 2026. The three runs each finished 2,290 optimizer steps and
300,154,880 supervised targets. The base prepared training and validation
artifact hashes matched. The full A4 recipe additionally uses routing; a
matching base artifact does not imply identical effective training choices.

| Run | Applied targets / update time | Applied targets / recorded wall time | Final validation loss |
| --- | ---: | ---: | ---: |
| A0 dense (matched-FLOP design baseline) | 75,566 tok/s | 73,508 tok/s | 5.6336 nats |
| A2 hybrid fast weights | 42,882 tok/s | 39,591 tok/s | 5.3977 nats |
| A4 DarkMatter full | 42,854 tok/s | 38,327 tok/s | 4.8497 nats |

The dense baseline processed more tokens per second. The hybrid runs ended at
lower validation loss on this fixed target budget. Those are distinct outcomes:
the run does not establish which recipe wins at equal elapsed time, a fixed
quality target, or on held-out capability. Final validation loss is not a measure
of exact recall, transfer, or useful model quality on its own. A2 versus A4 is a
configuration comparison, not an isolated attribution to any single component.

## Verified runtime settings

All three saved manifests report Linux kernel 7.3.0-11-generic,
PyTorch 2.15.0+xpu, four ranks with ZeRO-2, compiled blocks and FlexAttention,
BF16 stochastic rounding for master weights, sequence length 4,096, microbatch
1 and accumulation 32. The run records did not expose an exact Lab Git commit;
the linked declarations are analogous rather than an exact source pin.

## Read and reproduce appropriately

- [Open ablation declarations](https://github.com/supernovae/kybern-workshop/tree/main/experiments/darkmatter/ablations)
  are the starting point for analogous experiments.
- [Model Lab](https://github.com/supernovae/model-lab) owns the training runtime,
  checkpoint inspection, and verification. Keep the driver and framework pins,
  topology, global batch, precision, and validation data fixed.
- Use total processed targets divided by the clearly named cumulative timer;
  don't compare this calculation with the dashboard's instantaneous rate.
  Recorded wall time is the runtime's timer, not time from building the
  software or downloading data.
- The [aggregate receipt](../benchmarks/darkmatter-gate1-300m-quad-b70.json)
  records both types of timing and final loss. Original inputs, weight files,
  internal identifiers, and logs are not part of this backfill, so it is not a
  byte-for-byte public reproduction.
