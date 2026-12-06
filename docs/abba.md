# Compare matched training windows (ABBA)

Time four independent repeats in **stock, candidate, candidate, stock** order
from the same initial state and input stream. Follow the [optimization skill](../skills/intel-arc-training/SKILL.md)
to collect timings. This analyzer accepts observations from any engine. It
does not run training, extract timings from arbitrary logs, or authenticate the
reported synchronization. Do not mix operator-only timings or compile warmup
into the training window.

Save a JSON object with `schema_version: 1`, a nonempty `change` naming the one
variable, a predeclared nonnegative `max_eval_loss_regression` (nats per
target), and exactly four `trials`. Each trial has this shape:

```json
{
  "arm": "stock",
  "run_id": "stock-1",
  "variant": "baseline config and code digest",
  "pins": {
    "stack": "runtime, driver, compiler and build settings",
    "topology": "device/rank mapping, placement and power limits",
    "initial_state": "model, optimizer and RNG state digests",
    "batch_stream": "prepared batch order and mask digest",
    "tokenizer": "tokenizer digest",
    "workload": "unchanged model shape, precision, optimizer and batch knobs",
    "scope": "same update interval and timing boundaries",
    "eval_protocol": "same held-out next-token probe digest"
  },
  "all_ranks_synchronized": true,
  "window": {"updates": 8, "input_positions": 1048576, "applied_targets": 1000000, "elapsed_s": 20.0},
  "outside_window_s": {"startup": 2.0, "compile_warmup": 12.0, "evaluation": 1.0, "checkpoint": null},
  "eval_loss": 5.0
}
```

Use actual IDs/digests, not these placeholders. The `workload` pin lists only
unchanged knobs: for a precision A/B, record the changed precision in each
`variant`. The baseline pair must name one identical variant and the candidate
pair must name a different identical variant. Use `null` for an unmeasured
outside-window phase and `0` only if it was measured as zero or absent.
Evaluate the same holdout at the end of each measured segment. Keep task
accuracy, resume, allocator peaks and compiler artifacts alongside the receipt;
a loss check alone does not validate those.

```sh
python3 tools/abba.py /path/to/abba-observations.json
```

Output preserves the four samples, per-arm median applied targets/s, the median
speed ratio, first-to-last stock drift, and each adjacent stock/candidate
validation-loss delta. The exit status is `0` for comparable input within the
declared loss limit, `1` for invalid/unmatched input, and `2` for measured loss
regression beyond the limit (the timings still print). Small changes close to
stock drift need more independent repetitions. This is not a significance test,
a reproduction of a model result, or the public catalog format managed by
[`receipt.py`](../tools/receipt.py).
