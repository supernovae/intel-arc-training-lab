#!/usr/bin/env python3
"""Measure already-installed XPU low-precision GEMMs; not a training benchmark."""

import argparse
import json
import statistics
import time


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Visible XPU index.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--reverse", action="store_true", help="Try formats in reverse order.")
    parser.add_argument("--shape", type=int, nargs=3, action="append",
                        metavar=("M", "K", "N"), help="Repeat for multiple shapes.")
    args = parser.parse_args()
    args.shape = args.shape or [(256, 1024, 1024), (4096, 1024, 2752)]
    if args.device < 0 or args.warmup < 1 or args.samples < 3:
        parser.error("require device >= 0, warmup >= 1, samples >= 3")
    if any(min(s) < 32 or any(x % 32 for x in s) for s in args.shape):
        parser.error("all dimensions must be positive multiples of 32")
    return args


def main():
    args = parse_args()
    import torch
    import torch.nn.functional as F

    if not torch.xpu.is_available() or args.device >= torch.xpu.device_count():
        raise SystemExit("Requested XPU is unavailable; no CPU/GPU fallback.")
    device = torch.device("xpu", args.device)
    torch.xpu.set_device(device)
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(821)
    print(json.dumps({"torch": torch.__version__, "torch_git": torch.version.git_version,
                      "device": str(torch.xpu.get_device_properties(device)),
                      "seed": 821, "reverse": args.reverse, "scope": "forward GEMM only"}),
          flush=True)

    def quantize(x, mode):
        v = x.float()
        if mode == "int8":
            s = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127
            return (v / s).round().clamp(-127, 127).to(torch.int8), s
        if mode == "fp8":
            s = (v.abs().max().clamp_min(1e-6) / 448).reshape(1)
        else:
            v = v.unflatten(1, (-1, 32))
            s = torch.pow(2, torch.ceil(torch.log2(v.abs().amax(-1).clamp_min(1e-6) / 448)))
            return ((v / s.unsqueeze(-1)).clamp(-448, 448).flatten(1).to(torch.float8_e4m3fn),
                    s.to(torch.float8_e8m0fnu))
        return (v / s).clamp(-448, 448).to(torch.float8_e4m3fn), s

    def unpack(x, s, mode):
        if mode != "mxfp8":
            return x.float() * s.float()
        return (x.float().unflatten(1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(1)

    def mm(q, r, mode):
        aq, sa = q
        wq, sw = r
        if mode == "int8":
            return (torch._int_mm(aq, wq.T).float() * sa * sw.T).to(torch.bfloat16)
        if mode == "fp8":
            return torch._scaled_mm(aq, wq.T, sa, sw, out_dtype=torch.bfloat16)
        recipe = F.ScalingType.BlockWise1x32
        return F.scaled_mm(aq, wq.T, sa, recipe, sw, recipe, output_dtype=torch.bfloat16)

    def bench(fn):
        for _ in range(args.warmup):
            fn()
        samples = []
        for _ in range(args.samples):
            torch.xpu.synchronize(device)
            start = time.perf_counter()
            y = fn()
            torch.xpu.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000)
        return y, {"median_ms": statistics.median(samples), "samples_ms": samples}

    def relative_l2(actual, expected):
        actual, expected = actual.float(), expected.float()
        value = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
        return value if torch.isfinite(actual).all().item() else None

    for m, k, n in args.shape:
        a = torch.randn((m, k), generator=rng).to(device, torch.bfloat16)
        w = torch.randn((n, k), generator=rng).to(device, torch.bfloat16)
        shape = [m, k, n]
        ref, base = bench(lambda: a @ w.T)
        print(json.dumps({"shape": shape, "mode": "bf16", **base}), flush=True)
        modes = ("fp8", "mxfp8", "int8")
        for mode in (reversed(modes) if args.reverse else modes):
            row = {"shape": shape, "mode": mode}
            try:
                qa, qw = quantize(a, mode), quantize(w, mode)
                y, prepacked = bench(lambda: mm(qa, qw, mode))
                _, full = bench(lambda: mm(quantize(a, mode), quantize(w, mode), mode))
                u = unpack(*qa, mode).cpu()
                v = unpack(*qw, mode).cpu()
                oracle = (u @ v.T).to(device, torch.bfloat16)
                row.update(prepacked=prepacked, cast_both_and_matmul=full,
                           relative_l2_same_pack=relative_l2(y, oracle),
                           relative_l2_vs_bf16=relative_l2(y, ref))
                if mode != "int8":
                    try:
                        operand = qa[0].detach().requires_grad_()
                        torch.autograd.grad(mm((operand, qa[1]), qw, mode).float().sum(), operand)
                        row["direct_lhs_autograd"] = "returned"
                    except (RuntimeError, NotImplementedError) as error:
                        row["direct_lhs_autograd"] = str(error).splitlines()[0]
                else:
                    row["direct_lhs_autograd"] = "integer payload; not applicable"
            except (RuntimeError, AttributeError, TypeError, NotImplementedError, ValueError) as error:
                row["unavailable"] = f"{type(error).__name__}: {str(error).splitlines()[0]}"
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
