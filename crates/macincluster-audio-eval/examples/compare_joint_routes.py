"""在同一批有声输入区间，比较各方案逐输入的 TB 响应误差步长。"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from joint_response import payload, signed, transfer
from response_solver import CONTROL


def compare(args):
    io, probe = (args.tools / name for name in ("response_io", "point_transfer"))
    with args.source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = payload(args.source)
    with np.load(args.joint / "plan.npz") as plan:
        times, channels = plan["knots"], plan["channels"]
        energy, gains = plan["energy"], plan["gain"]
        budget = plan["sends"].shape[-1]
    np.testing.assert_array_equal(times, np.arange(0, len(raw), CONTROL))
    _, target = transfer(probe, args.source, len(raw), channels)
    target = target[:len(times)]
    x = signed(raw[times][:, channels]) * gains
    audible = (x != 0) & (energy >= 1e-6 * np.minimum(CONTROL, len(raw) - times)[:, None])
    audible = audible[:-2] & audible[1:-1] & audible[2:]
    target_step = target[2:] - target[:-2]

    def measure(adm, sends):
        meta = json.loads(subprocess.check_output([io, "describe", adm, str(CONTROL)]))
        if meta["rate"] != 48000 or meta["frames"] != len(raw) or meta["baked_gains"] or meta["reader_losses"]:
            raise ValueError("candidate timeline or gains do not match the comparison")
        output_channels = np.array([t["channel"] for t in meta["tracks"]])
        output_gains = np.array([t["gain"] for t in meta["tracks"]])
        np.testing.assert_array_equal(output_channels, np.arange(10, 10 + budget))
        _, h = transfer(probe, adm, len(raw), output_channels)
        h = h[:len(times)]
        pcm = signed(payload(adm)[times][:, output_channels])
        # 用原输入及份额重建控制点上的物理 PCM，同时检验槽序、增益和过渡时序。
        reconstructed = np.einsum("ti,tik->tk", x, sends) / output_gains
        peak_lsb = float(np.max(np.abs(pcm - reconstructed)))
        if not np.isfinite(peak_lsb) or peak_lsb > 16:
            raise ArithmeticError(f"control-point slot reconstruction differs by {peak_lsb} S24 LSB")
        error = sends @ h - target
        steps = np.sum((error[2:] - error[:-2]) ** 2, axis=-1)
        active = (pcm[:-2] != 0) & (pcm[1:-1] != 0) & (pcm[2:] != 0)
        moving = active & (np.linalg.norm(h[2:] - h[:-2], axis=-1) >= 0.01)
        persistent = (sends[:-2] >= 0.1) & (sends[1:-1] >= 0.1) & (sends[2:] >= 0.1)
        return steps, np.any(persistent & moving[:, None, :], axis=-1), peak_lsb

    encoded = subprocess.check_output([io, "bary-shares", args.source, str(budget), str(CONTROL)])
    bary = np.frombuffer(encoded, dtype="<f8").reshape(len(times), len(channels), budget)
    methods = {"bary": measure(args.bary, bary)}
    for label, work in (("joint", args.joint), ("warm", args.warm)):
        if work is None:
            continue
        fit = json.loads((work / "fit.json").read_text())
        if fit["source_sha256"] != digest or fit["budget"] != budget:
            raise ValueError("a plan uses a different source or budget")
        with np.load(work / "plan.npz") as plan:
            np.testing.assert_array_equal(plan["channels"], channels)
            np.testing.assert_array_equal(plan["knots"], times)
            methods[label] = measure(work / "joint.wav", plan["sends"])
    masks = {
        "all_audible": audible,
        "moving_input": audible & (np.linalg.norm(target_step, axis=-1) >= 0.01),
        "moving_carrier_in_all_methods": audible & np.logical_and.reduce([m[1] for m in methods.values()]),
    }
    rows = {}
    for label, mask in masks.items():
        rows[label] = {
            "input_intervals": int(mask.sum()),
            "error_step_rms": {
                name: float(np.sqrt(np.mean(sq[mask]))) if mask.any() else None
                for name, (sq, _, _) in methods.items()
            },
        }
    return {
        "source_sha256": digest,
        "budget": budget,
        "interval_samples": 2 * CONTROL,
        "groups": rows,
        "max_control_pcm_error_s24_lsb": {name: m[2] for name, m in methods.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tools", "source", "bary", "joint", "warm"):
        parser.add_argument("--" + name, type=Path, required=name != "warm")
    print(json.dumps(compare(parser.parse_args()), allow_nan=False, indent=2))
