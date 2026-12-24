"""按最终 ADM、全部实际采样和独立渲染核对联合规划。输入为 joint_response.py 的工作目录。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from joint_response import output_chunks, payload, pipe_pcm, save, signed
from dynamic_coverage import instant_bounds
from response_solver import CONTROL, Interpolation, pairs_for

PCM_SCALE = 1 << 23
SAMPLE_RATE = 48_000


def float_wave(path):
    with path.open("rb") as f:
        header = f.read(12)
        if header[:4] not in (b"RIFF", b"RF64", b"BW64") or header[8:] != b"WAVE":
            raise ValueError("expected WAVE")
        extended = None
        while head := f.read(8):
            tag, size = struct.unpack("<4sI", head)
            at = f.tell()
            if tag == b"ds64":
                _, extended = struct.unpack("<QQ", f.read(16))
            if size == 0xFFFFFFFF:
                if tag != b"data" or extended is None:
                    raise ValueError("unsupported extended size")
                size = extended
            if tag == b"fmt ":
                fmt = f.read(size)
                code, ch, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
                if code == 65534:
                    code = struct.unpack_from("<H", fmt, 24)[0]
            if tag == b"data":
                if (code, bits, rate, align) != (3, 32, SAMPLE_RATE, 4 * ch) or size % align:
                    raise ValueError("validation requires float32/48 kHz PCM")
                return np.memmap(path, mode="r", offset=at, dtype="<f4", shape=(size // align, ch))
            f.seek(at + size + size % 2)
    raise ValueError("missing PCM")


def dot_rows(a, b):
    return np.einsum("ij,ij->i", a, b)


def polynomial(g, dg, h, dh, target, dt):
    # 两条时间线各自线性插值，其合成响应在一个控制段内是二次式。
    return g @ h - target, g @ dh + dg @ h - dt, dg @ dh


class Accumulator:
    def __init__(self, n, want_bound):
        self.mass = np.zeros(n)
        self.vector = np.zeros((n, 12))
        self.square = np.zeros(n)
        self.seed_square = np.zeros(n)
        self.want_bound = want_bound
        self.first = np.zeros(12)
        self.second = np.zeros((12, 12))
        self.frozen_ab = np.zeros(2)

    def push(self, moment, fit, seed, target, dt, h, dh):
        m0, m1, m2, m3, m4 = moment
        self.mass += m0
        a, b, c = fit
        self.vector += m0[:, None] * a + m1[:, None] * b + m2[:, None] * c
        for coefs, total in ((fit, self.square), (seed, self.seed_square)):
            a, b, c = coefs
            total += (
                m0 * dot_rows(a, a)
                + 2 * m1 * dot_rows(a, b)
                + m2 * (dot_rows(b, b) + 2 * dot_rows(a, c))
                + 2 * m3 * dot_rows(b, c)
                + m4 * dot_rows(c, c)
            )
        if self.want_bound:
            self.first += m0 @ target + m1 @ dt
            cross = target.T @ (m1[:, None] * dt)
            self.second += target.T @ (m0[:, None] * target) + cross + cross.T + dt.T @ (m2[:, None] * dt)
            # 同一对已优化移动载体上，静止输入全程只用一个发送比例的最优权重。
            d, dd = h[0] - h[1], dh[0] - dh[1]
            v, dv = target[0] - h[1], dt[0] - dh[1]
            self.frozen_ab += [
                m0[0] * (v @ d) + m1[0] * (v @ dd + dv @ d) + m2[0] * (dv @ dd),
                m0[0] * (d @ d) + 2 * m1[0] * (d @ dd) + m2[0] * (dd @ dd),
            ]

    def summary(self, selected):
        mass = self.mass.sum()
        if mass <= 0:
            raise ValueError("no sounding samples in the evaluation window")
        result = {
            "joint_rms": float(np.sqrt(self.square.sum() / mass)),
            "seed_route_only_rms": float(np.sqrt(self.seed_square.sum() / mass)),
            "per_input": {},
        }
        for i in selected:
            if self.mass[i] <= 0:
                continue
            rms2 = self.square[i] / self.mass[i]
            bias = float(np.linalg.norm(self.vector[i] / self.mass[i]))
            result["per_input"][str(i)] = {
                "rms": float(np.sqrt(max(0, rms2))),
                "mean_bias_norm": bias,
                "rms_about_own_mean": float(np.sqrt(max(0, rms2 - bias * bias))),
                "seed_rms": float(np.sqrt(max(0, self.seed_square[i] / self.mass[i]))),
            }
        if self.want_bound:
            covariance = self.second / mass - np.outer(self.first / mass, self.first / mass)
            result["static_pair_affine_lower_rms"] = float(
                np.sqrt(np.maximum(0, np.linalg.eigvalsh(covariance)[:-1]).sum())
            )
            a, b = self.frozen_ab
            result["best_constant_send_to_first_carrier"] = float(np.clip(a / b if b else 0.0, 0, 1))
        return result


def route_audit(plan, indices, interval, src_pcm, out_pcm):
    ts = plan["times"]
    origin = np.flatnonzero(
        (ts[:-2] >= interval[0]) & (ts[2:] < interval[1]) & (ts[2:] - ts[:-2] == 2 * CONTROL)
    )
    ga = Interpolation(plan["knots"], ts[origin]).evaluate(plan["sends"])
    gm = Interpolation(plan["knots"], ts[origin + 1]).evaluate(plan["sends"])
    gb = Interpolation(plan["knots"], ts[origin + 2]).evaluate(plan["sends"])
    ha, hb = plan["observed"][origin], plan["observed"][origin + 2]
    dh = hb - ha
    delta = np.linalg.norm(dh, axis=2)
    tracks = plan["channels"]
    carrier_pcm = np.logical_and.reduce(
        [np.any(out_pcm[ts[origin + j], 10:] != 0, axis=-1) for j in (0, 1, 2)]
    )
    results = {}
    for i in indices:
        channel = tracks[i]
        # 相隔 1024 采样的两端及其中点都带声。份额在这三个节点间线性插值。
        audible = np.logical_and.reduce(
            [
                (plan["energy"][origin + j, i] >= np.minimum(CONTROL, len(src_pcm) - ts[origin + j]) * 1e-6)
                & np.any(src_pcm[ts[origin + j], channel] != 0, axis=-1)
                for j in (0, 1, 2)
            ]
        )
        common = np.minimum(np.minimum(ga[:, i], gm[:, i]), gb[:, i])
        moving = (common >= 0.1) & (delta >= 0.01) & carrier_pcm
        qualified = audible & moving.any(axis=1)
        motion = np.einsum("tk,tkd->td", ga[:, i], dh)
        compensation = np.einsum("tk,tkd->td", gb[:, i] - ga[:, i], hb)
        goal_step = plan["target"][origin + 2, i] - plan["target"][origin, i]
        coarse = plan["coarse_joint"][:, i]
        coarse_a = Interpolation(plan["path_knots"], ts[origin]).evaluate(coarse)
        coarse_b = Interpolation(plan["path_knots"], ts[origin + 2]).evaluate(coarse)
        coarse_delta = np.einsum("tk,tkd->td", coarse_b, hb) - np.einsum("tk,tkd->td", coarse_a, ha)

        def rms(x):
            return float(np.sqrt(np.mean(np.sum(x[qualified] ** 2, axis=1)))) if qualified.any() else None

        floor = None
        if qualified.any():
            # 允许在同一真实下一帧选任意两槽：能否维持原有偏差、同时跟随输入本身的运动？
            wanted = np.einsum("tk,tkd->td", ga[:, i], ha) + goal_step
            next_h = hb[qualified]
            pair, s = pairs_for(next_h, wanted[qualified, None, :])
            a, b = pair[:, 0].T
            row = np.arange(len(a))
            best = next_h[row, b] + s[:, 0, None] * (next_h[row, a] - next_h[row, b])
            floor = float(np.sqrt(np.mean(np.sum((best - wanted[qualified]) ** 2, axis=1))))
        results[str(i)] = dict(
            audible_pairs=int(audible.sum()),
            moving_pairs=int(qualified.sum()),
            split_moving_pairs=int(
                np.sum(qualified & (np.sum((common >= 0.1) & carrier_pcm, axis=1) >= 2))
            ),
            two_moving_pairs=int(np.sum(audible & (moving.sum(axis=1) >= 2))),
            motion_alone_step_rms=rms(motion - goal_step),
            actual_error_step_rms=rms(motion + compensation - goal_step),
            coarse_error_step_same_windows_rms=rms(coarse_delta - goal_step),
            compensation_step_rms=rms(compensation),
            best_two_send_error_step_rms=floor,
        )
    return results


def audit(work, source, selected, renders, *, synthetic, spans, witnesses):
    with np.load(work / "plan.npz") as stored:
        p = dict(stored)
    times, target = p["times"], p["target"]
    mapping = Interpolation(p["knots"], times)
    g, gs = mapping.evaluate(p["sends"]), mapping.evaluate(p["seed_sends"])
    output_gain = p.get("output_gain", np.ones(g.shape[-1]))
    h, hs = p["observed"], p["seed_h"]
    raw, y = payload(source), payload(work / "joint.wav")
    if not len(raw) == len(y) == times[-1] + 1:
        raise ValueError("mismatched frame counts")
    if any(z.shape != (len(raw), 12) for z in renders):
        raise ValueError("wrong full render dimensions")
    acc = {key: Accumulator(g.shape[1], synthetic) for key in spans}
    errors = np.zeros(2)
    mix_energy = {key: np.zeros(2) for key in spans}
    max_lsb = 0.0
    max_slot_lsb = 0.0
    active_outputs = np.zeros(g.shape[-1], dtype=bool)
    for j, (start, stop) in enumerate(zip(times, times[1:])):
        end = stop + int(j == len(times) - 2)
        u = (np.arange(start, end) - start) / (stop - start)
        step = u[:, None]
        raw_part = raw[start:end]
        x = signed(raw_part[:, p["channels"]]) * p["gain"] / PCM_SCALE
        yr = y[start:end]
        active_outputs |= np.any(yr[:, 10:] != 0, axis=(0, 2))
        if not np.array_equal(yr[:, 3], raw_part[:, 3]) or np.any(yr[:, :3]) or np.any(yr[:, 4:10]):
            raise ArithmeticError("bed bypass mismatch")
        stored = signed(yr[:, 10:]).astype(np.float64) / PCM_SCALE
        mixed = stored * output_gain
        expected = x @ g[j] + step * (x @ (g[j + 1] - g[j]))
        max_slot_lsb = max(max_slot_lsb, float(np.max(np.abs(stored - expected / output_gain))) * PCM_SCALE)
        if max_slot_lsb > 0.50001:
            raise ArithmeticError("carrier PCM disagrees with the planned sends")
        max_lsb = max(max_lsb, float(np.max(np.abs(mixed.sum(axis=1) - x.sum(axis=1)))) * PCM_SCALE)
        if max_lsb > np.sum(output_gain) / 2 + 1e-4:
            raise ArithmeticError("mix does not conserve amplitude at S24 precision")
        lfe = signed(raw_part[:, 3]) / PCM_SCALE
        t, dt = target[j], target[j + 1] - target[j]
        c, dc = h[j], h[j + 1] - h[j]
        fit = polynomial(g[j], g[j + 1] - g[j], c, dc, t, dt)
        seed = polynomial(gs[j], gs[j + 1] - gs[j], hs[j], hs[j + 1] - hs[j], t, dt)
        actual = []
        for k, (audio, a, b) in enumerate(((x, t, dt), (mixed, c, dc))):
            predicted = audio @ a + step * (audio @ b)
            predicted[:, 3] += lfe
            # 磁盘多声道掩码将后环绕排在侧环绕之前。
            rendered = renders[k][start:end][:, [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11]].astype(np.float64)
            errors[k] = max(errors[k], np.max(np.abs(rendered - predicted)))
            actual.append(rendered)
        for key, (a, b) in spans.items():
            lo, hi = max(a, start) - start, min(b, end) - start
            if hi <= lo:
                continue
            cut = slice(lo, hi)
            moments = np.polynomial.polynomial.polyvander(u[cut], 4).T @ (x[cut] ** 2)
            acc[key].push(moments, fit, seed, t, dt, c, dc)
            ra, rb = actual[0][cut], actual[1][cut]
            mix_energy[key] += [np.sum((ra - rb) ** 2), np.sum(ra**2)]
    if errors.max() > 3e-6:
        raise ArithmeticError(f"measured transfers do not reconstruct the two full renders: {errors}")
    stats = {key: obj.summary(selected) for key, obj in acc.items()}
    for key, span in spans.items():
        stats[key]["active_transport"] = route_audit(p, selected, span, raw, y)
        e, r = mix_energy[key]
        stats[key]["full_mix_tb_residual_db"] = float(10 * np.log10(e / r)) if e else None
    counts = ((p["sends"][:-1] > 1e-9) | (p["sends"][1:] > 1e-9)).sum(axis=2)
    meta = json.loads((work / "joint.json").read_text())
    pos = np.array(meta["positions"])
    stats["actual_output"] = {
        "positive_sends_max_between_knots": int(counts.max()),
        "nonzero_object_tracks": int(active_outputs.sum()),
        "variable_position_carriers": int(np.any(np.diff(pos, axis=0) != 0, axis=(0, 2)).sum()),
        "minimum_carrier_coordinate_excursion": float(np.min(np.linalg.norm(np.ptp(pos, axis=0), axis=1))),
        "full_render_validation_max_abs": errors.tolist(),
        "max_total_mix_error_s24_lsb": max_lsb,
        "max_slot_quantization_error_s24_lsb": max_slot_lsb,
    }
    if synthetic:
        # 同一移动解上显式计算静止源的最佳恒定份额及其逐采样误差。
        fixed = stats["whole"]["best_constant_send_to_first_carrier"]
        total = 0.0
        for j, (start, stop) in enumerate(zip(times, times[1:])):
            end = stop + int(j == len(times) - 2)
            f = ((np.arange(start, end) - start) / (stop - start))[:, None]
            a = np.array([fixed, 1 - fixed]) @ h[j] - target[j, 0]
            b = np.array([fixed, 1 - fixed]) @ h[j + 1] - target[j + 1, 0]
            x = signed(raw[start:end, p["channels"][0]]) * p["gain"][0] / PCM_SCALE
            total += np.sum((x[:, None] * (a + f * (b - a))) ** 2)
        stats["whole"]["stationary_best_frozen_route_rms"] = float(np.sqrt(total / acc["whole"].mass[0]))
        stats["whole"]["stationary_first_share_range"] = [float(g[:, 0, 0].min()), float(g[:, 0, 0].max())]
    if witnesses:
        stats["point_witnesses"] = {}
        for sample in witnesses:
            at = np.array([sample])
            hc = Interpolation(times, at).evaluate(h)[0]
            tc = Interpolation(times, at).evaluate(target)[0]
            gc = Interpolation(p["knots"], at).evaluate(p["sends"])[0]
            stats["point_witnesses"][str(sample)] = {
                str(i): dict(
                    oracle_linf=instant_bounds(hc, tc[i])["lower"],
                    actual_linf=float(np.max(abs(gc[i] @ hc - tc[i]))),
                    sends=[[int(k), float(gc[i, k])] for k in np.flatnonzero(gc[i] > 1e-9)],
                )
                for i in selected
            }
    return stats


def background_files(io, work, source, temp, selected):
    with np.load(work / "plan.npz") as stored:
        p = dict(stored)
    src, dst = temp / "input-bg.wav", temp / "output-bg.wav"
    shutil.copyfile(source, src)
    raw = payload(source)
    edited = np.memmap(src, mode="r+", dtype=np.uint8, offset=raw.offset, shape=raw.shape)
    physical = p["channels"][selected]
    for start in range(0, len(raw), 8192):
        edited[start : start + 8192, physical, :] = 0
    edited.flush()
    del edited
    mask = np.ones(len(p["channels"]))
    mask[selected] = 0
    pipe_pcm(
        [io, "write", work / "joint.json", dst, source],
        output_chunks(
            raw, p["channels"], p["gain"], p["knots"], p["sends"], mask=mask, output_gain=p.get("output_gain", 1.0)
        ),
    )
    return src, dst


def waveform_scores(reference, candidate, start, end, background=None):
    """同一绝对时间原点的误差。全混与各自伴奏之差也逐块计算。"""
    power = difference = peak = 0.0
    ild = []
    for at in range(start, end, 1024):
        block = slice(at, min(at + 1024, end))
        a = reference[block].astype(np.float64)
        b = candidate[block].astype(np.float64)
        if background is not None:
            a -= background[0][block]
            b -= background[1][block]
        delta = b - a
        power += np.sum(a * a)
        difference += np.sum(delta * delta)
        peak = max(peak, float(np.max(np.abs(delta))))
        if a.shape == (1024, 2):
            er, ec = np.mean(a * a, axis=0), np.mean(b * b, axis=0)
            ild.append(10 * np.log10((ec[0] / ec[1]) / (er[0] / er[1])) if min(*er, *ec) > 1e-6 else np.nan)
    result = {
        "residual_db": float(10 * np.log10(difference / power)) if power and difference else None,
        "max_abs_difference": peak,
    }
    if reference.shape[1] == 2:
        error = np.array(ild)
        voiced = np.isfinite(error)
        both = voiced[1:] & voiced[:-1]
        result["ild_abs_error_p95_db"] = (
            float(np.percentile(abs(error[voiced]), 95)) if voiced.any() else None
        )
        result["ild_error_step_p95_db"] = (
            float(np.percentile(abs(np.diff(error)[both]), 95)) if both.any() else None
        )
    return result


def select_tracks(channels, tracks, *, synthetic):
    """返回要逐轨核对的输入下标，以及在全混中隔离的输入组。"""
    if tracks is None:
        return list(range(len(channels))), [0] if synthetic else []
    indices = {int(channel) + 1: i for i, channel in enumerate(channels)}
    if not tracks or len(set(tracks)) != len(tracks):
        raise ValueError("--tracks requires distinct physical track numbers")
    for track in tracks:
        if track not in indices:
            raise ValueError(f"physical track {track} is not a full-band input in this plan")
    selected = [indices[track] for track in tracks]
    return selected, selected


def evaluation_spans(frames, window_seconds, witnesses):
    """把可选的整秒窗口转换为左闭右开的采样区间，所有渲染共用。"""
    spans = {"whole": (0, frames)}
    if window_seconds is not None:
        start, stop = window_seconds
        if not 0 <= start < stop or stop * SAMPLE_RATE > frames:
            raise ValueError("--window-seconds must be a nonempty interval within the input")
        spans[f"{start}_to_{stop}s"] = (start * SAMPLE_RATE, stop * SAMPLE_RATE)
    if any(not 0 <= sample < frames for sample in witnesses):
        raise ValueError("--witness-samples must be zero-based sample positions within the input")
    return spans


def run(args):
    work = args.work.resolve()
    source = args.source.resolve(strict=True) if args.source else work / "source.wav"
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != json.loads((work / "fit.json").read_text())["source_sha256"]:
        raise ValueError("the evaluation input differs from the planned master")
    with np.load(work / "plan.npz") as plan:
        channels = plan["channels"]
    synthetic = args.source is None
    selected, group = select_tracks(channels, args.tracks, synthetic=synthetic)
    frames = len(payload(source))
    spans = evaluation_spans(frames, args.window_seconds, args.witness_samples)
    probe = args.tools.resolve() / "point_transfer"
    io = args.tools.resolve() / "response_io"
    with TemporaryDirectory(dir=work) as folder:
        temp = Path(folder)
        bg_in, bg_out = background_files(io, work, source, temp, group) if group else (None, None)
        renderers = {"tb": lambda src, dst: [probe, "--render", src, dst]}
        if args.apple:
            renderers["binaural"] = lambda src, dst: [
                args.apple,
                "render",
                "-i",
                src,
                "-o",
                dst,
                "--renderer",
                "apple",
                "--output-layout",
                "binaural",
                "--apple-spatial-preset",
                "headphone-default",
                "--no-peak-limit",
            ]
        ctx = {}
        for name, command in renderers.items():
            full, muted = [], []
            for label, src, bg in [("input", source, bg_in), ("output", work / "joint.wav", bg_out)]:
                path = temp / (label + "-full-" + name + ".wav")
                subprocess.run(command(src, path), check=True)
                f = float_wave(path)
                if len(f) != frames:
                    raise ValueError("different render dimensions")
                full.append(f)
                if bg is not None:
                    bg_path = temp / (label + "-bg-" + name + ".wav")
                    subprocess.run(command(bg, bg_path), check=True)
                    background = float_wave(bg_path)
                    if background.shape != f.shape:
                        raise ValueError("different background render dimensions")
                    muted.append(background)
            if name == "tb":
                result = audit(
                    work, source, selected, full, synthetic=synthetic, spans=spans, witnesses=args.witness_samples
                )
            ctx[name] = {
                key: {"full_mix": waveform_scores(*full, *interval)} for key, interval in spans.items()
            }
            if muted:
                for key, interval in spans.items():
                    ctx[name][key]["in_context"] = waveform_scores(*full, *interval, background=muted)
    result["selected_wave_channels_one_based"] = [int(channels[i]) + 1 for i in selected]
    result["in_context_wave_channels_one_based"] = [int(channels[i]) + 1 for i in group]
    result["rendered"] = ctx
    save(work / "check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--tracks", nargs="+", type=int, help="one-based full-band tracks to examine and isolate in context"
    )
    parser.add_argument(
        "--window-seconds", nargs=2, type=int, metavar=("START", "END"), help="also score [START, END) in seconds"
    )
    parser.add_argument(
        "--witness-samples", nargs="+", type=int, default=(), help="zero-based samples for point response bounds"
    )
    parser.add_argument("--apple", type=Path, help="optional mradm for held-out headphone rendering")
    run(parser.parse_args())
