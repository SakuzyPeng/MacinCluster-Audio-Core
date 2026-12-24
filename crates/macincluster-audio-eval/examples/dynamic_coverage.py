"""检验已有动态簇的扬声器响应是否覆盖静止输入。需 NumPy、SciPy、soundfile 和 point_transfer 例程。"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np
import soundfile as sf
from scipy import sparse
from scipy.optimize import linprog


SPEAKERS = ("L", "R", "C", "LFE", "Lss", "Rss", "Lrs", "Rrs", "Ltf", "Rtf", "Ltr", "Rtr")
GAIN_TOLERANCE = 1e-5
FADE_SAMPLES = 1024
LP_OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def measure(probe, master, start, frames, scratch, track=None):
    with tempfile.TemporaryFile(dir=scratch) as stream:
        subprocess.run([probe, master, str(start), str(frames), "1"], stdout=stream, check=True)
        stream.seek(0)
        rows = np.genfromtxt(stream, names=True, dtype=None, encoding="utf-8", delimiter="\t")
    rows = np.atleast_1d(rows)
    rows = rows[rows["kind"] == "object"] if track is None else rows[rows["track"] == track]
    if len(rows) == 0:
        raise ValueError("no matching WAVE tracks")
    tracks = np.unique(rows["track"])
    shape = (frames, len(tracks))
    ids = rows["track"].reshape(shape)
    times = rows["sample"].reshape(shape)
    if not (np.all(ids == tracks) and np.all(times == np.arange(start, start + frames)[:, None])):
        raise ValueError("unexpected transfer matrix timeline or channel order")
    gains = np.stack([rows[s] for s in SPEAKERS], axis=-1).astype(np.float32).astype(np.float64)
    if not np.isfinite(gains).all():
        raise ValueError("nonfinite point response")
    return tracks, gains.reshape(*shape, len(SPEAKERS)), rows["nonzero"].reshape(shape).astype(bool)


def solve(cost, **constraints):
    solution = linprog(cost, method="highs", bounds=(0, None), options=LP_OPTIONS, **constraints)
    if not solution.success:
        raise ValueError(f"linear program did not solve: {solution.message}")
    return solution


def instant_bounds(matrix, target):
    """最小化最大声道误差。用返回的非负份额给上界，独立核对分离超平面给下界。"""
    channels, speakers = matrix.shape
    inequalities = np.column_stack((np.vstack((matrix.T, -matrix.T)), -np.ones(2 * speakers)))
    fit = solve(np.r_[np.zeros(channels), 1.0], A_ub=inequalities, b_ub=np.r_[target, -target],
                A_eq=np.r_[np.ones(channels), 0.0][None, :], b_eq=[1.0])
    weights = fit.x[:-1]
    if abs(weights.sum() - 1) > 1e-8 or weights.min() < -1e-8:
        raise ArithmeticError("invalid primal certificate")
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    upper = float(np.max(np.abs(weights @ matrix - target)))
    dual = fit.ineqlin.marginals
    plane = dual[:speakers] - dual[speakers:]
    norm = np.abs(plane).sum()
    if norm:
        plane /= norm
    lower = max(0.0, float(target @ plane - np.max(matrix @ plane)))
    if not lower - 1e-8 <= upper <= lower + 1e-8:
        raise ArithmeticError("primal solution and separating plane disagree")
    return {"lower": lower, "upper": upper, "separating_plane": plane.tolist()}


def shared_target(matrices, target, knots):
    """各结点复用目标 g，非负份额之和为 1。限制份额逐采样斜率，再最小化 g 的固定偏差。"""
    blocks, channels, speakers = matrices.shape
    weights = blocks * channels
    # 变量依次为各结点份额、共同目标 g 和最大绝对偏差。
    rows = sparse.block_diag([sparse.csc_matrix(np.vstack((h.T, np.ones(channels))))
                              for h in matrices], format="csc")
    common = sparse.csc_matrix(np.vstack((-np.eye(speakers), np.zeros(speakers))))
    equal = sparse.hstack((rows, sparse.vstack([common] * blocks),
                           sparse.csc_matrix((blocks * (speakers+1), 1))), format="csc")
    rhs = np.tile(np.r_[np.zeros(speakers), 1.0], blocks)
    limits = sparse.hstack((sparse.csc_matrix((2*speakers, weights)),
                            sparse.vstack((sparse.eye(speakers), -sparse.eye(speakers))),
                            -np.ones((2*speakers, 1))), format="csc")
    diff = sparse.diags((-np.ones(blocks-1), np.ones(blocks-1)), (0, 1), shape=(blocks-1, blocks))
    slew = sparse.hstack((sparse.kron(diff, sparse.eye(channels)),
                          sparse.csc_matrix(((blocks-1)*channels, speakers+1))))
    per_interval = np.repeat(np.diff(knots) / FADE_SAMPLES, channels)
    fit = solve(np.r_[np.zeros(weights+speakers), 1.0], A_eq=equal, b_eq=rhs,
                A_ub=sparse.vstack((limits, slew, -slew), format="csc"),
                b_ub=np.r_[target, -target, per_interval, per_interval])
    return fit.x[weights:-1], fit.x[:weights].reshape(blocks, channels)


def two_send_bound(matrix, target):
    """枚举单点或任意两点的线段，得到同一时刻只允许两个发送时的误差下界。"""
    if len(matrix) <= 2:
        return instant_bounds(matrix, target)["lower"]
    return min(instant_bounds(matrix[[left, right]], target)["lower"]
               for left, right in combinations(range(len(matrix)), 2))


def continuous_routes(matrix, original, start):
    length, channels, _ = matrix.shape
    frames = np.arange(length)
    boundaries = frames[(frames + start) % 512 == 0]
    for interval in (16, 8, 4, 2, 1):
        knots = np.unique(np.r_[frames[::interval], boundaries, length-1])
        target, endpoints = shared_target(matrix[knots], original, knots)
        routes = np.column_stack([np.interp(frames, knots, endpoints[:, i]) for i in range(channels)])
        if routes.min() < -1e-8 or np.max(np.abs(routes.sum(axis=1)-1)) > 1e-8:
            raise ArithmeticError("invalid convex weights")
        # 清除求解器的舍入误差后，用实际进入量化器的份额重新验算。
        routes = np.maximum(routes, 0)
        routes /= routes.sum(axis=1)[:, None]
        if np.max(np.abs(np.diff(routes, axis=0))) > 1/FADE_SAMPLES + 1e-8:
            raise ArithmeticError("route slope limit exceeded")
        error = np.max(np.abs(np.einsum("tk,tkd->td", routes, matrix)-target))
        if error <= GAIN_TOLERANCE:
            return target, routes, interval, float(error)
    raise ArithmeticError("no continuously routed target passed the samplewise check")


class Payload(NamedTuple):
    offset: int
    size: int
    channels: int
    rate: int
    align: int


def data_chunk(stream, *, write_probe=False):
    kind, _, fmt = struct.unpack("<4sI4s", stream.read(12))
    if kind not in (b"RIFF", b"RF64", b"BW64") or fmt != b"WAVE":
        raise ValueError("expected a cluster_master ADM WAVE")
    data_size = None
    channels = None
    while head := stream.read(8):
        tag, size = struct.unpack("<4sI", head)
        pos = stream.tell()
        if tag == b"ds64":
            _, data_size = struct.unpack("<QQ", stream.read(16))
        elif tag == b"fmt ":
            code, channels, rate, _, align, bits = struct.unpack("<HHIIHH", stream.read(16))
            if write_probe and (code != 1 or bits != 24 or align != 3*channels):
                raise ValueError("probe writing requires standard 24-bit PCM")
        elif tag == b"data":
            size = data_size if size == 0xffffffff else size
            if not channels or size is None or not align or size % align:
                raise ValueError("incomplete WAVE headers")
            return Payload(pos, size, channels, rate, align)
        if size == 0xffffffff:
            raise ValueError("unsupported extended size for non-audio chunk")
        stream.seek(pos + size + size % 2)
    raise ValueError("missing audio payload")


def render_probe(tool, dynamic, tracks, start, routes, expected, scratch):
    """沿用真实母版的元数据与时间原点。仅在检验窗输入幅度 1/4 的探针。"""
    path, out = scratch/"probe.wav", scratch/"rendered.wav"
    amp = 1 << 21
    raw = routes * amp
    quantized = np.floor(raw).astype(np.int32)
    remaining = amp - quantized.sum(axis=1)
    order = np.argsort(-(raw-quantized), axis=1, kind="stable")
    if not np.all((remaining >= 0) & (remaining <= len(tracks))):
        raise ArithmeticError("invalid quantization remainder")
    for n, extra in enumerate(remaining):
        quantized[n, order[n, :extra]] += 1
    if not np.all(quantized.sum(axis=1) == amp):
        raise ArithmeticError("integer shares do not sum to the probe amplitude")
    with dynamic.open("rb") as source, path.open("xb") as dest:
        payload = data_chunk(source, write_probe=True)
        source.seek(0)
        to_copy = payload.offset
        while to_copy:
            chunk = source.read(min(to_copy, 1 << 20))
            if not chunk:
                raise EOFError("incomplete WAVE prefix")
            dest.write(chunk)
            to_copy -= len(chunk)
        source.seek(payload.size, 1)
        dest.seek(payload.size, 1)
        shutil.copyfileobj(source, dest)
        dest.truncate(source.tell())
        if (start+len(routes))*payload.align > payload.size:
            raise ValueError("probe exceeds audio payload")
        dest.seek(payload.offset + start*payload.align)
        pcm = np.zeros((len(routes), payload.channels), dtype="<i4")
        pcm[:, tracks-1] = quantized
        dest.write(pcm.view(np.uint8).reshape(len(routes), payload.channels, 4)[:, :, :3].tobytes())
    subprocess.run([tool, "--render", path, out], check=True)
    with sf.SoundFile(out) as result:
        if (result.channels, result.samplerate, len(result)) != (
            len(SPEAKERS), payload.rate, payload.size // payload.align
        ):
            raise ValueError("unexpected rendered layout or timeline")
        result.seek(start)
        actual = result.read(len(routes), dtype="float64", always_2d=True)
    # WAVE 掩码将后环绕放在侧环绕之前。
    actual = actual[:, [0,1,2,3,6,7,4,5,8,9,10,11]] * 4
    if actual.shape != (len(routes), len(SPEAKERS)) or not np.isfinite(actual).all():
        raise ValueError("incomplete or nonfinite rendered probe")
    error = float(np.max(np.abs(actual - expected)))
    if error > GAIN_TOLERANCE + 2e-6:
        raise ArithmeticError(f"full renderer disagrees with common target: {error:g}")
    return error


def run(args, scratch):
    with args.original.open("rb") as source, args.dynamic.open("rb") as dynamic:
        src, dst = data_chunk(source), data_chunk(dynamic, write_probe=True)
    frames = src.size // src.align
    if (frames, src.rate) != (dst.size // dst.align, dst.rate):
        raise ValueError("input and clustered master must share their sample timeline")
    if not 0 <= args.start < args.start+args.count <= frames or args.count < 2:
        raise ValueError("window must contain at least two samples and fit the timeline")
    _, target_rows, sounding = measure(args.probe, args.original, args.start, args.count, scratch, args.track)
    tracks, matrix, active = measure(args.probe, args.dynamic, args.start, args.count, scratch)
    original = target_rows[0, 0]
    if not np.all(target_rows[:, 0] == original) or not sounding.any():
        raise ValueError("window must contain signal and a constant reference transfer")
    middle = args.count // 2
    bounds = instant_bounds(matrix[middle], original)
    target, routes, step, error = continuous_routes(matrix, original, args.start)
    # 同一组份额若要覆盖整窗，至少要在首、中、尾三处都成立。
    selected = np.unique([0, middle, len(matrix)-1])
    fixed_matrix = matrix[selected].transpose(1, 0, 2).reshape(len(tracks), -1)
    fixed = instant_bounds(fixed_matrix, np.tile(target, len(selected)))
    speaker_step = np.max(np.abs(np.diff(matrix, axis=0)), axis=-1)
    carrying = (np.minimum(routes[:-1], routes[1:]) >= .05) & active[:-1] & active[1:]
    moving = (speaker_step > 1e-6) & carrying & sounding[:-1] & sounding[1:]
    nontrivial = int(np.count_nonzero(moving.any(axis=1)))
    rendered = render_probe(args.probe, args.dynamic, tracks, args.start, routes, target, scratch)
    return dict(sample_rate=src.rate, input_wave_track=args.track, start=args.start, count=args.count,
                object_carriers=len(tracks), witness_sample=args.start+middle, original_target_bounds=bounds,
                speakers=SPEAKERS, original_target=original.tolist(), common_target=target.tolist(),
                fixed_offset_linf=float(np.max(np.abs(target-original))), knot_step=step,
                single_fixed_routing_lower_bound=fixed["lower"],
                single_fixed_routing_witness_samples=(selected+args.start).tolist(),
                two_sends_to_common_target_lower_bound_at_witness=two_send_bound(matrix[middle], target),
                max_weight_step=float(np.max(np.abs(np.diff(routes,axis=0)))),
                max_positive_sends=int((routes>1e-8).sum(axis=1).max()),
                adjacent_samples_using_moving_sounding_carriers=nontrivial,
                max_transfer_variation_from_target=error, max_rendered_error_from_target=rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="compiled point_transfer example")
    parser.add_argument("original", type=Path)
    parser.add_argument("dynamic", type=Path, help="dynamic ADM with unity output gains and a static bed")
    parser.add_argument("track", type=int, help="one-based source WAVE track")
    parser.add_argument("start", type=int, help="first sample")
    parser.add_argument("count", type=int, help="length of the short window")
    args = parser.parse_args()
    args.probe = args.probe.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="dynamic-coverage-") as tmp:
        print(json.dumps(run(args, Path(tmp)), ensure_ascii=False, indent=2, allow_nan=False))
