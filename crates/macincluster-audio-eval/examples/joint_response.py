"""响应域联合规划的可复现实验。先运行 cargo build --release --examples（评价工作区）。
python3 joint_response.py --tools <release/examples> --work <新目录> [--source <ADM> --budget N]
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

from dynamic_coverage import data_chunk
from response_solver import (
    Atlas,
    CONTROL,
    JointFit,
    KNOT,
    control_routes,
    pairs_for,
    seed_positions,
    simplex,
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8")


def transfer(probe, path, frames, channels):
    """取每个控制边界及最后一个采样。控制段内部是锁定参考后端的线性增益过渡。"""

    def read(start, count, hop):
        buf = subprocess.check_output([probe, "--gains", path, str(start), str(count), str(hop)])
        if buf[:4] != b"PTG1":
            raise ValueError("expected point_transfer binary response")
        (rows,) = struct.unpack_from("<I", buf, 4)
        ids = np.frombuffer(buf, dtype="<u4", count=rows, offset=8)
        if len(set(ids)) != rows:
            raise ValueError("ambiguous physical track binding")
        order = [list(ids).index(int(c) + 1) for c in channels]
        values = np.frombuffer(buf, dtype="<f4", offset=8 + 4 * rows).reshape(-1, rows, 12)
        if len(values) != (count + hop - 1) // hop or not np.isfinite(values).all():
            raise ValueError("incomplete reference transfer")
        return values[:, order].astype(np.float64)

    times = np.arange(0, frames, CONTROL, dtype=np.int64)
    gains = read(0, frames, CONTROL)
    if times[-1] != frames - 1:
        times = np.r_[times, frames - 1]
        gains = np.concatenate((gains, read(frames - 1, 1, 1)))
    return times, gains


def panning_atlas(io):
    xy = np.r_[-155, np.arange(-150, 151, 10), 155] / 155.0
    axes = (xy, xy, np.arange(0, 76, 5) / 75.0)
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    data = subprocess.check_output([io, "points"], input=coords.astype("<f4").tobytes())
    gains = np.frombuffer(data, dtype="<f4").reshape(*coords.shape[:-1], 12)
    np.testing.assert_allclose(np.linalg.norm(gains, axis=-1), 1.0, atol=2e-6, rtol=0)
    return Atlas(axes, gains)


def payload(path):
    with path.open("rb") as f:
        raw = data_chunk(f, write_probe=True)
    return np.memmap(
        path, mode="r", dtype=np.uint8, offset=raw.offset, shape=(raw.size // raw.align, raw.channels, 3)
    )


def check_bed_order(path, width):
    """原始 S24 旁路和混音以物理轨号工作，核对标准十路床的 CHNA 绑定。"""
    with path.open("rb") as stream:
        stream.read(12)
        extended = None
        while header := stream.read(8):
            tag, size = struct.unpack("<4sI", header)
            start = stream.tell()
            if tag == b"ds64":
                _, extended = struct.unpack("<QQ", stream.read(16))
            if size == 0xFFFFFFFF:
                if tag != b"data" or extended is None:
                    raise ValueError("unsupported extended chunk length")
                size = extended
            if tag == b"chna":
                channels, rows = struct.unpack("<HH", stream.read(4))
                if channels != width or rows != width or size != 4 + 40 * rows:
                    raise ValueError("expected one CHNA binding per physical channel")
                beds = {}
                seen = set()
                for _ in range(rows):
                    physical, _, track, pack = struct.unpack("<H12s14s11sx", stream.read(40))
                    if not 1 <= physical <= width or physical in seen:
                        raise ValueError("invalid CHNA track index")
                    seen.add(physical)
                    if pack.startswith(b"AP_0001"):
                        beds[physical] = track.rstrip(b"\x00").lower()
                expected = {i: f"at_000110{i:02x}_01".encode() for i in range(1, 11)}
                if beds != expected:
                    raise ValueError("trial requires the standard ten bed channels in WAVE order")
                return
            stream.seek(start + size + size % 2)
    raise ValueError("missing CHNA")


def signed(raw):
    a = raw.astype(np.int32)
    bits = a[..., 0] | a[..., 1] << 8 | a[..., 2] << 16
    return (bits ^ 0x800000) - 0x800000


def pack(x):
    scaled = np.rint(x)
    if not np.isfinite(scaled).all() or scaled.min() < -8388608 or scaled.max() > 8388607:
        raise ValueError("effective mix exceeds S24 headroom")
    return scaled.astype("<i4").view(np.uint8).reshape(*x.shape, 4)[..., :3]


def write_master(io, work, name, frames, positions, extents, diffuse, chunks, template=None, gains=None):
    path = work / (name + ".wav")
    description = work / (name + ".json")
    if path.exists() or description.exists():
        raise FileExistsError(name)
    save(
        description,
        dict(
            rate=48000,
            frames=int(frames),
            step=CONTROL,
            positions=positions.tolist(),
            extents=extents.tolist(),
            diffuse=diffuse.tolist(),
            gains=None if gains is None else gains.tolist(),
        ),
    )
    cmd = [io, "write", description, path]
    if template is not None:
        cmd.append(template)
    pipe_pcm(cmd, chunks)
    return path


def pipe_pcm(command, chunks):
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        try:
            for chunk in chunks:
                writer.stdin.write(chunk)
        finally:
            writer.stdin.close()
        if writer.wait():
            raise RuntimeError(f"ADM writer failed with status {writer.returncode}")


def synthetic(io, work):
    frames = 196 * CONTROL + 173  # 末尾特意保留不完整的控制段
    controls = np.arange(0, frames, CONTROL)
    phase = 2 * np.pi * np.clip((controls - 8192) / (frames - 16384), 0.0, 1.0)
    centre = np.array([-0.46, 0.60, 0.38])
    axis = np.column_stack((0.28 * np.cos(phase), 0.09 * np.sin(2 * phase), 0.23 * np.sin(phase)))
    left = centre + (0.90 + 0.25 * np.sin(phase + 0.4))[:, None] * axis
    right = centre - (1.05 + 0.23 * np.cos(2 * phase + 0.5))[:, None] * axis
    positions = np.stack((np.broadcast_to(centre, left.shape), left, right), axis=1)

    def chunks():
        for start in range(0, frames, 4096):
            t = np.arange(start, min(start + 4096, frames))
            signal = 0.15 * np.sin(
                2 * np.pi * t[:, None] * np.array([5, 9, 13]) / CONTROL + [0.13, 0.37, 0.81]
            )
            raw = np.zeros((len(t), 13, 3), dtype=np.uint8)
            raw[:, 10:] = pack(signal * (1 << 23))
            yield raw.tobytes()

    path = write_master(
        io, work, "source", frames, positions, np.zeros_like(positions), np.zeros(3), chunks()
    )
    return path, positions


def mixed_chunks(raw, channels, gains, knots, node_sends, chunk_frames):
    """同一节点矩阵用于整段或任意小片；在相邻整数采样节点之间对幅度份额插值。"""
    k = node_sends.shape[-1]
    for j, at in enumerate(knots):
        end = int(knots[j + 1]) if j + 1 < len(knots) else len(raw)
        left = node_sends[j]
        right = node_sends[min(j + 1, len(knots) - 1)]
        legs = list(zip(*np.nonzero((left != 0) | (right != 0))))
        for first in range(int(at), end, chunk_frames):
            last = min(end, first + chunk_frames)
            x = signed(raw[first:last, channels, :]) * gains
            f = (np.arange(first, last) - at) / (end - at)
            y = np.zeros((last - first, k))
            for i, slot in legs:  # 固定按输入顺序累加，有效增益由绝对采样决定。
                a, b = left[i, slot], right[i, slot]
                y[:, slot] += x[:, i] * (a if a == b else a + f * (b - a))
            yield slice(first, last), y


def compensation_gains(raw, channels, gains, knots, node_sends):
    # 为正负 S24 样本分别检查可表示范围。补偿对每个输出全程恒定。
    scale = np.ones(node_sends.shape[-1])
    for _, y in mixed_chunks(raw, channels, gains, knots, node_sends, 2048):
        scale = np.maximum(scale, np.maximum(y.max(axis=0) / 8388607, -y.min(axis=0) / 8388608))
    return scale


def output_chunks(
    raw, channels, gains, knots, node_sends, *, mask=None, zero=False, chunk_frames=2048, output_gain=1.0
):
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    width = 10 + node_sends.shape[-1]
    if zero:
        for first in range(0, len(raw), chunk_frames):
            yield bytes(min(chunk_frames, len(raw) - first) * width * 3)
        return
    use = gains if mask is None else gains * mask
    for span, y in mixed_chunks(raw, channels, use, knots, node_sends, chunk_frames):
        physical = np.zeros((len(y), width, 3), dtype=np.uint8)
        physical[:, 3] = raw[span, 3]
        physical[:, 10:] = pack(y / output_gain)
        yield physical.tobytes()


def output_shape(mapping, energy, sends, shapes, diffuses):
    # 控制块有效能量乘本控制点的实际份额平方，每块归入最近的位置节点。
    weights = energy[:, :, None] * sends**2
    nearest = np.where(mapping.frac <= 0.5, mapping.left, mapping.right)
    total = np.zeros((mapping.count, sends.shape[-1]))
    sums = np.zeros((*total.shape, 3))
    np.add.at(total, nearest, weights.sum(axis=1))
    np.add.at(sums, nearest, np.einsum("tik,ij->tkj", weights, shapes))
    sizes = np.divide(sums, total[:, :, None], out=np.zeros_like(sums), where=total[:, :, None] > 0)
    # 无贡献的中间节点在相邻有效尺寸间插值，两端保持。全曲选误差最小的可表示二值 diffuse。
    for k in range(sizes.shape[1]):
        active = np.flatnonzero(total[:, k] > 0)
        if len(active):
            for axis in range(3):
                sizes[:, k, axis] = np.interp(np.arange(len(sizes)), active, sizes[active, k, axis])
    diffuse = (np.einsum("tik,i->k", weights, diffuses) > 0.5 * total.sum(axis=0)).astype(float)
    # 锁定的 TB 原生尺寸后端只接受带非零尺寸的 diffuse=1。尺寸可落到点的
    # 载体采用可表示的常值 0；不通过抬高尺寸下限来改变原始空间大小。
    diffuse[~np.all(np.any(sizes > 1e-12, axis=2), axis=0)] = 0.0
    return np.clip(mapping.evaluate(sizes), 0.0, 1.0), diffuse


def shape_errors(energy, sends, sizes, diffuses, input_sizes, input_diffuses):
    """实际控制点上按有效能量与发送份额平方统计属性合并误差。"""
    weight = energy[:, :, None] * sends**2
    total = weight.sum()
    size_error = 0.0
    for axis in range(3):
        delta = sizes[:, None, :, axis] - input_sizes[None, :, None, axis]
        size_error += np.sum(weight * delta**2)
    diffuse_error = np.sum(weight * (diffuses[None, None, :] - input_diffuses[None, :, None]) ** 2)
    return {
        "extent_vector_rms": float(np.sqrt(size_error / total)),
        "diffuse_rms": float(np.sqrt(diffuse_error / total)),
    }


def track_positions(tracks, count):
    timelines = [
        np.broadcast_to(t["position"], (count, 3)) if t["fixed_position"] else t["positions"] for t in tracks
    ]
    positions = np.stack(timelines, axis=1)
    if positions.shape != (count, len(tracks), 3) or not np.isfinite(positions).all():
        raise ValueError("incomplete or nonfinite position timeline")
    return positions


def run(args):
    start = time.perf_counter()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    io = args.tools.resolve() / "response_io"
    probe = args.tools.resolve() / "point_transfer"
    if args.source is None:
        source, source_positions = synthetic(io, work)
    else:
        source = args.source.resolve(strict=True)
        source_positions = None
    meta = json.loads(subprocess.check_output([io, "describe", source, str(CONTROL)]))
    frames = meta["frames"]
    tracks = meta["tracks"]
    k = args.budget if args.budget is not None else (2 if args.source is None else 20)
    if not 2 <= k < len(tracks) or k > 118:
        raise ValueError("budget must be 2..118 and smaller than the full-band input count")
    if (
        meta["rate"] != 48000
        or meta["baked_gains"]
        or meta["reader_losses"]
        or not all(t["fixed_shape"] for t in tracks)
    ):
        raise ValueError("trial requires 48 kHz, native fixed shapes, no baked envelopes or reader losses")
    channels = np.array([t["channel"] for t in tracks])
    gain = np.array([t["gain"] for t in tracks])
    shapes = np.array([t["extent"] for t in tracks])
    diffuses = np.array([t["diffuse"] for t in tracks])
    energy = np.array([t["energy"] for t in tracks]).T
    controls = np.arange(0, frames, CONTROL)
    if len(controls) < 3 or len(energy) != len(controls):
        raise ValueError("insufficient or inconsistent input timeline")
    times, target = transfer(probe, source, frames, channels)
    raw = payload(source)
    check_bed_order(source, raw.shape[1])
    if len(raw) != frames or raw.shape[1] <= max(channels):
        raise ValueError("inconsistent physical PCM")
    knots = np.unique(np.r_[controls[:: KNOT // CONTROL], controls[-1]])
    atlas = panning_atlas(io)
    fit = JointFit(atlas, controls, knots, target[: len(controls)], energy)
    ki = fit.knot_indices
    seed_hash = None
    if args.initial_carriers is not None:
        prior = json.loads(subprocess.check_output([io, "describe", args.initial_carriers, str(CONTROL)]))
        if (
            prior["frames"] != frames or prior["rate"] != meta["rate"] or prior["reader_losses"]
            or [t["channel"] for t in prior["tracks"]] != list(range(10, 10 + k))
        ):
            raise ValueError("initial carriers must match the timeline and the output slots")
        seed = track_positions(prior["tracks"], len(controls))[ki]
        with args.initial_carriers.open("rb") as f:
            seed_hash = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        if source_positions is None:
            source_positions = track_positions(tracks, len(controls))
        radius = KNOT // (2 * CONTROL)
        power = np.stack([energy[max(0, i - radius) : min(len(energy), i + radius)].sum(axis=0) for i in ki])
        seed = seed_positions(source_positions[ki], target[ki], power, k)
    h0 = atlas.at(fit.heard_positions(seed)[ki])
    pairs, s0 = pairs_for(h0, target[ki])
    _, s_seed, fit0 = fit.optimize(seed, pairs, s0, move=False)
    path, s, fit1 = fit.optimize(seed, pairs, s_seed, move=True)
    print(f"joint surrogate objective {fit0['final']:.6g} -> {fit1['final']:.6g}", flush=True)

    # 由真实元数据重新探测同一后端，保留粗节点对照，再在控制点重解两发送。
    def materialize(name, trajectory, s):
        authored = fit.motion.evaluate(trajectory)
        sends = simplex(pairs, s, k)
        skel = write_master(
            io,
            work,
            name + "-probe",
            frames,
            authored,
            np.zeros_like(authored),
            np.zeros(k),
            output_chunks(raw, channels, gain, knots, sends, zero=True),
            source,
        )
        measured_times, h = transfer(probe, skel, frames, np.arange(10, 10 + k))
        np.testing.assert_array_equal(times, measured_times)
        skel.unlink()
        (work / (name + "-probe.json")).unlink()
        _, s, cal = fit.optimize(trajectory, pairs, s, move=False, measured=h[: len(controls)])
        return h, simplex(pairs, s, k), cal

    seed_h, coarse_seed, c0 = materialize("seed", seed, s_seed)
    observed, coarse_joint, c1 = materialize("fit", path, s)
    seed_sends, f0 = control_routes(seed_h[: len(controls)], target[: len(controls)], energy)
    sends, f1 = control_routes(observed[: len(controls)], target[: len(controls)], energy)
    authored = fit.motion.evaluate(path)
    ext, df = output_shape(fit.motion, energy, sends, shapes, diffuses)
    output_gain = compensation_gains(raw, channels, gain, controls, sends) if args.headroom else np.ones(k)
    output = write_master(
        io,
        work,
        "joint",
        frames,
        authored,
        ext,
        df,
        output_chunks(raw, channels, gain, controls, sends, output_gain=output_gain),
        source,
        gains=output_gain,
    )
    _, readback = transfer(probe, output, frames, np.arange(10, 10 + k))
    if np.max(np.abs(readback - observed)) > 2e-6:
        raise ArithmeticError("point response changed when writing final metadata and PCM")
    metadata_check = json.loads(subprocess.check_output([io, "check", work / "joint.json", output]))
    np.savez_compressed(
        work / "plan.npz",
        knots=controls,
        path_knots=knots,
        path=path,
        pairs=pairs,
        sends=sends,
        seed=seed,
        seed_sends=seed_sends,
        coarse_seed=coarse_seed,
        coarse_joint=coarse_joint,
        times=times,
        target=target,
        observed=observed,
        seed_h=seed_h,
        channels=channels,
        gain=gain,
        output_gain=output_gain,
        energy=energy,
    )
    with source.open("rb") as f:
        source_hash = hashlib.file_digest(f, "sha256").hexdigest()
    execution = dict(
        source_sha256=source_hash,
        initial_carriers_sha256=seed_hash,
        output_gain=output_gain.tolist(),
        frames=frames,
        inputs=len(tracks),
        budget=k,
        knot_samples=KNOT,
        control_samples=CONTROL,
        objective_absolute_and_first_difference=True,
        seed_route_fit=fit0,
        joint_fit=fit1,
        measured_seed_route_fit=c0,
        measured_joint_route_fit=c1,
        control_seed_fit=f0,
        control_joint_fit=f1,
        max_carrier_knot_change_from_seed=float(np.max(np.linalg.norm(path - seed, axis=-1))),
        surrogate_actual_gain_max=float(
            np.max(np.abs(atlas.at(fit.heard_positions(path)) - observed[: len(controls)]))
        ),
        metadata_readback=metadata_check,
        attribute_error=shape_errors(energy, sends, ext, df, shapes, diffuses),
        seconds_before_external_validation=time.perf_counter() - start,
    )
    save(work / "fit.json", execution)
    print(json.dumps(execution, indent=2), flush=True)
    return source, output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--budget", type=int, help="full-band output objects, excluding LFE")
    parser.add_argument("--headroom", action="store_true", help="store any S24 headroom as carrier gain")
    parser.add_argument("--initial-carriers", type=Path, help="initialize positions from a prior carrier ADM")
    run(parser.parse_args())
