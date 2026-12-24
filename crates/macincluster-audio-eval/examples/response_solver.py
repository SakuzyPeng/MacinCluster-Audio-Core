"""共同优化一套可移动载体轨迹与各输入的非负发送。仅依赖 NumPy、SciPy。"""

from itertools import combinations, product

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.signal import lfilter


CONTROL = 512
KNOT = 4096
BETA = np.exp(-CONTROL / 1200.0)  # 锁定版本 TB 后端的位置状态
MIN_POS = np.array([-1.0, -1.0, 0.0])
MAX_POS = np.ones(3)


def validate_finite(x, name):
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite {name}")


class Interpolation:
    """整数采样坐标上的线性插值及其转置。"""

    def __init__(self, knots, times):
        if len(knots) < 2 or (np.diff(knots) <= 0).any():
            raise ValueError("at least two ordered knots are required")
        self.left = np.clip(np.searchsorted(knots, times, side="right") - 1, 0, len(knots) - 2)
        self.right = self.left + 1
        self.frac = np.clip((times - knots[self.left]) / (knots[self.right] - knots[self.left]), 0.0, 1.0)
        self.count = len(knots)

    def evaluate(self, values):
        f = self.frac.reshape((-1,) + (1,) * (values.ndim - 1))
        return (1 - f) * values[self.left] + f * values[self.right]

    def adjoint(self, values):
        f = self.frac.reshape((-1,) + (1,) * (values.ndim - 1))
        out = np.zeros((self.count,) + values.shape[1:])
        np.add.at(out, self.left, (1 - f) * values)
        np.add.at(out, self.right, f * values)
        return out


class Atlas:
    """参考点平移器的房间响应格。仅优化时使用可微的单位范数三线性插值。"""

    def __init__(self, axes, data):
        self.axes = axes
        self.data = np.asarray(data, dtype=np.float64)
        if self.data.shape != tuple(map(len, axes)) + (12,):
            raise ValueError("unexpected panning atlas shape")
        validate_finite(self.data, "atlas")

    def at(self, points, gradient=False):
        if (
            not np.isfinite(points).all()
            or (points < MIN_POS - 1e-9).any()
            or (points > MAX_POS + 1e-9).any()
        ):
            raise ValueError("position outside point renderer's room")
        x = points.reshape(-1, 3)
        low, fraction, width = [], [], []
        for j, axis in enumerate(self.axes):
            i = np.clip(np.searchsorted(axis, x[:, j], side="right") - 1, 0, len(axis) - 2)
            span = axis[i + 1] - axis[i]
            low.append(i)
            width.append(span)
            fraction.append((x[:, j] - axis[i]) / span)
        raw = np.zeros((len(x), 12))
        if gradient:
            deriv = np.zeros((len(x), 3, 12))
        for dx, dy, dz in product((0, 1), repeat=3):
            bits = (dx, dy, dz)
            a, b, c = [u if bit else 1 - u for u, bit in zip(fraction, bits)]
            values = self.data[low[0] + dx, low[1] + dy, low[2] + dz]
            raw += (a * b * c)[:, None] * values
            if gradient:
                for j, factor in enumerate((b * c, a * c, a * b)):
                    slope = (1 if bits[j] else -1) * factor / width[j]
                    deriv[:, j] += slope[:, None] * values
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        h = raw / norm
        response = h.reshape(points.shape[:-1] + (12,))
        if not gradient:
            return response
        along = np.einsum("nd,njd->nj", h, deriv)
        jac = (deriv - along[:, :, None] * h[:, None, :]) / norm[:, :, None]
        return response, jac.reshape(points.shape[:-1] + (3, 12))


def pairs_for(responses, targets):
    """给定两个以上载体，枚举线段，每条线段做解析投影。"""
    t, n, _ = targets.shape
    k = responses.shape[1]
    if k < 2:
        raise ValueError("at least two carriers are required")
    a, b = np.array(list(combinations(range(k), 2))).T
    pairs = np.empty((t, n, 2), dtype=np.intp)
    shares = np.empty((t, n))
    for j, (h, goal) in enumerate(zip(responses, targets)):
        dif = h[a] - h[b]
        length = np.einsum("ij,ij->i", dif, dif)
        dots = goal @ dif.T - np.einsum("ij,ij->i", h[b], dif)
        s = np.clip(dots / np.maximum(length, 1e-20), 0.0, 1.0)
        # 所有候选共有 ||goal||²；相邻候选在端点上可能有相同的有效发送。
        cost = np.einsum("ij,ij->i", h[b], h[b]) - 2 * (goal @ h[b].T) - 2 * s * dots + s * s * length
        best = np.argmin(cost, axis=1)
        pairs[j, :, 0], pairs[j, :, 1] = a[best], b[best]
        shares[j] = s[np.arange(n), best]
    return pairs, shares


def seed_positions(x, reference, energy, budget):
    """逐节点独立产生初值，再按响应距离对齐编号。选中的位置在求解中全部可变。"""
    t, n, _ = x.shape
    if not 2 <= budget < n:
        raise ValueError("expected 2 <= budget < number of inputs")
    result = np.empty((t, budget, 3))
    previous = None
    for j, (coords, h, w) in enumerate(zip(x, reference, energy)):
        ds = np.sum((h[:, None] - h[None, :]) ** 2, axis=2)
        if budget == 2:
            # 三进二试件中穷举输入位置对作为初值，不指定哪一条轨迹应被保留。
            candidates = list(combinations(range(n), 2))

            def loss(pair):
                p, q = h[list(pair)]
                d = p - q
                g = np.clip(((h - q) @ d) / max(d @ d, 1e-20), 0.0, 1.0)
                return np.sum(w[:, None] * (q + g[:, None] * d - h) ** 2)

            chosen = list(min(candidates, key=loss))
        else:
            chosen = [int(np.argmax(w))]
            distance = ds[chosen[0]].copy()
            for _ in range(1, budget):
                score = w * distance
                score[chosen] = -1
                i = int(np.argmax(score))
                chosen.append(i)
                distance = np.minimum(distance, ds[i])
        chosen = np.asarray(chosen)
        if previous is not None:
            _, order = linear_sum_assignment(np.sum((previous[:, None] - h[chosen][None, :]) ** 2, axis=2))
            chosen = chosen[order]
        previous = h[chosen]
        result[j] = coords[chosen]
    return result


def simplex(pairs, shares, k):
    g = np.zeros(shares.shape + (k,))
    np.put_along_axis(g, pairs[..., 0, None], shares[..., None], axis=2)
    np.put_along_axis(g, pairs[..., 1, None], 1 - shares[..., None], axis=2)
    return g


def control_routes(response, target, energy):
    """真实控制点上先选两发送支撑，再解同一绝对误差与一阶误差目标。

    固定相邻控制点后，每个标量份额的精确最小值就是到线段的投影。
    偶、奇控制点交替更新，零能量不引入转移代价。
    """
    pairs, s = pairs_for(response, target)
    t = np.arange(len(response))[:, None]
    a, b = (response[t, pairs[..., j]] for j in (0, 1))
    direction, base = a - b, b - target
    length = np.einsum("tis,tis->ti", direction, direction)
    edge = np.minimum(energy[1:], energy[:-1])
    diagonal = energy.copy()
    diagonal[1:] += edge
    diagonal[:-1] += edge
    error = base + s[..., None] * direction

    def loss():
        diff = np.diff(error, axis=0)
        return float(
            np.sum(energy * np.einsum("tis,tis->ti", error, error))
            + np.sum(edge * np.einsum("tis,tis->ti", diff, diff))
        )

    initial = loss()
    for sweep in range(32):
        largest = 0.0
        for parity in (0, 1):
            ids = np.arange(parity, len(response), 2)
            neighbors = np.zeros_like(error[ids])
            earlier = ids > 0
            before = ids[earlier] - 1
            neighbors[earlier] += edge[before, :, None] * error[before]
            later = ids < len(response) - 1
            after = ids[later] + 1
            neighbors[later] += edge[after - 1, :, None] * error[after]
            denominator = diagonal[ids] * length[ids]
            numerator = np.einsum(
                "tis,tis->ti", direction[ids], neighbors - diagonal[ids, :, None] * base[ids]
            )
            next_s = np.clip(
                np.divide(numerator, denominator, out=s[ids].copy(), where=denominator > 0), 0.0, 1.0
            )
            largest = max(largest, float(np.max(abs(next_s - s[ids]), initial=0.0)))
            s[ids] = next_s
            error[ids] = base[ids] + next_s[..., None] * direction[ids]
        if largest < 1e-9:
            break
    final = loss()
    if not np.isfinite(final) or final > initial + 1e-9 * max(initial, 1.0):
        raise ArithmeticError("control route minimization increased the objective")
    return simplex(pairs, s, response.shape[1]), {
        "initial": initial,
        "final": final,
        "sweeps": sweep + 1,
        "max_last_step": largest,
    }


class JointFit:
    """在控制网格上优化绝对响应误差及误差的一阶差分。一个位置决定所有输入可用的同一列。"""

    def __init__(self, atlas, control_times, knot_times, target, energy, observation_stride=2):
        self.atlas = atlas
        self.motion = Interpolation(knot_times, control_times)
        self.obs = np.unique(
            np.r_[np.arange(0, len(control_times), observation_stride), len(control_times) - 1]
        )
        self.routes = Interpolation(knot_times, control_times[self.obs])
        self.target = target[self.obs]
        validate_finite(target, "reference response")
        validate_finite(energy, "effective energy")
        if energy.shape != target.shape[:2] or len(target) != len(control_times) or np.any(energy < 0):
            raise ValueError("inconsistent planning observations")
        self.w = energy[self.obs].copy()
        if self.w.min() < 0 or self.w.sum() <= 0:
            raise ValueError("nonnegative effective energies with at least one sounding input are required")
        self.w /= self.w.mean()  # 共同尺度，仅影响求解器数值条件
        self.adjacent = np.minimum(self.w[1:], self.w[:-1])
        self.knot_indices = np.searchsorted(control_times, knot_times)

    def heard_positions(self, path):
        authored = self.motion.evaluate(path)
        state, _ = lfilter([1 - BETA], [1, -BETA], authored, axis=0, zi=BETA * authored[:1])
        # 每个 512 采样控制段从上一控制响应起步。
        return np.concatenate((state[:1], state[:-1]))

    def motion_adjoint(self, derivative, path_shape):
        heard = np.zeros((len(self.motion.left),) + path_shape[1:])
        heard[self.obs] = derivative
        state = np.zeros_like(heard)
        state[0] = heard[0]
        state[:-1] += heard[1:]
        authored = lfilter([1 - BETA], [1, -BETA], state[::-1], axis=0)[::-1].copy()
        authored[0] /= 1 - BETA
        return self.motion.adjoint(authored)

    def loss_gradient(self, path, pairs, shares, fixed_response=None):
        """返回同一个时间域目标对路径坐标、份额的梯度。给定响应时只求份额梯度。"""
        if fixed_response is None:
            h, jac = self.atlas.at(self.heard_positions(path)[self.obs], True)
        else:
            h = fixed_response
        g = self.routes.evaluate(simplex(pairs, shares, path.shape[1]))
        error = g @ h - self.target
        diff = np.diff(error, axis=0)
        loss = np.sum(self.w * np.einsum("tis,tis->ti", error, error))
        loss += np.sum(self.adjacent * np.einsum("tis,tis->ti", diff, diff))
        grad = self.w[..., None] * error
        change = self.adjacent[..., None] * diff
        grad[1:] += change
        grad[:-1] -= change
        grad *= 2.0
        dg = self.routes.adjoint(grad @ h.swapaxes(1, 2))
        ds = (
            np.take_along_axis(dg, pairs[..., 0, None], axis=2)
            - np.take_along_axis(dg, pairs[..., 1, None], axis=2)
        )[..., 0]
        if fixed_response is not None:
            return loss, None, ds
        dh = g.swapaxes(1, 2) @ grad
        dp = self.motion_adjoint(np.einsum("tkd,tkjd->tkj", dh, jac), path.shape)
        return loss, dp, ds

    def optimize(self, path, pairs, shares, *, move, measured=None, iterations=40):
        if measured is not None and move:
            raise ValueError("measured responses are valid only on their original path")
        fixed = None
        if not move:
            fixed = (
                self.atlas.at(self.heard_positions(path)[self.obs])
                if measured is None
                else measured[self.obs]
            )

        def objective(vector):
            locations = vector[: path.size].reshape(path.shape) if move else path
            s = vector[-shares.size :].reshape(shares.shape)
            loss, dp, ds = self.loss_gradient(locations, pairs, s, fixed)
            return loss, np.r_[dp.ravel(), ds.ravel()] if move else ds.ravel()

        parameters = shares.ravel()
        bounds = [(0.0, 1.0)] * shares.size
        if move:
            parameters = np.r_[path.ravel(), parameters]
            bounds = list(zip(MIN_POS, MAX_POS)) * (path.size // 3) + bounds
        initial = float(objective(parameters)[0])
        fit = minimize(
            objective,
            parameters,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": iterations, "maxcor": 5, "ftol": 1e-11, "gtol": 1e-8},
        )
        if not np.isfinite(fit.fun) or fit.fun > initial + 1e-8 or not np.isfinite(fit.x).all():
            raise ArithmeticError("joint fit left the feasible descent path")
        new_path = fit.x[: path.size].reshape(path.shape) if move else path
        s = fit.x[-shares.size :].reshape(shares.shape)
        info = {
            "initial": initial,
            "final": float(fit.fun),
            "iterations": int(fit.nit),
            "stop": str(fit.message),
        }
        return new_path, s, info
