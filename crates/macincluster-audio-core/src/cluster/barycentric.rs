//! 在邻近簇组成的单纯形上投影对象位置，取投影的重心坐标作为幅度份额。

use super::panned::{COINCIDENT, Share};
use crate::scene::Position;

const TOLERANCE: f64 = 1.0e-9;

#[derive(Clone, Copy)]
struct Vertex {
    slot: usize,
    offset: [f64; 3],
    distance: f64,
}

struct Projection {
    shares: [Share; 4],
    residual: f64,
    spread: f64,
}

impl Projection {
    /// 新旧份额的重叠量。最大化它等价于最小化各槽位份额变化的绝对值之和。
    fn retained(&self, previous: &[Share]) -> f64 {
        previous
            .iter()
            .filter_map(|before| {
                self.shares
                    .iter()
                    .find(|after| after.slot == before.slot)
                    .map(|after| before.gain.min(after.gain))
            })
            .sum()
    }
}

/// 每次规划共用这两个缓冲区。枚举单纯形时只在栈上保存至多四个顶点。
#[derive(Default)]
pub(super) struct Search {
    nearest: Vec<Vertex>,
    projections: Vec<Projection>,
}

impl Search {
    pub(super) fn shares(
        &mut self,
        candidates: &[(usize, Position)],
        position: Position,
        count: usize,
        locality: f64,
        previous: &[Share],
    ) -> Vec<Share> {
        self.nearest.clear();
        self.nearest.extend(candidates.iter().map(|(slot, centre)| {
            let offset = [
                centre.x() - position.x(),
                centre.y() - position.y(),
                centre.z() - position.z(),
            ];
            Vertex {
                slot: *slot,
                offset,
                distance: dot(offset, offset).sqrt(),
            }
        }));
        self.nearest.sort_unstable_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then(left.slot.cmp(&right.slot))
        });
        self.nearest.truncate(count);
        let Some(&closest) = self.nearest.first() else {
            return Vec::new();
        };
        if closest.distance <= COINCIDENT {
            return vec![Share {
                slot: closest.slot,
                gain: 1.0,
            }];
        }
        // 距离用于选候选簇，槽位顺序用于枚举和数值运算。
        self.nearest.sort_unstable_by_key(|vertex| vertex.slot);
        self.projections.clear();
        let mut evaluate = |vertices: &[Vertex]| {
            self.projections.extend(project(vertices, closest.distance));
        };
        for (i, &a) in self.nearest.iter().enumerate() {
            evaluate(&[a]);
            for (j, &b) in self.nearest.iter().enumerate().skip(i.saturating_add(1)) {
                evaluate(&[a, b]);
                for (k, &c) in self.nearest.iter().enumerate().skip(j.saturating_add(1)) {
                    evaluate(&[a, b, c]);
                    for &d in self.nearest.iter().skip(k.saturating_add(1)) {
                        evaluate(&[a, b, c, d]);
                    }
                }
            }
        }

        // 直接比较代价差并缩放两项，保留很大 locality 下的残差判别，也避免乘法溢出。
        let scale = locality.max(1.0).recip();
        let locality_scaled = locality * scale;
        let delta = |left: &Projection, right: &Projection| {
            (left.spread - right.spread)
                .mul_add(locality_scaled, (left.residual - right.residual) * scale)
        };
        let Some(minimum) = self
            .projections
            .iter()
            .min_by(|left, right| delta(left, right).total_cmp(&0.0))
        else {
            return Vec::new();
        };
        let best = self
            .projections
            .iter()
            .filter(|projection| delta(projection, minimum) <= TOLERANCE * scale)
            .min_by(|left, right| {
                right
                    .retained(previous)
                    .total_cmp(&left.retained(previous))
                    .then_with(|| left.spread.total_cmp(&right.spread))
            })
            .unwrap_or(minimum);
        best.shares
            .into_iter()
            .filter(|share| share.gain > 0.0)
            .collect()
    }
}

/// 投影落在单纯形内才保留。零份额顶点会在输出时丢弃。
fn project(vertices: &[Vertex], closest: f64) -> Option<Projection> {
    let mut weights = projection_weights(vertices)?;
    for weight in &mut weights {
        if !weight.is_finite() || *weight < -TOLERANCE {
            return None;
        }
        if *weight < TOLERANCE {
            *weight = 0.0;
        }
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let mut projection = Projection {
        shares: [Share { slot: 0, gain: 0.0 }; 4],
        residual: 0.0,
        spread: 0.0,
    };
    let mut offset = [0.0; 3];
    for ((vertex, weight), share) in vertices.iter().zip(weights).zip(&mut projection.shares) {
        let gain = weight / total;
        *share = Share {
            slot: vertex.slot,
            gain,
        };
        for (sum, component) in offset.iter_mut().zip(vertex.offset) {
            *sum += gain * component;
        }
        // 公共的最近距离可以从代价中消去。顶点等距时这一项精确为零。
        projection.spread += gain * (vertex.distance - closest);
    }
    projection.residual = dot(offset, offset).sqrt();
    Some(projection)
}

fn projection_weights(vertices: &[Vertex]) -> Option<[f64; 4]> {
    let (first, rest) = vertices.split_first()?;
    let [x, y, z] = first.offset;
    let target = [-x, -y, -z];
    let edge = |vertex: Vertex| {
        [
            vertex.offset[0] - x,
            vertex.offset[1] - y,
            vertex.offset[2] - z,
        ]
    };
    let [u, v, w] = match *rest {
        [] => [0.0; 3],
        [b] => {
            let a = edge(b);
            let squared = dot(a, a);
            if squared <= COINCIDENT * COINCIDENT {
                return None;
            }
            [dot(a, target) / squared, 0.0, 0.0]
        }
        [b, c] => {
            let (a, b) = (edge(b), edge(c));
            let normal = cross(a, b);
            let squared = dot(normal, normal);
            if squared <= TOLERANCE * TOLERANCE * dot(a, a) * dot(b, b) {
                return None;
            }
            // 法向量点乘叉积会消去目标在仿射平面法线上的分量。
            [
                dot(cross(target, b), normal) / squared,
                dot(cross(a, target), normal) / squared,
                0.0,
            ]
        }
        [b, c, d] => {
            let (a, b, c) = (edge(b), edge(c), edge(d));
            let bc = cross(b, c);
            let det = dot(a, bc);
            if det.abs() <= TOLERANCE * (dot(a, a) * dot(b, b) * dot(c, c)).sqrt() {
                return None;
            }
            // 直接用三重积解线性方程，避免构造 Gram 矩阵后把条件数平方。
            [
                dot(target, bc) / det,
                dot(target, cross(c, a)) / det,
                dot(target, cross(a, b)) / det,
            ]
        }
        _ => return None,
    };
    Some([1.0 - (u + v + w), u, v, w])
}

fn dot([ax, ay, az]: [f64; 3], [bx, by, bz]: [f64; 3]) -> f64 {
    ax * bx + ay * by + az * bz
}

fn cross([ax, ay, az]: [f64; 3], [bx, by, bz]: [f64; 3]) -> [f64; 3] {
    [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    fn shares(centres: &[Position], position: Position, locality: f64) -> Vec<Share> {
        let candidates: Vec<_> = centres.iter().copied().enumerate().collect();
        Search::default().shares(&candidates, position, candidates.len(), locality, &[])
    }

    fn assert_image(centres: &[Position], shares: &[Share], expected: [f64; 3]) {
        let sum: f64 = shares.iter().map(|share| share.gain).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(shares.iter().all(|share| share.gain > 0.0));
        let mut image = [0.0; 3];
        for share in shares {
            let centre = centres.get(share.slot).expect("槽位应存在");
            for (sum, axis) in image.iter_mut().zip([centre.x(), centre.y(), centre.z()]) {
                *sum += share.gain * axis;
            }
        }
        for (actual, expected) in image.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-9, "{image:?}");
        }
    }

    #[test]
    fn reproduces_a_point_inside_a_tetrahedron() {
        let centres = [
            at(-1.0, -1.0, 0.0),
            at(1.0, -1.0, 0.0),
            at(0.0, 1.0, 0.0),
            at(0.0, 0.0, 1.0),
            at(1.0, 1.0, 1.0),
        ];
        let result = shares(&centres, at(0.1, -0.2, 0.3), 0.0);
        assert_eq!(result.len(), 4);
        assert_image(&centres, &result, [0.1, -0.2, 0.3]);
    }

    #[test]
    fn projects_to_the_nearest_face_and_drops_zero_shares() {
        let centres = [
            at(-0.5, 0.0, 0.0),
            at(0.5, 0.0, 0.0),
            at(0.0, 0.5, 0.0),
            at(0.5, 0.5, 0.0),
        ];
        let inside = shares(&centres, at(0.0, 0.2, 0.1), 0.0);
        assert_eq!(inside.len(), 3);
        assert_image(&centres, &inside, [0.0, 0.2, 0.0]);
        for y in [0.0, -0.5] {
            let edge = shares(&centres, at(0.0, y, 0.0), 0.0);
            assert_eq!(edge.len(), 2);
            assert_image(&centres, &edge, [0.0, 0.0, 0.0]);
        }
        assert_eq!(
            shares(&centres, at(0.0, 0.5, 0.0), 0.0),
            vec![Share { slot: 2, gain: 1.0 }]
        );
    }

    #[test]
    fn locality_trades_position_error_for_nearer_clusters() {
        let centres = [at(-1.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(0.0, 0.2, 0.0)];
        let target = at(0.0, 0.0, 0.0);
        let exact = shares(&centres, target, 0.0);
        assert_image(&centres, &exact, [0.0, 0.0, 0.0]);
        let candidates: Vec<_> = centres.into_iter().enumerate().collect();
        assert_eq!(
            Search::default().shares(&candidates, target, candidates.len(), 0.5, &exact),
            vec![Share { slot: 2, gain: 1.0 }]
        );
    }

    #[test]
    fn splits_a_short_segment_at_its_midpoint() {
        let centres = [at(0.0, 0.0, 0.0), at(1e-5, 0.0, 0.0)];
        let result = shares(&centres, at(5e-6, 0.0, 0.0), 0.0);
        assert_eq!(result.len(), 2);
        assert_image(&centres, &result, [5e-6, 0.0, 0.0]);
    }

    #[test]
    fn finite_large_locality_keeps_the_residual_between_equidistant_clusters() {
        let centres = [at(-1.0, -1.0, 0.0), at(1.0, 1.0, 0.0)];
        for locality in [1e16, f64::MAX] {
            let result = shares(&centres, at(0.0, 0.0, 0.0), locality);
            assert_eq!(result.len(), 2);
            assert_image(&centres, &result, [0.0, 0.0, 0.0]);
        }
    }
}
