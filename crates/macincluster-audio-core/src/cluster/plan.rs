//! 逐块规划：每个分析块独立聚类，再与上一块的输出槽位对齐。

use super::analysis::{Block, Source};
use crate::error::Result;
use crate::scene::Position;

/// 一个分析块的聚类结果。
#[derive(Debug)]
pub(super) struct Plan {
    /// 每个输入对象所在的输出槽位。
    pub(super) slot_of: Vec<usize>,
    /// 每个槽位在本块的位置；本块没有簇落在该槽位时为 `None`。
    pub(super) positions: Vec<Option<Position>>,
}

pub(super) fn plan(blocks: &[Block], slots: usize, bases: &[Position]) -> Result<Vec<Plan>> {
    // 每个槽位最近一次使用时的位置。
    let mut last: Vec<Option<Position>> = vec![None; slots];
    let mut plans: Vec<Plan> = Vec::new();
    for block in blocks {
        let total: f64 = block.sources.iter().map(|source| source.weight).sum();
        let raw: f64 = block.sources.iter().map(|source| source.energy).sum();
        let next = if total > 0.0 {
            partition(&block.sources, &mut last, bases)?
        } else if raw > 0.0 {
            // 规划权重全为零而实际有声：退回按原始能量分组，见设计文档 2.1 节。
            let energies: Vec<Source> = block
                .sources
                .iter()
                .map(|source| Source {
                    weight: source.energy,
                    ..*source
                })
                .collect();
            partition(&energies, &mut last, bases)?
        } else if let Some(previous) = plans.last() {
            Plan {
                slot_of: previous.slot_of.clone(),
                positions: vec![None; slots],
            }
        } else {
            let unit: Vec<Source> = block
                .sources
                .iter()
                .map(|source| Source {
                    weight: 1.0,
                    ..*source
                })
                .collect();
            partition(&unit, &mut last, bases)?
        };
        plans.push(next);
    }
    Ok(plans)
}

/// 对一个分析块聚类，并把簇对齐到输出槽位。`last` 的长度即槽位数。
fn partition(
    sources: &[Source],
    last: &mut [Option<Position>],
    bases: &[Position],
) -> Result<Plan> {
    let samples = sources
        .iter()
        .map(|source| (source.position, source.weight));
    let representatives = complete_representatives(samples, last.len(), bases);
    let cluster_of: Vec<usize> = sources
        .iter()
        .map(|source| nearest(&representatives, source.position))
        .collect();

    // 每个簇的加权坐标和与总权重。
    let mut sums = vec![[0.0_f64; 4]; representatives.len()];
    for (source, cluster) in sources.iter().zip(&cluster_of) {
        if let Some([x, y, z, weight]) = sums.get_mut(*cluster) {
            *x += source.weight * source.position.x();
            *y += source.weight * source.position.y();
            *z += source.weight * source.position.z();
            *weight += source.weight;
        }
    }
    let centroids = sums
        .iter()
        .zip(&representatives)
        .enumerate()
        .map(|(i, ([x, y, z, weight], representative))| {
            if i >= bases.len() && *weight > 0.0 {
                mean([*x, *y, *z, *weight])
            } else {
                Ok(*representative)
            }
        })
        .collect::<Result<Vec<Position>>>()?;

    let moving = match_slots(
        centroids.get(bases.len()..).unwrap_or_default(),
        last.get(bases.len()..).unwrap_or_default(),
    );
    let slot_of_cluster: Vec<_> = (0..bases.len())
        .chain(moving.into_iter().map(|k| k.saturating_add(bases.len())))
        .collect();
    let mut positions = vec![None; last.len()];
    for (centroid, slot) in centroids.iter().zip(&slot_of_cluster) {
        if let Some(position) = positions.get_mut(*slot) {
            *position = Some(*centroid);
        }
        if let Some(previous) = last.get_mut(*slot) {
            *previous = Some(*centroid);
        }
    }
    let slot_of = cluster_of
        .iter()
        .map(|cluster| slot_of_cluster.get(*cluster).copied().unwrap_or_default())
        .collect();
    Ok(Plan { slot_of, positions })
}

/// 由坐标和 `[x, y, z]` 与总权重求平均位置，总权重须为正。
pub(super) fn mean([x, y, z, weight]: [f64; 4]) -> Result<Position> {
    // 合法位置的凸组合仍在范围内，钳制只吸收舍入。
    Position::new(
        (x / weight).clamp(-1.0, 1.0),
        (y / weight).clamp(-1.0, 1.0),
        (z / weight).clamp(-1.0, 1.0),
    )
}

/// 最远优先遍历：先选权重最大的样本，再选“权重 × 到最近代表的距离”最大的样本。
pub(super) fn select_representatives(
    samples: impl ExactSizeIterator<Item = (Position, f64)> + Clone,
    limit: usize,
) -> Vec<Position> {
    complete_representatives(samples, limit, &[])
}

/// 已有的静止基底先参与最近距离计算，余下名额沿用同一最远优先规则。
fn complete_representatives(
    samples: impl ExactSizeIterator<Item = (Position, f64)> + Clone,
    limit: usize,
    bases: &[Position],
) -> Vec<Position> {
    if bases.len() == limit {
        return bases.to_vec();
    }
    let mut nearest: Vec<_> = samples
        .clone()
        .map(|(position, _)| {
            bases
                .iter()
                .map(|base| position.distance(*base))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mut representatives = bases.to_vec();
    let mut candidate = if bases.is_empty() {
        first_maximum(samples.clone().map(|(_, weight)| weight))
    } else {
        first_maximum(
            samples
                .clone()
                .zip(&nearest)
                .map(|((_, weight), distance)| weight * distance),
        )
    };
    while let Some((index, score)) = candidate {
        if score <= 0.0 || representatives.len() >= limit {
            break;
        }
        let Some((chosen, _)) = samples.clone().nth(index) else {
            break;
        };
        representatives.push(chosen);
        for (distance, (position, _)) in nearest.iter_mut().zip(samples.clone()) {
            *distance = distance.min(position.distance(chosen));
        }
        candidate = first_maximum(
            samples
                .clone()
                .zip(&nearest)
                .map(|((_, weight), distance)| weight * distance),
        );
    }
    representatives
}

/// 第一个取到最大值的下标及其值。
fn first_maximum(values: impl Iterator<Item = f64>) -> Option<(usize, f64)> {
    values
        .enumerate()
        .fold(None, |best, (index, value)| match best {
            Some((_, greatest)) if greatest >= value => best,
            _ => Some((index, value)),
        })
}

/// 距离 `position` 最近的代表的下标，距离相同时取靠前的一个。
pub(super) fn nearest(representatives: &[Position], position: Position) -> usize {
    representatives
        .iter()
        .enumerate()
        .fold(
            None,
            |best: Option<(usize, f64)>, (index, representative)| {
                let distance = representative.distance(position);
                match best {
                    Some((_, least)) if least <= distance => best,
                    _ => Some((index, distance)),
                }
            },
        )
        .map_or(0, |(index, _)| index)
}

/// 把簇对齐到槽位：有历史位置的槽位按“距离最近的一对优先”贪心配对，其余簇依次占用空闲槽位。
/// 簇数不超过槽位数，返回每个簇的槽位。
fn match_slots(centroids: &[Position], last: &[Option<Position>]) -> Vec<usize> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (cluster, centroid) in centroids.iter().enumerate() {
        for (slot, previous) in last.iter().enumerate() {
            if let Some(previous) = previous {
                pairs.push((centroid.distance(*previous), cluster, slot));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut slot_of: Vec<Option<usize>> = vec![None; centroids.len()];
    let mut free = vec![true; last.len()];
    for (_, cluster, slot) in pairs {
        if let (Some(entry), Some(available)) = (slot_of.get_mut(cluster), free.get_mut(slot))
            && entry.is_none()
            && *available
        {
            *entry = Some(slot);
            *available = false;
        }
    }
    let mut spare = free
        .iter()
        .enumerate()
        .filter(|(_, available)| **available)
        .map(|(slot, _)| slot);
    slot_of
        .into_iter()
        .map(|slot| {
            let slot = slot.or_else(|| spare.next());
            debug_assert!(slot.is_some(), "簇数不应超过槽位数");
            slot.unwrap_or_default()
        })
        .collect()
}
