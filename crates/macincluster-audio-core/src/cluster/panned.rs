//! 软分配（实验）。簇的位置可以全程固定（[`fixed`]），也可以取全局规划的槽位轨迹（[`soften`]）。

use super::analysis::{Block, Source};
use super::barycentric;
use super::plan::{Plan, mean, nearest, select_representatives};
use super::{Sharing, Spread};
use crate::error::Result;
use crate::scene::{Diffuse, Extent, ObjectInfo, Position};

/// 定簇的 k-means 迭代轮数上限；成员不再变化时提前停止。
const PLACEMENT_ROUNDS: usize = 100;

/// 与簇的距离不超过它时视为重合，对象整份归入该簇。
pub(super) const COINCIDENT: f64 = 1.0e-9;

/// 一个输入对象在一个槽位上的份额。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Share {
    pub(super) slot: usize,
    pub(super) gain: f64,
}

/// 规划结果：每块每个槽位的位置，以及每块每个输入对象的份额。
#[derive(Debug)]
pub(super) struct Panned {
    /// 采用原始静止位置、尺寸和 diffuse 的前缀槽位，值为代表输入的下标。
    pub(super) bases: Vec<usize>,
    /// 目标份额和块间过渡共用的归一指数。
    pub(super) law: f64,
    /// 输出对象全程为点声源，尺寸只由份额展开表示。
    pub(super) point_extents: bool,
    /// 外层按块，内层按槽位；槽位在该块不可用时为 `None`。各块的槽位数相同。
    pub(super) places: Vec<Vec<Option<Position>>>,
    /// 外层按块，内层按输入对象；每个对象的份额按槽位升序，增益的 `law` 次方之和为 1。
    pub(super) shares: Vec<Vec<Vec<Share>>>,
}

/// 一个输入对象在位置不变的一段块里的累计权重。
struct Sample {
    position: Position,
    weight: f64,
}

/// 固定簇：用加权 k-means 定出全程不变的簇位置，每块按对象位置平移。
pub(super) fn fixed(
    blocks: &[Block],
    objects: &[ObjectInfo],
    slots: usize,
    sharing: Sharing,
) -> Result<Panned> {
    let positions = place(&samples(blocks), slots)?;
    let candidates: Vec<(usize, Position)> = positions.iter().copied().enumerate().collect();
    let mut search = barycentric::Search::default();
    let mut previous_centres = Vec::new();
    let mut shares = Vec::with_capacity(blocks.len());
    let mut previous = None;
    for block in blocks {
        shares.push(block_shares(
            &candidates,
            block,
            objects,
            sharing,
            previous.zip(shares.last().map(Vec::as_slice)),
            &mut search,
            &mut previous_centres,
        ));
        previous = Some(block);
    }
    let row: Vec<Option<Position>> = positions.into_iter().map(Some).collect();
    Ok(Panned {
        bases: Vec::new(),
        law: sharing.law(),
        point_extents: point_extents(sharing),
        places: vec![row; blocks.len()],
        shares,
    })
}

/// 动态簇：槽位位置沿用硬分配规划的结果，每块只在该块有位置的槽位之间平移。
///
/// 一块里没有可用槽位时（整块静音且没有前文），对象按硬分配整份归入原来的槽位。
pub(super) fn soften(
    blocks: &[Block],
    objects: &[ObjectInfo],
    plans: &[Plan],
    sharing: Sharing,
) -> Panned {
    let mut search = barycentric::Search::default();
    let mut previous_centres = Vec::new();
    let mut shares = Vec::with_capacity(blocks.len());
    let mut previous = None;
    let mut candidates = Vec::new();
    for (block, plan) in blocks.iter().zip(plans) {
        candidates.clear();
        candidates.extend(
            plan.positions
                .iter()
                .enumerate()
                .filter_map(|(slot, position)| position.map(|position| (slot, position))),
        );
        let row = if candidates.is_empty() {
            previous_centres.iter_mut().for_each(Vec::clear);
            plan.slot_of
                .iter()
                .map(|&slot| vec![Share { slot, gain: 1.0 }])
                .collect()
        } else {
            block_shares(
                &candidates,
                block,
                objects,
                sharing,
                previous.zip(shares.last().map(Vec::as_slice)),
                &mut search,
                &mut previous_centres,
            )
        };
        shares.push(row);
        previous = Some(block);
    }
    Panned {
        bases: Vec::new(),
        law: sharing.law(),
        point_extents: point_extents(sharing),
        places: plans.iter().map(|plan| plan.positions.clone()).collect(),
        shares,
    }
}

#[derive(Clone, Copy, PartialEq)]
struct FixedState {
    position: Position,
    extent: Extent,
    diffuse: Diffuse,
}

struct BasisCandidate {
    input: usize,
    state: FixedState,
    energy: f64,
}

fn fixed_state(object: &ObjectInfo) -> Option<FixedState> {
    (object.position().is_constant()
        && object.extent().is_constant()
        && object.diffuse().is_constant())
    .then(|| FixedState {
        position: object.position().initial(),
        extent: object.extent().initial(),
        diffuse: object.diffuse().initial(),
    })
}

/// 按全曲有效能量和空间覆盖从原始静止状态中选基底。相同状态合并权重，
/// 同位但属性不同则保留得分最高的状态。整段计算只使用第一遍的块能量。
pub(super) fn native_bases(blocks: &[Block], objects: &[ObjectInfo], limit: usize) -> Vec<usize> {
    if limit == 0 {
        return Vec::new();
    }
    let eligible: Vec<_> = objects
        .iter()
        .enumerate()
        .filter_map(|(i, object)| Some((i, fixed_state(object)?)))
        .collect();
    let peak = eligible
        .iter()
        .flat_map(|(i, _)| blocks.iter().filter_map(|b| b.sources.get(*i)))
        .map(|s| s.energy)
        .fold(0.0_f64, f64::max);
    if peak == 0.0 {
        return Vec::new();
    }
    let mut groups = Vec::<BasisCandidate>::new();
    for (i, state) in eligible {
        let weight: f64 = blocks
            .iter()
            .filter_map(|b| b.sources.get(i))
            .map(|s| s.energy / peak)
            .sum();
        if weight == 0.0 {
            continue;
        }
        if let Some(group) = groups.iter_mut().find(|group| group.state == state) {
            group.energy += weight;
        } else {
            groups.push(BasisCandidate {
                input: i,
                state,
                energy: weight,
            });
        }
    }
    groups.sort_by(|a, b| b.energy.total_cmp(&a.energy));
    let sites = select_representatives(groups.iter().map(|g| (g.state.position, g.energy)), limit);
    sites
        .into_iter()
        .filter_map(|p| {
            groups
                .iter()
                .find(|g| g.state.position == p)
                .map(|g| g.input)
        })
        .collect()
}

impl Panned {
    /// 与基底原始状态完全相同的输入整份发送，已有尺寸直接由原载体表示。
    pub(super) fn use_bases(&mut self, bases: Vec<usize>, objects: &[ObjectInfo]) {
        if bases.is_empty() {
            return;
        }
        let states: Vec<_> = bases
            .iter()
            .map(|&i| objects.get(i).and_then(fixed_state))
            .collect();
        for (i, object) in objects.iter().enumerate() {
            if let Some(state) = fixed_state(object)
                && (!self.point_extents || state.extent.is_point())
                && let Some(slot) = states.iter().position(|s| *s == Some(state))
            {
                for row in &mut self.shares {
                    if let Some(sends) = row.get_mut(i) {
                        sends.clear();
                        sends.push(Share { slot, gain: 1.0 });
                    }
                }
            }
        }
        self.bases = bases;
    }
}

/// 展开尺寸且不保留输出对象尺寸。
fn point_extents(sharing: Sharing) -> bool {
    matches!(
        sharing,
        Sharing::Barycentric {
            spread: Some(Spread {
                keep_extent: false,
                ..
            }),
            ..
        }
    )
}

fn block_shares(
    candidates: &[(usize, Position)],
    block: &Block,
    objects: &[ObjectInfo],
    sharing: Sharing,
    previous: Option<(&Block, &[Vec<Share>])>,
    search: &mut barycentric::Search,
    previous_centres: &mut Vec<Vec<Share>>,
) -> Vec<Vec<Share>> {
    match sharing {
        Sharing::Distance {
            neighbours,
            rolloff,
            law,
        } => block
            .sources
            .iter()
            .map(|source| distance(candidates, source.position, neighbours, rolloff, law))
            .collect(),
        Sharing::Barycentric {
            candidates: count,
            locality,
            spread: None,
        } => block
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let before = previous
                    .filter(|(block, _)| block.sources.get(index).is_some_and(Source::sounding))
                    .and_then(|(_, shares)| shares.get(index))
                    .map_or(&[][..], Vec::as_slice);
                search.shares(candidates, source.position, count, locality, before)
            })
            .collect(),
        Sharing::Barycentric {
            candidates: count,
            locality,
            spread: Some(spread),
        } => {
            previous_centres.resize_with(block.sources.len(), Vec::new);
            block
                .sources
                .iter()
                .zip(previous_centres)
                .enumerate()
                .map(|(index, (source, previous_centre))| {
                    let centre = search.shares(
                        candidates,
                        source.position,
                        count,
                        locality,
                        previous_centre,
                    );
                    // 只保存中心点的份额。遇到静音块时重置历史。
                    previous_centre.clear();
                    if source.sounding() {
                        previous_centre.extend_from_slice(&centre);
                    }
                    let extent = objects
                        .get(index)
                        .map_or(Extent::POINT, |object| object.extent().at(block.middle));
                    if extent.is_point() {
                        centre
                    } else {
                        spread_shares(
                            search,
                            candidates,
                            source.position,
                            extent,
                            spread.scale,
                            (count, locality),
                            centre,
                        )
                    }
                })
                .collect()
        }
    }
}

/// 中心点权重为 1，每个虚拟端点的权重为该轴尺寸。合并后按总权重归一，再按槽位升序。
fn spread_shares(
    search: &mut barycentric::Search,
    candidates: &[(usize, Position)],
    position: Position,
    extent: Extent,
    scale: f64,
    (count, locality): (usize, f64),
    mut total: Vec<Share>,
) -> Vec<Share> {
    let centre = [position.x(), position.y(), position.z()];
    let mut weight = 1.0_f64;
    for (axis, size) in [extent.x(), extent.y(), extent.z()].into_iter().enumerate() {
        if size == 0.0 {
            continue;
        }
        let offset = scale * size;
        for sign in [-1.0_f64, 1.0] {
            let mut moved = centre;
            if let Some(value) = moved.get_mut(axis) {
                *value = sign.mul_add(offset, *value).clamp(-1.0, 1.0);
            }
            let [x, y, z] = moved;
            let Ok(point) = Position::new(x, y, z) else {
                continue;
            };
            weight += size;
            for share in search.shares(candidates, point, count, locality, &[]) {
                let gain = share.gain * size;
                match total
                    .iter_mut()
                    .find(|existing| existing.slot == share.slot)
                {
                    Some(existing) => existing.gain += gain,
                    None => total.push(Share { gain, ..share }),
                }
            }
        }
    }
    let normalization = weight.recip();
    for share in &mut total {
        share.gain *= normalization;
    }
    total.sort_by_key(|share| share.slot);
    total
}

/// 把每个对象位置不变的连续块并成一个样本。位置全程不变的对象只有一个样本。
/// 全程没有正规划权重时退回原始能量，再为零时每块计 1。
fn samples(blocks: &[Block]) -> Vec<Sample> {
    // 统一按所用权重的最大值缩放。每块每对象至多贡献 1，累计和与选点分数都不会溢出。
    let (max_weight, max_energy) = blocks
        .iter()
        .flat_map(|block| &block.sources)
        .fold((0.0_f64, 0.0_f64), |(weight, energy), source| {
            (weight.max(source.weight), energy.max(source.energy))
        });
    let inputs = blocks.first().map_or(0, |block| block.sources.len());
    let mut samples = Vec::new();
    for index in 0..inputs {
        let mut run: Option<Sample> = None;
        for source in blocks.iter().filter_map(|block| block.sources.get(index)) {
            let weight = if max_weight > 0.0 {
                source.weight / max_weight
            } else if max_energy > 0.0 {
                source.energy / max_energy
            } else {
                1.0
            };
            match &mut run {
                Some(sample) if sample.position == source.position => {
                    sample.weight += weight;
                }
                _ => {
                    samples.extend(run.take());
                    run = Some(Sample {
                        position: source.position,
                        weight,
                    });
                }
            }
        }
        samples.extend(run);
    }
    samples
}

/// 用加权 k-means 定出至多 `slots` 个簇的位置。
///
/// 初值与逐块规划一样按最远优先规则选出，之后交替执行“归入最近的簇”和“取加权质心”。
/// 最终没有正权重成员的簇被删去。
fn place(samples: &[Sample], slots: usize) -> Result<Vec<Position>> {
    let seeds = samples
        .iter()
        .map(|sample| (sample.position, sample.weight));
    let mut centres = select_representatives(seeds, slots);

    let mut membership: Vec<usize> = Vec::new();
    for _ in 0..PLACEMENT_ROUNDS {
        let assigned: Vec<usize> = samples
            .iter()
            .map(|sample| nearest(&centres, sample.position))
            .collect();
        if assigned == membership {
            break;
        }
        membership = assigned;
        let mut sums = vec![[0.0_f64; 4]; centres.len()];
        for (sample, centre) in samples.iter().zip(&membership) {
            if let Some([x, y, z, total]) = sums.get_mut(*centre) {
                *x += sample.weight * sample.position.x();
                *y += sample.weight * sample.position.y();
                *z += sample.weight * sample.position.z();
                *total += sample.weight;
            }
        }
        for (centre, sum) in centres.iter_mut().zip(&sums) {
            if sum[3] > 0.0 {
                *centre = mean(*sum)?;
            }
        }
    }

    let mut used = vec![false; centres.len()];
    for (centre, sample) in membership.iter().zip(samples) {
        if sample.weight > 0.0
            && let Some(flag) = used.get_mut(*centre)
        {
            *flag = true;
        }
    }
    Ok(centres
        .into_iter()
        .zip(used)
        .filter_map(|(centre, used)| used.then_some(centre))
        .collect())
}

/// 对象在 `position` 时的份额：在 `candidates`（槽位与位置）中取最近的 `neighbours` 个簇，
/// 增益与距离的 `rolloff` 次方成反比，按 `law` 次方之和归一为 1（1 是幅度和，2 是功率和）。
/// 与最近的簇重合时整份归入该簇。
///
/// 这是距离平移（DBAP）的简化形式，用作实验，来源见[模块文档](super#来源与工程选择)。
fn distance(
    candidates: &[(usize, Position)],
    position: Position,
    neighbours: usize,
    rolloff: f64,
    law: f64,
) -> Vec<Share> {
    let mut near: Vec<(f64, usize)> = candidates
        .iter()
        .map(|(slot, centre)| (centre.distance(position), *slot))
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    near.truncate(neighbours);
    let Some(&(closest, slot)) = near.first() else {
        return Vec::new();
    };
    if closest <= COINCIDENT {
        return vec![Share { slot, gain: 1.0 }];
    }
    // 以最近的距离归一，避免小距离的高次幂溢出。
    let mut shares: Vec<Share> = near
        .iter()
        .map(|(distance, slot)| Share {
            slot: *slot,
            gain: (closest / distance).powf(rolloff),
        })
        .collect();
    let norm = gain_norm(shares.iter().map(|share| share.gain), law);
    for share in &mut shares {
        share.gain /= norm;
    }
    shares.sort_by_key(|share| share.slot);
    shares
}

/// 份额向量的 L^law 范数。常用的幅度与功率规则绕过通用幂函数。
pub(super) fn gain_norm(gains: impl Iterator<Item = f64>, law: f64) -> f64 {
    if law == 1.0 {
        gains.sum()
    } else if law == 2.0 {
        gains.map(|gain| gain * gain).sum::<f64>().sqrt()
    } else {
        gains
            .map(|gain| gain.powf(law))
            .sum::<f64>()
            .powf(law.recip())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::analysis::Source;

    fn at(x: f64, y: f64) -> Position {
        Position::new(x, y, 0.0).expect("测试位置应合法")
    }

    fn slots(positions: &[Position]) -> Vec<(usize, Position)> {
        positions.iter().copied().enumerate().collect()
    }

    fn panning(neighbours: usize, rolloff: f64, law: f64) -> Sharing {
        Sharing::Distance {
            neighbours,
            rolloff,
            law,
        }
    }

    fn block(sources: &[(f64, Position)]) -> Block {
        Block {
            start: 0,
            middle: 0,
            sources: sources
                .iter()
                .map(|(energy, position)| Source {
                    weight: *energy,
                    energy: *energy,
                    position: *position,
                })
                .collect(),
        }
    }

    #[test]
    fn basis_selection_aggregates_equal_states_and_excludes_silence() {
        use crate::scene::{DiffuseTimeline, ObjectId, PositionTimeline};
        let (left, right, quiet) = (at(-1.0, 0.0), at(1.0, 0.0), at(0.0, 1.0));
        let object =
            |id, position| ObjectInfo::new(ObjectId(id), PositionTimeline::fixed(position));
        let objects = vec![
            object(1, right),
            object(2, left),
            object(3, left),
            object(4, left).with_diffuse(DiffuseTimeline::fixed(
                Diffuse::new(1.0).expect("合法 diffuse"),
            )),
            object(5, quiet),
        ];
        let blocks = [block(&[
            (1.0, right),
            (0.75, left),
            (0.75, left),
            (1.25, left),
            (0.0, quiet),
        ])];
        assert_eq!(native_bases(&blocks, &objects, 3), [1, 0]);
        assert!(native_bases(&[block(&[(0.0, right); 5])], &objects, 2).is_empty());
    }

    #[test]
    fn coincident_object_takes_one_cluster_and_shares_keep_unit_power() {
        let centres = [at(-1.0, 0.0), at(1.0, 0.0), at(-1.0, 1.0)];
        assert_eq!(
            distance(&slots(&centres), at(1.0, 0.0), 3, 1.0, 2.0),
            vec![Share { slot: 1, gain: 1.0 }]
        );
        let shares = distance(&slots(&centres), at(0.5, 0.0), 2, 1.0, 2.0);
        assert_eq!(
            shares.iter().map(|share| share.slot).collect::<Vec<_>>(),
            [0, 1]
        );
        let power: f64 = shares.iter().map(|share| share.gain * share.gain).sum();
        assert!((power - 1.0).abs() < 1e-12);
        // 距离 1.5 与 0.5，增益比 1:3。
        let [far, close] = shares.as_slice() else {
            panic!("应有两个份额");
        };
        assert!((close.gain / far.gain - 3.0).abs() < 1e-12);
        // 滚降越大越集中到最近的簇。
        let sharp = distance(&slots(&centres), at(0.5, 0.0), 2, 2.0, 2.0);
        assert!(sharp.last().is_some_and(|share| share.gain > close.gain));
    }

    #[test]
    fn amplitude_law_keeps_unit_sum() {
        let centres = [at(-1.0, 0.0), at(1.0, 0.0), at(-1.0, 1.0)];
        let shares = distance(&slots(&centres), at(0.5, 0.0), 3, 1.0, 1.0);
        let sum: f64 = shares.iter().map(|share| share.gain).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn midpoint_splits_evenly_and_one_neighbour_is_hard_assignment() {
        let centres = [at(-1.0, 0.0), at(1.0, 0.0)];
        let shares = distance(&slots(&centres), at(0.0, 0.0), 2, 1.0, 2.0);
        for share in &shares {
            assert!((share.gain - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        }
        assert_eq!(
            distance(&slots(&centres), at(0.2, 0.0), 1, 1.0, 2.0),
            vec![Share { slot: 1, gain: 1.0 }]
        );
    }

    #[test]
    fn clusters_settle_on_weighted_groups_and_drop_unused_slots() {
        let sources = [
            (3.0, at(-1.0, 0.0)),
            (1.0, at(-0.6, 0.0)),
            (2.0, at(1.0, 0.0)),
            (0.0, at(0.0, 1.0)),
        ];
        let blocks = [block(&sources), block(&sources)];
        let panned = fixed(&blocks, &[], 2, panning(1, 1.0, 2.0)).expect("规划应成功");
        assert!(
            panned
                .places
                .iter()
                .all(|row| Some(row) == panned.places.first())
        );
        let Some([Some(left), Some(right)]) = panned.places.first().map(Vec::as_slice) else {
            panic!("应有两个簇");
        };
        assert!((left.x() - -0.9).abs() < 1e-12, "{left:?}");
        assert_eq!(*right, at(1.0, 0.0));
        // 只有两个有声位置时，第三个槽位不启用。
        let fewer = fixed(
            &[block(&[
                (1.0, at(-1.0, 0.0)),
                (1.0, at(1.0, 0.0)),
                (0.0, at(0.0, 1.0)),
            ])],
            &[],
            3,
            panning(1, 1.0, 2.0),
        )
        .expect("规划应成功");
        assert_eq!(fewer.places.first().map(Vec::len), Some(2));
    }

    #[test]
    fn fixed_clusters_start_from_the_heaviest_sample_at_any_input_level() {
        let places = |scale| {
            let blocks = [block(&[
                (4.0 * scale, at(-1.0, 0.0)),
                (64.0 * scale, at(0.0, 0.0)),
                (16.0 * scale, at(1.0, 0.0)),
            ])];
            fixed(&blocks, &[], 2, panning(2, 1.0, 1.0))
                .expect("规划应成功")
                .places
        };
        let expected = vec![vec![Some(at(-1.0 / 17.0, 0.0)), Some(at(1.0, 0.0))]];
        assert_eq!(places(1.0), expected);
        assert_eq!(places(1.0 / 256.0), expected);
    }

    #[test]
    fn silent_scene_places_clusters_by_geometry() {
        let silent = [(0.0, at(-1.0, 0.0)), (0.0, at(1.0, 0.0))];
        let blocks = [block(&silent), block(&silent), block(&silent)];
        let panned = fixed(&blocks, &[], 2, panning(2, 1.0, 2.0)).expect("规划应成功");
        assert_eq!(panned.places.first().map(Vec::len), Some(2));
        assert_eq!(panned.shares.len(), 3);
    }

    #[test]
    fn soften_pans_between_the_slots_available_in_each_block() {
        let blocks = [
            block(&[(1.0, at(-1.0, 0.0)), (1.0, at(-0.5, 0.0))]),
            block(&[(0.0, at(-1.0, 0.0)), (0.0, at(-0.5, 0.0))]),
        ];
        let plans = [
            Plan {
                slot_of: vec![0, 1],
                positions: vec![Some(at(-1.0, 0.0)), Some(at(0.0, 0.0))],
            },
            Plan {
                slot_of: vec![0, 1],
                positions: vec![None, None],
            },
        ];
        let panned = soften(&blocks, &[], &plans, panning(2, 1.0, 1.0));
        let [first, second] = panned.shares.as_slice() else {
            panic!("应有两块");
        };
        // 第一块：第一个对象与槽位 0 重合；第二个对象到两个槽位等距，各取一半。
        assert_eq!(first.first(), Some(&vec![Share { slot: 0, gain: 1.0 }]));
        let halves: Vec<f64> = first
            .get(1)
            .map(|shares| shares.iter().map(|share| share.gain).collect())
            .unwrap_or_default();
        assert_eq!(halves, [0.5, 0.5]);
        // 第二块没有可用槽位，按硬分配整份归入原来的槽位。
        assert_eq!(second.get(1), Some(&vec![Share { slot: 1, gain: 1.0 }]));
        let expected: Vec<Vec<Option<Position>>> =
            plans.iter().map(|plan| plan.positions.clone()).collect();
        assert_eq!(panned.places, expected);
    }

    #[test]
    fn spread_splits_a_wide_object_towards_both_ends_at_unit_amplitude() {
        let centres = slots(&[at(-0.5, 0.0), at(0.0, 0.0), at(0.5, 0.0)]);
        let position = at(0.0, 0.0);
        let extent = Extent::new(0.5, 0.0, 0.0).expect("尺寸应合法");
        let mut search = barycentric::Search::default();
        let centre = search.shares(&centres, position, 3, 0.5, &[]);
        let shares = spread_shares(
            &mut search,
            &centres,
            position,
            extent,
            1.0,
            (3, 0.5),
            centre.clone(),
        );
        assert_eq!(
            shares,
            [
                Share {
                    slot: 0,
                    gain: 0.25
                },
                Share { slot: 1, gain: 0.5 },
                Share {
                    slot: 2,
                    gain: 0.25
                },
            ]
        );
        // 尺寸为零的轴不展开：点声源只有中心点，与不展开相同。
        let point = spread_shares(
            &mut search,
            &centres,
            position,
            Extent::POINT,
            1.0,
            (3, 0.5),
            centre.clone(),
        );
        assert_eq!(point, centre);
    }
}
