//! 全局规划：在整条时间线上同时权衡空间误差与换簇，目标函数与来源见[上级模块文档](super#全局规划)。

use super::analysis::{Block, Source};
use super::plan::{Plan, mean};
use crate::error::Result;
use crate::scene::Position;

/// 按字典序比较的代价：先比能量加权的一项，相等时再比等权的一项。
///
/// 等权项只在能量加权项完全相等时起作用，主要是静音对象：它们的能量加权代价恒为零，
/// 归属由几何距离决定。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cost {
    weighted: f64,
    plain: f64,
}

impl Cost {
    const ZERO: Self = Self {
        weighted: 0.0,
        plain: 0.0,
    };
    const INFINITE: Self = Self {
        weighted: f64::INFINITY,
        plain: f64::INFINITY,
    };

    fn plus(self, other: Self) -> Self {
        Self {
            weighted: self.weighted + other.weighted,
            plain: self.plain + other.plain,
        }
    }

    fn less_than(self, other: Self) -> bool {
        self.weighted < other.weighted
            || (self.weighted == other.weighted && self.plain < other.plain)
    }
}

/// 每个分析块内每个输入对象所在的槽位。
type Assignment = Vec<Vec<usize>>;
/// 每个分析块内每个槽位的位置，闲置时为 `None`。
type Trajectories = Vec<Vec<Option<Position>>>;

/// 从逐块规划出发做交替迭代，返回见过的目标函数最小的规划和实际执行的分配轮数。
///
/// 结果的目标函数不高于“`initial` 的成员关系加重算的槽位位置”。在用槽位重新编号为连续前缀。
pub(super) fn refine(
    blocks: &[Block],
    initial: Vec<Plan>,
    slots: usize,
    penalty: f64,
    iterations: usize,
    bases: &[Position],
) -> Result<(Vec<Plan>, usize)> {
    let mut assignment: Assignment = initial.into_iter().map(|plan| plan.slot_of).collect();
    let mut trajectories = locate(blocks, &assignment, slots, bases)?;
    let mut cost = objective(blocks, &assignment, &trajectories, penalty);
    let mut rounds = 0_usize;
    while rounds < iterations {
        let candidate = assign(blocks, &trajectories, penalty, slots);
        rounds = rounds.saturating_add(1);
        let located = locate(blocks, &candidate, slots, bases)?;
        let reached = objective(blocks, &candidate, &located, penalty);
        if !reached.less_than(cost) {
            break;
        }
        assignment = candidate;
        trajectories = located;
        cost = reached;
    }
    compact(&mut assignment, &mut trajectories, slots);
    let plans = assignment
        .into_iter()
        .zip(trajectories)
        .map(|(slot_of, positions)| Plan { slot_of, positions })
        .collect();
    Ok((plans, rounds))
}

/// 定位：每块每槽位取成员按规划权重加权的质心；规划权重全为零而原始能量不为零时按原始能量加权；
/// 两者都为零时取不加权的平均位置；无成员时闲置。
fn locate(
    blocks: &[Block],
    assignment: &[Vec<usize>],
    slots: usize,
    bases: &[Position],
) -> Result<Trajectories> {
    blocks
        .iter()
        .zip(assignment)
        .map(|(block, slot_of)| {
            // 每个槽位按规划权重和原始能量加权的坐标和与总量，以及不加权的坐标和与成员数。
            let mut weighted = vec![[0.0_f64; 4]; slots];
            let mut raw = vec![[0.0_f64; 4]; slots];
            let mut plain = vec![[0.0_f64; 4]; slots];
            for (source, slot) in block.sources.iter().zip(slot_of) {
                let place = source.position;
                if let Some([x, y, z, weight]) = weighted.get_mut(*slot) {
                    *x += source.weight * place.x();
                    *y += source.weight * place.y();
                    *z += source.weight * place.z();
                    *weight += source.weight;
                }
                if let Some([x, y, z, energy]) = raw.get_mut(*slot) {
                    *x += source.energy * place.x();
                    *y += source.energy * place.y();
                    *z += source.energy * place.z();
                    *energy += source.energy;
                }
                if let Some([x, y, z, count]) = plain.get_mut(*slot) {
                    *x += place.x();
                    *y += place.y();
                    *z += place.z();
                    *count += 1.0;
                }
            }
            weighted
                .into_iter()
                .zip(raw)
                .zip(plain)
                .enumerate()
                .map(|(slot, ((weighted, raw), plain))| {
                    if let Some(position) = bases.get(slot) {
                        return Ok(Some(*position));
                    }
                    let ([.., weight], [.., energy], [.., count]) = (weighted, raw, plain);
                    if weight > 0.0 {
                        mean(weighted).map(Some)
                    } else if energy > 0.0 {
                        mean(raw).map(Some)
                    } else if count > 0.0 {
                        mean(plain).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect()
        })
        .collect()
}

/// 一个对象在一个块内归入某槽位的代价；槽位闲置时不可选。
fn local(source: &Source, place: Option<Position>) -> Cost {
    place.map_or(Cost::INFINITE, |place| {
        let distance = source.position.distance(place);
        Cost {
            weighted: source.weight * distance,
            plain: distance,
        }
    })
}

/// 一个对象在相邻两块之间换簇的代价，`before` 是它在上一块的权重。
fn switching(penalty: f64, before: f64, source: &Source) -> Cost {
    Cost {
        weighted: penalty * before.min(source.weight),
        plain: penalty,
    }
}

/// 目标函数：全部对象在全部块内的归属代价，加上全部换簇的代价。
fn objective(
    blocks: &[Block],
    assignment: &[Vec<usize>],
    trajectories: &[Vec<Option<Position>>],
    penalty: f64,
) -> Cost {
    let mut total = Cost::ZERO;
    let mut previous: Option<(&Block, &Vec<usize>)> = None;
    for ((block, slot_of), places) in blocks.iter().zip(assignment).zip(trajectories) {
        for (index, (source, slot)) in block.sources.iter().zip(slot_of).enumerate() {
            let place = places.get(*slot).copied().flatten();
            total = total.plus(local(source, place));
            if let Some((earlier, earlier_slots)) = previous
                && let (Some(before), Some(earlier_slot)) =
                    (earlier.sources.get(index), earlier_slots.get(index))
                && earlier_slot != slot
            {
                total = total.plus(switching(penalty, before.weight, source));
            }
        }
        previous = Some((block, slot_of));
    }
    total
}

/// 第一个取到最小值的下标及其值。
fn minimum(costs: &[Cost]) -> (usize, Cost) {
    costs
        .iter()
        .enumerate()
        .fold((0, Cost::INFINITE), |(best, least), (index, cost)| {
            if cost.less_than(least) {
                (index, *cost)
            } else {
                (best, least)
            }
        })
}

/// 分配：槽位轨迹固定时，对每个对象独立做 Viterbi 动态规划，求出代价最小的槽位序列。
///
/// 换簇代价与去向无关，所以每块每槽位只需比较“留在原槽位”和“从上一块代价最小的槽位换来”。
/// 两者代价相等时留在原槽位。
fn assign(
    blocks: &[Block],
    trajectories: &[Vec<Option<Position>>],
    penalty: f64,
    slots: usize,
) -> Assignment {
    let objects = blocks.first().map_or(0, |block| block.sources.len());
    let mut assignment = vec![vec![0_usize; objects]; blocks.len()];
    // 每块每槽位是否沿用上一块的同一槽位，以及上一块代价最小的槽位。
    let mut stays = vec![true; blocks.len().saturating_mul(slots)];
    let mut origins = vec![0_usize; blocks.len()];
    let mut reached = vec![Cost::ZERO; slots];
    let mut next = vec![Cost::ZERO; slots];
    for object in 0..objects {
        let mut before: Option<f64> = None;
        for (((block, places), stays), origin) in blocks
            .iter()
            .zip(trajectories)
            .zip(stays.chunks_exact_mut(slots))
            .zip(&mut origins)
        {
            let Some(source) = block.sources.get(object) else {
                continue;
            };
            if let Some(before) = before {
                let (index, least) = minimum(&reached);
                *origin = index;
                let via = least.plus(switching(penalty, before, source));
                for (((cost, previous), place), stay) in
                    next.iter_mut().zip(&reached).zip(places).zip(stays)
                {
                    *stay = !via.less_than(*previous);
                    let carried = if *stay { *previous } else { via };
                    *cost = carried.plus(local(source, *place));
                }
                std::mem::swap(&mut reached, &mut next);
            } else {
                stays.fill(true);
                for (cost, place) in reached.iter_mut().zip(places) {
                    *cost = local(source, *place);
                }
            }
            before = Some(source.weight);
        }

        let (mut slot, _) = minimum(&reached);
        for ((row, stays), origin) in assignment
            .iter_mut()
            .zip(stays.chunks_exact(slots))
            .zip(&origins)
            .rev()
        {
            if let Some(entry) = row.get_mut(object) {
                *entry = slot;
            }
            if !stays.get(slot).copied().unwrap_or(true) {
                slot = *origin;
            }
        }
    }
    assignment
}

/// 把在用槽位重新编号为连续前缀，保持原有先后顺序。
fn compact(
    assignment: &mut [Vec<usize>],
    trajectories: &mut [Vec<Option<Position>>],
    slots: usize,
) {
    let mut used = vec![false; slots];
    for places in trajectories.iter() {
        for (used, place) in used.iter_mut().zip(places) {
            *used |= place.is_some();
        }
    }
    let mut renumbered = Vec::with_capacity(slots);
    let mut count = 0_usize;
    for used in &used {
        renumbered.push(count);
        if *used {
            count = count.saturating_add(1);
        }
    }
    if count == slots {
        return;
    }
    for places in trajectories.iter_mut() {
        let mut kept: Vec<Option<Position>> = places
            .iter()
            .zip(&used)
            .filter(|(_, used)| **used)
            .map(|(place, _)| *place)
            .collect();
        kept.resize(slots, None);
        *places = kept;
    }
    for slot in assignment.iter_mut().flatten() {
        *slot = renumbered.get(*slot).copied().unwrap_or_default();
    }
}

#[cfg(test)]
mod tests {
    use super::super::analysis::analyse;
    use super::super::plan::plan;
    use super::*;
    use crate::scene::{PositionEvent, PositionTimeline, Scene, SceneObject};
    use crate::synth::{self, SynthSpec};

    fn at(x: f64) -> Position {
        Position::new(x, 0.0, 0.0).expect("测试位置应合法")
    }

    /// 只有一个对象的分析块序列，每块给出该对象的权重；对象停在原点。
    fn solo(weights: &[f64]) -> Vec<Block> {
        weights
            .iter()
            .zip(0_u64..)
            .map(|(weight, index)| Block {
                start: index.saturating_mul(4),
                middle: index.saturating_mul(4).saturating_add(2),
                sources: vec![Source {
                    weight: *weight,
                    energy: *weight,
                    position: at(0.0),
                }],
            })
            .collect()
    }

    /// 两个槽位的轨迹，每块给出两个槽位到原点的距离；`None` 表示闲置。
    fn tracks(distances: &[[Option<f64>; 2]]) -> Trajectories {
        distances
            .iter()
            .map(|pair| pair.iter().map(|distance| distance.map(at)).collect())
            .collect()
    }

    /// 唯一对象在各块的槽位。
    fn path(assignment: &Assignment) -> Vec<usize> {
        assignment.iter().flatten().copied().collect()
    }

    #[test]
    fn penalty_decides_whether_a_brief_advantage_is_worth_two_switches() {
        let blocks = solo(&[1.0, 1.0, 1.0]);
        // 槽位 1 只在中间一块更近，换过去再换回来共省下 0.1。
        let trajectories = tracks(&[
            [Some(0.2), Some(0.5)],
            [Some(0.2), Some(0.1)],
            [Some(0.2), Some(0.5)],
        ]);
        for (penalty, expected) in [
            (0.0, [0, 1, 0]),
            (0.04, [0, 1, 0]),
            (0.06, [0, 0, 0]),
            (100.0, [0, 0, 0]),
        ] {
            let assignment = assign(&blocks, &trajectories, penalty, 2);
            assert_eq!(path(&assignment), expected, "penalty={penalty}");
        }
    }

    #[test]
    fn switching_next_to_silence_is_free() {
        let trajectories = tracks(&[
            [Some(0.1), Some(0.5)],
            [Some(0.1), Some(0.5)],
            [Some(0.5), Some(0.1)],
        ]);
        // 中间一块有声时，惩罚足够大就不换簇。
        let sounding = assign(&solo(&[1.0, 1.0, 1.0]), &trajectories, 100.0, 2);
        assert_eq!(path(&sounding), [0, 0, 0]);
        // 中间一块静音时换簇没有代价；静音块按几何距离留在槽位 0。
        let silent = assign(&solo(&[1.0, 0.0, 1.0]), &trajectories, 100.0, 2);
        assert_eq!(path(&silent), [0, 0, 1]);
    }

    #[test]
    fn idle_slot_cannot_be_chosen() {
        let blocks = solo(&[1.0, 1.0, 1.0]);
        let trajectories = tracks(&[
            [Some(0.1), Some(0.5)],
            [None, Some(0.5)],
            [Some(0.1), Some(0.5)],
        ]);
        // 惩罚小时绕开闲置的一块，惩罚大时全程留在另一个槽位。
        assert_eq!(path(&assign(&blocks, &trajectories, 0.1, 2)), [0, 1, 0]);
        assert_eq!(path(&assign(&blocks, &trajectories, 100.0, 2)), [1, 1, 1]);
    }

    #[test]
    fn ties_stay_put_and_silent_objects_follow_geometry() {
        let level = tracks(&[[Some(0.3), Some(0.3)]; 3]);
        assert_eq!(
            path(&assign(&solo(&[1.0, 1.0, 1.0]), &level, 0.0, 2)),
            [0, 0, 0]
        );
        // 全程静音的对象归入几何上更近的槽位，而不是下标最小的槽位。
        let nearer = tracks(&[[Some(0.5), Some(0.1)]; 3]);
        assert_eq!(
            path(&assign(&solo(&[0.0, 0.0, 0.0]), &nearer, 1.0, 2)),
            [1, 1, 1]
        );
    }

    #[test]
    fn objective_adds_distance_and_switch_costs() {
        let blocks = solo(&[2.0, 4.0, 0.0]);
        let trajectories = tracks(&[[Some(0.25), Some(0.5)]; 3]);
        let assignment = vec![vec![0], vec![1], vec![0]];
        let cost = objective(&blocks, &assignment, &trajectories, 3.0);
        // 归属：2 × 0.25 + 4 × 0.5 + 0；换簇：3 × min(2, 4) + 3 × min(4, 0)。
        assert_eq!(cost.weighted, 0.5 + 2.0 + 6.0);
        // 等权项：0.25 + 0.5 + 0.25，加两次换簇各 3。
        assert_eq!(cost.plain, 1.0 + 6.0);
    }

    #[test]
    fn locate_weights_by_energy_and_falls_back_to_plain_mean() {
        let blocks = vec![Block {
            start: 0,
            middle: 2,
            sources: vec![
                Source {
                    weight: 3.0,
                    energy: 3.0,
                    position: at(-1.0),
                },
                Source {
                    weight: 1.0,
                    energy: 1.0,
                    position: at(1.0),
                },
                Source {
                    weight: 0.0,
                    energy: 0.0,
                    position: at(0.5),
                },
                Source {
                    weight: 0.0,
                    energy: 0.0,
                    position: at(-0.5),
                },
                Source {
                    weight: 0.0,
                    energy: 0.0,
                    position: at(0.0),
                },
            ],
        }];
        // 槽位 0 有两个有声成员和一个静音成员，槽位 1 只有静音成员，槽位 2 没有成员。
        let trajectories = locate(&blocks, &[vec![0, 0, 0, 1, 1]], 3, &[]).expect("定位应成功");
        assert_eq!(trajectories, [vec![Some(at(-0.5)), Some(at(-0.25)), None]]);
    }

    #[test]
    fn compact_renumbers_used_slots_into_a_prefix() {
        let mut assignment = vec![vec![3, 1], vec![1, 3]];
        let mut trajectories = vec![
            vec![None, Some(at(0.1)), None, Some(at(0.3))],
            vec![None, Some(at(0.2)), None, None],
        ];
        compact(&mut assignment, &mut trajectories, 4);
        assert_eq!(assignment, [[1, 0], [0, 1]]);
        assert_eq!(
            trajectories,
            [
                vec![Some(at(0.1)), Some(at(0.3)), None, None],
                vec![Some(at(0.2)), None, None, None],
            ]
        );

        // 已经是连续前缀时保持不变。
        let mut dense = vec![vec![0, 1]];
        let mut places = vec![vec![Some(at(0.1)), Some(at(0.3))]];
        compact(&mut dense, &mut places, 2);
        assert_eq!(dense, [[0, 1]]);
        assert_eq!(places, [vec![Some(at(0.1)), Some(at(0.3))]]);
    }

    /// 十二个互不相关的噪声对象，各自在整个时长内匀速移动。
    fn wandering() -> Scene {
        const FRAMES: u64 = 4_800;
        let spec = SynthSpec {
            sample_rate: 48_000,
            frames: FRAMES,
            seed: 0x474C_4F42_414C,
            amplitude: 0.25,
        };
        let noise = synth::coincident(spec, 12, at(0.0)).expect("场景应可生成");
        let objects = noise
            .objects()
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let grid = |step: usize| ((index.saturating_mul(step) % 21) as f64 - 10.0) / 10.0;
                let from = Position::new(grid(5), grid(11), 0.0).expect("位置应合法");
                let to = Position::new(grid(8), grid(13), 0.0).expect("位置应合法");
                let timeline = PositionTimeline::new(
                    from,
                    vec![PositionEvent {
                        sample: 0,
                        ramp_samples: FRAMES,
                        target: to,
                    }],
                )
                .expect("时间线应合法");
                SceneObject::new(source.id(), source.pcm().to_vec(), timeline)
            })
            .collect();
        Scene::new(48_000, FRAMES, objects).expect("场景应合法")
    }

    #[test]
    fn refinement_never_raises_the_objective() {
        const SLOTS: usize = 4;
        let blocks = analyse(&wandering(), 240).expect("分析应成功");
        assert_eq!(blocks.len(), 20);
        for penalty in [0.0, 0.5, 4.0, 1.0e6] {
            let initial: Assignment = plan(&blocks, SLOTS, &[])
                .expect("规划应成功")
                .into_iter()
                .map(|plan| plan.slot_of)
                .collect();
            let located = locate(&blocks, &initial, SLOTS, &[]).expect("定位应成功");
            let before = objective(&blocks, &initial, &located, penalty);

            let (plans, rounds) = refine(
                &blocks,
                plan(&blocks, SLOTS, &[]).expect("规划应成功"),
                SLOTS,
                penalty,
                16,
                &[],
            )
            .expect("规划应成功");
            assert!((1..=16).contains(&rounds), "rounds={rounds}");
            assert_eq!(plans.len(), blocks.len());
            let (refined, trajectories): (Assignment, Trajectories) = plans
                .into_iter()
                .map(|plan| (plan.slot_of, plan.positions))
                .unzip();
            assert!(refined.iter().flatten().all(|slot| *slot < SLOTS));
            let after = objective(&blocks, &refined, &trajectories, penalty);
            assert!(
                !before.less_than(after),
                "penalty={penalty} before={before:?} after={after:?}"
            );
        }
    }

    #[test]
    fn a_single_round_stops_after_one_assignment() {
        let blocks = analyse(&wandering(), 240).expect("分析应成功");
        let (_, rounds) = refine(
            &blocks,
            plan(&blocks, 4, &[]).expect("规划应成功"),
            4,
            0.5,
            1,
            &[],
        )
        .expect("规划应成功");
        assert_eq!(rounds, 1);
    }
}
