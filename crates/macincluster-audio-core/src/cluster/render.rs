//! 渲染：由规划结果得到输出对象的位置、尺寸与 diffuse 时间线、成员关系，并按片段混出输出 PCM。

use super::analysis::{Block, Source};
use super::panned::{Panned, Share, gain_norm};
use super::plan::Plan;
use super::{ClusterConfig, DiffuseRule, SoftTransition};
use crate::error::Result;
use crate::membership::{Membership, MembershipRow};
use crate::scene::{
    Diffuse, DiffuseTimeline, Extent, ExtentTimeline, Interpolate, ObjectId, ObjectInfo, Position,
    PositionTimeline, SceneInfo, Timeline, TimelineEvent,
};

mod handoff;

/// 一个输入对象在一个分析块内的去向。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Route {
    /// 本块所在的槽位。
    slot: usize,
    /// 上一块有声且在另一个槽位时为那个槽位；本块开头要从它淡出。
    from: Option<usize>,
}

/// 软分配下一个输入对象在一个分析块内对一个槽位的份额：块开头从 `from` 线性过渡到 `to`。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Leg {
    slot: usize,
    from: f64,
    to: f64,
}

impl Leg {
    fn at(self, progress: f64) -> f64 {
        if self.from == self.to {
            self.to
        } else {
            self.from * (1.0 - progress) + self.to * progress
        }
    }

    fn normalized(self, progress: f64, scale: f64) -> f64 {
        (self.at(progress) * scale).min(1.0)
    }
}

/// 入块淡化和可选的块尾预交接。短尾按实际长度计算，时间坐标独立于 PCM 分片。
#[derive(Debug, Clone, PartialEq)]
struct SoftBlock {
    entry: Vec<Leg>,
    exit: Option<Box<[Leg]>>,
    entry_ramp: Ramp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ramp {
    Block,
    Fade,
    FromBoundary,
    ToBoundary,
}

#[derive(Clone, Copy)]
struct Span<'a> {
    legs: &'a [Leg],
    offset: u64,
    remaining: u64,
    fade: u64,
    ramp: Ramp,
}

impl<'a> Span<'a> {
    fn progress(self, index: u64) -> f64 {
        let n = self.offset.saturating_add(index);
        if n >= self.fade {
            return 1.0;
        }
        match self.ramp {
            Ramp::Block | Ramp::Fade => (n as f64 + 1.0) / (self.fade as f64 + 1.0),
            Ramp::FromBoundary => n as f64 / self.fade as f64,
            Ramp::ToBoundary => (n as f64 + 1.0) / self.fade as f64,
        }
    }

    fn shares(self, law: f64) -> impl Iterator<Item = Share> + 'a {
        let progress = self.progress(0);
        let scale = if needs_normalization(self.legs, law) {
            normalization_scale(self.legs, progress, law)
        } else {
            1.0
        };
        self.legs
            .iter()
            .map(move |leg| Share {
                slot: leg.slot,
                gain: leg.normalized(progress, scale),
            })
            .filter(|s| s.gain > 0.0)
    }
}

impl SoftBlock {
    fn span(&self, within: u64, length: u64, fade: u64) -> Span<'_> {
        let mut entry_length = length;
        if let Some(exit) = &self.exit {
            // 给相邻的两次交接各留一段；前置淡出最多占用半块。
            let tail = fade.min(length / 2);
            entry_length = length.saturating_sub(tail);
            if within >= entry_length {
                return Span {
                    legs: exit,
                    offset: within.saturating_sub(entry_length),
                    remaining: length.saturating_sub(within),
                    fade: tail,
                    ramp: Ramp::ToBoundary,
                };
            }
        }
        Span {
            legs: &self.entry,
            offset: within,
            remaining: entry_length.saturating_sub(within),
            fade: if self.entry_ramp == Ramp::Block {
                length
            } else {
                fade.min(length)
            },
            ramp: self.entry_ramp,
        }
    }
}

/// 每个输入对象在每块内的去向。
#[derive(Debug, Clone, PartialEq)]
enum Routes {
    /// 硬分配：每块只进一个槽位。
    Hard(Vec<Vec<Route>>),
    /// 软分配：每块按份额进若干槽位。
    Soft { legs: Vec<Vec<SoftBlock>>, law: f64 },
}

/// 按块混音所需的全部信息，不含 PCM。
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Mixing {
    block_frames: u64,
    crossfade_frames: u64,
    /// 每个输入对象的增益。
    gains: Vec<f64>,
    routes: Routes,
}

impl Mixing {
    /// 输入对象数。
    pub(super) fn inputs(&self) -> usize {
        match &self.routes {
            Routes::Hard(routes) => routes.len(),
            Routes::Soft { legs, .. } => legs.len(),
        }
    }

    /// 输入对象 `input` 在采样 `sample` 上送到各输出对象的份额，不含对象增益，规则与 [`mix`] 相同。
    /// 结果按输出对象序号写入 `out`，份额为零的输出不写入；`input` 或 `sample` 超出范围时 `out` 为空。
    pub(super) fn shares_at(
        &self,
        input: usize,
        sample: u64,
        frames: u64,
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        if sample >= frames {
            return;
        }
        let block_frames = self.block_frames;
        let block_start = sample.saturating_sub(sample.checked_rem(block_frames).unwrap_or(0));
        let block_length = block_start
            .saturating_add(block_frames)
            .min(frames)
            .saturating_sub(block_start);
        let within = sample.saturating_sub(block_start);
        let Ok(block) = usize::try_from(sample.checked_div(block_frames).unwrap_or(0)) else {
            return;
        };
        match &self.routes {
            Routes::Soft { legs, law } => {
                let Some(legs) = legs.get(input).and_then(|legs| legs.get(block)) else {
                    return;
                };
                let span = legs.span(within, block_length, self.crossfade_frames);
                out.extend(span.shares(*law).map(|share| (share.slot, share.gain)));
            }
            Routes::Hard(routes) => {
                let Some(route) = routes.get(input).and_then(|routes| routes.get(block)) else {
                    return;
                };
                let fade = self.crossfade_frames.min(block_length);
                // 与 `segment` 相同的线性淡化：块内第 `within` 个采样的淡入系数。
                let ramp = (within < fade).then(|| (within as f32 + 1.0) / (fade as f32 + 1.0));
                match (route.from, ramp) {
                    (Some(before), Some(ramp)) => {
                        let mut pair = [
                            (route.slot, f64::from(ramp)),
                            (before, f64::from(1.0 - ramp)),
                        ];
                        pair.sort_by_key(|(slot, _)| *slot);
                        out.extend(pair.into_iter().filter(|(_, share)| *share != 0.0));
                    }
                    _ => out.push((route.slot, 1.0)),
                }
            }
        }
    }
}

/// 由规划结果得到输出场景元数据、成员关系和混音信息。
pub(super) fn layout(
    input: &SceneInfo,
    config: ClusterConfig,
    blocks: &[Block],
    plans: &[Plan],
) -> Result<(SceneInfo, Membership, Mixing)> {
    let timelines = (0..config.budget)
        .map_while(|slot| {
            timelines(slot, input.objects(), blocks, plans, config.diffuse).transpose()
        })
        .collect::<Result<Vec<Tracks>>>()?;

    let mut rows = Vec::with_capacity(input.objects().len());
    let mut routes = Vec::with_capacity(input.objects().len());
    for (index, object) in input.objects().iter().enumerate() {
        let mut slots = Vec::with_capacity(blocks.len());
        let mut own = Vec::with_capacity(blocks.len());
        let mut previous: Option<usize> = None;
        for (plan, analysis) in plans.iter().zip(blocks) {
            let slot = plan.slot_of.get(index).copied().unwrap_or_default();
            own.push(Route {
                slot,
                from: previous.filter(|before| *before != slot),
            });
            slots.push(slot_id(slot));
            previous = analysis
                .sources
                .get(index)
                .filter(|source| source.sounding())
                .map(|_| slot);
        }
        rows.push(MembershipRow {
            input: object.id(),
            outputs: slots,
        });
        routes.push(own);
    }

    let objects = timelines
        .into_iter()
        .enumerate()
        .map(|(slot, tracks)| {
            ObjectInfo::new(slot_id(slot), tracks.position)
                .with_extent(tracks.extent)
                .with_diffuse(tracks.diffuse)
        })
        .collect();
    Ok((
        SceneInfo::new(input.sample_rate(), input.frames(), objects)?,
        Membership::new(config.block_frames, rows)?,
        Mixing {
            block_frames: config.block_frames,
            crossfade_frames: config.crossfade_frames,
            gains: input.objects().iter().map(ObjectInfo::gain).collect(),
            routes: Routes::Hard(routes),
        },
    ))
}

/// 由软分配的规划结果得到输出场景元数据、成员关系和混音信息。
///
/// 按选定时序线性插值并逐采样归一。上一块无声时直接起音。
/// 成员关系记录本块目标份额最大的槽位，尺寸和 diffuse 按实际混音份额加权。
pub(super) fn layout_panned(
    input: &SceneInfo,
    config: ClusterConfig,
    blocks: &[Block],
    panned: &Panned,
    timing: SoftTransition,
) -> Result<(SceneInfo, Membership, Mixing)> {
    let jumps = match timing {
        SoftTransition::Handoff { min_distance, .. } => {
            handoff::jumps(blocks, panned, min_distance)
        }
        _ => Vec::new(),
    };
    let schedule = Schedule {
        jumps,
        fade: timing.frames(config.block_frames),
    };
    let mut rows = Vec::with_capacity(input.objects().len());
    let mut legs = Vec::with_capacity(input.objects().len());
    for (index, object) in input.objects().iter().enumerate() {
        let mut outputs = Vec::with_capacity(blocks.len());
        let mut own: Vec<SoftBlock> = Vec::with_capacity(blocks.len());
        let mut previous: Option<&[Share]> = None;
        for (t, (shares, block)) in panned.shares.iter().zip(blocks).enumerate() {
            let current = shares.get(index).map_or(&[][..], Vec::as_slice);
            let sounding = block.sources.get(index).is_some_and(Source::sounding);
            let before = previous.unwrap_or(current);
            let moving = schedule
                .jumps
                .get(t)
                .filter(|mask| !mask.is_empty() && sounding && previous.is_some());
            let bridge = moving.and_then(|mask| handoff::bridge(before, current, mask, panned.law));
            let boundary = bridge.as_deref().unwrap_or(before);
            if let Some(mask) = moving
                && let Some(last) = own.last_mut()
                && (boundary != before
                    || last.entry.iter().any(|leg| {
                        leg.from > 0.0
                            && leg.to == 0.0
                            && mask.get(leg.slot) == Some(&handoff::Motion::Jump)
                    }))
            {
                // 原块首淡化可能还在进行。由前置窗前最后一个真实份额接起，窗外采样保持原时序。
                let length = config.block_frames;
                let prior = length
                    .saturating_sub(schedule.fade.min(length / 2))
                    .saturating_sub(1);
                let start: Vec<_> = last
                    .span(prior, length, schedule.fade)
                    .shares(panned.law)
                    .collect();
                last.exit = Some(transition(&start, boundary).into_boxed_slice());
            }
            own.push(SoftBlock {
                entry: transition(boundary, current),
                exit: None,
                entry_ramp: match (timing, bridge.is_some()) {
                    (_, true) => Ramp::FromBoundary,
                    (SoftTransition::Fade { .. }, false) => Ramp::Fade,
                    _ => Ramp::Block,
                },
            });
            let dominant = current
                .iter()
                .fold(None, |best: Option<Share>, share| match best {
                    Some(best) if best.gain >= share.gain => Some(best),
                    _ => Some(*share),
                })
                .map_or(0, |share| share.slot);
            outputs.push(slot_id(dominant));
            previous = sounding.then_some(current);
        }
        rows.push(MembershipRow {
            input: object.id(),
            outputs,
        });
        legs.push(own);
    }

    let slots = panned.places.first().map_or(0, Vec::len);
    let objects = (0..slots)
        .map_while(|slot| {
            panned_tracks(slot, input, config, blocks, panned, &legs, &schedule).transpose()
        })
        .enumerate()
        .map(|(slot, tracks)| {
            tracks.map(|tracks| {
                ObjectInfo::new(slot_id(slot), tracks.position)
                    .with_extent(tracks.extent)
                    .with_diffuse(tracks.diffuse)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((
        SceneInfo::new(input.sample_rate(), input.frames(), objects)?,
        Membership::new(config.block_frames, rows)?,
        Mixing {
            block_frames: config.block_frames,
            crossfade_frames: schedule.fade,
            gains: input.objects().iter().map(ObjectInfo::gain).collect(),
            routes: Routes::Soft {
                legs,
                law: panned.law,
            },
        },
    ))
}

/// 从上一块的份额过渡到本块的份额：两边出现过的槽位各一条，按槽位升序。
fn transition(before: &[Share], after: &[Share]) -> Vec<Leg> {
    let mut legs: Vec<Leg> = after
        .iter()
        .map(|share| Leg {
            slot: share.slot,
            from: before
                .iter()
                .find(|earlier| earlier.slot == share.slot)
                .map_or(0.0, |earlier| earlier.gain),
            to: share.gain,
        })
        .collect();
    legs.extend(
        before
            .iter()
            .filter(|earlier| after.iter().all(|share| share.slot != earlier.slot))
            .map(|earlier| Leg {
                slot: earlier.slot,
                from: earlier.gain,
                to: 0.0,
            }),
    );
    legs.sort_by_key(|leg| leg.slot);
    legs
}

fn needs_normalization(legs: &[Leg], law: f64) -> bool {
    // 幅度归一的两个端点线性插值后，份额之和仍为 1。
    law != 1.0 && legs.iter().any(|leg| leg.from != leg.to)
}

fn normalization_scale(legs: &[Leg], progress: f64, law: f64) -> f64 {
    gain_norm(legs.iter().map(|leg| leg.at(progress)), law).recip()
}

struct Schedule {
    jumps: Vec<Vec<handoff::Motion>>,
    fade: u64,
}

/// 软分配下一个槽位的三条时间线，规则同 [`timelines`]，成员权重乘以份额的平方；
/// 槽位在任何块都没有位置时为 `None`。
fn panned_tracks(
    slot: usize,
    input: &SceneInfo,
    config: ClusterConfig,
    blocks: &[Block],
    panned: &Panned,
    routes: &[Vec<SoftBlock>],
    schedule: &Schedule,
) -> Result<Option<Tracks>> {
    if let Some(source) = panned.bases.get(slot).and_then(|&i| input.objects().get(i)) {
        return Ok(Some(Tracks {
            position: PositionTimeline::fixed(source.position().initial()),
            extent: ExtentTimeline::fixed(if panned.point_extents {
                Extent::POINT
            } else {
                source.extent().initial()
            }),
            diffuse: DiffuseTimeline::fixed(match config.diffuse {
                DiffuseRule::Zero => Diffuse::NONE,
                DiffuseRule::NativeBases | DiffuseRule::Blend => source.diffuse().initial(),
            }),
        }));
    }
    let mut fallback: Option<Position> = None;
    let mut last_place: Option<Position> = None;
    let mut positions = Vec::with_capacity(blocks.len());
    let mut extents = Vec::with_capacity(blocks.len());
    let mut diffuses =
        (config.diffuse == DiffuseRule::Blend).then(|| Vec::with_capacity(blocks.len()));
    for (index, (block, places)) in blocks.iter().zip(&panned.places).enumerate() {
        let place = places.get(slot).copied().flatten();
        fallback = fallback.or(place);
        last_place = place.or(last_place);
        let length = config
            .block_frames
            .min(input.frames().saturating_sub(block.start));
        let members_at = |within| -> Vec<(Source, &ObjectInfo)> {
            block
                .sources
                .iter()
                .zip(routes)
                .zip(input.objects())
                .filter(|((source, _), _)| source.sounding())
                .filter_map(|((source, route), object)| {
                    let span = route.get(index)?.span(within, length, schedule.fade);
                    let leg = span.legs.iter().find(|leg| leg.slot == slot)?;
                    let progress = span.progress(0);
                    let scale = if needs_normalization(span.legs, panned.law) {
                        normalization_scale(span.legs, progress, panned.law)
                    } else {
                        1.0
                    };
                    let gain = leg.normalized(progress, scale);
                    let energy = (source.energy * gain) * gain;
                    (energy > 0.0).then_some((
                        Source {
                            weight: (source.weight * gain) * gain,
                            energy,
                            position: source.position,
                        },
                        object,
                    ))
                })
                .collect()
        };
        let mut members = members_at(block.middle.saturating_sub(block.start));
        // 短淡化或前置交接可能只在块首或块尾送入有声信号。
        let timed_edges = if schedule.jumps.is_empty() {
            schedule.fade != config.block_frames
        } else {
            [index, index.saturating_add(1)]
                .iter()
                .any(|&i| schedule.jumps.get(i).is_some_and(|row| !row.is_empty()))
        };
        if members.is_empty() && timed_edges {
            members = members_at(0);
            if members.is_empty() {
                members = members_at(length.saturating_sub(1));
            }
        }
        // 本块没有规划位置的槽位仍可能在淡出，沿用最近的规划位置。
        let position = last_place.filter(|_| !members.is_empty());
        // 尺寸只靠份额展开表示时，输出对象全程为点声源。
        let extent = position
            .filter(|_| !panned.point_extents)
            .map(|_| {
                blend(
                    members
                        .iter()
                        .map(|(source, object)| (source, object.extent().at(block.middle))),
                    |extent| [extent.x(), extent.y(), extent.z()],
                    |[x, y, z]| Extent::new(x, y, z),
                )
            })
            .transpose()?;
        if let Some(values) = &mut diffuses {
            let diffuse = position
                .map(|_| {
                    blend(
                        members
                            .iter()
                            .map(|(source, object)| (source, object.diffuse().at(block.middle))),
                        |diffuse| [diffuse.value()],
                        |[value]| Diffuse::new(value),
                    )
                })
                .transpose()?;
            values.push(diffuse);
        }
        positions.push(position);
        extents.push(extent);
    }
    let jumps = |index: usize| {
        schedule.jumps.get(index).and_then(|row| row.get(slot)) == Some(&handoff::Motion::Jump)
    };
    let Some(position) = connect(blocks, &positions, fallback, jumps)? else {
        return Ok(None);
    };
    let extent = connect(blocks, &extents, Some(Extent::POINT), jumps)?
        .unwrap_or_else(|| ExtentTimeline::fixed(Extent::POINT));
    let diffuse = match diffuses {
        Some(values) => connect(blocks, &values, None, jumps)?.unwrap_or_default(),
        None => DiffuseTimeline::default(),
    };
    Ok(Some(Tracks {
        position,
        extent,
        diffuse,
    }))
}

/// 把从 `cursor` 起的一段输入混到输出。输出须已清零；片段长度已校验。
pub(super) fn mix(
    mixing: &Mixing,
    frames: u64,
    cursor: u64,
    input: &[&[f32]],
    output: &mut [&mut [f32]],
) {
    let length = input.first().map_or(0, |slice| slice.len());
    let block_frames = mixing.block_frames;
    let mut scales = Vec::new();
    let mut offset = 0_usize;
    while offset < length {
        let position = cursor.saturating_add(u64::try_from(offset).unwrap_or(u64::MAX));
        let block_start = position.saturating_sub(position.checked_rem(block_frames).unwrap_or(0));
        let block_end = block_start.saturating_add(block_frames).min(frames);
        let within_block = position.saturating_sub(block_start);
        let block_length = block_end.saturating_sub(block_start);
        let take = usize::try_from(block_end.saturating_sub(position))
            .unwrap_or(usize::MAX)
            .min(length.saturating_sub(offset));
        let until = offset.saturating_add(take);
        let block =
            usize::try_from(position.checked_div(block_frames).unwrap_or(0)).unwrap_or(usize::MAX);
        if let Routes::Soft { legs, law } = &mixing.routes {
            for ((source, legs), gain) in input.iter().zip(legs).zip(&mixing.gains) {
                let Some(route) = legs.get(block) else {
                    continue;
                };
                let mut start = offset;
                while start < until {
                    let relative = u64::try_from(start.saturating_sub(offset)).unwrap_or(u64::MAX);
                    let span = route.span(
                        within_block.saturating_add(relative),
                        block_length,
                        mixing.crossfade_frames,
                    );
                    let end = start
                        .saturating_add(usize::try_from(span.remaining).unwrap_or(usize::MAX))
                        .min(until);
                    let Some(samples) = source.get(start..end) else {
                        break;
                    };
                    scales.clear();
                    if needs_normalization(span.legs, *law) {
                        scales.extend(
                            (0_u64..)
                                .take(samples.len())
                                .map(|i| normalization_scale(span.legs, span.progress(i), *law)),
                        );
                    }
                    for leg in span.legs {
                        if let Some(destination) = output
                            .get_mut(leg.slot)
                            .and_then(|pcm| pcm.get_mut(start..end))
                        {
                            panned_segment(destination, samples, *gain, *leg, span, &scales);
                        }
                    }
                    start = end;
                }
            }
            offset = until;
            continue;
        }
        let Routes::Hard(routes) = &mixing.routes else {
            return;
        };
        // 与按整块渲染时相同：淡化长度不超过本块长度。
        let fade = usize::try_from(mixing.crossfade_frames.min(block_length)).unwrap_or(usize::MAX);
        let within = usize::try_from(within_block).unwrap_or(usize::MAX);
        for ((source, routes), gain) in input.iter().zip(routes).zip(&mixing.gains) {
            let (Some(route), Some(source)) = (routes.get(block), source.get(offset..until)) else {
                continue;
            };
            let incoming = if route.from.is_some() { fade } else { 0 };
            if let Some(destination) = output
                .get_mut(route.slot)
                .and_then(|pcm| pcm.get_mut(offset..until))
            {
                segment(destination, source, *gain, incoming, within, Fade::In);
            }
            if let Some(destination) = route
                .from
                .filter(|_| fade > 0)
                .and_then(|before| output.get_mut(before))
                .and_then(|pcm| pcm.get_mut(offset..until))
            {
                segment(destination, source, *gain, fade, within, Fade::Out);
            }
        }
        offset = until;
    }
}

fn slot_id(slot: usize) -> ObjectId {
    ObjectId(u64::try_from(slot).unwrap_or(u64::MAX))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fade {
    In,
    Out,
}

/// 把一段源信号乘增益后加到目标上。`within` 是这一段在块内的起点，块开头 `fade` 个样本内做线性淡化；
/// 淡出只作用于淡化区间。淡化区间与其后的直通区间分成两个循环，后者不带分支。
fn segment(
    destination: &mut [f32],
    source: &[f32],
    gain: f64,
    fade: usize,
    within: usize,
    direction: Fade,
) {
    let faded = fade
        .saturating_sub(within)
        .min(destination.len())
        .min(source.len());
    let (Some((faded_part, direct)), Some((faded_source, direct_source))) = (
        destination.split_at_mut_checked(faded),
        source.split_at_checked(faded),
    ) else {
        return;
    };
    let steps = fade as f32 + 1.0;
    for (index, (output, sample)) in (within..).zip(faded_part.iter_mut().zip(faded_source)) {
        let sample = (f64::from(*sample) * gain) as f32;
        let ramp = (index as f32 + 1.0) / steps;
        *output += match direction {
            Fade::In => sample * ramp,
            Fade::Out => sample * (1.0 - ramp),
        };
    }
    if direction == Fade::In {
        for (output, sample) in direct.iter_mut().zip(direct_source) {
            *output += (f64::from(*sample) * gain) as f32;
        }
    }
}

/// 把一段源信号乘增益和份额后加到目标上。需要重新归一时，`scales` 给出各采样的共同缩放因子。
fn panned_segment(
    destination: &mut [f32],
    source: &[f32],
    gain: f64,
    leg: Leg,
    span: Span<'_>,
    scales: &[f64],
) {
    if leg.from == leg.to && scales.is_empty() {
        let effective = gain * leg.to;
        if effective != 0.0 {
            for (output, sample) in destination.iter_mut().zip(source) {
                *output += (f64::from(*sample) * effective) as f32;
            }
        }
        return;
    }
    let scales = scales.iter().copied().chain(std::iter::repeat(1.0));
    for (index, ((output, sample), scale)) in
        (0_u64..).zip(destination.iter_mut().zip(source).zip(scales))
    {
        let progress = span.progress(index);
        let share = leg.normalized(progress, scale);
        *output += (f64::from(*sample) * gain * share) as f32;
    }
}

/// 一个输出对象的三条时间线。
struct Tracks {
    position: PositionTimeline,
    extent: ExtentTimeline,
    diffuse: DiffuseTimeline,
}

/// 一个槽位的时间线；槽位从未被规划使用时为 `None`。
///
/// 槽位在某块“有声”指它在该块有原始能量为正的成员。位置取规划给出的槽位位置；尺寸取有声成员按规划权重的加权平均，
/// 与位置质心同权，成员取值全部相同时直接取该值，见 [`blend`]。diffuse 按 `rule`：全程为 0，或与尺寸
/// 同样取加权平均。各条时间线按同一规则连成，见 [`connect`]。全程没有有声块的槽位，位置用首次规划的位置，
/// 尺寸为点声源，diffuse 为 0。
fn timelines(
    slot: usize,
    objects: &[ObjectInfo],
    blocks: &[Block],
    plans: &[Plan],
    rule: DiffuseRule,
) -> Result<Option<Tracks>> {
    let mut fallback: Option<Position> = None;
    let mut positions = Vec::with_capacity(blocks.len());
    let mut extents = Vec::with_capacity(blocks.len());
    let mut diffuses = (rule == DiffuseRule::Blend).then(|| Vec::with_capacity(blocks.len()));
    for (block, plan) in blocks.iter().zip(plans) {
        let position = plan.positions.get(slot).copied().flatten();
        fallback = fallback.or(position);
        let members = || {
            block
                .sources
                .iter()
                .zip(&plan.slot_of)
                .zip(objects)
                .filter_map(|((source, assigned), object)| {
                    (*assigned == slot && source.sounding()).then_some((source, object))
                })
        };
        let voiced = members().next().is_some();
        let position = position.filter(|_| voiced);
        let extent = position
            .map(|_| {
                blend(
                    members().map(|(source, object)| (source, object.extent().at(block.middle))),
                    |extent| [extent.x(), extent.y(), extent.z()],
                    |[x, y, z]| Extent::new(x, y, z),
                )
            })
            .transpose()?;
        if let Some(values) = &mut diffuses {
            let diffuse = position
                .map(|_| {
                    blend(
                        members()
                            .map(|(source, object)| (source, object.diffuse().at(block.middle))),
                        |diffuse| [diffuse.value()],
                        |[value]| Diffuse::new(value),
                    )
                })
                .transpose()?;
            values.push(diffuse);
        }
        positions.push(position);
        extents.push(extent);
    }
    let Some(position) = connect(blocks, &positions, fallback, |_| false)? else {
        return Ok(None);
    };
    let extent = connect(blocks, &extents, Some(Extent::POINT), |_| false)?
        .unwrap_or_else(|| ExtentTimeline::fixed(Extent::POINT));
    let diffuse = match diffuses {
        Some(values) => connect(blocks, &values, None, |_| false)?.unwrap_or_default(),
        None => DiffuseTimeline::default(),
    };
    Ok(Some(Tracks {
        position,
        extent,
        diffuse,
    }))
}

/// 有声成员某项属性的能量加权平均，按 `parts` 给出的分量分别平均。成员不能为空，权重都为正。
///
/// 这是工程选择，没有引用外部算法：一个输出对象只能有一个尺寸和一个 diffuse，取值差别大的成员
/// 合在一起时都会失真。取值全部相同时直接返回该值，避免加权求和的舍入带来逐块的微小变化。
/// 合法取值的凸组合仍在范围内，`build` 之前的钳制只吸收舍入；两项属性的分量范围都是 `[0, 1]`。
fn blend<'a, T: Copy + PartialEq, const N: usize>(
    members: impl Iterator<Item = (&'a Source, T)>,
    parts: impl Fn(T) -> [f64; N],
    build: impl Fn([f64; N]) -> Result<T>,
) -> Result<T> {
    let mut first: Option<T> = None;
    let mut uniform = true;
    // 按规划权重和按原始能量的加权和；规划权重全为零时退回原始能量，与质心的规则相同。
    let mut sums = [[0.0_f64; N]; 2];
    let mut totals = [0.0_f64; 2];
    for (source, current) in members {
        uniform &= first.is_none_or(|first| first == current);
        first = first.or(Some(current));
        for ((sum, total), weight) in sums
            .iter_mut()
            .zip(&mut totals)
            .zip([source.weight, source.energy])
        {
            for (sum, part) in sum.iter_mut().zip(parts(current)) {
                *sum += weight * part;
            }
            *total += weight;
        }
    }
    let [(weighted, weight), (raw, energy)] = [(sums[0], totals[0]), (sums[1], totals[1])];
    let (sums, total) = if weight > 0.0 {
        (weighted, weight)
    } else {
        (raw, energy)
    };
    match first {
        Some(current) if uniform => Ok(current),
        _ => build(sums.map(|sum| (sum / total).clamp(0.0, 1.0))),
    }
}

/// 把槽位逐块的取值连成时间线。`values` 与 `blocks` 一一对应，槽位在该块无声或闲置时为 `None`。
///
/// 相邻两个有声块之间，从前一块中点线性过渡到后一块中点；无声时保持最近的有声值，恢复发声时在块起点
/// 直接跳到新值。一个有声块都没有时用 `fallback` 作为全程不变的值，`fallback` 也为 `None` 时返回 `None`。
fn connect<T: Interpolate>(
    blocks: &[Block],
    values: &[Option<T>],
    fallback: Option<T>,
    jump: impl Fn(usize) -> bool,
) -> Result<Option<Timeline<T>>> {
    let mut initial: Option<T> = None;
    let mut events = Vec::new();
    let mut adjacent: Option<(u64, T)> = None;
    let mut current: Option<T> = None;
    for (index, (block, value)) in blocks.iter().zip(values).enumerate() {
        if let Some(value) = *value {
            if initial.is_none() {
                initial = Some(value);
            } else if let Some((middle, before)) = adjacent
                && !jump(index)
            {
                if value != before {
                    events.push(TimelineEvent {
                        sample: middle,
                        ramp_samples: block.middle.saturating_sub(middle),
                        target: value,
                    });
                }
            } else if current != Some(value) {
                events.push(TimelineEvent {
                    sample: block.start,
                    ramp_samples: 0,
                    target: value,
                });
            }
            current = Some(value);
        }
        adjacent = value.map(|value| (block.middle, value));
    }
    initial
        .or(fallback)
        .map(|initial| Timeline::new(initial, events))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoff_empties_the_moving_slot_on_both_sides_of_the_jump() {
        let place = |x| Position::new(x, 0.0, 0.0).expect("位置合法");
        let objects = [-1.0, 1.0, -0.8]
            .into_iter()
            .zip(0_u64..)
            .map(|(x, id)| {
                let size = if id == 1 { 0.75 } else { 0.25 };
                ObjectInfo::new(ObjectId(id), PositionTimeline::fixed(place(x)))
                    .with_extent(ExtentTimeline::fixed(
                        Extent::new(size, size, size).expect("尺寸合法"),
                    ))
                    .with_diffuse(DiffuseTimeline::fixed(
                        Diffuse::new(size).expect("diffuse 合法"),
                    ))
            })
            .collect();
        let info = SceneInfo::new(48_000, 17, objects).expect("场景合法");
        let blocks: Vec<_> = [(0, 4), (8, 12), (16, 16)]
            .into_iter()
            .map(|(start, middle)| Block {
                start,
                middle,
                sources: info
                    .objects()
                    .iter()
                    .map(|o| Source {
                        weight: 1.0,
                        energy: 1.0,
                        position: o.position().at(middle),
                    })
                    .collect(),
            })
            .collect();
        let sends = |slots: [usize; 3]| slots.map(|slot| vec![Share { slot, gain: 1.0 }]).to_vec();
        let panned = Panned {
            bases: Vec::new(),
            law: 1.0,
            point_extents: false,
            places: [-1.0, 1.0, -1.0]
                .map(|x| vec![Some(place(x)), Some(place(-0.8))])
                .to_vec(),
            shares: vec![sends([0, 1, 1]), sends([1, 0, 1]), sends([0, 1, 1])],
        };
        let config = ClusterConfig {
            budget: 2,
            block_frames: 8,
            crossfade_frames: 3,
            planning: crate::Planning::GlobalPanned {
                switch_penalty: 2.0,
                iterations: 16,
                sharing: crate::Sharing::Distance {
                    neighbours: 2,
                    rolloff: 2.0,
                    law: 1.0,
                },
            },
            diffuse: DiffuseRule::Blend,
        };
        let make =
            |timing| layout_panned(&info, config, &blocks, &panned, timing).expect("布局合法");
        let (base, members, _) = make(SoftTransition::Block);
        let (short, _, _) = make(SoftTransition::Fade { frames: 3 });
        for control in [base, short] {
            let slot = control.objects().first().expect("旧槽位");
            assert!(slot.position().at(7).x() > -1.0);
        }
        let (out, handoff_members, mix_plan) = make(SoftTransition::Handoff {
            frames: 3,
            min_distance: 0.3,
        });
        assert_eq!(handoff_members, members);
        let slot = out.objects().first().expect("旧槽位");
        assert_eq!(slot.position().at(7), place(-1.0));
        assert_eq!(slot.position().at(8), place(1.0));
        assert_eq!(slot.extent().at(7).x(), 0.25);
        assert_eq!(slot.extent().at(8).x(), 0.75);
        assert_eq!(slot.diffuse().at(7).value(), 0.25);
        assert_eq!(slot.diffuse().at(8).value(), 0.75);
        for input in 0..3 {
            let mut signal = vec![vec![0.0_f32; 17]; 3];
            signal.get_mut(input).expect("输入存在").fill(1.0);
            let signal: Vec<_> = signal.iter().map(Vec::as_slice).collect();
            let mut pcm = [[0.0_f32; 17]; 2];
            mix(
                &mix_plan,
                17,
                0,
                &signal,
                &mut pcm.each_mut().map(|p| p.as_mut_slice()),
            );
            let [a, b] = pcm;
            let mut shares = Vec::new();
            for (n, (a, b)) in (0_u64..).zip(a.into_iter().zip(b)) {
                mix_plan.shares_at(input, n, 17, &mut shares);
                assert_eq!(
                    a,
                    shares
                        .iter()
                        .find(|(slot, _)| *slot == 0)
                        .map_or(0.0, |s| s.1 as f32)
                );
                assert!((a + b - 1.0).abs() < f32::EPSILON);
                if matches!(n, 7 | 8 | 15 | 16) {
                    assert_eq!(a, 0.0, "边界两侧的持续信号都已交出");
                }
            }
        }

        // 同时交换两个槽位时无人能接替。原有连续运动和每个采样的归一份额都需保留。
        let mut swap = panned;
        for (positions, x) in swap.places.iter_mut().zip([1.0, -1.0, 1.0]) {
            *positions.last_mut().expect("第二个位置") = Some(place(x));
        }
        let run = |timing| layout_panned(&info, config, &blocks, &swap, timing).expect("布局合法");
        let (control, _, ordinary) = run(SoftTransition::Block);
        let (result, _, kept) = run(SoftTransition::Handoff {
            frames: 3,
            min_distance: 0.3,
        });
        assert_eq!(result, control);
        let (mut wanted, mut actual) = (Vec::new(), Vec::new());
        for input in 0..3 {
            for n in 0..17 {
                ordinary.shares_at(input, n, 17, &mut wanted);
                kept.shares_at(input, n, 17, &mut actual);
                assert_eq!(wanted, actual);
            }
        }
    }

    #[test]
    fn crossfade_preserves_effective_samples_with_extreme_gain() {
        for (pcm, gain) in [(1e-40_f32, 1e40), (1e38_f32, 1e-46)] {
            let source = [pcm; 4];
            let expected = (f64::from(pcm) * gain) as f32;
            assert!(expected > 0.0 && expected.is_finite());
            let mut incoming = [0.0_f32; 4];
            let mut outgoing = [0.0_f32; 4];
            segment(&mut incoming, &source, gain, 2, 0, Fade::In);
            segment(&mut outgoing, &source, gain, 2, 0, Fade::Out);
            for (into, out) in incoming.into_iter().zip(outgoing) {
                assert!(((into + out) / expected - 1.0).abs() < 2.0 * f32::EPSILON);
            }
            assert_eq!(incoming.get(2..), Some([expected; 2].as_slice()));
            assert_eq!(outgoing.get(2..), Some([0.0; 2].as_slice()));
        }
    }

    #[test]
    fn a_fade_split_across_segments_matches_one_segment() {
        let source: Vec<f32> = (0..6_u16)
            .map(|value| f32::from(value) * 0.1 + 0.05)
            .collect();
        for direction in [Fade::In, Fade::Out] {
            let mut whole = [0.0_f32; 6];
            segment(&mut whole, &source, 0.7, 4, 0, direction);
            let mut split = [0.0_f32; 6];
            let (head, tail) = split.split_at_mut(3);
            let (first, second) = source.split_at(3);
            segment(head, first, 0.7, 4, 0, direction);
            segment(tail, second, 0.7, 4, 3, direction);
            assert_eq!(whole, split);
        }
    }
}
