//! 把母版模型里的一个对象转成场景对象的元数据：位置、尺寸与 diffuse 时间线，增益与激活状态。
//!
//! 随时间变化的增益和激活状态记成[增益包络](Envelope)，读音频时按片段乘进 PCM。

use macin_atmos::{Gain, ObjectSpec, ObjectUpdate};
use macincluster_audio_core::{
    Diffuse, DiffuseEvent, DiffuseTimeline, Extent, ExtentEvent, ExtentTimeline, ObjectId,
    ObjectInfo, Position, PositionEvent, PositionTimeline,
};

use crate::error::{Error, Result};

/// 一个对象的转换结果。
#[derive(Debug)]
pub(crate) struct Converted {
    pub(crate) info: ObjectInfo,
    /// 增益或激活状态随时间变化时，要乘进 PCM 的包络；全程不变时为 `None`。
    pub(crate) envelope: Option<Envelope>,
    /// 对象在某个时刻带有非零尺寸。
    pub(crate) sized: bool,
    /// 对象在某个时刻带有非零 diffuse。
    pub(crate) diffused: bool,
}

/// 一段线性过渡：从 `start` 起历时 `length`，由 `from` 变到 `to`。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ramp {
    start: u64,
    length: u64,
    from: f64,
    to: f64,
}

impl Ramp {
    const fn held(value: f64) -> Self {
        Self {
            start: 0,
            length: 0,
            from: value,
            to: value,
        }
    }

    fn at(self, sample: u64) -> f64 {
        let done = sample.saturating_sub(self.start);
        if done >= self.length {
            self.to
        } else {
            self.from + (self.to - self.from) * (done as f64 / self.length as f64)
        }
    }
}

/// 从 `start` 起、到下一段开始为止生效的增益与激活状态。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
    start: u64,
    gain: Ramp,
    active: bool,
}

impl Span {
    /// 整段内不变的乘数；乘数随时间变化时为 `None`。
    fn constant(self) -> Option<f64> {
        if !self.active {
            Some(0.0)
        } else if self.gain.length == 0 || self.gain.from == self.gain.to {
            Some(self.gain.to)
        } else {
            None
        }
    }

    fn factor(self, sample: u64) -> f64 {
        if self.active {
            self.gain.at(sample)
        } else {
            0.0
        }
    }
}

/// 随时间变化的增益与激活状态，按采样位置乘进 PCM。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Envelope {
    /// 起点严格递增，第一段从 0 开始。
    spans: Vec<Span>,
}

impl Envelope {
    /// 把包络乘进从 `start` 起的一段 PCM。
    pub(crate) fn apply(&self, start: u64, pcm: &mut [f32]) {
        let end = start.saturating_add(u64::try_from(pcm.len()).unwrap_or(u64::MAX));
        let ends = self
            .spans
            .iter()
            .skip(1)
            .map(|next| next.start)
            .chain(std::iter::once(u64::MAX));
        for (span, until) in self.spans.iter().zip(ends) {
            if until <= start || span.start >= end || span.constant() == Some(1.0) {
                continue;
            }
            let from = usize::try_from(span.start.saturating_sub(start)).unwrap_or(usize::MAX);
            let to = usize::try_from(until.min(end).saturating_sub(start)).unwrap_or(usize::MAX);
            let first = start.max(span.start);
            if let Some(range) = pcm.get_mut(from..to) {
                for (sample, value) in (first..).zip(range) {
                    *value = (f64::from(*value) * span.factor(sample)) as f32;
                }
            }
        }
    }
}

/// 转换一个对象。`updates` 是这个对象自己的更新，按时间不减的顺序排列；`frames` 是场景长度。
pub(crate) fn object(
    spec: &ObjectSpec,
    updates: impl IntoIterator<Item = ObjectUpdate>,
    frames: u64,
) -> Result<Converted> {
    let track = spec.id.0;
    let place = |[x, y, z]: [f64; 3], sample: u64| {
        Position::new(x, y, z).map_err(|source| Error::Position {
            track,
            sample,
            source,
        })
    };
    // 格式库的“没有尺寸”与三轴为 0 等价，都是点声源。
    let size = |extent: Option<macin_atmos::Extent>, sample: u64| {
        let [x, y, z] = extent.map_or([0.0; 3], macin_atmos::Extent::xyz);
        Extent::new(x, y, z).map_err(|source| Error::Extent {
            track,
            sample,
            source,
        })
    };
    let spread = |value: f64, sample: u64| {
        Diffuse::new(value).map_err(|source| Error::Diffuse {
            track,
            sample,
            source,
        })
    };
    let level = |gain: Gain, sample: u64| {
        let linear = spec.adm.effective_gain(gain)?.linear();
        if linear.is_finite() {
            Ok(linear)
        } else {
            Err(Error::InvalidGain { track, sample })
        }
    };

    let initial = spec.initial;
    let origin = place(initial.position, 0)?;
    let mut span = Span {
        start: 0,
        gain: Ramp::held(level(initial.gain, 0)?),
        active: initial.active,
    };
    let mut spans = vec![span];
    let mut events: Vec<PositionEvent> = Vec::new();
    let mut target = initial.position;
    // 当前位置过渡结束的采样位置。
    let mut settled = 0_u64;
    let first_size = size(initial.extent, 0)?;
    let mut sizes: Vec<ExtentEvent> = Vec::new();
    let mut size_target = first_size;
    let mut size_settled = 0_u64;
    let first_spread = spread(initial.diffuse, 0)?;
    let mut spreads: Vec<DiffuseEvent> = Vec::new();
    let mut spread_target = first_spread;
    let mut spread_settled = 0_u64;
    let mut previous = 0_u64;

    for update in updates {
        let sample = update.sample;
        if sample < previous {
            return Err(Error::UpdateOutOfOrder { track, sample });
        }
        previous = sample;
        if sample >= frames {
            // 场景结束之后的更新不影响任何样本。
            continue;
        }
        let patch = update.patch;
        match update.ramp_samples {
            Some(length) => {
                if let Some(gain) = patch.gain {
                    span.gain = Ramp {
                        start: sample,
                        length,
                        from: span.gain.at(sample),
                        to: level(gain, sample)?,
                    };
                }
                // 目标没变且上一段过渡已经结束时，新的过渡不改变轨迹。
                if let Some(next) = patch.position
                    && (next != target || sample < settled)
                {
                    events.push(PositionEvent {
                        sample,
                        ramp_samples: length,
                        target: place(next, sample)?,
                    });
                    settled = sample.saturating_add(length);
                    target = next;
                }
                // 尺寸与位置各自过渡，规则相同。
                if let Some(next) = patch.extent {
                    let next = size(next, sample)?;
                    if next != size_target || sample < size_settled {
                        sizes.push(ExtentEvent {
                            sample,
                            ramp_samples: length,
                            target: next,
                        });
                        size_settled = sample.saturating_add(length);
                        size_target = next;
                    }
                }
                // diffuse 也与位置、尺寸各自过渡，规则相同。
                if let Some(next) = patch.diffuse {
                    let next = spread(next, sample)?;
                    if next != spread_target || sample < spread_settled {
                        spreads.push(DiffuseEvent {
                            sample,
                            ramp_samples: length,
                            target: next,
                        });
                        spread_settled = sample.saturating_add(length);
                        spread_target = next;
                    }
                }
            }
            None if patch.has_continuous() => {
                return Err(Error::MissingRamp { track, sample });
            }
            None => {}
        }
        if let Some(active) = patch.active {
            span.active = active;
        }
        span.start = sample;
        match spans.last_mut() {
            Some(last) if last.start == sample => *last = span,
            _ => spans.push(span),
        }
    }

    let timeline = PositionTimeline::new(origin, events)?;
    let sized = !first_size.is_point() || sizes.iter().any(|event| !event.target.is_point());
    let extent = ExtentTimeline::new(first_size, sizes)?;
    let diffused = !first_spread.is_none() || spreads.iter().any(|event| !event.target.is_none());
    let diffuse = DiffuseTimeline::new(first_spread, spreads)?;
    let info = ObjectInfo::new(ObjectId(track), timeline)
        .with_extent(extent)
        .with_diffuse(diffuse);
    let first = spans.first().and_then(|span| span.constant());
    let uniform = first
        .filter(|value| *value >= 0.0 && spans.iter().all(|span| span.constant() == Some(*value)));
    if let Some(gain) = uniform {
        // 乘数全程不变：保留 PCM，把它记成对象增益。
        return Ok(Converted {
            info: info.with_gain(gain),
            envelope: None,
            sized,
            diffused,
        });
    }
    Ok(Converted {
        info,
        envelope: Some(Envelope { spans }),
        sized,
        diffused,
    })
}

#[cfg(test)]
mod tests {
    use macin_atmos::{ObjectPatch, TrackId};
    use macincluster_audio_core::SceneObject;

    use super::*;

    const TRACK: u64 = 7;

    fn spec() -> ObjectSpec {
        ObjectSpec::new(TrackId(TRACK), "object")
    }

    fn update(sample: u64, ramp_samples: Option<u64>, patch: ObjectPatch) -> ObjectUpdate {
        ObjectUpdate {
            track: TrackId(TRACK),
            sample,
            ramp_samples,
            patch,
        }
    }

    fn moved(sample: u64, ramp: u64, position: [f64; 3]) -> ObjectUpdate {
        let patch = ObjectPatch {
            position: Some(position),
            ..ObjectPatch::default()
        };
        update(sample, Some(ramp), patch)
    }

    fn gained(sample: u64, ramp: u64, gain: Gain) -> ObjectUpdate {
        let patch = ObjectPatch {
            gain: Some(gain),
            ..ObjectPatch::default()
        };
        update(sample, Some(ramp), patch)
    }

    fn switched(sample: u64, active: bool) -> ObjectUpdate {
        let patch = ObjectPatch {
            active: Some(active),
            ..ObjectPatch::default()
        };
        update(sample, None, patch)
    }

    /// 转换结果连同乘过包络的 PCM。
    struct Applied {
        object: SceneObject,
        baked: bool,
        sized: bool,
        diffused: bool,
    }

    fn convert(spec: &ObjectSpec, updates: &[ObjectUpdate], pcm: &[f32]) -> Result<Applied> {
        let frames = u64::try_from(pcm.len()).expect("测试长度应可表示");
        let converted = object(spec, updates.iter().copied(), frames)?;
        let mut samples = pcm.to_vec();
        if let Some(envelope) = &converted.envelope {
            envelope.apply(0, &mut samples);
        }
        let info = converted.info;
        let object = SceneObject::new(info.id(), samples, info.position().clone())
            .with_gain(info.gain())
            .with_extent(info.extent().clone())
            .with_diffuse(info.diffuse().clone());
        Ok(Applied {
            object,
            baked: converted.envelope.is_some(),
            sized: converted.sized,
            diffused: converted.diffused,
        })
    }

    fn ones() -> [f32; 8] {
        [1.0; 8]
    }

    fn position(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    #[test]
    fn still_object_keeps_its_pcm_with_unit_gain() {
        let mut spec = spec();
        spec.initial.position = [0.25, -0.5, 1.0];
        let pcm = [0.5, -0.25, 0.0];
        let result = convert(&spec, &[], &pcm).expect("静止对象应可转换");
        assert_eq!(result.object.id(), ObjectId(TRACK));
        assert_eq!(result.object.pcm(), pcm);
        assert_eq!(result.object.gain(), 1.0);
        assert_eq!(
            *result.object.position(),
            PositionTimeline::fixed(position(0.25, -0.5, 1.0))
        );
        assert!(!result.baked);
        assert!(!result.sized);
    }

    #[test]
    fn empty_audio_is_accepted() {
        let result = convert(&spec(), &[moved(0, 4, [0.5, 0.0, 0.0])], &[]).expect("空音频合法");
        assert!(result.object.pcm().is_empty());
        assert!(result.object.position().events().is_empty());
    }

    #[test]
    fn constant_gain_becomes_the_object_gain() {
        for gain in [Gain::Linear(0.5), Gain::Decibels(-6.0), Gain::Decibels(3.0)] {
            let mut spec = spec();
            spec.initial.gain = gain;
            let result = convert(&spec, &[], &ones()).expect("恒定增益应可转换");
            assert_eq!(result.object.gain(), gain.linear());
            assert_eq!(result.object.pcm(), ones());
            assert!(!result.baked);
        }
    }

    #[test]
    fn inactive_or_silent_object_has_zero_gain() {
        let mut inactive = spec();
        inactive.initial.active = false;
        let mut silent = spec();
        silent.initial.gain = Gain::Silence;
        for spec in [inactive, silent] {
            let result = convert(&spec, &[], &ones()).expect("静音对象应可转换");
            assert_eq!(result.object.gain(), 0.0);
            assert_eq!(result.object.pcm(), ones());
            assert!(!result.baked);
        }
    }

    #[test]
    fn change_at_the_first_sample_replaces_the_initial_state() {
        let updates = [gained(0, 0, Gain::Linear(0.25)), switched(0, true)];
        let result = convert(&spec(), &updates, &ones()).expect("首样本更新应可转换");
        assert_eq!(result.object.gain(), 0.25);
        assert_eq!(result.object.pcm(), ones());
        assert!(!result.baked);
    }

    #[test]
    fn position_update_becomes_an_event_with_the_same_timing() {
        let result =
            convert(&spec(), &[moved(2, 4, [0.8, 0.0, 0.0])], &ones()).expect("位置更新应可转换");
        let timeline = result.object.position();
        assert_eq!(
            timeline.events(),
            [PositionEvent {
                sample: 2,
                ramp_samples: 4,
                target: position(0.8, 0.0, 0.0),
            }]
        );
        assert_eq!(timeline.position_at(1), position(0.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(4), position(0.4, 0.0, 0.0));
        assert_eq!(timeline.position_at(6), position(0.8, 0.0, 0.0));
        assert!(!result.baked);
    }

    #[test]
    fn unchanged_target_after_a_finished_ramp_adds_no_event() {
        let updates = [
            moved(0, 2, [0.8, 0.0, 0.0]),
            moved(4, 2, [0.8, 0.0, 0.0]),
            gained(6, 1, Gain::Linear(0.5)),
        ];
        let result = convert(&spec(), &updates, &ones()).expect("更新应可转换");
        assert_eq!(result.object.position().events().len(), 1);
    }

    #[test]
    fn gain_update_preserves_an_in_progress_position_ramp() {
        let updates = [
            moved(0, 8, [0.8, 0.0, 0.0]),
            gained(4, 0, Gain::Linear(1.0)),
        ];
        let result = convert(&spec(), &updates, &ones()).expect("更新应可转换");
        let timeline = result.object.position();
        assert_eq!(timeline.events().len(), 1);
        assert_eq!(timeline.position_at(2), position(0.2, 0.0, 0.0));
        assert_eq!(timeline.position_at(4), position(0.4, 0.0, 0.0));
        assert_eq!(timeline.position_at(8), position(0.8, 0.0, 0.0));
        // 增益目标没有变，乘数全程为 1。
        assert!(!result.baked);
        assert_eq!(result.object.gain(), 1.0);
    }

    #[test]
    fn position_update_preserves_an_in_progress_gain_ramp() {
        let updates = [gained(0, 8, Gain::Silence), moved(4, 0, [0.5, 0.0, 0.0])];
        let result = convert(&spec(), &updates, &ones()).expect("更新应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]
        );
        assert_eq!(result.object.gain(), 1.0);
        assert!(result.baked);
    }

    #[test]
    fn extent_update_preserves_position_and_gain_ramps() {
        let updates = [
            moved(0, 8, [1.0, 0.0, 0.0]),
            gained(0, 8, Gain::Silence),
            update(
                4,
                Some(0),
                ObjectPatch {
                    extent: Some(Some(macin_atmos::Extent::Uniform(0.25))),
                    ..ObjectPatch::default()
                },
            ),
        ];
        let result = convert(&spec(), &updates, &ones()).expect("更新应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]
        );
        assert_eq!(
            result.object.position().position_at(4),
            position(0.5, 0.0, 0.0)
        );
        assert_eq!(result.object.position().events().len(), 1);
        assert!(result.baked);
        assert!(result.sized);
    }

    #[test]
    fn same_sample_position_jump_starts_the_following_ramp() {
        let updates = [moved(2, 0, [-1.0, 0.0, 0.0]), moved(2, 4, [1.0, 0.0, 0.0])];
        let result = convert(&spec(), &updates, &ones()).expect("同点跳变和过渡应可转换");
        let timeline = result.object.position();
        assert_eq!(timeline.events().len(), 2);
        assert_eq!(timeline.position_at(1), position(0.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(2), position(-1.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(4), position(0.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(6), position(1.0, 0.0, 0.0));
    }

    #[test]
    fn gain_ramp_is_multiplied_into_the_pcm() {
        let result =
            convert(&spec(), &[gained(2, 4, Gain::Silence)], &ones()).expect("增益过渡应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0]
        );
        assert_eq!(result.object.gain(), 1.0);
        assert!(result.baked);
    }

    #[test]
    fn gain_jump_applies_from_its_sample() {
        let result = convert(&spec(), &[gained(3, 0, Gain::Linear(0.5))], &ones())
            .expect("增益跳变应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        );
        assert!(result.baked);
    }

    #[test]
    fn interrupted_gain_ramp_continues_from_the_interpolated_value() {
        let updates = [gained(0, 4, Gain::Silence), gained(2, 2, Gain::Linear(1.0))];
        let result = convert(&spec(), &updates, &ones()).expect("增益过渡应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 0.75, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn deactivation_silences_until_reactivation() {
        let updates = [switched(2, false), switched(5, true)];
        let result = convert(&spec(), &updates, &ones()).expect("激活状态应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(result.object.gain(), 1.0);
        assert!(result.baked);
    }

    #[test]
    fn updates_at_the_same_sample_combine() {
        let updates = [
            gained(3, 0, Gain::Linear(0.5)),
            moved(3, 0, [0.5, 0.0, 0.0]),
            switched(6, false),
            switched(6, true),
        ];
        let result = convert(&spec(), &updates, &ones()).expect("同一采样的更新应可转换");
        assert_eq!(
            result.object.pcm(),
            [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        );
        assert_eq!(
            result.object.position().events(),
            [PositionEvent {
                sample: 3,
                ramp_samples: 0,
                target: position(0.5, 0.0, 0.0),
            }]
        );
    }

    #[test]
    fn negative_constant_gain_is_multiplied_into_the_pcm() {
        let mut spec = spec();
        spec.initial.gain = Gain::Linear(-1.0);
        let result = convert(&spec, &[], &[0.5, -0.25]).expect("负增益应可转换");
        assert_eq!(result.object.pcm(), [-0.5, 0.25]);
        assert_eq!(result.object.gain(), 1.0);
        assert!(result.baked);
    }

    #[test]
    fn updates_past_the_end_are_ignored() {
        let updates = [gained(8, 0, Gain::Silence), moved(9, 0, [0.5, 0.0, 0.0])];
        let result = convert(&spec(), &updates, &ones()).expect("结尾之后的更新应被忽略");
        assert_eq!(result.object.pcm(), ones());
        assert_eq!(result.object.gain(), 1.0);
        assert!(result.object.position().events().is_empty());
        assert!(!result.baked);
    }

    #[test]
    fn non_zero_extent_is_reported() {
        let mut uniform = spec();
        uniform.initial.extent = Some(macin_atmos::Extent::Uniform(0.2));
        assert!(convert(&uniform, &[], &ones()).expect("应可转换").sized);

        let mut zero = spec();
        zero.initial.extent = Some(macin_atmos::Extent::Cartesian([0.0; 3]));
        assert!(!convert(&zero, &[], &ones()).expect("应可转换").sized);

        let patch = ObjectPatch {
            extent: Some(Some(macin_atmos::Extent::Cartesian([0.0, 0.1, 0.0]))),
            ..ObjectPatch::default()
        };
        let later = convert(&spec(), &[update(4, Some(0), patch)], &ones()).expect("应可转换");
        assert!(later.sized);
        assert!(later.object.position().events().is_empty());
    }

    fn sized(sample: u64, ramp: u64, extent: Option<macin_atmos::Extent>) -> ObjectUpdate {
        let patch = ObjectPatch {
            extent: Some(extent),
            ..ObjectPatch::default()
        };
        update(sample, Some(ramp), patch)
    }

    fn size(x: f64, y: f64, z: f64) -> Extent {
        Extent::new(x, y, z).expect("测试尺寸应合法")
    }

    #[test]
    fn extent_enters_the_scene_with_its_timing() {
        let mut spec = spec();
        spec.initial.extent = Some(macin_atmos::Extent::Uniform(0.25));
        let updates = [
            moved(0, 8, [1.0, 0.0, 0.0]),
            sized(
                2,
                4,
                Some(macin_atmos::Extent::Cartesian([0.75, 0.5, 0.25])),
            ),
            // 目标没变且上一段过渡已经结束：不产生事件。
            sized(
                6,
                2,
                Some(macin_atmos::Extent::Cartesian([0.75, 0.5, 0.25])),
            ),
            // “没有尺寸”即点声源。
            sized(7, 0, None),
        ];
        let result = convert(&spec, &updates, &ones()).expect("尺寸更新应可转换");
        let timeline = result.object.extent();
        assert_eq!(timeline.initial(), size(0.25, 0.25, 0.25));
        assert_eq!(
            timeline.events(),
            [
                ExtentEvent {
                    sample: 2,
                    ramp_samples: 4,
                    target: size(0.75, 0.5, 0.25),
                },
                ExtentEvent {
                    sample: 7,
                    ramp_samples: 0,
                    target: Extent::POINT,
                },
            ]
        );
        assert_eq!(timeline.at(4), size(0.5, 0.375, 0.25));
        assert_eq!(timeline.at(7), Extent::POINT);
        // 尺寸更新不打断位置过渡。
        assert_eq!(result.object.position().events().len(), 1);
        assert_eq!(
            result.object.position().position_at(4),
            position(0.5, 0.0, 0.0)
        );
        assert!(result.sized);
        assert!(!result.baked);

        let plain = convert(&self::spec(), &[], &ones()).expect("应可转换");
        assert_eq!(*plain.object.extent(), ExtentTimeline::default());
    }

    #[test]
    fn position_update_preserves_an_in_progress_extent_ramp() {
        let updates = [
            sized(0, 8, Some(macin_atmos::Extent::Uniform(1.0))),
            moved(4, 0, [0.5, 0.0, 0.0]),
        ];
        let result = convert(&spec(), &updates, &ones()).expect("更新应可转换");
        let timeline = result.object.extent();
        assert_eq!(timeline.events().len(), 1);
        assert_eq!(timeline.at(2), size(0.25, 0.25, 0.25));
        assert_eq!(timeline.at(4), size(0.5, 0.5, 0.5));
        assert_eq!(timeline.at(8), size(1.0, 1.0, 1.0));
    }

    fn spread(sample: u64, ramp: u64, value: f64) -> ObjectUpdate {
        let patch = ObjectPatch {
            diffuse: Some(value),
            ..ObjectPatch::default()
        };
        update(sample, Some(ramp), patch)
    }

    fn diffuse(value: f64) -> Diffuse {
        Diffuse::new(value).expect("测试 diffuse 应合法")
    }

    #[test]
    fn diffuse_enters_the_scene_with_its_timing() {
        let mut spec = spec();
        spec.initial.diffuse = 1.0;
        let updates = [
            moved(0, 8, [1.0, 0.0, 0.0]),
            spread(2, 4, 0.5),
            // 目标没变且上一段过渡已经结束：不产生事件。
            spread(6, 2, 0.5),
            spread(7, 0, 0.0),
        ];
        let result = convert(&spec, &updates, &ones()).expect("diffuse 更新应可转换");
        let timeline = result.object.diffuse();
        assert_eq!(timeline.initial(), diffuse(1.0));
        assert_eq!(
            timeline.events(),
            [
                DiffuseEvent {
                    sample: 2,
                    ramp_samples: 4,
                    target: diffuse(0.5),
                },
                DiffuseEvent {
                    sample: 7,
                    ramp_samples: 0,
                    target: Diffuse::NONE,
                },
            ]
        );
        assert_eq!(timeline.at(4), diffuse(0.75));
        // diffuse 更新不打断位置过渡。
        assert_eq!(result.object.position().events().len(), 1);
        assert_eq!(
            result.object.position().position_at(4),
            position(0.5, 0.0, 0.0)
        );
        assert!(result.diffused);
        assert!(!result.sized);

        let plain = convert(&self::spec(), &[], &ones()).expect("应可转换");
        assert_eq!(*plain.object.diffuse(), DiffuseTimeline::default());
        assert!(!plain.diffused);
    }

    #[test]
    fn invalid_diffuse_is_rejected_with_its_location() {
        let mut wide = spec();
        wide.initial.diffuse = 1.5;
        assert!(matches!(
            convert(&wide, &[], &ones()),
            Err(Error::Diffuse {
                track: TRACK,
                sample: 0,
                ..
            })
        ));
        assert!(matches!(
            convert(&spec(), &[spread(3, 0, f64::NAN)], &ones()),
            Err(Error::Diffuse {
                track: TRACK,
                sample: 3,
                ..
            })
        ));
    }

    #[test]
    fn invalid_extent_is_rejected_with_its_location() {
        let mut wide = spec();
        wide.initial.extent = Some(macin_atmos::Extent::Uniform(1.5));
        assert!(matches!(
            convert(&wide, &[], &ones()),
            Err(Error::Extent {
                track: TRACK,
                sample: 0,
                ..
            })
        ));
        let invalid = sized(
            3,
            0,
            Some(macin_atmos::Extent::Cartesian([0.0, f64::NAN, 0.0])),
        );
        assert!(matches!(
            convert(&spec(), &[invalid], &ones()),
            Err(Error::Extent {
                track: TRACK,
                sample: 3,
                ..
            })
        ));
    }

    #[test]
    fn invalid_input_is_rejected_with_its_location() {
        let mut far = spec();
        far.initial.position = [0.0, 1.5, 0.0];
        assert!(matches!(
            convert(&far, &[], &ones()),
            Err(Error::Position {
                track: TRACK,
                sample: 0,
                ..
            })
        ));
        assert!(matches!(
            convert(&spec(), &[moved(3, 0, [f64::NAN, 0.0, 0.0])], &ones()),
            Err(Error::Position {
                track: TRACK,
                sample: 3,
                ..
            })
        ));

        let mut loud = spec();
        loud.initial.gain = Gain::Linear(f64::INFINITY);
        assert!(matches!(
            convert(&loud, &[], &ones()),
            Err(Error::InvalidGain {
                track: TRACK,
                sample: 0
            })
        ));
        assert!(matches!(
            convert(&spec(), &[gained(5, 0, Gain::Linear(f64::NAN))], &ones()),
            Err(Error::InvalidGain {
                track: TRACK,
                sample: 5
            })
        ));

        assert!(matches!(
            convert(&spec(), &[switched(4, false), switched(3, true)], &ones()),
            Err(Error::UpdateOutOfOrder {
                track: TRACK,
                sample: 3
            })
        ));

        let patch = ObjectPatch {
            position: Some([0.5, 0.0, 0.0]),
            ..ObjectPatch::default()
        };
        assert!(matches!(
            convert(&spec(), &[update(2, None, patch)], &ones()),
            Err(Error::MissingRamp {
                track: TRACK,
                sample: 2
            })
        ));
    }

    #[test]
    fn envelope_applied_in_any_chunks_matches_one_pass() {
        let updates = [
            gained(1, 5, Gain::Silence),
            switched(4, false),
            switched(6, true),
            gained(6, 3, Gain::Linear(2.0)),
        ];
        let pcm: Vec<f32> = (0..12_u16)
            .map(|value| f32::from(value) * 0.05 - 0.2)
            .collect();
        let whole = convert(&spec(), &updates, &pcm).expect("应可转换");
        let envelope = object(&spec(), updates, 12)
            .expect("应可转换")
            .envelope
            .expect("增益随时间变化");
        for split in [1_usize, 2, 5, 7, 12] {
            let mut samples = pcm.clone();
            let mut start = 0_u64;
            for chunk in samples.chunks_mut(split) {
                envelope.apply(start, chunk);
                start += chunk.len() as u64;
            }
            assert_eq!(samples, whole.object.pcm(), "split={split}");
        }
    }
}
