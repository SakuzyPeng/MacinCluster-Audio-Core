//! 写回：把聚类结果写成 ADM BWF 或 DAMF 母版，见[写回](crate#写回)。

use macin_atmos::{
    BED_CHANNELS, Gain, MasterSpec, MultiWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock,
    Target, TrackId, WriteReport,
};
use macincluster_audio_core::{
    ClusterPlan, Extent, HeadroomPlan, Interpolate, ObjectInfo, Timeline, headroom,
};

/// 无法原样写进 ADM 的属性，见 [`check_adm_ramps`]。
#[derive(Clone, Copy)]
enum Lost {
    Position,
    Extent,
    Diffuse,
}

use crate::bed::BedChannel;
use crate::error::{Error, Result};
use crate::source::{Chunk, READ_FRAMES, Source};

/// 写出的母版里登记的创建工具。
const CREATION_TOOL: &str = "MacinCluster-Audio-Atmos";

impl Source {
    /// 读一遍音频并渲染 `plan`，返回每个输出对象的采样峰值，供 [`headroom::prepare`] 使用。
    ///
    /// # Errors
    ///
    /// `plan` 不是由本母版的场景元数据得到时返回 [`Error::Scene`](crate::Error::Scene)；读取失败同 [`Source::audio`]。
    pub fn peaks(&self, plan: &ClusterPlan) -> Result<Vec<f32>> {
        let count = plan.output().objects().len();
        let mut peaks = vec![0.0_f32; count];
        let mut buffers = vec![vec![0.0_f32; READ_FRAMES]; count];
        let mut renderer = plan.renderer();
        let mut audio = self.audio()?;
        let mut chunk = Chunk::default();
        loop {
            let read = audio.read(READ_FRAMES, &mut chunk)?;
            if read == 0 {
                break;
            }
            let mut targets = slices(&mut buffers, read);
            renderer.render(&chunk.scene(), &mut targets)?;
            for (peak, target) in peaks.iter_mut().zip(&targets) {
                *peak = peak.max(headroom::peak(target));
            }
        }
        Ok(peaks)
    }

    /// 读一遍音频，渲染 `plan`、按 `fitted` 做净空处理，写出到每个目标，返回各目标的写入报告。
    ///
    /// 输出的对象就是 `fitted` 的场景对象；床声道见[写回](crate#写回)。
    ///
    /// # Errors
    ///
    /// - 输出对象超过格式库允许的数量、目标已存在等写入错误：[`Error::Format`](crate::Error::Format)。
    /// - 输出对象位置不在 `[-1, 1]` 内等：[`Error::Format`](crate::Error::Format)。
    /// - `plan` 或 `fitted` 与本母版不符、净空回转误差过大：[`Error::Scene`](crate::Error::Scene)。
    /// - ADM 目标无法原样写出位置、尺寸或 diffuse 的过渡：[`Error::UnsupportedAdmPositionRamp`]、
    ///   [`Error::UnsupportedAdmExtentRamp`]、[`Error::UnsupportedAdmDiffuseRamp`]。
    ///   在创建任何目标前拒绝；具体限制见[写回](crate#写回)。
    /// - DAMF 目标遇到非零 diffuse：[`Error::Format`](crate::Error::Format)。DAMF 没有原生 diffuse，
    ///   格式库按默认的损失策略拒绝，同样在创建任何目标前。
    pub fn write(
        &self,
        plan: &ClusterPlan,
        fitted: &HeadroomPlan,
        targets: &[Target],
    ) -> Result<Vec<WriteReport>> {
        let objects = fitted.scene().objects();
        if targets.iter().any(|target| target.profile.is_adm()) {
            check_adm_ramps(objects)?;
        }
        let spec = self.output_spec(objects);
        let mut writer = MultiWriter::create(&spec, targets)?;
        writer.schedule_updates(&updates(objects))?;
        for (_, level) in self.bypassed_bed() {
            if !level.updates.is_empty() {
                writer.schedule_bed_updates(&level.updates)?;
            }
        }

        let count = objects.len();
        let width = BED_CHANNELS.saturating_add(count);
        let mut buffers = vec![vec![0.0_f32; READ_FRAMES]; count];
        let mut interleaved = Vec::with_capacity(READ_FRAMES.saturating_mul(width));
        let mut renderer = plan.renderer();
        let mut audio = self.audio()?;
        let mut chunk = Chunk::default();
        loop {
            let start = audio.position();
            let read = audio.read(READ_FRAMES, &mut chunk)?;
            if read == 0 {
                break;
            }
            let mut rendered = slices(&mut buffers, read);
            renderer.render(&chunk.scene(), &mut rendered)?;
            for (index, pcm) in rendered.iter_mut().enumerate() {
                fitted.apply(index, start, pcm)?;
            }
            let bed: Vec<&[f32]> = BedChannel::ALL
                .iter()
                .map(|channel| self.bed_output(&chunk, *channel))
                .collect();
            interleaved.clear();
            for frame in 0..read {
                for channel in bed.iter().copied().chain(rendered.iter().map(|pcm| &**pcm)) {
                    interleaved.push(channel.get(frame).copied().unwrap_or(0.0));
                }
            }
            writer.write_block(PcmBlock::F32Interleaved(&interleaved), &[])?;
        }
        Ok(writer.finish()?)
    }

    /// 输出母版里一条床声道的内容。
    fn bed_output<'a>(&self, chunk: &'a Chunk, channel: BedChannel) -> &'a [f32] {
        if self.options().bed.bypasses(channel) {
            chunk.bed(channel)
        } else {
            &[]
        }
    }

    /// 输出母版的模型：沿用源母版的采样率、帧率与节目名，对象换成输出对象。
    fn output_spec(&self, objects: &[ObjectInfo]) -> MasterSpec {
        let source = self.spec();
        let objects = objects
            .iter()
            .enumerate()
            .map(|(index, object)| {
                let number = u64::try_from(index).unwrap_or(u64::MAX).saturating_add(1);
                let mut spec = ObjectSpec::new(TrackId(number), format!("Cluster {number}"));
                let initial = object.position().initial();
                spec.initial.position = [initial.x(), initial.y(), initial.z()];
                spec.initial.gain = Gain::Linear(object.gain());
                spec.initial.extent = extent(object.extent().initial());
                spec.initial.diffuse = object.diffuse().initial().value();
                spec
            })
            .collect();
        let mut spec = MasterSpec {
            name: source.name.clone(),
            sample_rate: source.sample_rate,
            profile: source.profile,
            frame_rate: source.frame_rate,
            objects,
            creation_tool: CREATION_TOOL.into(),
            creation_tool_version: env!("CARGO_PKG_VERSION").into(),
            ..MasterSpec::default()
        };
        for (channel, level) in self.bypassed_bed() {
            if let Some(state) = spec.bed.get_mut(channel as usize) {
                state.gain = level.gain;
                state.active = level.active;
            }
        }
        spec
    }
}

/// 母版模型里的尺寸：点声源写成“没有尺寸”，三轴相同写成统一尺寸，其余写成三轴尺寸。
fn extent(value: Extent) -> Option<macin_atmos::Extent> {
    let (x, y, z) = (value.x(), value.y(), value.z());
    if value.is_point() {
        None
    } else if x == y && y == z {
        Some(macin_atmos::Extent::Uniform(x))
    } else {
        Some(macin_atmos::Extent::Cartesian([x, y, z]))
    }
}

/// macin-atmos 0.2.0 的 ADM writer 按块写出，一个块只有一个过渡标记，覆盖块里的全部属性；
/// 它也不写独立的过渡起点块：首块只能给出终点，后续块依赖上一块的终点。所以只要某个块里
/// 有任何属性在过渡：
///
/// - 首采样上的块无法给出过渡起点，过渡中的属性只剩终点；
/// - 其余采样上，任何属性在块起点的跳变都会被写成过渡，包括同点跳变后接过渡的起点。
///
/// 在每个事件采样点比较三条时间线执行事件前后的值，避免把已覆盖的过渡或无作用跳变误判为损失。
fn check_adm_ramps(objects: &[ObjectInfo]) -> Result<()> {
    for object in objects {
        let (position, extent, diffuse) = (object.position(), object.extent(), object.diffuse());
        let mut samples: Vec<u64> = position
            .events()
            .iter()
            .map(|event| event.sample)
            .chain(extent.events().iter().map(|event| event.sample))
            .chain(diffuse.events().iter().map(|event| event.sample))
            .collect();
        samples.sort_unstable();
        samples.dedup();
        for sample in samples {
            let ramping = position.ramp_target_at(sample).is_some()
                || extent.ramp_target_at(sample).is_some()
                || diffuse.ramp_target_at(sample).is_some();
            if !ramping {
                continue;
            }
            let lost = [
                (Lost::Position, lost_in_adm(position, sample)),
                (Lost::Extent, lost_in_adm(extent, sample)),
                (Lost::Diffuse, lost_in_adm(diffuse, sample)),
            ];
            let id = object.id();
            match lost.into_iter().find(|(_, lost)| *lost) {
                Some((Lost::Position, _)) => {
                    return Err(Error::UnsupportedAdmPositionRamp { object: id, sample });
                }
                Some((Lost::Extent, _)) => {
                    return Err(Error::UnsupportedAdmExtentRamp { object: id, sample });
                }
                Some((Lost::Diffuse, _)) => {
                    return Err(Error::UnsupportedAdmDiffuseRamp { object: id, sample });
                }
                None => {}
            }
        }
    }
    Ok(())
}

/// 从 `sample` 起的块带过渡标记时，这条时间线在块起点是否无法原样写出。
fn lost_in_adm<T: Interpolate>(timeline: &Timeline<T>, sample: u64) -> bool {
    if sample == 0 {
        timeline
            .ramp_target_at(0)
            .is_some_and(|target| target != timeline.at(0))
    } else {
        timeline.at(sample) != timeline.before_events_at(sample)
    }
}

/// 输出对象的位置、尺寸与 diffuse 事件，逐条转成母版的更新。轨道号与 [`Source::write`] 的对象顺序对应。
///
/// 格式库要求同一轨道的更新按采样位置不减，所以三条时间线按采样位置稳定合并：
/// 同一采样点上依次是位置、尺寸、diffuse，各自保持原有顺序。各项属性的过渡互不打断，先后不影响结果。
fn updates(objects: &[ObjectInfo]) -> Vec<ObjectUpdate> {
    let mut updates = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        let track = TrackId(u64::try_from(index).unwrap_or(u64::MAX).saturating_add(1));
        let positions = object.position().events().iter().map(|event| {
            let target = event.target;
            let patch = ObjectPatch {
                position: Some([target.x(), target.y(), target.z()]),
                ..ObjectPatch::default()
            };
            (event.sample, event.ramp_samples, patch)
        });
        let extents = object.extent().events().iter().map(|event| {
            // macin-atmos 0.2.0 的 ADM writer 遇到 None 会跳过尺寸插值。过渡到点声源时
            // 保留显式的零目标，才能在其他事件、过渡终点或片尾分块时写出正确的中间值。
            let target = extent(event.target)
                .or_else(|| (event.ramp_samples > 0).then_some(macin_atmos::Extent::Uniform(0.0)));
            let patch = ObjectPatch {
                extent: Some(target),
                ..ObjectPatch::default()
            };
            (event.sample, event.ramp_samples, patch)
        });
        let diffuses = object.diffuse().events().iter().map(|event| {
            let patch = ObjectPatch {
                diffuse: Some(event.target.value()),
                ..ObjectPatch::default()
            };
            (event.sample, event.ramp_samples, patch)
        });
        let mut merged: Vec<_> = positions.chain(extents).chain(diffuses).collect();
        merged.sort_by_key(|(sample, ..)| *sample);
        updates.extend(
            merged
                .into_iter()
                .map(|(sample, ramp, patch)| ObjectUpdate {
                    track,
                    sample,
                    ramp_samples: Some(ramp),
                    patch,
                }),
        );
    }
    updates
}

/// 每个缓冲取前 `length` 个样本。缓冲长度都不小于 `length`。
fn slices(buffers: &mut [Vec<f32>], length: usize) -> Vec<&mut [f32]> {
    buffers
        .iter_mut()
        .map(|buffer| {
            let length = length.min(buffer.len());
            buffer.get_mut(..length).unwrap_or_default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use macincluster_audio_core::{
        Diffuse, DiffuseEvent, DiffuseTimeline, ObjectId, Position, PositionEvent, PositionTimeline,
    };

    use super::*;

    fn object(position: Vec<PositionEvent>, diffuse: (f64, Vec<DiffuseEvent>)) -> ObjectInfo {
        let origin = Position::new(0.0, 0.0, 0.0).expect("位置应合法");
        let (initial, events) = diffuse;
        ObjectInfo::new(
            ObjectId(4),
            PositionTimeline::new(origin, position).expect("时间线应合法"),
        )
        .with_diffuse(
            DiffuseTimeline::new(Diffuse::new(initial).expect("diffuse 应合法"), events)
                .expect("时间线应合法"),
        )
    }

    fn moved(sample: u64, ramp_samples: u64, x: f64) -> PositionEvent {
        PositionEvent {
            sample,
            ramp_samples,
            target: Position::new(x, 0.0, 0.0).expect("位置应合法"),
        }
    }

    fn spread(sample: u64, ramp_samples: u64, value: f64) -> DiffuseEvent {
        DiffuseEvent {
            sample,
            ramp_samples,
            target: Diffuse::new(value).expect("diffuse 应合法"),
        }
    }

    #[test]
    fn adm_check_covers_diffuse() {
        let rejected = |object: ObjectInfo| match check_adm_ramps(&[object]) {
            Err(Error::UnsupportedAdmDiffuseRamp { sample, .. }) => Some(("diffuse", sample)),
            Err(Error::UnsupportedAdmPositionRamp { sample, .. }) => Some(("position", sample)),
            Ok(()) => None,
            Err(other) => panic!("意外的错误 {other:?}"),
        };
        // 首采样上的 diffuse 过渡只剩终点。
        assert_eq!(
            rejected(object(vec![], (0.0, vec![spread(0, 480, 1.0)]))),
            Some(("diffuse", 0))
        );
        // 位置正在过渡时 diffuse 跳变，会被写成过渡。
        assert_eq!(
            rejected(object(
                vec![moved(100, 800, 1.0)],
                (0.0, vec![spread(500, 0, 1.0)])
            )),
            Some(("diffuse", 500))
        );
        // diffuse 正在过渡时位置跳变。
        assert_eq!(
            rejected(object(
                vec![moved(500, 0, 0.5)],
                (0.0, vec![spread(100, 800, 1.0)])
            )),
            Some(("position", 500))
        );
        // 两项都在块起点连续：可以写出。
        assert_eq!(
            rejected(object(
                vec![moved(100, 800, 1.0)],
                (1.0, vec![spread(100, 400, 0.0), spread(500, 0, 0.0)])
            )),
            None
        );
        assert_eq!(
            rejected(object(vec![], (0.5, vec![spread(240, 0, 1.0)]))),
            None
        );
    }
}
