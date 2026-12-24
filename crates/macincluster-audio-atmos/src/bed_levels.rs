//! 床声道的增益和激活时间线。转成场景对象与旁路写回共享同一组初值和更新。

use macin_atmos::adm::AdmReader;
use macin_atmos::damf::DamfReader;
use macin_atmos::{
    BED_CHANNELS, BedPatch, BedUpdate, Gain, LossPolicy, MappingDiagnostic, MappingDiagnosticKind,
    ObjectPatch, ObjectSpec, ObjectUpdate, TrackId,
};

use crate::bed::BedChannel;
use crate::convert::{self, Converted};
use crate::error::{Error, Result};

#[derive(Debug)]
pub(crate) struct BedLevel {
    pub(crate) gain: Gain,
    pub(crate) active: bool,
    pub(crate) updates: Vec<BedUpdate>,
}

impl BedLevel {
    /// 使用与母版对象相同的增益/激活包络，位置取床声道的固定坐标。
    pub(crate) fn object(
        &self,
        channel: BedChannel,
        position: [f64; 3],
        frames: u64,
    ) -> Result<Converted> {
        let track = TrackId(channel.object_id().0);
        let mut spec = ObjectSpec::new(track, channel.label());
        spec.initial.position = position;
        spec.initial.gain = self.gain;
        spec.initial.active = self.active;
        let updates = self.updates.iter().map(|update| ObjectUpdate {
            track,
            sample: update.sample,
            ramp_samples: update.ramp_samples,
            patch: ObjectPatch {
                gain: update.patch.gain,
                active: update.patch.active,
                ..ObjectPatch::default()
            },
        });
        convert::object(&spec, updates, frames)
    }

    /// ADM DirectSpeakers 块内保持固定增益，块间直接跳变。
    fn set_gain(&mut self, channel: usize, sample: u64, gain: Gain) {
        if sample == 0 {
            self.gain = gain;
            return;
        }
        let previous = self
            .updates
            .last()
            .and_then(|u| u.patch.gain)
            .unwrap_or(self.gain);
        if previous.linear() != gain.linear() {
            self.updates.push(BedUpdate {
                channel,
                sample,
                ramp_samples: Some(0),
                patch: BedPatch {
                    gain: Some(gain),
                    ..BedPatch::default()
                },
            });
        }
    }
}

pub(crate) type BedLevels = [BedLevel; BED_CHANNELS];

pub(crate) fn damf(reader: &DamfReader, frames: u64) -> Result<BedLevels> {
    let mut levels = reader.spec().bed.map(|state| BedLevel {
        gain: state.gain,
        active: state.active,
        updates: Vec::new(),
    });
    if reader.bed_update_count() > 0 {
        for update in reader.bed_updates()? {
            let update = update?;
            let BedPatch { gain, active, .. } = update.patch;
            if update.sample < frames && (gain.is_some() || active.is_some()) {
                let level = levels
                    .get_mut(update.channel)
                    .ok_or(Error::UnknownBedChannel(update.channel))?;
                level.updates.push(BedUpdate {
                    patch: BedPatch {
                        gain,
                        active,
                        ..BedPatch::default()
                    },
                    ramp_samples: gain.and(update.ramp_samples),
                    ..update
                });
            }
        }
    }
    Ok(levels)
}

pub(crate) fn adm(
    reader: &AdmReader,
    frames: u64,
    diagnostics: &mut Vec<MappingDiagnostic>,
) -> Result<BedLevels> {
    let spec = reader.spec();
    let object = spec.bed_timing.unwrap_or_default();
    let origin = object.start.unwrap_or(0);
    let add = |start: u64, duration: u64| {
        start
            .checked_add(duration)
            .ok_or(macincluster_audio_core::Error::SamplePositionOverflow)
    };
    let object_end = object
        .duration
        .map(|d| add(origin, d))
        .transpose()?
        .unwrap_or(frames)
        .min(frames);
    // 每路延迟到下一块才封闭上一个区间，连续块之间只需一次增益更新。
    let mut tracks = BedChannel::ALL.map(|channel| {
        let level = BedLevel {
            gain: Gain::Silence,
            active: true,
            updates: Vec::new(),
        };
        (channel, level, 0)
    });
    let first = spec.bed_blocks.iter().flatten().cloned().map(Ok);
    for block in first.chain(reader.bed_blocks()) {
        let block = block?;
        let channel = block.channel;
        let (bed, level, previous_end) = tracks
            .get_mut(channel)
            .ok_or(Error::UnknownBedChannel(channel))?;
        let start = add(origin, block.timing.start.unwrap_or(0))?;
        let end = block
            .timing
            .duration
            .map(|d| add(start, d))
            .transpose()?
            .unwrap_or(object_end)
            .min(object_end);
        if start >= end {
            continue;
        }
        if start < *previous_end {
            let error = Error::OverlappingBedBlocks {
                channel: *bed,
                sample: start,
            };
            if spec.loss_policy == LossPolicy::Reject {
                return Err(error);
            }
            diagnostics.push(MappingDiagnostic {
                kind: MappingDiagnosticKind::Loss,
                track: None,
                sample: Some(start),
                field: "bed_timing",
                message: format!("{error}. Using the later block"),
            });
        } else if start > *previous_end {
            level.set_gain(channel, *previous_end, Gain::Silence);
        }
        let gain = spec
            .bed_adm
            .effective_gain(block.gain.unwrap_or_default())?;
        if !gain.linear().is_finite() {
            return Err(Error::InvalidGain {
                track: bed.object_id().0,
                sample: start,
            });
        }
        level.set_gain(channel, start, gain);
        *previous_end = end;
    }
    for ((channel, level, end), first) in tracks.iter_mut().zip(&spec.bed_blocks) {
        if first.is_none() {
            // 没有床的 ADM 使用格式库补齐的静音 PCM 与默认床配置。
            level.gain = Gain::default();
        } else if *end < frames {
            level.set_gain(*channel as usize, *end, Gain::Silence);
        }
    }
    Ok(tracks.map(|(_, level, _)| level))
}
