//! 打开的母版：元数据常驻内存，音频每读一遍就从头流式读取一次。

use std::collections::BTreeMap;
use std::path::Path;

use macin_atmos::adm::AdmReader;
use macin_atmos::damf::{AudioSource, DamfReader};
use macin_atmos::{BED_CHANNELS, MappingDiagnostic, MasterSpec, ObjectUpdate};
use macincluster_audio_core::{Energies, EnergyMeter, Scene, SceneInfo, Weighting};

use crate::bed::{BED_OBJECT_ID_BASE, BedChannel};
use crate::bed_levels::{self, BedLevel, BedLevels};
use crate::convert::{self, Converted, Envelope};
use crate::error::{Error, Result};
use crate::{Bed, Master, Options, Report};

/// 每次从音频源读取的帧数。
pub(crate) const READ_FRAMES: usize = 65_536;
/// 24 位整数满幅对应的浮点除数。
const FULL_SCALE: f32 = 8_388_608.0;

#[derive(Debug)]
enum Reader {
    Adm(AdmReader),
    Damf(DamfReader),
}

impl Reader {
    fn audio(&self) -> Result<AudioSource> {
        Ok(match self {
            Self::Adm(reader) => reader.audio()?,
            Self::Damf(reader) => reader.audio()?,
        })
    }
}

/// 一个打开的母版，见[流式读取](crate#流式读取)。
///
/// 打开时读入全部元数据并转换成场景元数据；全带床声道作为对象进入场景时，还会先扫描一遍音频，
/// 找出有效信号全程为零的床声道。音频本身不常驻内存。读取期间源文件须保持不变。
#[derive(Debug)]
pub struct Source {
    reader: Reader,
    spec: MasterSpec,
    info: SceneInfo,
    /// 每个场景对象读自哪个音频声道：0 到 9 是床声道，其后是母版对象。
    channels: Vec<usize>,
    /// 每个场景对象要乘进 PCM 的增益包络。
    envelopes: Vec<Option<Envelope>>,
    bed_levels: BedLevels,
    options: Options,
    report: Report,
}

impl Source {
    /// 打开 ADM BWF 母版。
    ///
    /// # Errors
    ///
    /// 同 [`read_adm`](crate::read_adm)。
    pub fn open_adm(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let reader = AdmReader::open(path, options.loss_policy)?;
        let spec = reader.spec().clone();
        let diagnostics = reader.diagnostics().to_vec();
        let updates = reader.updates()?;
        Self::assemble(Reader::Adm(reader), spec, updates, diagnostics, options)
    }

    /// 打开 DAMF 母版，`manifest` 是 `.atmos` 清单文件的路径。
    ///
    /// # Errors
    ///
    /// 同 [`read_adm`](crate::read_adm)。
    pub fn open_damf(manifest: impl AsRef<Path>, options: Options) -> Result<Self> {
        let reader = DamfReader::open(manifest, options.loss_policy)?;
        let spec = reader.spec().clone();
        let diagnostics = reader.diagnostics().to_vec();
        let updates = reader.updates()?;
        Self::assemble(Reader::Damf(reader), spec, updates, diagnostics, options)
    }

    /// 按扩展名打开母版：`.atmos` 按 DAMF 清单读取，其余按 ADM BWF 读取。
    ///
    /// # Errors
    ///
    /// 同 [`Source::open_adm`]。
    pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let path = path.as_ref();
        if path
            .extension()
            .is_some_and(|extension| extension == "atmos")
        {
            Self::open_damf(path, options)
        } else {
            Self::open_adm(path, options)
        }
    }

    fn assemble(
        reader: Reader,
        spec: MasterSpec,
        updates: impl Iterator<Item = macin_atmos::Result<ObjectUpdate>>,
        mut diagnostics: Vec<MappingDiagnostic>,
        options: Options,
    ) -> Result<Self> {
        let mut by_track: BTreeMap<u64, Vec<ObjectUpdate>> = BTreeMap::new();
        for object in &spec.objects {
            let track = object.id.0;
            if track >= BED_OBJECT_ID_BASE {
                return Err(Error::ReservedTrackId { track });
            }
            by_track.insert(track, Vec::new());
        }
        for update in updates {
            let update = update?;
            let track = update.track.0;
            by_track
                .get_mut(&track)
                .ok_or(Error::UnknownTrack { track })?
                .push(update);
        }

        let mut audio = reader.audio()?;
        let frames = audio.frames();
        let bed_levels = match &reader {
            Reader::Adm(reader) => bed_levels::adm(reader, frames, &mut diagnostics)?,
            Reader::Damf(reader) => bed_levels::damf(reader, frames)?,
        };
        let mut report = Report {
            diagnostics,
            ..Report::default()
        };
        let mut objects = Vec::new();
        let mut channels = Vec::new();
        let mut envelopes = Vec::new();
        for (index, object) in spec.objects.iter().enumerate() {
            let own = by_track.get(&object.id.0).map_or(&[][..], Vec::as_slice);
            let converted = convert::object(object, own.iter().copied(), frames)?;
            let id = converted.info.id();
            if converted.envelope.is_some() {
                report.baked_gain.push(id);
            }
            if converted.sized {
                report.sized.push(id);
            }
            if converted.diffused {
                report.diffuse.push(id);
            }
            objects.push(converted.info);
            channels.push(BED_CHANNELS.saturating_add(index));
            envelopes.push(converted.envelope);
        }
        if options.bed == Bed::StaticObjects {
            let mut beds = Vec::new();
            for (channel, level) in BedChannel::ALL.into_iter().zip(&bed_levels) {
                if let Some(position) = channel.coordinates() {
                    beds.push((channel, level.object(channel, position, frames)?));
                }
            }
            let active = active_bed(&mut audio, &beds)?;
            for ((channel, converted), sounding) in beds.into_iter().zip(active) {
                if !sounding {
                    report.silent_bed.push(channel);
                    continue;
                }
                report.bed.push(channel);
                if converted.envelope.is_some() {
                    report.baked_gain.push(channel.object_id());
                }
                objects.push(converted.info);
                channels.push(channel as usize);
                envelopes.push(converted.envelope);
            }
        }
        Ok(Self {
            reader,
            info: SceneInfo::new(spec.sample_rate, frames, objects)?,
            spec,
            channels,
            envelopes,
            bed_levels,
            options,
            report,
        })
    }

    /// 场景元数据：对象在前，按母版模型的顺序；进入场景的床声道在后，按 [`BedChannel::ALL`] 的顺序。
    #[must_use]
    pub const fn info(&self) -> &SceneInfo {
        &self.info
    }

    /// 打开时的选项。
    #[must_use]
    pub const fn options(&self) -> Options {
        self.options
    }

    /// 转换过程的记录。
    #[must_use]
    pub const fn report(&self) -> &Report {
        &self.report
    }

    /// 格式库读出的母版模型。写回时沿用其中的采样率、帧率与节目名等字段。
    #[must_use]
    pub const fn spec(&self) -> &MasterSpec {
        &self.spec
    }

    /// 从头读一遍音频。
    ///
    /// # Errors
    ///
    /// 音频无法打开时返回 [`Error::Format`]。
    pub fn audio(&self) -> Result<Audio<'_>> {
        Ok(Audio {
            source: self,
            inner: self.reader.audio()?,
            raw: Vec::new(),
            cursor: 0,
        })
    }

    /// 读一遍音频，算出场景的分块能量。
    ///
    /// # Errors
    ///
    /// 读取失败时返回 [`Error::Format`] 或 [`Error::AudioLength`]；能量溢出等返回 [`Error::Scene`]。
    pub fn energies(&self, block_frames: u64) -> Result<Energies> {
        self.weighted_energies(block_frames, Weighting::Energy)
    }

    /// 同 [`Source::energies`]，规划权重按 `weighting` 计算。
    ///
    /// # Errors
    ///
    /// 同 [`Source::energies`]；权重参数不合法或采样率不受支持时返回 [`Error::Scene`]。
    pub fn weighted_energies(&self, block_frames: u64, weighting: Weighting) -> Result<Energies> {
        let mut meter = EnergyMeter::with_weighting(&self.info, block_frames, weighting)?;
        let mut audio = self.audio()?;
        let mut chunk = Chunk::default();
        while audio.read(READ_FRAMES, &mut chunk)? > 0 {
            meter.push(&chunk.scene())?;
        }
        Ok(meter.finish()?)
    }

    /// 把整段音频读进内存，得到 [`Master`]。
    ///
    /// # Errors
    ///
    /// 母版长度超出本平台可寻址的范围时返回 [`Error::SceneTooLong`]；其余同 [`Source::audio`]。
    pub fn into_master(self) -> Result<Master> {
        let frames = self.info.frames();
        let length = usize::try_from(frames).map_err(|_| Error::SceneTooLong { frames })?;
        let mut pcm: Vec<Vec<f32>> = self
            .info
            .objects()
            .iter()
            .map(|_| Vec::with_capacity(length))
            .collect();
        let mut lfe = Vec::with_capacity(length);
        let mut audio = self.audio()?;
        let mut chunk = Chunk::default();
        while audio.read(READ_FRAMES, &mut chunk)? > 0 {
            for (target, source) in pcm.iter_mut().zip(&chunk.scene) {
                target.extend_from_slice(source);
            }
            lfe.extend_from_slice(chunk.bed(BedChannel::Lfe));
        }
        drop(audio);
        Ok(Master {
            scene: Scene::from_parts(self.info, pcm)?,
            lfe,
            report: self.report,
        })
    }

    /// 音频源的声道数：10 条床声道加母版对象。
    fn width(&self) -> usize {
        BED_CHANNELS.saturating_add(self.spec.objects.len())
    }

    pub(crate) fn bypassed_bed(&self) -> impl Iterator<Item = (BedChannel, &BedLevel)> {
        BedChannel::ALL
            .into_iter()
            .zip(&self.bed_levels)
            .filter(|(channel, _)| self.options.bed.bypasses(*channel))
    }
}

/// 扫描有效信号。固定增益的声道直接检查原始 PCM，动态增益与后续读音频使用同一包络。
fn active_bed(audio: &mut AudioSource, beds: &[(BedChannel, Converted)]) -> Result<Vec<bool>> {
    let mut active = vec![false; beds.len()];
    let mut raw = Vec::new();
    let mut pcm = Vec::new();
    let mut start = 0_u64;
    loop {
        let read = audio.read_s24(READ_FRAMES, &mut raw)?;
        if read == 0 {
            break;
        }
        let frame_bytes = raw.len().checked_div(read).unwrap_or(0);
        for (flag, (channel, converted)) in active.iter_mut().zip(beds) {
            if *flag || converted.info.gain() == 0.0 {
                continue;
            }
            let mut samples = raw
                .chunks_exact(frame_bytes.max(1))
                .filter_map(|frame| frame.as_chunks::<3>().0.get(*channel as usize));
            *flag = if let Some(envelope) = &converted.envelope {
                pcm.clear();
                pcm.extend(samples.map(|sample| decode(*sample)));
                envelope.apply(start, &mut pcm);
                pcm.iter().any(|value| *value != 0.0)
            } else {
                samples.any(|sample| *sample != [0; 3])
            };
        }
        if active
            .iter()
            .zip(beds)
            .all(|(flag, (_, bed))| *flag || bed.info.gain() == 0.0)
        {
            break;
        }
        start = start.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
    }
    Ok(active)
}

/// 一遍音频读取，按片段给出场景声道与床声道。
#[derive(Debug)]
pub struct Audio<'a> {
    source: &'a Source,
    inner: AudioSource,
    raw: Vec<u8>,
    cursor: u64,
}

impl Audio<'_> {
    /// 已经读出的采样数。
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.cursor
    }

    /// 读出至多 `frames` 帧到 `chunk`，返回实际读出的帧数；读到结尾时返回 0。
    ///
    /// 场景声道已乘过增益包络，床声道是原始 PCM。
    ///
    /// # Errors
    ///
    /// 读取失败时返回 [`Error::Format`]；读到结尾时总帧数与母版长度不符返回 [`Error::AudioLength`]。
    pub fn read(&mut self, frames: usize, chunk: &mut Chunk) -> Result<usize> {
        let source = self.source;
        let read = self.inner.read_s24(frames, &mut self.raw)?;
        let expected = source.info.frames();
        if read == 0 {
            chunk.resize(source.info.objects().len(), 0);
            if self.cursor != expected {
                return Err(Error::AudioLength {
                    expected,
                    actual: self.cursor,
                });
            }
            return Ok(0);
        }
        let end = self
            .cursor
            .saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
        if end > expected {
            return Err(Error::AudioLength {
                expected,
                actual: end,
            });
        }
        chunk.resize(source.info.objects().len(), read);
        let frame_bytes = source.width().saturating_mul(3);
        for (frame, raw) in self.raw.chunks_exact(frame_bytes).enumerate() {
            let samples = raw.as_chunks::<3>().0;
            for (bed, sample) in chunk.bed.iter_mut().zip(samples) {
                if let Some(target) = bed.get_mut(frame) {
                    *target = decode(*sample);
                }
            }
            for (target, channel) in chunk.scene.iter_mut().zip(&source.channels) {
                if let (Some(target), Some(sample)) = (target.get_mut(frame), samples.get(*channel))
                {
                    *target = decode(*sample);
                }
            }
        }
        for (pcm, envelope) in chunk.scene.iter_mut().zip(&source.envelopes) {
            if let Some(envelope) = envelope {
                envelope.apply(self.cursor, pcm);
            }
        }
        self.cursor = end;
        Ok(read)
    }
}

/// 24 位小端补码：放进高三字节再算术右移，恢复符号。
fn decode([low, middle, high]: [u8; 3]) -> f32 {
    let value = i32::from_le_bytes([0, low, middle, high]) >> 8;
    value as f32 / FULL_SCALE
}

/// 一个音频片段：每个场景对象一段，以及 10 条床声道，长度相同。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chunk {
    scene: Vec<Vec<f32>>,
    bed: Vec<Vec<f32>>,
}

impl Chunk {
    fn resize(&mut self, objects: usize, frames: usize) {
        self.scene.resize_with(objects, Vec::new);
        self.bed.resize_with(BED_CHANNELS, Vec::new);
        for channel in self.scene.iter_mut().chain(&mut self.bed) {
            channel.clear();
            channel.resize(frames, 0.0);
        }
    }

    /// 片段长度，单位为帧。
    #[must_use]
    pub fn len(&self) -> usize {
        self.bed.first().map_or(0, Vec::len)
    }

    /// 片段是否为空。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 场景声道，顺序与 [`Source::info`] 的对象一致，可以直接送给聚类库的流式接口。
    #[must_use]
    pub fn scene(&self) -> Vec<&[f32]> {
        self.scene.iter().map(Vec::as_slice).collect()
    }

    /// 一条床声道的原始 PCM。
    #[must_use]
    pub fn bed(&self, channel: BedChannel) -> &[f32] {
        BedChannel::ALL
            .iter()
            .position(|candidate| *candidate == channel)
            .and_then(|index| self.bed.get(index))
            .map_or(&[][..], Vec::as_slice)
    }
}
