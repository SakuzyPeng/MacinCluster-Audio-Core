//! 分块能量：流式处理的第一遍。
//!
//! 聚类规划和三项评价以每个对象在每个分析块内的有效能量为输入。
//! [`EnergyMeter`] 按任意长度的片段接收 PCM，逐块累加有效能量 `Σ (pcm × gain)²`，
//! 最后得到 [`Energies`]。块内按采样顺序累加，所以片段怎么切都不影响结果，
//! 与把整块一次求和逐位相同。
//!
//! 第 `b` 块覆盖采样位置 `[b × block_frames, (b + 1) × block_frames)`，最后一块可能较短。
//! 保存的数据量是“对象数 × 块数”个 `f64`，与 PCM 相比小三个数量级以上（块长 1024 时）。
//!
//! 除原始有效能量外，计量器还按 [`Weighting`] 算出每块的规划权重：规划用权重，渲染判断是否有声、
//! 评价计算误差都用原始能量。[`Weighting::Energy`] 下两者相同，不另外保存。感知权重的滤波器状态和
//! 平滑包络跨片段连续递推，块内按采样顺序累加，所以同样与片段的切法无关。

use crate::error::{Error, Result};
use crate::scene::{ObjectId, Scene, SceneInfo};
use crate::weighting::{Analyzer, Weighting};

/// 每个对象在每个分析块内的有效能量，以及规划权重。
#[derive(Debug, Clone, PartialEq)]
pub struct Energies {
    block_frames: u64,
    frames: u64,
    /// 每个对象一行，顺序与场景对象一致。
    rows: Vec<Vec<f64>>,
    /// 规划权重，形状与 `rows` 相同；`None` 表示与原始能量相同。
    weights: Option<Vec<Vec<f64>>>,
}

impl Energies {
    /// 一次算出整个场景的分块能量，与把全部 PCM 作为一个片段送入 [`EnergyMeter`] 相同。
    ///
    /// # Errors
    ///
    /// 同 [`EnergyMeter::new`] 与 [`EnergyMeter::push`]。
    pub fn of(scene: &Scene, block_frames: u64) -> Result<Self> {
        Self::weighted(scene, block_frames, Weighting::Energy)
    }

    /// 同 [`Energies::of`]，规划权重按 `weighting` 计算。
    ///
    /// # Errors
    ///
    /// 同 [`EnergyMeter::with_weighting`] 与 [`EnergyMeter::push`]。
    pub fn weighted(scene: &Scene, block_frames: u64, weighting: Weighting) -> Result<Self> {
        let mut meter = EnergyMeter::with_weighting(&scene.info(), block_frames, weighting)?;
        let chunk: Vec<&[f32]> = scene.objects().iter().map(|object| object.pcm()).collect();
        meter.push(&chunk)?;
        meter.finish()
    }

    /// 分析块长度，单位为采样。
    #[must_use]
    pub const fn block_frames(&self) -> u64 {
        self.block_frames
    }

    /// 场景长度，单位为采样。
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// 分析块数量。
    #[must_use]
    pub fn block_count(&self) -> usize {
        block_count(self.frames, self.block_frames)
    }

    /// 每个对象一行的分块能量，顺序与场景对象一致。
    #[must_use]
    pub fn rows(&self) -> &[Vec<f64>] {
        &self.rows
    }

    /// 每个对象一行的规划权重，形状与 [`Energies::rows`] 相同；[`Weighting::Energy`] 下就是原始能量。
    #[must_use]
    pub fn weights(&self) -> &[Vec<f64>] {
        self.weights.as_deref().unwrap_or(&self.rows)
    }

    /// 直接给出原始能量和规划权重，供测试构造规划权重与原始能量不一致的情形。
    #[cfg(test)]
    pub(crate) fn from_parts(
        block_frames: u64,
        frames: u64,
        rows: Vec<Vec<f64>>,
        weights: Vec<Vec<f64>>,
    ) -> Self {
        Self {
            block_frames,
            frames,
            rows,
            weights: Some(weights),
        }
    }

    /// 校验这组能量属于 `info`，并且块长为 `block_frames`。
    pub(crate) fn check(&self, info: &SceneInfo, block_frames: u64) -> Result<()> {
        if self.rows.len() != info.objects().len() {
            return Err(Error::ChannelCountMismatch {
                expected: info.objects().len(),
                actual: self.rows.len(),
            });
        }
        if self.frames != info.frames() {
            return Err(Error::FrameCountMismatch {
                input: info.frames(),
                output: self.frames,
            });
        }
        if self.block_frames != block_frames {
            return Err(Error::BlockLengthMismatch {
                expected: block_frames,
                actual: self.block_frames,
            });
        }
        Ok(())
    }
}

/// `frames` 个采样按 `block_frames` 分块的块数。
fn block_count(frames: u64, block_frames: u64) -> usize {
    usize::try_from(frames.div_ceil(block_frames)).unwrap_or(usize::MAX)
}

/// 流式累加分块能量，见[模块文档](self)。
///
/// 片段是“每个对象一段”的平面布局，各段长度相同，顺序与场景对象一致。
/// 出错之后累加器的状态不再有意义，不应继续使用。
#[derive(Debug, Clone)]
pub struct EnergyMeter {
    block_frames: u64,
    frames: u64,
    ids: Vec<ObjectId>,
    gains: Vec<f64>,
    cursor: u64,
    /// 当前块的起点。
    block_start: u64,
    /// 当前块内各对象已经累加的能量。
    current: Vec<f64>,
    rows: Vec<Vec<f64>>,
    /// 感知权重的分析状态；[`Weighting::Energy`] 下为 `None`。
    analyzer: Option<Analyzer>,
    weights: Option<Vec<Vec<f64>>>,
}

impl EnergyMeter {
    /// 为 `info` 描述的场景准备累加器，规划权重取原始能量。
    ///
    /// # Errors
    ///
    /// `block_frames` 为零时返回 [`Error::ZeroBlockLength`]。
    pub fn new(info: &SceneInfo, block_frames: u64) -> Result<Self> {
        Self::with_weighting(info, block_frames, Weighting::Energy)
    }

    /// 同 [`EnergyMeter::new`]，规划权重按 `weighting` 计算。
    ///
    /// # Errors
    ///
    /// - `block_frames` 为零：[`Error::ZeroBlockLength`]。
    /// - 权重参数不合法或采样率不受支持：同 [`Weighting::validate`]。
    pub fn with_weighting(
        info: &SceneInfo,
        block_frames: u64,
        weighting: Weighting,
    ) -> Result<Self> {
        if block_frames == 0 {
            return Err(Error::ZeroBlockLength);
        }
        weighting.validate(info.sample_rate())?;
        let count = info.objects().len();
        let blocks = block_count(info.frames(), block_frames);
        let rows = || {
            (0..count)
                .map(|_| Vec::with_capacity(blocks.min(1 << 20)))
                .collect::<Vec<_>>()
        };
        let analyzer = Analyzer::new(weighting, info.sample_rate(), count);
        Ok(Self {
            block_frames,
            frames: info.frames(),
            ids: info.objects().iter().map(|object| object.id()).collect(),
            gains: info.objects().iter().map(|object| object.gain()).collect(),
            cursor: 0,
            block_start: 0,
            current: vec![-0.0; count],
            rows: rows(),
            weights: analyzer.as_ref().map(|_| rows()),
            analyzer,
        })
    }

    /// 已经送入的采样数。
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.cursor
    }

    /// 送入下一个片段。
    ///
    /// # Errors
    ///
    /// - 片段的声道数不等于对象数：[`Error::ChannelCountMismatch`]。
    /// - 各声道长度不同：[`Error::ChunkLengthMismatch`]。
    /// - 累计长度超过场景长度：[`Error::StreamLengthMismatch`]。
    /// - 样本不是有限值：[`Error::NonFiniteSample`]，`sample` 为场景内的绝对位置。
    /// - 某块的有效能量、滤波后均方值或规划权重超出 `f64` 范围：[`Error::EnergyOverflow`]。
    pub fn push(&mut self, chunk: &[&[f32]]) -> Result<()> {
        let length = check_chunk(chunk, self.ids.len())?;
        let wide = u64::try_from(length).map_err(|_| Error::SamplePositionOverflow)?;
        let end = self
            .cursor
            .checked_add(wide)
            .ok_or(Error::SamplePositionOverflow)?;
        if end > self.frames {
            return Err(Error::StreamLengthMismatch {
                expected: self.frames,
                actual: end,
            });
        }
        let mut offset = 0_usize;
        while offset < length {
            let block_end = self
                .cursor
                .saturating_sub(self.cursor.checked_rem(self.block_frames).unwrap_or(0))
                .saturating_add(self.block_frames)
                .min(self.frames);
            let available =
                usize::try_from(block_end.saturating_sub(self.cursor)).unwrap_or(usize::MAX);
            let take = available.min(length.saturating_sub(offset));
            let until = offset.saturating_add(take);
            for (index, (((slice, energy), gain), id)) in chunk
                .iter()
                .zip(&mut self.current)
                .zip(&self.gains)
                .zip(&self.ids)
                .enumerate()
            {
                let part = slice.get(offset..until).unwrap_or_default();
                // 先整体检查有限性，累加循环里不再带分支。
                if !part.iter().all(|sample| sample.is_finite()) {
                    let index = part
                        .iter()
                        .position(|sample| !sample.is_finite())
                        .unwrap_or_default();
                    // `cursor` 已经是这一段起点在场景内的位置。
                    let inside = u64::try_from(index).unwrap_or(u64::MAX);
                    return Err(Error::NonFiniteSample {
                        object: *id,
                        sample: self.cursor.saturating_add(inside),
                    });
                }
                // 与 SceneObject::energy 相同：先乘增益再平方，按采样顺序累加。
                for sample in part {
                    let effective = f64::from(*sample) * gain;
                    *energy += effective * effective;
                }
                if let Some(analyzer) = &mut self.analyzer {
                    analyzer.push(index, part.iter().map(|sample| f64::from(*sample) * gain));
                }
            }
            offset = until;
            self.cursor = self
                .cursor
                .saturating_add(u64::try_from(take).unwrap_or(u64::MAX));
            if self.cursor == block_end {
                self.close()?;
            }
        }
        Ok(())
    }

    /// 结束当前块，检查各对象的块能量，并算出规划权重。
    fn close(&mut self) -> Result<()> {
        let length = self.cursor.saturating_sub(self.block_start);
        for (index, ((energy, row), id)) in self
            .current
            .iter_mut()
            .zip(&mut self.rows)
            .zip(&self.ids)
            .enumerate()
        {
            if !energy.is_finite() {
                return Err(Error::EnergyOverflow { object: *id });
            }
            row.push(*energy);
            if let (Some(analyzer), Some(weights)) = (&mut self.analyzer, &mut self.weights) {
                let weight = analyzer.close(index, *energy, length);
                if !weight.is_finite() {
                    return Err(Error::EnergyOverflow { object: *id });
                }
                if let Some(weights) = weights.get_mut(index) {
                    weights.push(weight);
                }
            }
            *energy = -0.0;
        }
        self.block_start = self.cursor;
        Ok(())
    }

    /// 结束累加。
    ///
    /// # Errors
    ///
    /// 场景有对象而送入的采样数不等于场景长度时返回 [`Error::StreamLengthMismatch`]。
    /// 没有对象的场景不需要送入任何片段。
    pub fn finish(self) -> Result<Energies> {
        if !self.ids.is_empty() && self.cursor != self.frames {
            return Err(Error::StreamLengthMismatch {
                expected: self.frames,
                actual: self.cursor,
            });
        }
        Ok(Energies {
            block_frames: self.block_frames,
            frames: self.frames,
            rows: self.rows,
            weights: self.weights,
        })
    }
}

/// 检查平面片段的声道数与各声道长度，返回片段长度。
pub(crate) fn check_chunk(chunk: &[&[f32]], channels: usize) -> Result<usize> {
    if chunk.len() != channels {
        return Err(Error::ChannelCountMismatch {
            expected: channels,
            actual: chunk.len(),
        });
    }
    let length = chunk.first().map_or(0, |slice| slice.len());
    if let Some(slice) = chunk.iter().find(|slice| slice.len() != length) {
        return Err(Error::ChunkLengthMismatch {
            expected: length,
            actual: slice.len(),
        });
    }
    Ok(length)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Position, PositionTimeline, SceneObject};
    use crate::synth::{self, SynthSpec};

    const SPEC: SynthSpec = SynthSpec {
        sample_rate: 48_000,
        frames: 10_007,
        seed: 0x454E_4552_4759,
        amplitude: 0.5,
    };

    fn origin() -> Position {
        Position::new(0.0, 0.0, 0.0).expect("原点合法")
    }

    fn scene() -> Scene {
        let noise = synth::coincident(SPEC, 3, origin()).expect("合成场景应合法");
        let objects = noise
            .objects()
            .iter()
            .zip([1.0, 0.5, 3.0])
            .map(|(object, gain)| object.clone().with_gain(gain))
            .collect();
        Scene::new(SPEC.sample_rate, SPEC.frames, objects).expect("场景应合法")
    }

    /// 按块直接用 SceneObject::energy 计算，作为参照。
    fn reference(scene: &Scene, block: usize) -> Vec<Vec<f64>> {
        scene
            .objects()
            .iter()
            .map(|object| {
                object
                    .pcm()
                    .chunks(block)
                    .map(|chunk| object.energy(chunk).expect("能量应有限"))
                    .collect()
            })
            .collect()
    }

    fn rows_bits(rows: &[Vec<f64>]) -> Vec<Vec<u64>> {
        rows.iter()
            .map(|row| row.iter().map(|value| value.to_bits()).collect())
            .collect()
    }

    #[test]
    fn any_chunking_matches_whole_block_sums_bit_for_bit() {
        let input = scene();
        let expected = rows_bits(&reference(&input, 480));
        for chunk in [1_usize, 7, 479, 480, 481, 4_096, 10_007] {
            let mut meter = EnergyMeter::new(&input.info(), 480).expect("块长合法");
            let mut start = 0_usize;
            while start < 10_007 {
                let end = start.saturating_add(chunk).min(10_007);
                let slices: Vec<&[f32]> = input
                    .objects()
                    .iter()
                    .map(|object| object.pcm().get(start..end).expect("范围合法"))
                    .collect();
                meter.push(&slices).expect("片段合法");
                start = end;
            }
            assert_eq!(meter.position(), 10_007);
            let energies = meter.finish().expect("长度完整");
            assert_eq!(rows_bits(energies.rows()), expected, "chunk={chunk}");
            assert_eq!(energies.block_count(), 21);
            assert_eq!(energies.rows().first().map(Vec::len), Some(21));
        }
        assert_eq!(
            rows_bits(Energies::of(&input, 480).expect("应可计算").rows()),
            expected
        );
    }

    #[test]
    fn empty_and_zero_length_scenes_have_no_blocks() {
        let silent = Scene::new(48_000, 0, vec![]).expect("空场景合法");
        let energies = Energies::of(&silent, 16).expect("空场景可计算");
        assert_eq!(energies.block_count(), 0);
        assert!(energies.rows().is_empty());

        let empty = Scene::new(
            48_000,
            0,
            vec![SceneObject::new(
                ObjectId(1),
                vec![],
                PositionTimeline::fixed(origin()),
            )],
        )
        .expect("零长度场景合法");
        let energies = Energies::of(&empty, 16).expect("零长度可计算");
        assert_eq!(energies.rows(), [Vec::<f64>::new()]);

        let objectless = SceneInfo::new(48_000, 100, vec![]).expect("合法");
        let energies = EnergyMeter::new(&objectless, 16)
            .expect("块长合法")
            .finish()
            .expect("没有对象时无需送入片段");
        assert_eq!(energies.block_count(), 7);
    }

    #[test]
    fn invalid_streams_are_rejected() {
        let input = scene();
        let info = input.info();
        assert_eq!(
            EnergyMeter::new(&info, 0).map(|_| ()),
            Err(Error::ZeroBlockLength)
        );
        let zeros = [0.0_f32; 8];
        let short = [0.0_f32; 7];
        let mut meter = EnergyMeter::new(&info, 4).expect("块长合法");
        assert_eq!(
            meter.push(&[&zeros, &zeros]),
            Err(Error::ChannelCountMismatch {
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            meter.push(&[&zeros, &short, &zeros]),
            Err(Error::ChunkLengthMismatch {
                expected: 8,
                actual: 7
            })
        );
        meter.push(&[&zeros, &zeros, &zeros]).expect("片段合法");
        assert_eq!(
            meter.clone().finish(),
            Err(Error::StreamLengthMismatch {
                expected: 10_007,
                actual: 8
            })
        );
        let rest = vec![0.0_f32; 10_000];
        assert_eq!(
            meter.push(&[&rest, &rest, &rest]),
            Err(Error::StreamLengthMismatch {
                expected: 10_007,
                actual: 10_008
            })
        );
        let mut broken = [0.0_f32; 8];
        if let Some(sample) = broken.get_mut(5) {
            *sample = f32::NAN;
        }
        assert_eq!(
            meter.push(&[&zeros, &broken, &zeros]),
            Err(Error::NonFiniteSample {
                object: ObjectId(1),
                sample: 13
            })
        );
    }

    #[test]
    fn energy_overflow_names_the_object() {
        let loud = Scene::new(
            48_000,
            2,
            vec![
                SceneObject::new(ObjectId(4), vec![1.0; 2], PositionTimeline::fixed(origin())),
                SceneObject::new(ObjectId(9), vec![1.0; 2], PositionTimeline::fixed(origin()))
                    .with_gain(f64::MAX),
            ],
        )
        .expect("场景合法");
        assert_eq!(
            Energies::of(&loud, 2),
            Err(Error::EnergyOverflow {
                object: ObjectId(9)
            })
        );
    }

    #[test]
    fn mismatched_energies_are_detected() {
        let input = scene();
        let energies = Energies::of(&input, 480).expect("应可计算");
        assert_eq!(energies.check(&input.info(), 480), Ok(()));
        assert_eq!(
            energies.check(&input.info(), 512),
            Err(Error::BlockLengthMismatch {
                expected: 512,
                actual: 480
            })
        );
        let fewer = SceneInfo::new(
            48_000,
            10_007,
            input.info().objects().get(..2).expect("应有对象").to_vec(),
        )
        .expect("合法");
        assert_eq!(
            energies.check(&fewer, 480),
            Err(Error::ChannelCountMismatch {
                expected: 2,
                actual: 3
            })
        );
        let longer = SceneInfo::new(48_000, 20_000, input.info().objects().to_vec()).expect("合法");
        assert_eq!(
            energies.check(&longer, 480),
            Err(Error::FrameCountMismatch {
                input: 20_000,
                output: 10_007
            })
        );
    }

    fn candidate() -> Weighting {
        Weighting::PerceptualBroadband(crate::weighting::Broadband::CANDIDATE)
    }

    /// 按 `chunk` 切片送入整段场景。
    fn metered(input: &Scene, block: u64, weighting: Weighting, chunk: usize) -> Energies {
        let frames = usize::try_from(input.frames()).expect("长度可表示");
        let mut meter =
            EnergyMeter::with_weighting(&input.info(), block, weighting).expect("参数合法");
        let mut start = 0_usize;
        while start < frames {
            let end = start.saturating_add(chunk).min(frames);
            let slices: Vec<&[f32]> = input
                .objects()
                .iter()
                .map(|object| object.pcm().get(start..end).expect("范围合法"))
                .collect();
            meter.push(&slices).expect("片段合法");
            start = end;
        }
        meter.finish().expect("长度完整")
    }

    #[test]
    fn energy_weighting_reuses_the_raw_energies() {
        let energies = Energies::of(&scene(), 480).expect("应可计算");
        assert!(energies.weights.is_none());
        assert_eq!(rows_bits(energies.weights()), rows_bits(energies.rows()));
    }

    #[test]
    fn perceptual_weights_do_not_depend_on_chunking() {
        let input = scene();
        let whole = Energies::weighted(&input, 480, candidate()).expect("应可计算");
        assert_eq!(rows_bits(whole.rows()), rows_bits(&reference(&input, 480)));
        assert_eq!(whole.weights().first().map(Vec::len), Some(21));
        for chunk in [1_usize, 7, 479, 480, 481, 4_096, 10_007] {
            let energies = metered(&input, 480, candidate(), chunk);
            assert_eq!(
                rows_bits(energies.rows()),
                rows_bits(whole.rows()),
                "chunk={chunk}"
            );
            assert_eq!(
                rows_bits(energies.weights()),
                rows_bits(whole.weights()),
                "chunk={chunk}"
            );
        }
    }

    #[test]
    fn filtered_mean_can_fit_when_the_squares_overflow() {
        let weighting = Weighting::PerceptualBroadband(crate::weighting::Broadband {
            exponent: 1.0,
            attack_ms: 0.0,
            release_ms: 0.0,
            ..crate::weighting::Broadband::CANDIDATE
        });
        let input = |pcm: &[f32], gain| {
            Scene::new(
                48_000,
                pcm.len() as u64,
                vec![
                    SceneObject::new(ObjectId(0), pcm.to_vec(), PositionTimeline::fixed(origin()))
                        .with_gain(gain),
                ],
            )
            .expect("场景应合法")
        };
        let first = |rows: &[Vec<f64>]| {
            rows.first()
                .and_then(|row| row.first().copied())
                .expect("应有一块")
        };
        // 两个用例分别使首个滤波样本的平方上溢，以及仅使整个块的平方和上溢。
        for (pcm, gain) in [
            ([1.0, 0.0].as_slice(), 1e154_f64),
            ([1.0, -1.0, 1.0, -1.0].as_slice(), 5e153_f64),
        ] {
            let unit = Energies::weighted(&input(pcm, 1.0), 8, weighting).expect("应可计算");
            let expected = first(unit.weights()) * (gain * gain);
            let scaled = input(pcm, gain);
            let whole = Energies::weighted(&scaled, 8, weighting).expect("均方值可表示");
            let actual = first(whole.weights());
            assert!(
                (actual / expected - 1.0).abs() < 1e-14,
                "{actual:e} vs {expected:e}"
            );
            assert_eq!(whole, metered(&scaled, 8, weighting, 1));
        }
        assert_eq!(
            Energies::weighted(&input(&[1.0], 1e154), 8, weighting),
            Err(Error::EnergyOverflow {
                object: ObjectId(0),
            })
        );
    }

    #[test]
    fn digital_silence_after_a_loud_block_has_no_weight() {
        // 前 960 个采样是满幅噪声，其后是数字静音：滤波器有余振，包络未衰减完，权重仍须为零。
        let noise = synth::coincident(SPEC, 1, origin()).expect("合成场景应合法");
        let pcm: Vec<f32> = noise
            .objects()
            .first()
            .expect("应有对象")
            .pcm()
            .iter()
            .enumerate()
            .map(|(index, sample)| if index < 960 { *sample } else { 0.0 })
            .collect();
        let input = Scene::new(
            48_000,
            SPEC.frames,
            vec![SceneObject::new(
                ObjectId(0),
                pcm,
                PositionTimeline::fixed(origin()),
            )],
        )
        .expect("场景应合法");
        let energies = Energies::weighted(&input, 480, candidate()).expect("应可计算");
        let (raw, weights) = (
            energies.rows().first().expect("应有对象"),
            energies.weights().first().expect("应有对象"),
        );
        assert!(raw.iter().take(2).all(|energy| *energy > 0.0));
        assert!(weights.iter().take(2).all(|weight| *weight > 0.0));
        for (block, (energy, weight)) in raw.iter().zip(weights).enumerate().skip(2) {
            assert_eq!(*energy, 0.0, "block={block}");
            assert_eq!(*weight, 0.0, "block={block}");
        }
    }

    #[test]
    fn prefilter_lowers_bass_relative_to_presence() {
        // 等幅的 60 Hz 与 4 kHz 正弦：K-weighting 下 4 kHz 的稳态权重更高。
        let tone = |frequency: f64| -> Vec<f32> {
            (0..48_000_u32)
                .map(|n| {
                    (0.5 * (2.0 * core::f64::consts::PI * frequency * f64::from(n) / 48_000.0)
                        .sin()) as f32
                })
                .collect()
        };
        let input = Scene::new(
            48_000,
            48_000,
            vec![
                SceneObject::new(ObjectId(0), tone(60.0), PositionTimeline::fixed(origin())),
                SceneObject::new(
                    ObjectId(1),
                    tone(4_000.0),
                    PositionTimeline::fixed(origin()),
                ),
            ],
        )
        .expect("场景应合法");
        let linear = Weighting::PerceptualBroadband(crate::weighting::Broadband {
            exponent: 1.0,
            ..crate::weighting::Broadband::CANDIDATE
        });
        let energies = Energies::weighted(&input, 4_800, linear).expect("应可计算");
        let last = |row: &Vec<f64>| row.last().copied().expect("应有块");
        let ratio = last(energies.weights().get(1).expect("应有对象"))
            / last(energies.weights().first().expect("应有对象"));
        // 稳态下比值等于两处响应之差：4 kHz 的 +3.968 dB 减去 60 Hz 的 −2.899 dB。
        let decibels = 10.0 * ratio.log10();
        assert!((decibels - 6.867).abs() < 0.01, "ratio={decibels} dB");
        // 原始能量相等，不受预滤波影响。
        let raw = last(energies.rows().get(1).expect("应有对象"))
            / last(energies.rows().first().expect("应有对象"));
        assert!((raw - 1.0).abs() < 1e-3, "raw={raw}");
    }

    #[test]
    fn weighting_parameters_are_checked_when_the_meter_is_created() {
        let input = Scene::new(44_100, 4, vec![]).expect("场景应合法");
        assert_eq!(
            EnergyMeter::with_weighting(&input.info(), 2, candidate()).err(),
            Some(Error::UnsupportedSampleRate {
                sample_rate: 44_100
            })
        );
        assert!(EnergyMeter::with_weighting(&input.info(), 2, Weighting::Energy).is_ok());
    }
}
