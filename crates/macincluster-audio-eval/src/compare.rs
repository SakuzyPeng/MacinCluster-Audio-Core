//! 比较两份参考渲染：参考（原始母版的渲染）与待测（处理后母版的渲染）。
//!
//! # 指标
//!
//! LFE 声道单独报告，下面的“全带声道”不含它。
//!
//! - **电平差**：待测与参考的全带声道总能量之比，单位 dB。
//! - **波形残差**：`Σ(待测 − 参考)² / Σ参考²`，单位 dB，对相位敏感。两份渲染相干时才有意义；
//!   渲染器做去相关时（EAR 渲染 diffuse 对象）它接近或超过 0 dB，不能用来比较。
//! - **空间能量误差**：`Σ|P_t − P_r| / ΣP_r`，对帧、全带声道、频带求和，`P` 是该帧该声道该频带的
//!   均方功率。它按能量加权，表示有多大比例的能量落在了不同的声道、频带或时刻；与相位无关。
//! - **下混能量误差**：先把各全带声道的功率相加，再按同一式子对帧和频带求和。它不含空间分布，
//!   只反映音色和电平的变化；空间能量误差超出它的部分来自能量在声道之间的重新分配。
//! - **电平误差**：对 `max(P_r, P_t)` 不低于底限的单元，取 `|10·log10(max(P_t, F) / max(P_r, F))|`
//!   的算术平均，`F` 是底限。每个单元等权，不按能量加权，安静的单元与响的单元同样计入。
//!
//! 能量加权和等权两种汇总同时报告：前者偏向响的内容，后者偏向安静的内容。
//!
//! # 分析方式
//!
//! 周期 Hann 窗，窗长是帧移的两倍（默认 2048 与 1024）。场景外补零，首帧的窗中心在第 0 个采样，
//! 末尾补到最后一个采样被两个窗覆盖为止。单边功率谱按 `N·Σh²` 归一化，除直流和奈奎斯特外的频点乘 2，
//! 得到均方功率的估计，再按频带汇总。
//!
//! 频带取 Zwicker 的 24 个临界频带（上限 15.5 kHz），其上到奈奎斯特的频点归入第 25 个频带，
//! 不丢弃任何频点。采样率较低时，高于奈奎斯特的频带为空。
//!
//! 窗函数用 `libm` 的余弦，FFT 用 MacinRender 的标量实现，不调用平台数学库。
//! 结果与送入片段的切分方式无关。

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use mradm_dsp::Complex32;
use mradm_dsp::fft::RealFft;
use mradm_wav::Reader;

use crate::error::{Error, Result};

/// Zwicker 临界频带的边界，单位 Hz。相邻两项之间是一个频带，最后一项以上归入额外的一个频带。
pub const BAND_EDGES_HZ: [f64; 25] = [
    0.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1_080.0, 1_270.0, 1_480.0,
    1_720.0, 2_000.0, 2_320.0, 2_700.0, 3_150.0, 3_700.0, 4_400.0, 5_300.0, 6_400.0, 7_700.0,
    9_500.0, 12_000.0, 15_500.0,
];

/// 频带数：24 个临界频带加上 15.5 kHz 以上的一个。
pub const BANDS: usize = BAND_EDGES_HZ.len();

/// 一次读取的帧数。
const READ_FRAMES: usize = 16_384;

/// 比较参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompareConfig {
    /// 帧移，单位为采样；窗长是它的两倍。
    pub hop: usize,
    /// 电平误差的底限，单位 dBFS，按单元的均方功率计；换算后的功率必须为有限正数。
    pub floor_dbfs: f64,
    /// LFE 的声道序号；`None` 表示全部声道都按全带处理。
    pub lfe: Option<usize>,
}

impl Default for CompareConfig {
    fn default() -> Self {
        Self {
            hop: 1_024,
            floor_dbfs: -80.0,
            lfe: Some(crate::render::LFE_CHANNEL),
        }
    }
}

/// 一个声道在整段上的能量，都是样本平方和。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChannelEnergy {
    /// 参考渲染的能量。
    pub reference: f64,
    /// 待测渲染的能量。
    pub test: f64,
    /// 两者之差的能量。
    pub residual: f64,
}

/// 比较结果，各项定义见[模块文档](self#指标)。
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// 采样率。
    pub sample_rate: u32,
    /// 每个声道的帧数。
    pub frames: u64,
    /// 各声道的能量，含 LFE。
    pub channels: Vec<ChannelEnergy>,
    /// 全带声道的电平差，单位 dB。
    pub level_delta_db: f64,
    /// 全带声道的波形残差，单位 dB；完全相同时为负无穷。
    pub residual_db: f64,
    /// LFE 的波形残差，单位 dB；没有 LFE 或参考 LFE 无声时为 `None`。
    pub lfe_residual_db: Option<f64>,
    /// 空间能量误差。
    pub spatial_energy_error: f64,
    /// 下混能量误差。
    pub downmix_energy_error: f64,
    /// 电平误差，单位 dB；没有单元高于底限时为 0。
    pub level_error_db: f64,
    /// 计入电平误差的单元数。
    pub level_cells: u64,
}

fn decibels(ratio: f64) -> f64 {
    10.0 * libm::log10(ratio)
}

/// 窗、FFT 和频带汇总。
struct Analyzer {
    fft: RealFft,
    window: Vec<f32>,
    /// 每个频点所属的频带。
    band_of_bin: Vec<usize>,
    /// 每个频点的权重：单边谱的系数除以归一化因子。
    weight: Vec<f64>,
    frame: Vec<f32>,
    spectrum: Vec<Complex32>,
}

impl Analyzer {
    fn new(sample_rate: u32, hop: usize) -> Result<Self> {
        let length = hop.checked_mul(2).ok_or(Error::InvalidConfig)?;
        let fft = RealFft::new(length).map_err(|error| Error::Analysis(error.to_string()))?;
        let bins = fft.bins();
        let window: Vec<f32> = (0..length)
            .map(|index| {
                let phase = 2.0 * std::f64::consts::PI * index as f64 / length as f64;
                (0.5 - 0.5 * libm::cos(phase)) as f32
            })
            .collect();
        let power: f64 = window
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        let scale = length as f64 * power;
        let last = bins.saturating_sub(1);
        let band_of_bin = (0..bins)
            .map(|bin| {
                let frequency = bin as f64 * f64::from(sample_rate) / length as f64;
                BAND_EDGES_HZ
                    .iter()
                    .skip(1)
                    .position(|edge| frequency < *edge)
                    .unwrap_or(BANDS.saturating_sub(1))
            })
            .collect();
        let weight = (0..bins)
            .map(|bin| {
                let sides = if bin == 0 || bin == last { 1.0 } else { 2.0 };
                sides / scale
            })
            .collect();
        Ok(Self {
            fft,
            window,
            band_of_bin,
            weight,
            frame: vec![0.0; length],
            spectrum: vec![Complex32::new(0.0, 0.0); bins],
        })
    }

    /// 一帧各频带的均方功率。`current` 不足一个帧移时其后补零。
    fn powers(&mut self, previous: &[f32], current: &[f32], out: &mut [f64; BANDS]) -> Result<()> {
        let samples = previous
            .iter()
            .chain(current)
            .copied()
            .chain(std::iter::repeat(0.0));
        for ((slot, window), sample) in self.frame.iter_mut().zip(&self.window).zip(samples) {
            *slot = sample * window;
        }
        self.fft
            .forward(&self.frame, &mut self.spectrum)
            .map_err(|error| Error::Analysis(error.to_string()))?;
        if let Some(bin) = self
            .spectrum
            .iter()
            .position(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(Error::AnalysisOverflow { bin });
        }
        out.fill(0.0);
        for ((value, band), weight) in self
            .spectrum
            .iter()
            .zip(&self.band_of_bin)
            .zip(&self.weight)
        {
            if let Some(total) = out.get_mut(*band) {
                let re = f64::from(value.re);
                let im = f64::from(value.im);
                *total += (re * re + im * im) * weight;
            }
        }
        Ok(())
    }
}

/// 一份渲染的分帧状态：每个声道上一个帧移和正在填充的帧移。
#[derive(Debug)]
struct Stream {
    previous: Vec<Vec<f32>>,
    current: Vec<Vec<f32>>,
}

impl Stream {
    fn new(channels: usize, hop: usize) -> Self {
        Self {
            previous: vec![vec![0.0; hop]; channels],
            current: vec![Vec::with_capacity(hop); channels],
        }
    }

    /// 当前帧移分析完毕：它成为下一帧的前半段。
    fn advance(&mut self, hop: usize) {
        for (previous, current) in self.previous.iter_mut().zip(&mut self.current) {
            current.resize(hop, 0.0);
            std::mem::swap(previous, current);
            current.clear();
        }
    }
}

/// 逐片段比较两份渲染。两份渲染按相同的切分同步送入。
pub struct Comparator {
    config: CompareConfig,
    floor: f64,
    sample_rate: u32,
    analyzer: Analyzer,
    reference: Stream,
    test: Stream,
    frames: u64,
    channels: Vec<ChannelEnergy>,
    reference_power: f64,
    spatial: f64,
    downmix: f64,
    level_sum: f64,
    level_cells: u64,
}

impl std::fmt::Debug for Comparator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Comparator")
            .field("config", &self.config)
            .field("sample_rate", &self.sample_rate)
            .field("frames", &self.frames)
            .finish_non_exhaustive()
    }
}

impl Comparator {
    /// 创建比较器。
    ///
    /// # Errors
    ///
    /// 帧移、采样率或声道数为零，底限不是有限值或无法换算成有限正功率，或 LFE 序号超出声道数时返回
    /// [`Error::InvalidConfig`]；FFT 无法建立时返回 [`Error::Analysis`]。
    pub fn new(sample_rate: u32, channels: usize, config: CompareConfig) -> Result<Self> {
        if config.hop == 0
            || sample_rate == 0
            || channels == 0
            || !config.floor_dbfs.is_finite()
            || config.lfe.is_some_and(|lfe| lfe >= channels)
        {
            return Err(Error::InvalidConfig);
        }
        let floor = libm::pow(10.0, config.floor_dbfs / 10.0);
        if !floor.is_finite() || floor <= 0.0 {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            config,
            floor,
            sample_rate,
            analyzer: Analyzer::new(sample_rate, config.hop)?,
            reference: Stream::new(channels, config.hop),
            test: Stream::new(channels, config.hop),
            frames: 0,
            channels: vec![ChannelEnergy::default(); channels],
            reference_power: 0.0,
            spatial: 0.0,
            downmix: 0.0,
            level_sum: 0.0,
            level_cells: 0,
        })
    }

    /// 送入下一个片段。两份片段都是按声道交错的整数帧，长度相同。
    /// 发生错误后应丢弃比较器，已处理的片段不会回滚。
    ///
    /// # Errors
    ///
    /// - 片段不是整数帧或两份长度不同：[`Error::ChunkShape`]。
    /// - 样本不是有限值：[`Error::NonFiniteSample`]。
    /// - 频谱分析失败：[`Error::Analysis`]。
    /// - 有限样本在 FFT 中溢出：[`Error::AnalysisOverflow`]。
    pub fn push(&mut self, reference: &[f32], test: &[f32]) -> Result<()> {
        let width = self.channels.len();
        if reference.len() != test.len() || !reference.len().is_multiple_of(width) {
            return Err(Error::ChunkShape);
        }
        for (reference, test) in reference.chunks_exact(width).zip(test.chunks_exact(width)) {
            let samples = reference.iter().zip(test);
            let buffers = self
                .reference
                .current
                .iter_mut()
                .zip(&mut self.test.current);
            for (channel, (((r, t), energy), (r_buffer, t_buffer))) in
                samples.zip(&mut self.channels).zip(buffers).enumerate()
            {
                if !r.is_finite() || !t.is_finite() {
                    return Err(Error::NonFiniteSample {
                        channel,
                        frame: self.frames,
                    });
                }
                let (r64, t64) = (f64::from(*r), f64::from(*t));
                energy.reference += r64 * r64;
                energy.test += t64 * t64;
                energy.residual += (t64 - r64) * (t64 - r64);
                r_buffer.push(*r);
                t_buffer.push(*t);
            }
            self.frames = self.frames.saturating_add(1);
            let filled = self.reference.current.first().map_or(0, Vec::len);
            if filled == self.config.hop {
                self.analyse()?;
            }
        }
        Ok(())
    }

    /// 分析当前帧并推进。
    fn analyse(&mut self) -> Result<()> {
        let mut reference = [0.0_f64; BANDS];
        let mut test = [0.0_f64; BANDS];
        let mut reference_mix = [0.0_f64; BANDS];
        let mut test_mix = [0.0_f64; BANDS];
        let streams = self
            .reference
            .previous
            .iter()
            .zip(&self.reference.current)
            .zip(self.test.previous.iter().zip(&self.test.current));
        for (channel, ((r_previous, r_current), (t_previous, t_current))) in streams.enumerate() {
            if self.config.lfe == Some(channel) {
                continue;
            }
            self.analyzer
                .powers(r_previous, r_current, &mut reference)?;
            self.analyzer.powers(t_previous, t_current, &mut test)?;
            let cells = reference.iter().zip(&test);
            for ((r, t), (r_mix, t_mix)) in cells.zip(reference_mix.iter_mut().zip(&mut test_mix)) {
                self.reference_power += r;
                self.spatial += (t - r).abs();
                *r_mix += r;
                *t_mix += t;
                if r.max(*t) >= self.floor {
                    // 分别取对数，避免合法的极低底限使功率之比溢出。
                    self.level_sum +=
                        (decibels(t.max(self.floor)) - decibels(r.max(self.floor))).abs();
                    self.level_cells = self.level_cells.saturating_add(1);
                }
            }
        }
        for (r, t) in reference_mix.iter().zip(&test_mix) {
            self.downmix += (t - r).abs();
        }
        self.reference.advance(self.config.hop);
        self.test.advance(self.config.hop);
        Ok(())
    }

    /// 结束比较。
    ///
    /// # Errors
    ///
    /// - 没有送入任何样本：[`Error::Empty`]。
    /// - 参考渲染的全带声道全程无声：[`Error::SilentReference`]。
    /// - 频谱分析失败：[`Error::Analysis`]。
    /// - 尾帧的有限样本在 FFT 中溢出：[`Error::AnalysisOverflow`]。
    pub fn finish(mut self) -> Result<Comparison> {
        if self.frames == 0 {
            return Err(Error::Empty);
        }
        // 不足一个帧移的尾部补零分析；再补一帧，让最后一个帧移也被后半窗覆盖。
        if self
            .reference
            .current
            .first()
            .is_some_and(|c| !c.is_empty())
        {
            self.analyse()?;
        }
        self.analyse()?;

        let mut total = ChannelEnergy::default();
        for (channel, energy) in self.channels.iter().enumerate() {
            if self.config.lfe != Some(channel) {
                total.reference += energy.reference;
                total.test += energy.test;
                total.residual += energy.residual;
            }
        }
        if total.reference <= 0.0 || self.reference_power <= 0.0 {
            return Err(Error::SilentReference);
        }
        let lfe_residual_db = self
            .config
            .lfe
            .and_then(|lfe| self.channels.get(lfe))
            .filter(|energy| energy.reference > 0.0)
            .map(|energy| decibels(energy.residual / energy.reference));
        Ok(Comparison {
            sample_rate: self.sample_rate,
            frames: self.frames,
            level_delta_db: decibels(total.test / total.reference),
            residual_db: decibels(total.residual / total.reference),
            lfe_residual_db,
            spatial_energy_error: self.spatial / self.reference_power,
            downmix_energy_error: self.downmix / self.reference_power,
            level_error_db: if self.level_cells == 0 {
                0.0
            } else {
                self.level_sum / self.level_cells as f64
            },
            level_cells: self.level_cells,
            channels: self.channels,
        })
    }
}

fn open(path: &Path) -> Result<Reader<BufReader<File>>> {
    Reader::new(BufReader::new(File::open(path)?)).map_err(|error| Error::Wav(error.to_string()))
}

/// 比较两份渲染文件。
///
/// # Errors
///
/// - 文件无法读取：[`Error::Io`] 或 [`Error::Wav`]。
/// - 声道数、采样率或长度不同：[`Error::ShapeMismatch`]。
/// - 其余同 [`Comparator`]。
pub fn compare_files(reference: &Path, test: &Path, config: CompareConfig) -> Result<Comparison> {
    let mut reference = open(reference)?;
    let mut test = open(test)?;
    let (r_info, t_info) = (reference.info(), test.info());
    for (what, r, t) in [
        (
            "channel count",
            u64::from(r_info.format.channels),
            u64::from(t_info.format.channels),
        ),
        (
            "sample rate",
            u64::from(r_info.format.sample_rate),
            u64::from(t_info.format.sample_rate),
        ),
        ("frame count", r_info.frames, t_info.frames),
    ] {
        if r != t {
            return Err(Error::ShapeMismatch {
                what,
                reference: r,
                test: t,
            });
        }
    }
    let channels = usize::from(r_info.format.channels);
    let mut comparator = Comparator::new(r_info.format.sample_rate, channels, config)?;
    let length = READ_FRAMES
        .checked_mul(channels)
        .ok_or(Error::InvalidConfig)?;
    let mut r_buffer = vec![0.0_f32; length];
    let mut t_buffer = vec![0.0_f32; length];
    loop {
        let r_frames = reference
            .read_frames(&mut r_buffer)
            .map_err(|error| Error::Wav(error.to_string()))?;
        let t_frames = test
            .read_frames(&mut t_buffer)
            .map_err(|error| Error::Wav(error.to_string()))?;
        if r_frames != t_frames {
            return Err(Error::ShapeMismatch {
                what: "frames read",
                reference: r_frames,
                test: t_frames,
            });
        }
        if r_frames == 0 {
            break;
        }
        let samples = usize::try_from(r_frames)
            .ok()
            .and_then(|frames| frames.checked_mul(channels))
            .ok_or(Error::InvalidConfig)?;
        let (Some(r), Some(t)) = (r_buffer.get(..samples), t_buffer.get(..samples)) else {
            return Err(Error::InvalidConfig);
        };
        comparator.push(r, t)?;
    }
    comparator.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;
    const CHANNELS: usize = 4;
    const LFE: usize = 3;

    fn config() -> CompareConfig {
        CompareConfig {
            hop: 64,
            floor_dbfs: -80.0,
            lfe: Some(LFE),
        }
    }

    /// 各声道频率不同的正弦，按声道交错。
    fn signal(frames: usize, amplitude: [f32; CHANNELS]) -> Vec<f32> {
        (0..frames)
            .flat_map(|frame| {
                amplitude.into_iter().enumerate().map(move |(channel, a)| {
                    let cycles = (channel as f64 + 1.0) * 500.0 * frame as f64 / f64::from(RATE);
                    a * libm::sin(2.0 * std::f64::consts::PI * cycles) as f32
                })
            })
            .collect()
    }

    fn compare(reference: &[f32], test: &[f32], chunk: usize) -> Comparison {
        let mut comparator = Comparator::new(RATE, CHANNELS, config()).expect("参数合法");
        let step = chunk.saturating_mul(CHANNELS);
        for (r, t) in reference.chunks(step).zip(test.chunks(step)) {
            comparator.push(r, t).expect("片段合法");
        }
        comparator.finish().expect("参考有声")
    }

    #[test]
    fn identical_renders_have_no_error() {
        let audio = signal(1_000, [0.5, 0.25, 0.125, 0.5]);
        let result = compare(&audio, &audio, 1_000);
        assert_eq!(result.frames, 1_000);
        assert_eq!(result.level_delta_db, 0.0);
        assert_eq!(result.residual_db, f64::NEG_INFINITY);
        assert_eq!(result.lfe_residual_db, Some(f64::NEG_INFINITY));
        assert_eq!(result.spatial_energy_error, 0.0);
        assert_eq!(result.downmix_energy_error, 0.0);
        assert_eq!(result.level_error_db, 0.0);
        assert!(result.level_cells > 0);
    }

    #[test]
    fn doubling_the_amplitude_quadruples_every_power() {
        let reference = signal(1_000, [0.25, 0.25, 0.125, 0.25]);
        let test: Vec<f32> = reference.iter().map(|sample| sample * 2.0).collect();
        let result = compare(&reference, &test, 1_000);
        let six = decibels(4.0);
        assert!((result.level_delta_db - six).abs() < 1e-9);
        // 残差等于参考本身。
        assert!(result.residual_db.abs() < 1e-9);
        assert!((result.spatial_energy_error - 3.0).abs() < 1e-6);
        assert!((result.downmix_energy_error - 3.0).abs() < 1e-6);
        // 高于底限的单元都差 6.02 dB；低于底限的单元被底限抬高，差值更小。
        assert!(result.level_error_db > 0.0 && result.level_error_db <= six + 1e-9);
    }

    #[test]
    fn moving_energy_between_channels_is_a_spatial_error_only() {
        // 同一信号从声道 0 移到声道 1：下混不变，空间误差是全部能量的两倍。
        let frames = 1_024;
        let tone: Vec<f32> = signal(frames, [0.5, 0.0, 0.0, 0.0])
            .chunks(CHANNELS)
            .filter_map(|frame| frame.first().copied())
            .collect();
        let place = |channel: usize| -> Vec<f32> {
            tone.iter()
                .flat_map(|sample| {
                    (0..CHANNELS).map(move |index| if index == channel { *sample } else { 0.0 })
                })
                .collect()
        };
        let result = compare(&place(0), &place(1), frames);
        assert!((result.spatial_energy_error - 2.0).abs() < 1e-9);
        assert!(result.downmix_energy_error < 1e-12);
        assert_eq!(result.level_delta_db, 0.0);
        assert_eq!(result.lfe_residual_db, None);
    }

    #[test]
    fn lfe_is_reported_separately() {
        let reference = signal(1_000, [0.5, 0.25, 0.125, 0.5]);
        let mut test = reference.clone();
        for frame in test.chunks_mut(CHANNELS) {
            if let Some(sample) = frame.get_mut(LFE) {
                *sample = 0.0;
            }
        }
        let result = compare(&reference, &test, 1_000);
        assert_eq!(result.spatial_energy_error, 0.0);
        assert_eq!(result.residual_db, f64::NEG_INFINITY);
        assert_eq!(result.lfe_residual_db, Some(0.0));
    }

    #[test]
    fn result_does_not_depend_on_chunking() {
        let reference = signal(1_000, [0.5, 0.25, 0.125, 0.5]);
        let test = signal(1_000, [0.25, 0.5, 0.125, 0.25]);
        let whole = compare(&reference, &test, 1_000);
        for chunk in [1, 7, 64, 65, 333] {
            assert_eq!(compare(&reference, &test, chunk), whole, "chunk={chunk}");
        }
    }

    #[test]
    fn every_sample_is_covered_by_the_window() {
        // 首尾各放一个脉冲：补零的首帧和补出的末帧保证两端的样本都有非零窗值。
        for frames in [64_usize, 65, 100, 128] {
            for position in [0, frames.saturating_sub(1)] {
                let length = frames.saturating_mul(CHANNELS);
                let mut audio = vec![0.0_f32; length];
                if let Some(sample) = audio.get_mut(position.saturating_mul(CHANNELS)) {
                    *sample = 1.0;
                }
                let silent = vec![0.0_f32; length];
                let result = compare(&audio, &silent, frames);
                assert!(
                    (result.spatial_energy_error - 1.0).abs() < 1e-9,
                    "frames={frames} position={position}"
                );
            }
        }
    }

    #[test]
    fn finite_samples_that_overflow_the_fft_return_an_error() {
        // 分别覆盖 push 中的完整帧和 finish 中补零的尾帧，以及两条输入路径。
        for frames in [63, 64, 128] {
            let loud = vec![f32::MAX / 4.0; frames];
            let quiet = vec![0.125; frames];
            for (reference, test) in [(&loud, &loud), (&loud, &quiet), (&quiet, &loud)] {
                let mut comparator = Comparator::new(
                    RATE,
                    1,
                    CompareConfig {
                        lfe: None,
                        ..config()
                    },
                )
                .expect("参数合法");
                let result = comparator
                    .push(reference, test)
                    .and_then(|()| comparator.finish());
                assert!(
                    matches!(result, Err(Error::AnalysisOverflow { .. })),
                    "{result:?}"
                );
            }
        }
    }

    #[test]
    fn unrepresentable_power_floors_are_rejected() {
        for floor_dbfs in [-4_000.0, 4_000.0, -f64::MAX, f64::MAX] {
            assert!(matches!(
                Comparator::new(
                    RATE,
                    CHANNELS,
                    CompareConfig {
                        floor_dbfs,
                        ..config()
                    }
                ),
                Err(Error::InvalidConfig)
            ));
        }
    }

    #[test]
    fn a_subnormal_power_floor_keeps_level_errors_finite() {
        // 10^(-3200/10) 仍可表示，但有声功率除以它会溢出。
        let mut comparator = Comparator::new(
            RATE,
            1,
            CompareConfig {
                floor_dbfs: -3_200.0,
                lfe: None,
                ..config()
            },
        )
        .expect("有限正底限合法");
        comparator
            .push(&[0.125; 128], &[0.0; 128])
            .expect("样本合法");
        let result = comparator.finish().expect("参考有声");
        assert!(result.level_error_db.is_finite());
        assert!(result.level_error_db > 1_000.0);
        assert_eq!(result.spatial_energy_error, 1.0);
        assert_eq!(result.downmix_energy_error, 1.0);
    }

    #[test]
    fn invalid_input_is_rejected() {
        for bad in [
            CompareConfig { hop: 0, ..config() },
            CompareConfig {
                floor_dbfs: f64::NAN,
                ..config()
            },
            CompareConfig {
                lfe: Some(CHANNELS),
                ..config()
            },
        ] {
            assert!(matches!(
                Comparator::new(RATE, CHANNELS, bad),
                Err(Error::InvalidConfig)
            ));
        }
        assert!(matches!(
            Comparator::new(0, CHANNELS, config()),
            Err(Error::InvalidConfig)
        ));
        let mut comparator = Comparator::new(RATE, CHANNELS, config()).expect("参数合法");
        assert!(matches!(
            comparator.push(&[0.0; 5], &[0.0; 5]),
            Err(Error::ChunkShape)
        ));
        assert!(matches!(
            comparator.push(&[0.0; 4], &[0.0; 8]),
            Err(Error::ChunkShape)
        ));
        assert!(matches!(
            comparator.push(&[0.0, f32::NAN, 0.0, 0.0], &[0.0; 4]),
            Err(Error::NonFiniteSample {
                channel: 1,
                frame: 0
            })
        ));
        let empty = Comparator::new(RATE, CHANNELS, config()).expect("参数合法");
        assert!(matches!(empty.finish(), Err(Error::Empty)));
        let mut silent = Comparator::new(RATE, CHANNELS, config()).expect("参数合法");
        silent.push(&[0.0; 4], &[1.0; 4]).expect("片段合法");
        assert!(matches!(silent.finish(), Err(Error::SilentReference)));
    }
}
