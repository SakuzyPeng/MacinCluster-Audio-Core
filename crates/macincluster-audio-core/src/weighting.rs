//! 分析块的规划权重：未加权能量的对照基线，以及感知响度加权的第一步（Tier 1）。
//!
//! **状态：研究基线。** 这里的权重是规划用的相对量，不是 ISO 532-1 响度，没有 Sone 单位，
//! 也不据此判断对象是否可闻。设计和取舍见 `docs/PSYCHOACOUSTIC_MODEL.md` 第 2.1 节。
//!
//! [`Weighting::Energy`] 的权重就是块内有效能量 `Σ (pcm × gain)²`，与原始能量相同。
//! [`Weighting::PerceptualBroadband`] 依次做三步，每步都可以单独关闭，供消融实验对比：
//!
//! 1. **预滤波**：对有效信号施加 ITU-R BS.1770 的 K-weighting 两级滤波，第二级高通的转折频率可调，
//!    见 [`Prefilter`]。只作用于分析路径，渲染仍混合原始信号。
//! 2. **非对称包络平滑**：对块均方值 `E(t)` 做一阶递归平滑，上升用起音时间常数，下降用释放时间常数。
//! 3. **幂律压缩**：权重取平滑包络的 `γ` 次幂。
//!
//! 块 `t` 的权重是 `a(t) · Ẽ(t)^γ`。活动标记 `a(t)` 要求该块的原始有效能量和预滤波后的均方值都为正；
//! 包络在不活动的块上照常递推，但它的残留值不会让该块获得权重。
//!
//! # 来源与工程选择
//!
//! - K-weighting 的系数来自 ITU-R BS.1770-5（2023）表 1 与表 2，只给出 48 kHz 的值；标准要求其他采样率
//!   另选系数，使频率响应与 48 kHz 下相同。这里用双线性变换由模拟原型参数推导两级系数，参数化与公开实现
//!   libebur128 相同；48 kHz 下推导结果与标准的表相差不超过 `1e-15`，见单元测试。96 kHz 下的响应
//!   在 20 Hz 到 20 kHz 内与 48 kHz 相差约 0.02 dB。只接受这两种采样率，其他采样率返回
//!   [`Error::UnsupportedSampleRate`]。
//! - 可调高通沿用第二级的 Q，只替换转折频率；转折频率取多少没有文献来源，由消融实验判断。
//! - 非对称包络与时间常数受 Zwicker 与 Fastl *Psychoacoustics: Facts and Models* 中时间整合现象的启发，
//!   幂律映射的动机来自 Stevens (1957)；具体公式和参数都是工程选择。
//! - 活动标记同时要求原始有效能量为正，是相对设计文档的补充：IIR 滤波器在数字静音后仍有余振，
//!   只看预滤波后的能量会让静音块获得规划权重，破坏“静音处换簇没有代价”的机制。
//! - 设计文档中的门限实验没有进入公共接口。

use core::f64::consts::{LN_2, PI};

use crate::error::{Error, Result};

/// BS.1770 第二级 RLB 高通的转折频率，单位 Hz。
pub const RLB_HIGHPASS_HZ: f64 = 38.135_470_876_024_44;

/// 第一级高架滤波器的模拟原型参数：转折频率（Hz）、增益（dB）、Q，以及基带增益的指数。
const SHELF_HZ: f64 = 1_681.974_450_955_533;
const SHELF_GAIN_DB: f64 = 3.999_843_853_973_347;
const SHELF_Q: f64 = 0.707_175_236_955_419_6;
const SHELF_BAND_EXPONENT: f64 = 0.499_666_774_154_541_6;
/// 第二级高通的 Q。
const HIGHPASS_Q: f64 = 0.500_327_037_323_877_3;

/// 预滤波支持的采样率。
const SAMPLE_RATES: [u32; 2] = [48_000, 96_000];

/// 分析块权重的计算方式。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Weighting {
    /// 对照基线：未加权的有效能量 `Σ (pcm × gain)²`，与原始能量相同。
    #[default]
    Energy,
    /// Tier 1：预滤波、非对称包络平滑与幂律压缩，见[模块文档](self)。
    PerceptualBroadband(Broadband),
}

/// [`Weighting::PerceptualBroadband`] 的参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Broadband {
    /// 预滤波；`None` 表示不滤波，直接用有效信号的块均方值。
    pub prefilter: Option<Prefilter>,
    /// 幂指数 `γ`，有限且 `0 < γ <= 1`；1 表示不压缩。
    pub exponent: f64,
    /// 起音时间常数，单位毫秒，有限且非负；0 表示上升时不平滑。
    pub attack_ms: f64,
    /// 释放时间常数，单位毫秒，有限且非负；0 表示下降时不平滑。
    pub release_ms: f64,
}

impl Broadband {
    /// 设计文档给出的候选参数：标准 K-weighting、`γ = 0.3`、起音 10 ms、释放 120 ms。
    pub const CANDIDATE: Self = Self {
        prefilter: Some(Prefilter::K_WEIGHTING),
        exponent: 0.3,
        attack_ms: 10.0,
        release_ms: 120.0,
    };
}

/// K-weighting 预滤波：第一级高架滤波器加第二级二阶高通。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prefilter {
    /// 第二级高通的转折频率，单位 Hz，须在 `(0, 采样率 / 2)` 内并产生稳定的双二阶系数。
    pub highpass_hz: f64,
}

impl Prefilter {
    /// BS.1770 的标准 K-weighting。
    pub const K_WEIGHTING: Self = Self {
        highpass_hz: RLB_HIGHPASS_HZ,
    };
}

impl Weighting {
    /// 检查参数，以及预滤波是否支持 `sample_rate`。
    ///
    /// # Errors
    ///
    /// - 幂指数、时间常数或高通转折频率不合法：[`Error::InvalidWeighting`]。
    /// - 启用了预滤波而采样率不是 48 kHz 或 96 kHz：[`Error::UnsupportedSampleRate`]。
    pub fn validate(self, sample_rate: u32) -> Result<()> {
        let Self::PerceptualBroadband(broadband) = self else {
            return Ok(());
        };
        let time = |value: f64| value.is_finite() && value >= 0.0;
        if !(broadband.exponent.is_finite()
            && broadband.exponent > 0.0
            && broadband.exponent <= 1.0)
            || !time(broadband.attack_ms)
            || !time(broadband.release_ms)
        {
            return Err(Error::InvalidWeighting);
        }
        if let Some(prefilter) = broadband.prefilter {
            if !SAMPLE_RATES.contains(&sample_rate) {
                return Err(Error::UnsupportedSampleRate { sample_rate });
            }
            let nyquist = f64::from(sample_rate) / 2.0;
            let cutoff = prefilter.highpass_hz;
            if !(cutoff.is_finite() && cutoff > 0.0 && cutoff < nyquist) {
                return Err(Error::InvalidWeighting);
            }
            if !Biquad::highpass(f64::from(sample_rate), cutoff).stable() {
                return Err(Error::InvalidWeighting);
            }
        }
        Ok(())
    }
}

/// 文字形式，供命令行使用：`energy`；`broadband` 取 [`Broadband::CANDIDATE`]；
/// `broadband:exponent=0.3,attack=10,release=120,highpass=38.1` 逐项覆盖候选参数，
/// `highpass=off` 关闭预滤波。时间单位为毫秒，频率单位为 Hz。解析只检查格式，参数范围由
/// [`Weighting::validate`] 检查。
impl core::str::FromStr for Weighting {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        let (name, fields) = text.split_once(':').unwrap_or((text, ""));
        match name {
            "energy" if fields.is_empty() => Ok(Self::Energy),
            "broadband" => {
                let mut broadband = Broadband::CANDIDATE;
                for field in fields.split(',').filter(|field| !field.is_empty()) {
                    let (key, value) = field.split_once('=').ok_or(Error::InvalidWeighting)?;
                    let number = || value.parse::<f64>().map_err(|_| Error::InvalidWeighting);
                    match key {
                        "exponent" => broadband.exponent = number()?,
                        "attack" => broadband.attack_ms = number()?,
                        "release" => broadband.release_ms = number()?,
                        "highpass" if value == "off" => broadband.prefilter = None,
                        "highpass" => {
                            broadband.prefilter = Some(Prefilter {
                                highpass_hz: number()?,
                            });
                        }
                        _ => return Err(Error::InvalidWeighting),
                    }
                }
                Ok(Self::PerceptualBroadband(broadband))
            }
            _ => Err(Error::InvalidWeighting),
        }
    }
}

/// 与 [`FromStr`](core::str::FromStr) 的写法相同，`broadband` 总是写出全部参数。
impl core::fmt::Display for Weighting {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Energy => write!(f, "energy"),
            Self::PerceptualBroadband(broadband) => {
                write!(
                    f,
                    "broadband:exponent={},attack={},release={},highpass=",
                    broadband.exponent, broadband.attack_ms, broadband.release_ms
                )?;
                match broadband.prefilter {
                    Some(prefilter) => write!(f, "{}", prefilter.highpass_hz),
                    None => write!(f, "off"),
                }
            }
        }
    }
}

/// 双二阶滤波器的系数，`a0` 归一化为 1。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    /// 第一级高架滤波器。
    fn shelf(sample_rate: f64) -> Self {
        let k = (PI * SHELF_HZ / sample_rate).tan();
        let high = 10.0_f64.powf(SHELF_GAIN_DB / 20.0);
        let band = high.powf(SHELF_BAND_EXPONENT);
        let norm = 1.0 + k / SHELF_Q + k * k;
        Self {
            b: [
                (high + band * k / SHELF_Q + k * k) / norm,
                2.0 * (k * k - high) / norm,
                (high - band * k / SHELF_Q + k * k) / norm,
            ],
            a: [
                2.0 * (k * k - 1.0) / norm,
                (1.0 - k / SHELF_Q + k * k) / norm,
            ],
        }
    }

    /// 第二级二阶高通，转折频率为 `cutoff`。
    ///
    /// 标准的第二级分子是未归一化的 `(1, -2, 1)`，高频增益略高于 1（48 kHz 下奈奎斯特频率处约 +0.04 dB）。
    /// 换用其他转折频率或采样率时，分子按比例缩放，使奈奎斯特频率处的增益与标准 48 kHz 第二级相同，
    /// 只改变转折频率；标准转折频率在 48 kHz 下保持标准的系数。
    fn highpass(sample_rate: f64, cutoff: f64) -> Self {
        let k = (PI * cutoff / sample_rate).tan();
        let reference_k = (PI * RLB_HIGHPASS_HZ / 48_000.0).tan();
        let normalization = |k| 1.0 + k / HIGHPASS_Q + k * k;
        let norm = normalization(k);
        // z = -1 时，分母为 4 / norm。直接用 norm 求比例，避免相近系数相减。
        let scale = normalization(reference_k) / norm;
        Self {
            b: [scale, -2.0 * scale, scale],
            a: [
                2.0 * (k * k - 1.0) / norm,
                (1.0 - k / HIGHPASS_Q + k * k) / norm,
            ],
        }
    }

    /// 实系数二阶分母的两个极点须严格位于单位圆内。
    fn stable(self) -> bool {
        let [a1, a2] = self.a;
        a2.abs() < 1.0 && a1.abs() < 1.0 + a2
    }
}

/// 两级滤波器及其状态（转置直接 II 型）。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Chain {
    stages: [Biquad; 2],
    state: [[f64; 2]; 2],
}

impl Chain {
    fn new(sample_rate: u32, prefilter: Prefilter) -> Self {
        let rate = f64::from(sample_rate);
        Self {
            stages: [
                Biquad::shelf(rate),
                Biquad::highpass(rate, prefilter.highpass_hz),
            ],
            state: [[0.0; 2]; 2],
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        let mut value = input;
        for (stage, [z1, z2]) in self.stages.iter().zip(&mut self.state) {
            let [b0, b1, b2] = stage.b;
            let [a1, a2] = stage.a;
            let output = b0 * value + *z1;
            *z1 = b1 * value - a1 * output + *z2;
            *z2 = b2 * value - a2 * output;
            value = output;
        }
        value
    }
}

/// 按采样顺序累加。平方或平方和上溢时，以 2 的幂缩放已经累加的能量及后续样本。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct SumOfSquares {
    sum: f64,
    scaled: bool,
}

impl SumOfSquares {
    // 块长小于 2^64。样本乘以 2^-32 后，平方和的量级至多为原块均方值。
    const SAMPLE_SCALE: f64 = 1.0 / (1_u64 << 32) as f64;
    const SQUARED_SCALE: f64 = Self::SAMPLE_SCALE * Self::SAMPLE_SCALE;

    fn add(&mut self, sample: f64) {
        if !self.scaled {
            let sum = self.sum + sample * sample;
            if sum.is_finite() {
                self.sum = sum;
                return;
            }
            self.sum *= Self::SQUARED_SCALE;
            self.scaled = true;
        }
        let scaled = sample * Self::SAMPLE_SCALE;
        self.sum += scaled * scaled;
    }

    fn mean(self, samples: f64) -> f64 {
        let denominator = if self.scaled {
            samples * Self::SQUARED_SCALE
        } else {
            samples
        };
        self.sum / denominator
    }
}

/// 一个对象的感知权重分析状态：预滤波器、当前块内的平方和，以及平滑包络。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tracker {
    chain: Option<Chain>,
    /// 当前块内预滤波后信号的平方和；不滤波时不使用。
    filtered: SumOfSquares,
    envelope: f64,
}

/// 一组对象共用的感知权重参数，以及每个对象的分析状态。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Analyzer {
    sample_rate: f64,
    exponent: f64,
    attack_ms: f64,
    release_ms: f64,
    trackers: Vec<Tracker>,
}

impl Analyzer {
    /// 为 `objects` 个对象建立分析状态；`Energy` 不需要分析状态，返回 `None`。参数须已校验。
    pub(crate) fn new(weighting: Weighting, sample_rate: u32, objects: usize) -> Option<Self> {
        let Weighting::PerceptualBroadband(broadband) = weighting else {
            return None;
        };
        let tracker = Tracker {
            chain: broadband
                .prefilter
                .map(|prefilter| Chain::new(sample_rate, prefilter)),
            filtered: SumOfSquares::default(),
            envelope: 0.0,
        };
        Some(Self {
            sample_rate: f64::from(sample_rate),
            exponent: broadband.exponent,
            attack_ms: broadband.attack_ms,
            release_ms: broadband.release_ms,
            trackers: vec![tracker; objects],
        })
    }

    /// 第 `index` 个对象送入一段有效信号；不滤波时什么也不做，块均方值直接取原始能量。
    pub(crate) fn push(&mut self, index: usize, effective: impl Iterator<Item = f64>) {
        let Some(tracker) = self.trackers.get_mut(index) else {
            return;
        };
        if let Some(chain) = &mut tracker.chain {
            for sample in effective {
                tracker.filtered.add(chain.process(sample));
            }
        }
    }

    /// 结束第 `index` 个对象的当前块并返回它的规划权重。`energy` 是该块的原始有效能量，
    /// `length` 是该块的实际采样数。
    pub(crate) fn close(&mut self, index: usize, energy: f64, length: u64) -> f64 {
        let Some(tracker) = self.trackers.get_mut(index) else {
            return 0.0;
        };
        let samples = length as f64;
        let mean = match tracker.chain {
            Some(_) => core::mem::take(&mut tracker.filtered).mean(samples),
            None => energy / samples,
        };
        if !mean.is_finite() {
            return mean;
        }
        let constant = if mean > tracker.envelope {
            self.attack_ms
        } else {
            self.release_ms
        };
        tracker.envelope = if constant == 0.0 {
            mean
        } else {
            let log_decay = -(samples / self.sample_rate) * 1_000.0 / constant;
            // 从系数较大的端点插值，保留慢起音的增量和快释放的尾部。
            if log_decay >= -LN_2 {
                tracker.envelope - log_decay.exp_m1() * (mean - tracker.envelope)
            } else {
                mean + log_decay.exp() * (tracker.envelope - mean)
            }
        };
        if energy > 0.0 && mean > 0.0 {
            if self.exponent == 1.0 {
                tracker.envelope
            } else {
                tracker.envelope.powf(self.exponent)
            }
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 数字频率 `frequency` 处的幅度响应，单位 dB。
    fn response(chain: &Chain, frequency: f64, sample_rate: f64) -> f64 {
        let omega = 2.0 * core::f64::consts::PI * frequency / sample_rate;
        let mut gain = 1.0;
        for stage in &chain.stages {
            let [b0, b1, b2] = stage.b;
            let [a1, a2] = stage.a;
            let (re1, im1) = (omega.cos(), -omega.sin());
            let (re2, im2) = ((2.0 * omega).cos(), -(2.0 * omega).sin());
            let numerator = (b0 + b1 * re1 + b2 * re2, b1 * im1 + b2 * im2);
            let denominator = (1.0 + a1 * re1 + a2 * re2, a1 * im1 + a2 * im2);
            gain *= numerator.0.hypot(numerator.1) / denominator.0.hypot(denominator.1);
        }
        20.0 * gain.log10()
    }

    #[test]
    fn derived_coefficients_reproduce_the_bs1770_tables_at_48_khz() {
        // ITU-R BS.1770-5 表 1 与表 2。
        let shelf = Biquad::shelf(48_000.0);
        let expected = [
            1.535_124_859_586_97,
            -2.691_696_189_406_38,
            1.198_392_810_852_85,
            -1.690_659_293_182_41,
            0.732_480_774_215_85,
        ];
        let actual = [shelf.b[0], shelf.b[1], shelf.b[2], shelf.a[0], shelf.a[1]];
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-14, "{actual} vs {expected}");
        }
        let highpass = Biquad::highpass(48_000.0, RLB_HIGHPASS_HZ);
        assert_eq!(highpass.b, [1.0, -2.0, 1.0]);
        for (actual, expected) in highpass
            .a
            .iter()
            .zip([-1.990_047_454_833_98, 0.990_072_250_366_21])
        {
            assert!((actual - expected).abs() <= 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn response_matches_the_design_document_and_agrees_across_sample_rates() {
        let standard = Chain::new(48_000, Prefilter::K_WEIGHTING);
        let doubled = Chain::new(96_000, Prefilter::K_WEIGHTING);
        for (frequency, expected) in [(50.0, -3.9), (100.0, -1.1), (1_000.0, 0.7), (4_000.0, 4.0)] {
            let at_48 = response(&standard, frequency, 48_000.0);
            assert!((at_48 - expected).abs() < 0.06, "{frequency} Hz: {at_48}");
        }
        for frequency in [20.0, 100.0, 1_000.0, 10_000.0, 20_000.0] {
            let gap =
                response(&standard, frequency, 48_000.0) - response(&doubled, frequency, 96_000.0);
            assert!(gap.abs() < 0.03, "{frequency} Hz: {gap}");
        }
        // 第二级的高频增益在各种采样率和转折频率下都与标准 48 kHz 第二级相同。
        let reference = Biquad::highpass(48_000.0, RLB_HIGHPASS_HZ);
        let gain = |stage: Biquad| {
            let [b0, b1, b2] = stage.b;
            let [a1, a2] = stage.a;
            (b0 - b1 + b2) / (1.0 - a1 + a2)
        };
        for (rate, cutoff) in [
            (96_000.0, RLB_HIGHPASS_HZ),
            (48_000.0, 150.0),
            (96_000.0, 120.0),
        ] {
            let gap = gain(Biquad::highpass(rate, cutoff)) - gain(reference);
            assert!(gap.abs() < 1e-12, "{rate} Hz {cutoff} Hz: {gap}");
        }
        // 调高高通转折频率后低频衰减更多，高频几乎不变。
        let steep = Chain::new(48_000, Prefilter { highpass_hz: 150.0 });
        assert!(response(&steep, 60.0, 48_000.0) < response(&standard, 60.0, 48_000.0) - 6.0);
        assert!(
            (response(&steep, 4_000.0, 48_000.0) - response(&standard, 4_000.0, 48_000.0)).abs()
                < 0.05
        );
    }

    #[test]
    fn validation_rejects_bad_parameters_and_unsupported_rates() {
        let candidate = Weighting::PerceptualBroadband(Broadband::CANDIDATE);
        assert_eq!(candidate.validate(48_000), Ok(()));
        assert_eq!(candidate.validate(96_000), Ok(()));
        assert_eq!(
            candidate.validate(44_100),
            Err(Error::UnsupportedSampleRate {
                sample_rate: 44_100
            })
        );
        // 不滤波时不依赖采样率。
        let plain = Weighting::PerceptualBroadband(Broadband {
            prefilter: None,
            ..Broadband::CANDIDATE
        });
        assert_eq!(plain.validate(44_100), Ok(()));
        assert_eq!(Weighting::Energy.validate(1), Ok(()));
        let with = |change: fn(&mut Broadband)| {
            let mut broadband = Broadband::CANDIDATE;
            change(&mut broadband);
            Weighting::PerceptualBroadband(broadband).validate(48_000)
        };
        for change in [
            (|b: &mut Broadband| b.exponent = 0.0) as fn(&mut Broadband),
            |b| b.exponent = 1.5,
            |b| b.exponent = f64::NAN,
            |b| b.attack_ms = -1.0,
            |b| b.release_ms = f64::INFINITY,
            |b| b.prefilter = Some(Prefilter { highpass_hz: 0.0 }),
            |b| {
                b.prefilter = Some(Prefilter {
                    highpass_hz: 24_000.0,
                })
            },
            |b| {
                b.prefilter = Some(Prefilter {
                    highpass_hz: f64::NAN,
                })
            },
        ] {
            assert_eq!(with(change), Err(Error::InvalidWeighting));
        }
    }

    #[test]
    fn cutoff_near_dc_or_nyquist_requires_stable_coefficients() {
        for rate in SAMPLE_RATES {
            let weighting = |highpass_hz| {
                Weighting::PerceptualBroadband(Broadband {
                    prefilter: Some(Prefilter { highpass_hz }),
                    ..Broadband::CANDIDATE
                })
            };
            let nyquist = f64::from(rate) / 2.0;
            assert_eq!(weighting(nyquist - 1.0).validate(rate), Ok(()));
            for cutoff in [f64::MIN_POSITIVE, nyquist - 0.000_01, nyquist.next_down()] {
                assert_eq!(
                    weighting(cutoff).validate(rate),
                    Err(Error::InvalidWeighting)
                );
            }
        }
    }

    #[test]
    fn envelope_rises_and_decays_with_its_own_time_constants() {
        let broadband = Broadband {
            prefilter: None,
            exponent: 1.0,
            attack_ms: 0.0,
            release_ms: 20.0,
        };
        let mut analyzer = Analyzer::new(Weighting::PerceptualBroadband(broadband), 48_000, 1)
            .expect("应有分析状态");
        // 起音时间常数为 0：第一块直接到达均方值。
        assert_eq!(analyzer.close(0, 480.0, 480), 1.0);
        // 能量归零：活动标记为 0，权重立即为 0，包络照常衰减。块长 10 ms、释放 20 ms，系数为 e^-0.5。
        assert_eq!(analyzer.close(0, 0.0, 480), 0.0);
        let coefficient = (-0.5_f64).exp();
        let tracker = analyzer.trackers.first().expect("应有状态");
        assert!((tracker.envelope - coefficient).abs() < 1e-15);
        // 均方值 0.5 低于残留包络，仍按释放平滑。
        let expected = coefficient * coefficient + (1.0 - coefficient) * 0.5;
        assert!((analyzer.close(0, 240.0, 480) - expected).abs() < 1e-15);
        // 均方值 2 高于包络，起音时间常数为 0，直接到达。
        assert_eq!(analyzer.close(0, 960.0, 480), 2.0);
    }

    #[test]
    fn slow_attack_keeps_a_positive_increment_in_every_block() {
        let weighting = Weighting::PerceptualBroadband(Broadband {
            prefilter: None,
            exponent: 1.0,
            attack_ms: 1e18,
            release_ms: 0.0,
        });
        let mut analyzer = Analyzer::new(weighting, 48_000, 1).expect("应有分析状态");
        let increment = 1_024.0 / 48_000.0 * 1_000.0 / 1e18;
        for blocks in [1.0, 2.0] {
            let weight = analyzer.close(0, 1_024.0, 1_024);
            assert!((weight / increment - blocks).abs() < 1e-14, "{weight:e}");
        }
    }

    #[test]
    fn exponent_compresses_a_20_db_difference() {
        let weight = |energy: f64| {
            let broadband = Broadband {
                prefilter: None,
                exponent: 0.3,
                attack_ms: 0.0,
                release_ms: 0.0,
            };
            let mut analyzer = Analyzer::new(Weighting::PerceptualBroadband(broadband), 48_000, 1)
                .expect("应有分析状态");
            analyzer.close(0, energy, 1)
        };
        let ratio = weight(1.0) / weight(0.01);
        assert!((ratio - 100.0_f64.powf(0.3)).abs() < 1e-12, "ratio={ratio}");
    }

    #[test]
    fn text_form_round_trips() {
        assert_eq!("energy".parse(), Ok(Weighting::Energy));
        assert_eq!(
            "broadband".parse(),
            Ok(Weighting::PerceptualBroadband(Broadband::CANDIDATE))
        );
        let custom: Weighting = "broadband:exponent=0.5,highpass=off,release=0"
            .parse()
            .expect("格式合法");
        assert_eq!(
            custom,
            Weighting::PerceptualBroadband(Broadband {
                prefilter: None,
                exponent: 0.5,
                attack_ms: 10.0,
                release_ms: 0.0,
            })
        );
        for weighting in [
            Weighting::Energy,
            custom,
            Weighting::PerceptualBroadband(Broadband::CANDIDATE),
        ] {
            assert_eq!(weighting.to_string().parse(), Ok(weighting));
        }
        for text in [
            "",
            "loudness",
            "energy:x=1",
            "broadband:gamma=1",
            "broadband:exponent",
            "broadband:attack=fast",
        ] {
            assert_eq!(
                text.parse::<Weighting>(),
                Err(Error::InvalidWeighting),
                "{text}"
            );
        }
    }
}
