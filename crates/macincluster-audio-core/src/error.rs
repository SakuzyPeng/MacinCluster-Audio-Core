//! 结构化错误。
//!
//! 所有公共入口返回同一个 [`Error`]，变体携带定位问题所需的对象身份、采样位置或下标。

use core::fmt;

use crate::scene::{Axis, ObjectId};

/// 本 crate 的统一结果类型。
pub type Result<T> = core::result::Result<T, Error>;

/// 场景构造、合成与评价中的结构化错误。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// 采样率为零。
    ZeroSampleRate,
    /// 位置分量不是有限值。
    PositionNotFinite { axis: Axis },
    /// 位置分量超出 `[-1, 1]`。
    PositionOutOfRange { axis: Axis },
    /// 尺寸分量不是有限值。
    ExtentNotFinite { axis: Axis },
    /// 尺寸分量超出 `[0, 1]`。
    ExtentOutOfRange { axis: Axis },
    /// diffuse 不是 `[0, 1]` 内的有限值。
    InvalidDiffuse,
    /// 感知权重的幂指数、时间常数或高通转折频率不合法。
    InvalidWeighting,
    /// 预滤波不支持这个采样率；目前只支持 48 kHz 和 96 kHz。
    UnsupportedSampleRate { sample_rate: u32 },
    /// 插值比例不是 `[0, 1]` 内的有限值。
    InvalidInterpolationFraction,
    /// 时间线事件的采样位置倒退，`index` 是违规事件的下标。
    EventOutOfOrder { index: usize },
    /// 时间线事件的 `sample + ramp_samples` 溢出；`index` 是违规事件的下标。
    RampOverflow { index: usize },
    /// 对象 PCM 长度与场景长度不一致。
    PcmLengthMismatch {
        object: ObjectId,
        expected: u64,
        actual: u64,
    },
    /// 对象 PCM 含非有限值；`sample` 是第一个违规样本的位置。
    NonFiniteSample { object: ObjectId, sample: u64 },
    /// 对象身份在同一场景内重复。
    DuplicateObjectId { object: ObjectId },
    /// 位置、尺寸或 diffuse 事件落在场景长度之外。
    EventBeyondScene {
        object: ObjectId,
        sample: u64,
        frames: u64,
    },
    /// 场景长度无法在当前平台上分配为连续缓冲。
    FrameCountTooLarge { frames: u64 },
    /// 对象数量无法表示为对象身份。
    ObjectCountTooLarge { count: usize },
    /// 合成幅度不是 `[0, 1]` 内的有限值。
    InvalidAmplitude,
    /// 评价分块长度为零。
    ZeroBlockLength,
    /// 待比较的两个场景采样率不同。
    SampleRateMismatch { input: u32, output: u32 },
    /// 待比较的两个场景长度不同。
    FrameCountMismatch { input: u64, output: u64 },
    /// 成员关系引用了输入场景中不存在的对象。
    UnknownInputObject { object: ObjectId },
    /// 成员关系引用了输出场景中不存在的对象。
    UnknownOutputObject { object: ObjectId },
    /// 输入对象没有被分配到任何输出对象。
    UnassignedObject { object: ObjectId },
    /// 输入对象被分配了不止一次。
    DuplicateAssignment { object: ObjectId },
    /// 采样位置累加溢出。
    SamplePositionOverflow,
    /// 各输入对象的成员关系块数不一致；`object` 是第一个不一致的对象。
    MembershipLengthMismatch { object: ObjectId },
    /// 对象预算为零。
    ZeroBudget,
    /// 要求的静止基底数超出输出对象总预算。
    BasisBudgetExceeded { bases: usize, budget: usize },
    /// 聚类分析块短于两个采样。
    BlockTooShort { block_frames: u64 },
    /// 交叉淡化长度超过分析块长度。
    CrossfadeTooLong {
        crossfade_frames: u64,
        block_frames: u64,
    },
    /// 换簇惩罚不是有限的非负数。
    InvalidSwitchPenalty,
    /// 全局规划的迭代轮数为零。
    ZeroIterations,
    /// 软分配的份额参数超出 [`Sharing`](crate::Sharing) 的取值范围。
    InvalidPanning,
    /// 软分配渲染时序与规划不匹配，或交接窗、位移门限不合法。
    InvalidSoftTransition,
    /// 发声段或静音段的时长范围为空，或允许零长度。
    InvalidGating,
    /// 对象增益不是有限的非负数。
    InvalidGain { object: ObjectId },
    /// 对象有效能量、滤波后均方值、规划权重或累加到该对象时的总量超出 `f64` 范围。
    EnergyOverflow { object: ObjectId },
    /// 净空上限不在 `(0, 1]` 内。
    InvalidCeiling,
    /// 净空输入峰值不是有限的非负数。
    InvalidPeak { object: ObjectId },
    /// 补偿方式的参数不合法：增益上限或档位不是有限正数，或档位没有严格升序。
    InvalidCompensation,
    /// 对象所需的补偿增益超出了补偿方式允许的范围。
    CompensationUnavailable { object: ObjectId },
    /// 净空衰减系数超出了有限 `f64` 范围。
    HeadroomAttenuationOverflow { object: ObjectId },
    /// 净空缩放、回转后的 PCM 相对误差超过 `f32::EPSILON`。
    HeadroomPrecisionLoss { object: ObjectId, sample: u64 },
    /// 流式片段的声道数与场景对象数不一致。
    ChannelCountMismatch { expected: usize, actual: usize },
    /// 规划和输入场景在 `index` 处的对象身份不同。
    PlanInputMismatch {
        index: usize,
        expected: ObjectId,
        actual: ObjectId,
    },
    /// 同一流式片段里各声道的长度不一致；`expected` 是第一个声道的长度。
    ChunkLengthMismatch { expected: usize, actual: usize },
    /// 流式送入的采样总数与场景长度不一致：超出场景长度，或结束时不足。
    StreamLengthMismatch { expected: u64, actual: u64 },
    /// 分块能量的块长与聚类或成员关系的块长不一致。
    BlockLengthMismatch { expected: u64, actual: u64 },
    /// 评价的电平底限不是有限值，或换算成均方值后不是有限正数。
    InvalidFloor,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroSampleRate => write!(f, "sample rate must be nonzero"),
            Self::PositionNotFinite { axis } => {
                write!(f, "position {axis:?} component is not finite")
            }
            Self::PositionOutOfRange { axis } => {
                write!(f, "position {axis:?} component is outside -1..=1")
            }
            Self::ExtentNotFinite { axis } => {
                write!(f, "extent {axis:?} component is not finite")
            }
            Self::ExtentOutOfRange { axis } => {
                write!(f, "extent {axis:?} component is outside 0..=1")
            }
            Self::InvalidInterpolationFraction => {
                write!(f, "interpolation fraction must be finite and within 0..=1")
            }
            Self::InvalidDiffuse => write!(f, "diffuse must be finite and within 0..=1"),
            Self::InvalidWeighting => write!(
                f,
                "weighting needs 0 < exponent <= 1, finite non-negative time constants and a cutoff between DC and Nyquist that gives a stable high-pass filter"
            ),
            Self::UnsupportedSampleRate { sample_rate } => write!(
                f,
                "the K-weighting prefilter supports 48 kHz and 96 kHz, not {sample_rate} Hz"
            ),
            Self::EventOutOfOrder { index } => {
                write!(f, "timeline event {index} goes backwards in time")
            }
            Self::RampOverflow { index } => {
                write!(f, "timeline event {index} ramp end overflows")
            }
            Self::PcmLengthMismatch {
                object,
                expected,
                actual,
            } => write!(
                f,
                "object {} has {actual} samples, expected {expected}",
                object.0
            ),
            Self::NonFiniteSample { object, sample } => {
                write!(f, "object {} has a non-finite sample at {sample}", object.0)
            }
            Self::DuplicateObjectId { object } => {
                write!(f, "object id {} is used more than once", object.0)
            }
            Self::EventBeyondScene {
                object,
                sample,
                frames,
            } => write!(
                f,
                "object {} has a timeline event at {sample}, beyond {frames} frames",
                object.0
            ),
            Self::FrameCountTooLarge { frames } => {
                write!(f, "{frames} frames cannot be allocated on this platform")
            }
            Self::ObjectCountTooLarge { count } => {
                write!(f, "{count} objects cannot be identified")
            }
            Self::InvalidAmplitude => write!(f, "amplitude must be finite and within 0..=1"),
            Self::ZeroBlockLength => write!(f, "block length must be nonzero"),
            Self::SampleRateMismatch { input, output } => {
                write!(f, "sample rates differ: input {input}, output {output}")
            }
            Self::FrameCountMismatch { input, output } => {
                write!(f, "frame counts differ: input {input}, output {output}")
            }
            Self::UnknownInputObject { object } => {
                write!(f, "assignment names unknown input object {}", object.0)
            }
            Self::UnknownOutputObject { object } => {
                write!(f, "assignment names unknown output object {}", object.0)
            }
            Self::UnassignedObject { object } => {
                write!(f, "input object {} has no assignment", object.0)
            }
            Self::DuplicateAssignment { object } => {
                write!(f, "input object {} is assigned more than once", object.0)
            }
            Self::SamplePositionOverflow => write!(f, "sample position overflows"),
            Self::MembershipLengthMismatch { object } => write!(
                f,
                "input object {} has a different number of membership blocks",
                object.0
            ),
            Self::ZeroBudget => write!(f, "object budget must be nonzero"),
            Self::BasisBudgetExceeded { bases, budget } => {
                write!(f, "{bases} fixed bases exceed object budget {budget}")
            }
            Self::BlockTooShort { block_frames } => write!(
                f,
                "analysis block of {block_frames} frames is shorter than 2"
            ),
            Self::CrossfadeTooLong {
                crossfade_frames,
                block_frames,
            } => write!(
                f,
                "crossfade of {crossfade_frames} frames exceeds the {block_frames}-frame block"
            ),
            Self::InvalidSwitchPenalty => {
                write!(f, "switch penalty must be finite and non-negative")
            }
            Self::ZeroIterations => write!(f, "global planning needs at least one iteration"),
            Self::InvalidPanning => write!(f, "soft assignment sharing parameters out of range"),
            Self::InvalidSoftTransition => write!(
                f,
                "timed transitions require dynamic soft assignment, a positive handoff window and a finite nonnegative handoff distance"
            ),
            Self::InvalidGain { object } => write!(
                f,
                "object {} gain must be finite and non-negative",
                object.0
            ),
            Self::InvalidCeiling => write!(f, "headroom ceiling must be within 0..=1 and nonzero"),
            Self::InvalidPeak { object } => write!(
                f,
                "object {} headroom peak must be finite and non-negative",
                object.0
            ),
            Self::InvalidCompensation => write!(
                f,
                "compensation gains must be finite, positive and strictly ascending"
            ),
            Self::CompensationUnavailable { object } => write!(
                f,
                "object {} needs more compensating gain than is allowed",
                object.0
            ),
            Self::HeadroomAttenuationOverflow { object } => write!(
                f,
                "object {} headroom attenuation exceeds the finite f64 range",
                object.0
            ),
            Self::HeadroomPrecisionLoss { object, sample } => write!(
                f,
                "object {} headroom scaling loses PCM precision at sample {sample}",
                object.0
            ),
            Self::EnergyOverflow { object } => {
                write!(
                    f,
                    "effective energy or planning weight overflows at object {}",
                    object.0
                )
            }
            Self::ChannelCountMismatch { expected, actual } => {
                write!(f, "stream chunk has {actual} channels, expected {expected}")
            }
            Self::PlanInputMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "plan expects object {} at input index {index}, got object {}",
                expected.0, actual.0
            ),
            Self::ChunkLengthMismatch { expected, actual } => write!(
                f,
                "stream chunk channel has {actual} samples, expected {expected}"
            ),
            Self::StreamLengthMismatch { expected, actual } => write!(
                f,
                "stream delivers {actual} frames, but the scene has {expected}"
            ),
            Self::BlockLengthMismatch { expected, actual } => write!(
                f,
                "block energies use {actual}-frame blocks, expected {expected}"
            ),
            Self::InvalidFloor => write!(
                f,
                "evaluation floor must be finite and map to a positive finite mean square"
            ),
            Self::InvalidGating => write!(
                f,
                "gating segment lengths must be nonzero with minimum not above maximum"
            ),
        }
    }
}

impl core::error::Error for Error {}
