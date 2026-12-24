//! 适配器的结构化错误。

use std::fmt;

/// 适配器的结果类型。
pub type Result<T> = std::result::Result<T, Error>;

/// 把母版转成场景时可能出现的错误。轨道号即母版模型里的 `TrackId`。
#[derive(Debug)]
pub enum Error {
    /// 格式库在打开母版、读取音频或迭代元数据更新时报告的错误。
    Format(macin_atmos::Error),
    /// 聚类库在构造时间线或场景时报告的错误。
    Scene(macincluster_audio_core::Error),
    /// 对象位置不合法；`sample` 是该位置开始生效的采样位置。
    Position {
        track: u64,
        sample: u64,
        source: macincluster_audio_core::Error,
    },
    /// 对象尺寸不合法；`sample` 是该尺寸开始生效的采样位置。
    Extent {
        track: u64,
        sample: u64,
        source: macincluster_audio_core::Error,
    },
    /// 对象 diffuse 不合法；`sample` 是该值开始生效的采样位置。
    Diffuse {
        track: u64,
        sample: u64,
        source: macincluster_audio_core::Error,
    },
    /// 对象增益不是有限值。
    InvalidGain { track: u64, sample: u64 },
    /// 对象轨道号落在保留给床声道的身份范围内。
    ReservedTrackId { track: u64 },
    /// 元数据更新引用了母版没有声明的轨道。
    UnknownTrack { track: u64 },
    /// 床元数据引用了 7.1.2 之外的声道序号。
    UnknownBedChannel(usize),
    /// 两个 ADM 床声道块在同一采样上都生效。
    OverlappingBedBlocks {
        channel: crate::BedChannel,
        sample: u64,
    },
    /// 同一轨道的元数据更新出现时间倒退。
    UpdateOutOfOrder { track: u64, sample: u64 },
    /// 更新修改了位置、增益或尺寸，却没有给出过渡时长。
    MissingRamp { track: u64, sample: u64 },
    /// 读到的音频帧数与母版声明的长度不一致。
    AudioLength { expected: u64, actual: u64 },
    /// 母版长度超出本平台可寻址的范围。
    SceneTooLong { frames: u64 },
    /// 当前格式库无法在 ADM 中原样写出该采样点上的位置：过渡的起点会丢失，或者位置跳变落在
    /// 尺寸或 diffuse 正在过渡的块里、被写成过渡。`object` 是输出场景的对象身份。
    UnsupportedAdmPositionRamp {
        object: macincluster_audio_core::ObjectId,
        sample: u64,
    },
    /// 与 [`Error::UnsupportedAdmPositionRamp`] 相同，只是无法原样写出的是尺寸。
    UnsupportedAdmExtentRamp {
        object: macincluster_audio_core::ObjectId,
        sample: u64,
    },
    /// 与 [`Error::UnsupportedAdmPositionRamp`] 相同，只是无法原样写出的是 diffuse。
    UnsupportedAdmDiffuseRamp {
        object: macincluster_audio_core::ObjectId,
        sample: u64,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(error) => write!(f, "master format error: {error}"),
            Self::Scene(error) => write!(f, "scene error: {error}"),
            Self::Position {
                track,
                sample,
                source,
            } => write!(
                f,
                "track {track} has an invalid position at sample {sample}: {source}"
            ),
            Self::Extent {
                track,
                sample,
                source,
            } => write!(
                f,
                "track {track} has an invalid extent at sample {sample}: {source}"
            ),
            Self::Diffuse {
                track,
                sample,
                source,
            } => write!(
                f,
                "track {track} has an invalid diffuse at sample {sample}: {source}"
            ),
            Self::InvalidGain { track, sample } => {
                write!(f, "track {track} has a non-finite gain at sample {sample}")
            }
            Self::ReservedTrackId { track } => write!(
                f,
                "track {track} collides with the identities reserved for bed channels"
            ),
            Self::UnknownTrack { track } => {
                write!(f, "an update refers to undeclared track {track}")
            }
            Self::UnknownBedChannel(channel) => write!(f, "unknown bed channel {channel}"),
            Self::OverlappingBedBlocks { channel, sample } => {
                write!(
                    f,
                    "bed {} has overlapping ADM blocks at sample {sample}",
                    channel.label()
                )
            }
            Self::UpdateOutOfOrder { track, sample } => write!(
                f,
                "track {track} has an update at sample {sample} that goes back in time"
            ),
            Self::MissingRamp { track, sample } => write!(
                f,
                "track {track} changes a continuous property at sample {sample} without a ramp"
            ),
            Self::AudioLength { expected, actual } => write!(
                f,
                "audio delivered {actual} frames but the master declares {expected}"
            ),
            Self::SceneTooLong { frames } => {
                write!(f, "{frames} frames exceed the addressable range")
            }
            Self::UnsupportedAdmPositionRamp { object, sample } => write!(
                f,
                "object {} position ramp at sample {sample} cannot be preserved in ADM by macin-atmos 0.2.0; use DAMF",
                object.0
            ),
            Self::UnsupportedAdmExtentRamp { object, sample } => write!(
                f,
                "object {} extent change at sample {sample} cannot be preserved in ADM by macin-atmos 0.2.0; use DAMF",
                object.0
            ),
            Self::UnsupportedAdmDiffuseRamp { object, sample } => write!(
                f,
                "object {} diffuse change at sample {sample} cannot be preserved in ADM by macin-atmos 0.2.0",
                object.0
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Format(error) => Some(error),
            Self::Scene(error)
            | Self::Position { source: error, .. }
            | Self::Extent { source: error, .. }
            | Self::Diffuse { source: error, .. } => Some(error),
            _ => None,
        }
    }
}

impl From<macin_atmos::Error> for Error {
    fn from(error: macin_atmos::Error) -> Self {
        Self::Format(error)
    }
}

impl From<macincluster_audio_core::Error> for Error {
    fn from(error: macincluster_audio_core::Error) -> Self {
        Self::Scene(error)
    }
}
