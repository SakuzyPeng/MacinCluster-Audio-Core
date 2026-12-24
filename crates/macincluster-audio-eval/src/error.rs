//! 评价过程中的错误。

use std::fmt;

/// 本 crate 的结果类型。
pub type Result<T> = std::result::Result<T, Error>;

/// 参考渲染与比较的错误。
#[derive(Debug)]
pub enum Error {
    /// 文件无法打开或读取。
    Io(std::io::Error),
    /// 渲染结果不是可读的 WAVE / RF64 文件。
    Wav(String),
    /// 参考渲染失败，保留后端的错误码、消息和上下文。
    Render(mradm_engine::request::Error),
    /// 本地离线渲染意外请求了平台服务。
    UnexpectedRenderIsland,
    /// 频谱分析失败。
    Analysis(String),
    /// 有限样本在 f32 FFT 中溢出。
    AnalysisOverflow {
        /// 第一个非有限频点的序号。
        bin: usize,
    },
    /// 比较参数不合法：帧移、采样率、声道数、LFE 序号或电平底限不合法。
    InvalidConfig,
    /// 两份渲染结果的声道数、采样率或长度不同。
    ShapeMismatch {
        /// 不同的是哪一项。
        what: &'static str,
        /// 参考渲染的取值。
        reference: u64,
        /// 待测渲染的取值。
        test: u64,
    },
    /// 送入比较器的片段不是整数帧，或两份片段长度不同。
    ChunkShape,
    /// 样本不是有限值。
    NonFiniteSample {
        /// 声道序号。
        channel: usize,
        /// 帧位置。
        frame: u64,
    },
    /// 没有任何样本。
    Empty,
    /// 参考渲染的全带声道全程无声，相对误差没有定义。
    SilentReference,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Wav(message) => write!(f, "cannot read rendered audio: {message}"),
            Self::Render(error) => write!(f, "reference render failed: {}", error.message),
            Self::UnexpectedRenderIsland => write!(f, "unexpected platform island during render"),
            Self::Analysis(message) => write!(f, "spectrum analysis failed: {message}"),
            Self::AnalysisOverflow { bin } => {
                write!(f, "spectrum analysis overflowed at bin {bin}")
            }
            Self::InvalidConfig => write!(f, "invalid comparison configuration"),
            Self::ShapeMismatch {
                what,
                reference,
                test,
            } => write!(
                f,
                "renders differ in {what}: reference {reference}, test {test}"
            ),
            Self::ChunkShape => write!(f, "chunks must hold whole frames of equal length"),
            Self::NonFiniteSample { channel, frame } => {
                write!(f, "channel {channel} sample at frame {frame} is not finite")
            }
            Self::Empty => write!(f, "renders hold no samples"),
            Self::SilentReference => write!(f, "reference render is silent"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
