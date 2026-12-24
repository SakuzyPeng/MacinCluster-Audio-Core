//! 参考渲染：用 MacinRender ADM Core 的离线渲染把一份 ADM 母版渲染成 7.1.4 的 float32 WAVE。
//!
//! 渲染关闭峰值限制和响度归一化，输出不做任何电平后处理，两次渲染的结果才能直接相减。
//! 输出声道按 WAVE 掩码排列：L、R、C、LFE、Lrs、Rrs、Lss、Rss、Ltf、Rtf、Ltr、Rtr。
//!
//! 两个后端都应用 ADM 的对象增益、块增益和静音。对尺寸的处理不同，见 [`Condition`]：Triple Balance
//! 可以选择忽略尺寸，EAR 的尺寸和 diffuse 总是参与渲染。
//! 当前固定的渲染器版本中，两个后端都将 `jumpPosition=1` 的增益当成瞬时跳变，即使指定了正的
//! `interpolationLength`。因此，原始增益包络与按该包络烘焙的 PCM 尚不能保证渲染等价。

use std::path::Path;

use mradm_dsp::room::screen::RoomScreenGeometry;
use mradm_engine::backend::{BinauralSpreadMode, Screens, SpeakerSpread};
use mradm_engine::catalog::Platform;
use mradm_engine::render::{Event, PathText, Render, Request, Reuse, RoomOptions};
use mradm_engine::request::{BitDepth, DsRouting, Selection};
use mradm_ffi::api::render::FfiHost;

use crate::error::{Error, Result};

/// 参考渲染的输出布局。
pub const LAYOUT: &str = "7.1.4";
/// 输出声道数。
pub const CHANNELS: usize = 12;
/// LFE 在输出中的声道序号。
pub const LFE_CHANNEL: usize = 3;

/// 参考渲染的条件：后端以及是否渲染对象尺寸。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Condition {
    /// Triple Balance 后端，忽略对象尺寸。只反映位置和电平的变化。
    TripleBalancePoint,
    /// Triple Balance 后端，渲染对象尺寸。
    TripleBalanceSize,
    /// EAR（ITU-R BS.2127）后端。尺寸和 diffuse 总是参与渲染。
    Ear,
}

impl Condition {
    /// 全部条件，按报告顺序。
    pub const ALL: [Self; 3] = [Self::TripleBalancePoint, Self::TripleBalanceSize, Self::Ear];

    /// 用于文件名和报告的短标签。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TripleBalancePoint => "tb-point",
            Self::TripleBalanceSize => "tb-size",
            Self::Ear => "ear",
        }
    }

    /// 输出之间是否相干。EAR 对 diffuse 对象做去相关，波形残差在它上面没有意义。
    #[must_use]
    pub const fn coherent(self) -> bool {
        !matches!(self, Self::Ear)
    }
}

fn text(path: &Path) -> PathText {
    let utf8 = path.to_string_lossy().into_owned();
    PathText {
        display: utf8.clone(),
        utf8,
    }
}

/// 渲染请求。除后端、布局、尺寸和两项后处理开关外，取值与 MacinRender 的默认 `RenderOptions` 相同
/// （出自其 `mradm-ffi/examples/consistency/request.rs`）。
fn request(input: &Path, output: &Path, condition: Condition) -> Request {
    let (renderer, spread) = match condition {
        Condition::TripleBalancePoint => (Selection::TripleBalance, SpeakerSpread::None),
        Condition::TripleBalanceSize => (Selection::TripleBalance, SpeakerSpread::Automatic),
        Condition::Ear => (Selection::Ear, SpeakerSpread::Automatic),
    };
    Request {
        input: text(input),
        output: Some(text(output)),
        renderer: renderer as u32,
        output_layout: LAYOUT.to_owned(),
        input_layout: None,
        input_channel_labels: Vec::new(),
        measure_loudness: false,
        loudness_target_lufs: -23.0,
        // 不做峰值限制：限制器的增益取决于整段内容，会让两次渲染的电平不可比。
        peak_limit: false,
        peak_limit_dbtp: -1.0,
        peak_normalize_to_limit: false,
        final_gain_db: 0.0,
        output_bit_depth: BitDepth::F32 as u32,
        opus_bitrate_per_ch_kbps: 0,
        apac_bitrate_kbps: 0,
        apac_drc_music: true,
        apac_caf: false,
        sofa: None,
        semantic_policy_path: None,
        semantic_policy_json: None,
        matrix_path: None,
        matrix_json: None,
        semantic_report_path: None,
        capture_semantic_report: false,
        default_interp_ms: 5,
        object_smoothing_frames: 0,
        apple_geometry: false,
        routing: DsRouting::Automatic as u32,
        speaker_spread: spread as u32,
        triple_balance_mode: 0,
        binaural_spread: BinauralSpreadMode::Automatic as u32,
        split_power: false,
        apple_spatial_preset: 0,
        apple_speaker_rendering_flags: false,
        listener_orientation: [0.0; 3],
        render_start_sec: 0.0,
        render_end_sec: None,
        room: RoomOptions {
            package: None,
            hrir: Vec::new(),
            metres: 0.0,
            quality: 0,
        },
        screens: Screens {
            has_reference: false,
            reference: RoomScreenGeometry::default(),
            has_reproduction: false,
            reproduction: RoomScreenGeometry::default(),
        },
        internal_allow_speaker_stereo: false,
        iamf_mp4: false,
        iamf_layers: Vec::new(),
    }
}

/// 把 `input` 渲染到 `output`，返回渲染器的日志行。`output` 已存在时由渲染器决定是否覆盖。
///
/// # Errors
///
/// 渲染失败时返回带后端错误码的 [`Error::Render`]，意外的平台请求返回 [`Error::UnexpectedRenderIsland`]。
pub fn render(input: &Path, output: &Path, condition: Condition) -> Result<Vec<String>> {
    let platform = Platform {
        sofa: false,
        ..Platform::default()
    };
    let mut render = Render::new(
        request(input, output, condition),
        platform,
        Reuse::default(),
    );
    let mut logs = Vec::new();
    loop {
        match render.next(false, &FfiHost) {
            Event::Log(line) => logs.push(format!("{}: {}", line.module, line.message)),
            Event::Progress(_) | Event::Continue => {}
            Event::Island(_) => return Err(Error::UnexpectedRenderIsland),
            Event::Done => break,
        }
    }
    match render.outcome().and_then(|outcome| outcome.error.as_ref()) {
        Some(error) => Err(Error::Render(error.clone())),
        None => Ok(logs),
    }
}
