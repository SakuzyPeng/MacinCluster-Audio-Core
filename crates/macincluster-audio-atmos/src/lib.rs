//! Atmos 母版适配器：把 ADM BWF 或 DAMF 母版读成聚类库的场景，并把聚类结果写回母版。
//!
//! 文件格式由格式库 `macin-atmos` 解析和写出，本 crate 只做模型之间的映射。两种母版读出来是同一个模型，
//! 所以两种容器走同一条转换路径。
//!
//! # 流式读取
//!
//! [`Source`] 打开母版时只把元数据转成 [`SceneInfo`](macincluster_audio_core::SceneInfo)，
//! 音频不常驻内存：[`Source::audio`] 每调用一次就从头读一遍，按片段给出场景声道和床声道。
//! 聚类的两遍（分块能量与渲染）和写回各读一遍，内存里只有元数据、分块能量和一个片段的音频。
//! 整段音频放得进内存时，[`read_adm`] 和 [`read_damf`] 一次读成 [`Master`]，结果与流式读取相同。
//!
//! # 映射规则
//!
//! - **身份**：对象的 [`ObjectId`] 取格式库读出的 `TrackId`：ADM 是文件里从 1 起的轨道号，DAMF 是
//!   DAMF ID。同一份内容存成两种容器，对象身份并不相同。床声道使用 [`BED_OBJECT_ID_BASE`] 起的
//!   保留身份，见 [`BedChannel::object_id`]。
//! - **位置**：母版的更新是“在某个采样位置开始、历时若干采样、过渡到目标值”，与聚类库的
//!   位置事件语义相同，坐标轴方向也相同，逐条对应。同一采样点的事件按母版顺序处理，保留跳变后的
//!   过渡起点。目标没变且上一段过渡已经结束的更新不产生事件。
//! - **尺寸**：对象的宽、深、高记成尺寸时间线，三个分量依次对应场景的 X、Y、Z 轴；母版里
//!   “没有尺寸”记成点声源。尺寸更新与位置更新的过渡规则相同，两者各自过渡、互不打断。
//! - **diffuse**：ADM 对象块的原生 `diffuse` 记成 diffuse 时间线，过渡规则与位置相同，带非零值的对象在
//!   [`Report::diffuse`] 里列出。DAMF 的 `decorr` 不是同一个量，不读进 diffuse；适配器不开启格式库的
//!   近似映射。
//! - **增益与激活状态**：ADM 对象层增益与块增益相乘，对象层静音使有效增益全程为 0。
//!   有效增益全程不变时记成对象增益，PCM 原样保留。不活动的对象增益为 0。
//!   随时间变化时把增益乘进 PCM，对象增益记为 1，并在 [`Report::baked_gain`] 里列出。
//!   带过渡时长的更新会让增益从当时的值线性过渡到目标值。
//! - **床声道**：LFE 从不进入场景，原样放在 [`Master::lfe`]。其余 9 条全带床声道按
//!   [`Options::bed`] 处理：作为位置固定的对象进入场景，或者整体旁路。静音扫描按有效信号计算。
//!   ADM 床对象和 DirectSpeakers 块共同决定增益，块外静音。DAMF 床增益按过渡时长插值，激活状态即时生效。
//! - **场景中的顺序**：先是对象，按母版模型的顺序；然后是进入场景的床声道，按 [`BedChannel::ALL`] 的顺序。
//!
//! # 写回
//!
//! [`Source::write`] 把聚类输出写成母版，可以一次写出多种配置。
//!
//! - **对象**：每个输出对象写成一个母版对象，轨道号从 1 起按输出顺序编号，名为 `Cluster n`。
//!   初始位置取位置时间线的初值，其后的位置事件逐条写成带过渡时长的位置更新；尺寸同样处理，
//!   点声源通常写成“没有尺寸”；过渡到点声源时保留显式零尺寸，使 ADM 分块不截短尺寸过渡。
//!   三轴相同写成统一尺寸。对象增益取净空处理补回后的值，写成线性增益。
//!   diffuse 写成原生 `diffuse`，为 0 时省略。聚类库原样通过的对象带着原来的尺寸和 diffuse 写回；
//!   聚类后的输出对象带成员尺寸的能量加权平均，diffuse 缺省为 0，规则见聚类库的
//!   [`cluster`](mod@macincluster_audio_core::cluster) 模块和 [`DiffuseRule`](macincluster_audio_core::DiffuseRule)。
//!   DAMF 没有原生 diffuse：目标包含 DAMF 而输出对象带非零 diffuse 时，格式库按默认的损失策略拒绝，
//!   在创建任何输出之前返回 [`Error::Format`]。
//! - **床声道**：旁路声道的原始 PCM 和增益时间线分别写回，LFE 始终旁路。全带床声道作为对象进入聚类时（[`Bed::StaticObjects`]），
//!   其内容已经并入输出对象，床里这 9 条留空；不进入场景时（[`Bed::Omit`]）原样写回。
//!   后一种情况下母版的全带信号数是“9 + 输出对象数”，调用方要相应地减小预算。
//! - **其余字段**：采样率、帧率和节目名沿用源母版，创建工具记为本 crate；其余渲染属性取格式库的缺省值。
//!
//! 写入前须先做净空处理：格式库拒绝超出 ±1 的样本。流程是读一遍算峰值（[`Source::peaks`]），
//! 由 [`headroom::prepare`](macincluster_audio_core::headroom::prepare) 决定系数，
//! 写回时逐片段施加。所以完整的“读入、聚类、写回”共读四遍音频：扫描静音床声道、分块能量、峰值和写回。
//!
//! 当前 `macin-atmos 0.2.0` 的 ADM 写出按块进行，一个块只有一个过渡标记，覆盖位置、尺寸和 diffuse。
//! 它不能保留首采样上过渡的起点，也不能保留同一采样点跳变后接过渡的独立起点；一项属性正在过渡时，
//! 另一项属性的跳变也会被写成过渡。目标包含 ADM（Standard 或 Logic）时，在创建任何输出之前返回
//! [`Error::UnsupportedAdmPositionRamp`]、[`Error::UnsupportedAdmExtentRamp`] 或
//! [`Error::UnsupportedAdmDiffuseRamp`]，指出对象和采样位置；前两种时间线可以写成两种 DAMF，
//! 带 diffuse 的没有替代格式。无作用的跳变和被同点后续跳变覆盖的过渡不受此限制。
//! 聚类输出的三条时间线都在块中点或恢复发声的块起点变化，总能写成 ADM。
//!
//! # 来源与工程选择
//!
//! 以下都是工程选择，没有引用外部算法：
//!
//! - 增益在线性幅度上做线性插值。
//! - 按格式库的逐属性更新语义，只重启更新里出现的位置、尺寸、diffuse 或增益过渡，其余属性继续原来的过渡。
//! - 床声道的对象位置取格式库写 ADM 时给床声道的 Cartesian 坐标。
//! - 写回时增益写成线性值，不量化到目标格式的档位；需要档位时在净空处理一步用
//!   [`Compensation::Steps`](macincluster_audio_core::Compensation::Steps) 指定。
//! - 有效信号全程为零的全带床声道只在 [`Report::silent_bed`] 里列出。
//! - 同一 ADM 床声道的有效块重叠时，[`LossPolicy::Reject`] 返回 [`Error::OverlappingBedBlocks`]。
//!   [`LossPolicy::Allow`] 采用后一个块并记录 `bed_timing`。旁路的 DAMF 床增益渐变写往 ADM 时会收到格式库的损失错误。
//!
//! # 已知局限
//!
//! - [`read_adm`] 和 [`read_damf`] 把整段音频读进内存，每个进入场景的声道占 `4 × frames` 字节；
//!   [`Source`] 没有这个限制。
//! - 区域、吸附等位置、尺寸和 diffuse 之外的渲染属性不进入场景，也不逐个报告。`macin-atmos 0.2.0`
//!   把更多 ADM 字段读进模型（如 `objectDivergence`），这些字段不再出现在 [`Report::diagnostics`] 里，
//!   但同样不进入场景。带非零尺寸或 diffuse 的对象在 [`Report::sized`] 和 [`Report::diffuse`] 里列出：
//!   它们参与聚类时，尺寸并入输出对象的加权平均，diffuse 缺省置 0，都不再逐个保留。
//! - 把床声道当作点对象不保证与渲染器对床声道的处理等效，这一点没有验证。
//! - 超出 `[-1, 1]` 的位置和非有限增益直接报错，不做钳制。
//! - 格式库在读取时按 [`LossPolicy`] 丢弃的字段见 [`Report::diagnostics`]；这些字段也不会写回。
//! - 写回的母版只有位置、尺寸、diffuse 和增益，区域等属性都取缺省值；输出对象数受格式库上限 118 约束。

mod bed;
mod bed_levels;
mod convert;
mod error;
mod source;
mod write;

use std::path::Path;

use macincluster_audio_core::{ObjectId, Scene};

pub use bed::{BED_OBJECT_ID_BASE, BedChannel};
pub use error::{Error, Result};
pub use macin_atmos::{LossPolicy, MappingDiagnostic, Profile, Target, WriteReport};
pub use source::{Audio, Chunk, Source};

/// 全带床声道的处理方式。LFE 不受影响，总是旁路。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bed {
    /// 每条非静音的全带床声道作为位置固定的对象进入场景，与对象共用聚类预算。
    #[default]
    StaticObjects,
    /// 全带床声道不进入场景，场景里只有对象；写回时床声道原样保留。
    Omit,
}

impl Bed {
    fn bypasses(self, channel: BedChannel) -> bool {
        self == Self::Omit || channel == BedChannel::Lfe
    }
}

/// 读取选项。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Options {
    /// 格式映射有损或 ADM 床声道块重叠时的处理策略。默认报错。
    pub loss_policy: LossPolicy,
    /// 全带床声道的处理方式。
    pub bed: Bed,
}

/// 整段读进内存的母版。
#[derive(Debug, Clone, PartialEq)]
pub struct Master {
    /// 全带信号组成的场景：对象，以及按 [`Options::bed`] 进入场景的床声道。
    pub scene: Scene,
    /// LFE 声道的 PCM，长度等于场景长度。它不参与聚类。
    pub lfe: Vec<f32>,
    /// 转换过程的记录。
    pub report: Report,
}

/// 转换过程中没有进入场景或被改写的内容。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Report {
    /// 格式库的读取诊断和适配器处理 ADM 床声道重叠时记录的损失。
    pub diagnostics: Vec<MappingDiagnostic>,
    /// 作为静止对象进入场景的床声道。
    pub bed: Vec<BedChannel>,
    /// 有效信号全程为零的全带床声道。[`Bed::Omit`] 下总是空的。
    pub silent_bed: Vec<BedChannel>,
    /// 增益或激活状态随时间变化、已经乘进 PCM 的对象。
    pub baked_gain: Vec<ObjectId>,
    /// 带非零尺寸的对象。尺寸进入场景，原样通过时写回；参与聚类时并入输出对象尺寸的加权平均。
    pub sized: Vec<ObjectId>,
    /// 带非零 diffuse 的输入对象。聚类输出的处理方式见 [`DiffuseRule`](macincluster_audio_core::DiffuseRule)。
    pub diffuse: Vec<ObjectId>,
}

/// 把 ADM BWF 母版整段读进内存。
///
/// # Errors
///
/// 文件无法读取、不在格式库支持的 Atmos 子集内，或者含有 [`LossPolicy::Reject`] 不允许丢弃的内容时
/// 返回 [`Error::Format`]；映射不成立时返回对应的结构化错误，见 [`Error`]。
pub fn read_adm(path: impl AsRef<Path>, options: Options) -> Result<Master> {
    Source::open_adm(path, options)?.into_master()
}

/// 把 DAMF 母版整段读进内存，`manifest` 是 `.atmos` 清单文件的路径。
///
/// # Errors
///
/// 与 [`read_adm`] 相同。
pub fn read_damf(manifest: impl AsRef<Path>, options: Options) -> Result<Master> {
    Source::open_damf(manifest, options)?.into_master()
}
