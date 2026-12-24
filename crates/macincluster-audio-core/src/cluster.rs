//! 空间聚类：逐块规划的对照基线，以及面向离线处理的全局规划。
//!
//! **状态：研究基线。** 缺省按有效能量加权，也可以使用单独的宽带感知权重。
//!
//! 输入对象数不超过预算时，场景原样通过，对象身份、增益、尺寸和 diffuse 都保持不变。否则分三段处理：
//!
//! 1. **分析**：把场景按 `block_frames` 切成分析块。对象位置取块中点处的值，
//!    权重缺省取块内有效信号的能量，即样本平方和乘以对象增益的平方；也可以按
//!    [`Weighting`] 取感知权重。判断对象在块内是否有声总看原始能量。
//! 2. **规划**：决定每块内每个输入对象归入哪个输出槽位，以及每个槽位的位置，方式由 [`Planning`] 选择。
//! 3. **渲染**：按规划混出各槽位的 PCM 和位置时间线。
//!
//! 规划使用分块能量和场景元数据，可以利用任意远的前后文。
//!
//! # 逐块规划
//!
//! [`Planning::PerBlock`] 对每块独立完成以下步骤，只参考上一块的槽位位置：
//!
//! 1. **选代表**：权重最大的对象作为第一个代表；此后每次选出“权重 × 到最近代表的距离”最大的对象，
//!    直到代表数达到预算，或剩余对象都与某个代表重合、或权重为零。
//! 2. **分配**：每个对象归入距离最近的代表，得到互不相交的簇。
//! 3. **定位**：簇的位置取成员按权重加权的笛卡尔质心。
//! 4. **对齐**：把本块的簇与上一块的输出槽位配对，优先配对距离最近的一对，
//!    使每个输出对象的位置尽量连续；配不上的簇占用尚未使用的槽位。
//!
//! 整块静音时沿用上一块的成员关系；场景开头就静音时按等权重聚类。
//!
//! # 全局规划
//!
//! [`Planning::Global`] 把成员关系当成整条时间线上的优化问题。记 `w_i(t)` 为对象 `i` 在块 `t` 的权重，
//! `p_i(t)` 为它的位置，`c_k(t)` 为槽位 `k` 的位置，`k_i(t)` 为对象 `i` 所在的槽位，`λ` 为换簇惩罚，最小化
//!
//! ```text
//! J = Σ_t Σ_i w_i(t) · d(p_i(t), c_{k_i(t)}(t))
//!   + λ · Σ_{t≥1} Σ_i [k_i(t) ≠ k_i(t−1)] · min(w_i(t−1), w_i(t))
//! ```
//!
//! 第一项是[空间误差几何基线](crate::metric)的分子。第二项是换簇代价：`λ` 的单位是房间归一化距离，
//! 换簇只有在累计省下的“距离 × 块数”超过 `λ` 时才划算。权重取相邻两块中较小的一个，
//! 所以紧邻静音的换簇没有代价，规划会把换簇挪到静音处，那里也不需要交叉淡化。
//!
//! 求解从逐块规划的成员关系出发，交替执行两步，至多 `iterations` 轮：
//!
//! 1. **定位**：每块每槽位取成员的能量加权质心；成员全静音时取不加权的平均位置；没有成员时该槽位在该块闲置。
//! 2. **分配**：槽位轨迹固定时，各对象互不影响。对每个对象做一次动态规划，状态是槽位，
//!    精确求出代价最小的槽位序列。闲置的槽位在该块不可选。
//!
//! 一轮分配之后 `J` 没有下降就停止，并保留此前的结果，所以结果的 `J` 不高于
//! “逐块规划的成员关系加重算的槽位位置”。代价按字典序比较：先比上式的能量加权值，
//! 完全相等时再比把权重都换成 1 的同一式子。静音对象的能量加权代价恒为零，因此按几何距离归属。
//! 迭代后不再使用的槽位被删去，其余槽位按原顺序重新编号。
//!
//! # 软分配（实验）
//!
//! 软分配允许对象同时进入几个邻近的簇。
//!
//! - [`Planning::Panned`]：簇的位置全程固定。对全部对象在全部块内的位置做加权 k-means，得到至多预算个簇。
//!   权重取全程的规划权重，全为零时退回原始能量，再为零时每块计 1。全程使用同一比例缩放权重，防止累加溢出。
//!   初值先取权重最大的样本，此后取“权重 × 到最近簇的距离”最大的样本。再交替执行“归入最近的簇”与
//!   “取加权质心”，成员不再变化或满 100 轮时停止。最终没有正权重成员的簇被删去。
//! - [`Planning::GlobalPanned`]：簇随内容移动。先按[全局规划](self#全局规划)求出成员关系和槽位轨迹，
//!   只保留每块每个槽位的位置，再在该块有位置的槽位之间平移；一块里没有可用槽位时按硬分配处理。
//!   槽位位置仍是硬分配成员的质心，没有按份额重新计算。
//! - [`Planning::HybridPanned`] 先在位置、尺寸与 diffuse 全程固定的输入中按全曲有效能量选取原生基底。
//!   空间选点使用同一最远优先规则，后续按“全曲有效能量 × 到最近基底的距离”排序。
//!   基底位置在每轮分配和定位中都可用，动态余量仍由全局规划求解。两类槽位共用同一输出预算。
//!   保留输出尺寸时，与基底状态相同的输入全程以单位份额直送。其他输入也能向基底发送。
//!   [`DiffuseRule::NativeBases`] 保留基底原始 diffuse，动态槽位使用 0。
//!
//! 之后的步骤相同：
//!
//! 1. **份额**按对象在块中点的位置计算。分配点与簇重合时，该点的整份归入该簇。
//!    - [`Sharing::Distance`] 取最近的 `neighbours` 个簇，增益与距离的 `rolloff` 次方成反比，
//!      按 `law` 次方之和归一为 1。这是距离平移（DBAP）的简化形式。
//!    - [`Sharing::Barycentric`] 在最近的 `candidates` 个簇中枚举一至四个顶点的单纯形，
//!      保留对象在仿射包上的投影落在单纯形内的结果，以重心坐标作为幅度份额（`law = 1`）。
//!      代价是表示位置的残差加上 `locality` 乘以份额加权的顶点距离。共线或共面的顶点用低维单纯形处理。
//!      代价相差至多 `1e-9` 时，若紧邻的上一块有声则优先保留其份额，再比较份额加权的顶点距离与槽位顺序。
//!      `locality` 为 0 时，表示位置取候选簇凸包内的最近点（允许数值容差）。
//!      带 [`Spread`] 时，使用块中点的尺寸确定虚拟点。中心点和每个非零尺寸轴的两个端点分别求份额。
//!      中心点用自身在紧邻上一有声块的份额处理平局，端点逐块独立求解。合并时中心权重为 1，
//!      每个端点权重为该轴尺寸，再按总权重归一。`keep_extent` 为 `false` 时，聚类生成的对象全程为点声源。
//! 2. **渲染**：对象按份额同时进入几个输出对象。缺省在整个块内从上一块的份额线性插值到本块的份额，每个采样按
//!    `law` 归一。上一块无声时直接取本块的值。淡出期间，当前没有规划位置的槽位沿用最近的规划位置。
//!    动态簇还可用 [`plan_with_transition`] 指定短淡化，或让有接替槽的跨房交接在块尾预先淡出，
//!    在边界同步跳变位置、尺寸和 diffuse，再接入新成员。
//!    尺寸与 diffuse 按块中点实际使用的“份额平方 × 权重”加权，时间线连接规则同硬分配。
//!    成员关系记录本块目标份额最大的槽位，基于成员关系的几何空间误差和换簇统计只反映主簇。
//!
//! 同一对象的几份副本在渲染后怎样叠加取决于簇落在哪些扬声器上：落在同一扬声器或缩混到同一声道时是相干叠加，
//! 幅度相加；落在相距较远的扬声器上时接近功率相加。`law` 为 1 时保持幅度之和，输出 PCM 之和与输入相同；
//! 为 2 时保持功率之和，相干叠加时电平偏高，最多约为 `10·log10(neighbours)` dB。参考渲染上的对照显示副本基本是相干叠加，
//! 采用 1 可以保持相干叠加的电平。`neighbours` 为 1 时，每块的目标份额集中于最近的簇，仍保留块间过渡。
//!
//! # 渲染
//!
//! 输出对象的 PCM 是成员有效信号 `pcm × gain` 的直接求和，输出对象的增益为 1。成员换簇发生在块边界，新簇在该块开头
//! `crossfade_frames` 个样本内线性淡入，旧簇同步淡出，两者增益之和恒为 1。
//! 输入对象上一块全静音时，恢复发声直接归入当前簇。
//! 输出对象的位置在相邻有声块中点之间线性过渡。槽位的成员全静音或槽位闲置时保持最近的有声位置，
//! 恢复发声时在块起点直接跳到新位置。全程只有静音成员的槽位使用首次规划位置。
//!
//! 输出对象身份是槽位序号，从 0 起连续编号，与输入对象身份无关。
//!
//! 渲染时输出对象的尺寸缺省取有声成员尺寸的能量加权平均，与位置质心同权。
//! 成员取值全部相同时直接取该值。`Spread` 可将聚类生成的对象置为点声源。
//! diffuse 由 [`DiffuseRule`] 决定，缺省全程为 0，也可以与尺寸一样取加权平均。
//! 这些时间线与位置时间线按同一规则连接：相邻有声块中点之间线性过渡，无声时保持，恢复发声时在块起点跳变；
//! 全程只有静音成员的槽位是点声源，diffuse 为 0。这是工程选择：一个输出对象只能有一个尺寸，
//! 取值差别大的成员合在一起时都会失真，成员位置的分散程度也没有计入尺寸。
//!
//! # 流式处理
//!
//! 分析和渲染各从头到尾顺序读一遍 PCM。规划使用分块能量和场景元数据。
//! 因此整段场景不必放进内存，可以分两遍按任意长度的片段处理：
//!
//! 1. 用 [`EnergyMeter`](crate::energy::EnergyMeter) 读第一遍，得到 [`Energies`]。
//! 2. 由场景元数据 [`SceneInfo`] 和能量调用 [`plan`]，得到 [`ClusterPlan`]。
//! 3. 用 [`ClusterPlan::renderer`] 读第二遍，逐个片段混出输出。
//!
//! 内存里只有元数据、每个对象每块一个 `f64` 的能量和规划结果；全局规划另需每块每槽位一个回溯标记。
//! 片段怎么切不影响结果，与 [`cluster`] 一次处理整段场景逐位相同。
//! 两遍读到的 PCM 须完全一致，由调用方保证。
//!
//! # 来源与工程选择
//!
//! 逐块规划的选代表与分配两步是 Hochbaum–Shmoys 启发式的最远优先遍历，按权重加权的做法、
//! 加权质心、与上一帧对齐以及成员进出簇时的交叉淡化，均参照 Tsingos、Gallo 与 Drettakis 的
//! *Perceptual Audio Rendering of Complex Virtual Environments*（SIGGRAPH 2004）第 5、6 节。
//! Hochbaum–Shmoys 启发式按该文的引用使用，原始文献未另行核对。
//!
//! 与该文不同之处都是工程选择：
//!
//! - 权重用块内能量，没有响度模型，也没有跨块平滑。
//! - 距离用房间坐标的欧氏距离。该文的度量以听者为中心，而本仓库的场景没有听者位置。
//! - 质心在笛卡尔坐标中计算，该文在以听者为原点的球坐标中计算。
//! - 对齐按“距离最近的一对优先”全局贪心，该文按簇的响度从大到小逐个匹配。
//! - 没有掩蔽剔除；权重为零的对象不会成为代表，也不影响质心。
//! - 交叉淡化长度由调用方给定。
//!
//! 软分配的份额参照距离平移（DBAP，Lossius、Baltazar 与 de la Hogue，ICMC 2009）的思路：增益与距离的幂成反比。
//! 原始文献未另行核对；只取最近的几个簇、归一指数可选、没有空间模糊项，这些是这里的选择。
//! 重心坐标份额借鉴 Pulkki（JAES 1997）的 VBAP 对包围声源的扬声器组的选取方式，原始文献未另行核对。
//! 房间坐标中的单纯形投影、幅度归一、局部性代价和跨块平局规则都是本仓库的工程选择。
//! 尺寸展开借鉴 MDAP（Pulkki，*Uniform spreading of amplitude panned virtual sources*，WASPAA 1999）用多个虚拟源
//! 展宽声像的思路，原始文献未另行核对。虚拟点的位置、端点按轴尺寸加权、中心点的平局规则以及输出尺寸的处理
//! 都是这里的工程选择。
//!
//! 全局规划是本仓库的工程设计，不出自某篇论文。它的两步分别是 k-means 式的交替迭代
//! 和 Viterbi 式的动态规划，都是通用算法；目标函数、换簇权重和平局规则是这里的选择。
//!
//! # 已知局限
//!
//! - 逐块规划每块独立重新聚类，能量接近的对象可能在相邻块之间反复换簇。
//! - 全局规划只保证不比它的初值差，结果是局部最优，依赖逐块规划给出的初值。
//!   平均位置不是距离之和的精确最小点，所以定位步不保证 `J` 下降。
//! - 全局规划可能让一些槽位失去全部成员，输出对象数因此低于预算，预算没有用足。
//! - 全局规划的目标与空间误差几何基线同源，用后者评价前者有循环论证的成分。
//! - 求和后的输出样本可能超过标称满幅。聚类这一步不处理，由[净空步骤](crate::headroom)
//!   把超限的对象衰减并用增益补回。
//! - 淡出期间，旧簇已经移向它的新成员，淡出的尾音随之偏移。
//! - 逐块规划每块的成本约为“对象数 × 预算”次距离计算，另加“预算²”量级的对齐排序。
//!   全局规划每轮再加“块数 × 对象数 × 预算”次距离计算，并为每块每槽位保存一个回溯标记。
//! - 重心坐标每个对象块至多检查 793 个单纯形。候选簇集合或最低代价的表示变化时，仍可能换用另一组簇。

mod analysis;
mod barycentric;
mod global;
mod panned;
mod plan;
mod render;

use crate::energy::{Energies, check_chunk};
use crate::error::{Error, Result};
use crate::membership::{Assignment, Membership};
use crate::scene::{Scene, SceneInfo};
use crate::synth::buffer;
use crate::weighting::Weighting;

/// 聚类参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterConfig {
    /// 输出对象数上限，必须非零。
    pub budget: usize,
    /// 分析块长度，单位为采样，至少为 2。
    pub block_frames: u64,
    /// 硬分配换簇时的交叉淡化长度，不超过 `block_frames`，0 表示直接切换。软分配时序见 [`SoftTransition`]。
    pub crossfade_frames: u64,
    /// 成员关系的规划方式。
    pub planning: Planning,
    /// 聚类输出对象的 diffuse 怎样确定。
    pub diffuse: DiffuseRule,
}

/// 动态软分配的渲染时序。三种模式使用相同的逐块槽位位置和目标份额。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum SoftTransition {
    /// 原有整块线性淡化，位置在有声块中点之间移动。
    #[default]
    Block,
    /// 在新块开头淡化，槽位按原时序移动。0 采样表示直接切换。
    Fade { frames: u64 },
    /// 对超过给定位移且有旧成员退出的槽位，先交出声音，再在块边界搬迁。
    /// 持续发声的输入须能通过两端份额中的其他槽位交接。普通边界和无法腾空的槽位沿用整块时序。
    Handoff { frames: u64, min_distance: f64 },
}

impl SoftTransition {
    fn frames(self, block: u64) -> u64 {
        match self {
            Self::Block => block,
            Self::Fade { frames } | Self::Handoff { frames, .. } => frames,
        }
    }

    fn validate(self, config: ClusterConfig) -> Result<()> {
        if self == Self::Block {
            return Ok(());
        }
        if !matches!(
            config.planning,
            Planning::GlobalPanned { .. } | Planning::HybridPanned { .. }
        ) || matches!(self, Self::Handoff { frames, min_distance } if frames == 0 || !min_distance.is_finite() || min_distance < 0.0)
        {
            return Err(Error::InvalidSoftTransition);
        }
        let frames = self.frames(config.block_frames);
        if frames > config.block_frames {
            return Err(Error::CrossfadeTooLong {
                crossfade_frames: frames,
                block_frames: config.block_frames,
            });
        }
        Ok(())
    }
}

/// 聚类输出对象的 diffuse 规则。预算内原样通过的对象不受影响，总是保留原来的 diffuse。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffuseRule {
    /// 输出对象的 diffuse 全程为 0，写回 ADM 时省略这个字段。
    ///
    /// 这是缺省值。依据是仓库所有者在 Dolby Atmos Renderer 5.5 上的对照：ADM 省略 `diffuse` 与写成 1，
    /// 9.1.6 与双耳输出逐采样相同，DD+ JOC 和两种 AC-4 的音频包逐包相同。中间值没有直接对照。
    #[default]
    Zero,
    /// 输出对象的 diffuse 取有声成员的能量加权平均，规则与尺寸相同。
    ///
    /// 平均值常落在 0 与 1 之间，参考渲染器的 Triple Balance 后端按原生尺寸渲染时只接受 0 或 1。
    Blend,
    /// 原生静止基底保留代表输入的 diffuse，其余聚类输出为 0。
    NativeBases,
}

/// 成员关系的规划方式。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Planning {
    /// 每个分析块独立聚类，只与上一块对齐槽位，见[逐块规划](self#逐块规划)。
    PerBlock,
    /// 在整条时间线上同时权衡空间误差与换簇，见[全局规划](self#全局规划)。
    Global {
        /// 换簇惩罚 `λ`，单位为房间归一化距离，须有限且非负。
        switch_penalty: f64,
        /// 分配步的轮数上限，必须非零；目标函数不再下降时提前停止。
        iterations: usize,
    },
    /// 固定簇上的软分配（实验），见[软分配](self#软分配实验)。
    Panned {
        /// 份额规则。
        sharing: Sharing,
    },
    /// 全局规划加软分配（实验）。槽位轨迹由 [`Planning::Global`] 给出，份额规则见 [`Sharing`]。
    GlobalPanned {
        /// 换簇惩罚，同 [`Planning::Global`]。
        switch_penalty: f64,
        /// 分配步的轮数上限，同 [`Planning::Global`]。
        iterations: usize,
        /// 份额规则。
        sharing: Sharing,
    },
    /// 全局软分配加原生静止基底。基底保留原始位置，所有输入均可向其发送，
    /// 其余槽位参与全局动态规划。尺寸展开与 diffuse 输出依各自配置。
    HybridPanned {
        switch_penalty: f64,
        iterations: usize,
        sharing: Sharing,
        /// 静止基底数上限，须不超过总预算。无合适基底时全部名额用于动态槽位。
        bases: usize,
    },
}

/// 软分配的份额规则（实验），见[软分配](self#软分配实验)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sharing {
    /// 距离平移，常用于相邻簇之间连续过渡。
    Distance {
        /// 每块目标份额最多包含的簇数，必须非零。
        neighbours: usize,
        /// 增益与距离的这个次方成反比，须为正的有限数。
        rolloff: f64,
        /// 份额的归一指数，须在 `[1, 2]` 内。1 保持幅度之和，2 保持功率之和。
        law: f64,
    },
    /// 在候选簇组成的单纯形上投影。份额的幅度之和为 1。
    Barycentric {
        /// 参与搜索的最近簇数，须在 `1..=12` 内。
        candidates: usize,
        /// 局部性权重，须为非负的有限数。值越大越偏向把份额分给近处的簇。
        locality: f64,
        /// 尺寸展开（实验）；`None` 时对象按中心点分配。
        spread: Option<Spread>,
    },
}

/// 尺寸展开（实验），参照 MDAP：带尺寸的对象在每块展开成若干虚拟点，即中心点，以及每个非零尺寸轴
/// 两端各一个点，偏移为该轴尺寸的 `scale` 倍，超出房间的坐标钳制到边界。中心权重为 1，各端点的权重
/// 为该轴尺寸。将各点的重心份额加权混合，使幅度之和为 1。见[软分配](self#软分配实验)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    /// 虚拟点偏移与尺寸之比，须在 `(0, 2]` 内。
    pub scale: f64,
    /// 聚类生成的对象在 `true` 时取成员尺寸的加权平均，在 `false` 时全程为点声源，由份额表示尺寸。
    /// 输入对象数不超过预算时，场景原样通过并保留尺寸。
    pub keep_extent: bool,
}

impl Sharing {
    /// 重心坐标搜索的候选簇数上限。四顶点组合数随候选簇数的四次方增长。
    pub const MAX_CANDIDATES: usize = 12;

    /// 校验份额参数。
    ///
    /// # Errors
    /// 参数超出对应规则的范围时返回 [`Error::InvalidPanning`]。
    pub fn validate(self) -> Result<()> {
        let valid = match self {
            Self::Distance {
                neighbours,
                rolloff,
                law,
            } => {
                neighbours > 0 && rolloff.is_finite() && rolloff > 0.0 && (1.0..=2.0).contains(&law)
            }
            Self::Barycentric {
                candidates,
                locality,
                spread,
            } => {
                (1..=Self::MAX_CANDIDATES).contains(&candidates)
                    && locality.is_finite()
                    && locality >= 0.0
                    && spread.is_none_or(|spread| spread.scale > 0.0 && spread.scale <= 2.0)
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidPanning)
        }
    }

    const fn law(self) -> f64 {
        match self {
            Self::Distance { law, .. } => law,
            Self::Barycentric { .. } => 1.0,
        }
    }
}

impl Planning {
    /// 全局规划的换簇惩罚和迭代轮数。
    const fn global(self) -> Option<(f64, usize)> {
        match self {
            Self::Global {
                switch_penalty,
                iterations,
            }
            | Self::GlobalPanned {
                switch_penalty,
                iterations,
                ..
            }
            | Self::HybridPanned {
                switch_penalty,
                iterations,
                ..
            } => Some((switch_penalty, iterations)),
            Self::PerBlock | Self::Panned { .. } => None,
        }
    }

    /// 软分配的份额规则。
    const fn sharing(self) -> Option<Sharing> {
        match self {
            Self::Panned { sharing }
            | Self::GlobalPanned { sharing, .. }
            | Self::HybridPanned { sharing, .. } => Some(sharing),
            Self::PerBlock | Self::Global { .. } => None,
        }
    }
}

/// 聚类结果。
#[derive(Debug, Clone, PartialEq)]
pub struct Clustering {
    /// 输出场景，对象数不超过预算；全局规划下可能少于预算。
    pub scene: Scene,
    /// 输入对象到输出对象的成员关系。软分配时记录每块目标份额最大的槽位，原样通过时全程不变。
    pub membership: Membership,
    /// 全局规划实际执行的分配轮数；逐块规划和原样通过时为 0。
    pub rounds: usize,
}

/// 把场景聚类到不超过 `config.budget` 个输出对象，算法见[模块文档](self)。
///
/// 这是整段场景都在内存里时的入口，等价于 [`Energies::of`]、[`plan`] 加一次
/// [`Renderer::render`]，结果逐位相同。PCM 放不进内存时改用这三步按片段处理，
/// 见[流式处理](self#流式处理)。
///
/// # Errors
///
/// - 预算为零：[`Error::ZeroBudget`]。
/// - 分析块短于两个采样：[`Error::BlockTooShort`]。
/// - 交叉淡化长于分析块：[`Error::CrossfadeTooLong`]。
/// - 换簇惩罚不是有限的非负数：[`Error::InvalidSwitchPenalty`]。
/// - 全局规划的迭代轮数为零：[`Error::ZeroIterations`]。
/// - 软分配的份额参数不合法：[`Error::InvalidPanning`]。
/// - 静止基底数超过预算：[`Error::BasisBudgetExceeded`]。
/// - 输出缓冲无法分配：[`Error::FrameCountTooLarge`]。
/// - 求和结果溢出为非有限值：[`Error::NonFiniteSample`]。
/// - 有效能量或分析块总能量超出 `f64` 范围：[`Error::EnergyOverflow`]。
pub fn cluster(input: &Scene, config: ClusterConfig) -> Result<Clustering> {
    cluster_with(input, config, Weighting::Energy)
}

/// 同 [`cluster`]，规划权重按 `weighting` 计算，等价于 [`Energies::weighted`]、[`plan`] 加一次渲染。
///
/// # Errors
///
/// 同 [`cluster`]。权重参数或采样率错误见 [`Weighting::validate`]，滤波后均方值或规划权重上溢返回
/// [`Error::EnergyOverflow`]。
pub fn cluster_with(
    input: &Scene,
    config: ClusterConfig,
    weighting: Weighting,
) -> Result<Clustering> {
    cluster_with_transition(input, config, weighting, SoftTransition::Block)
}

/// 同 [`cluster_with`]，可为动态软分配选择独立的渲染时序。
///
/// # Errors
///
/// 同 [`cluster_with`]。时序与规划不匹配、交接窗为零或位移门限不合法时返回
/// [`Error::InvalidSoftTransition`]，淡化超出分析块时返回 [`Error::CrossfadeTooLong`]。
pub fn cluster_with_transition(
    input: &Scene,
    config: ClusterConfig,
    weighting: Weighting,
    transition: SoftTransition,
) -> Result<Clustering> {
    validate(config)?;
    transition.validate(config)?;
    weighting.validate(input.sample_rate())?;
    if input.objects().len() <= config.budget {
        return pass_through(input);
    }
    let info = input.info();
    let energies = Energies::weighted(input, config.block_frames, weighting)?;
    let plan = plan_with_transition(&info, &energies, config, transition)?;
    let mut outputs = Vec::with_capacity(plan.output.objects().len());
    for _ in plan.output.objects() {
        let (mut pcm, length) = buffer(input.frames())?;
        pcm.resize(length, 0.0);
        outputs.push(pcm);
    }
    let sources: Vec<&[f32]> = input.objects().iter().map(|object| object.pcm()).collect();
    let mut targets: Vec<&mut [f32]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();
    plan.renderer().render(&sources, &mut targets)?;
    Ok(Clustering {
        scene: Scene::from_parts(plan.output, outputs)?,
        membership: plan.membership,
        rounds: plan.rounds,
    })
}

fn validate(config: ClusterConfig) -> Result<()> {
    if config.budget == 0 {
        return Err(Error::ZeroBudget);
    }
    if config.block_frames < 2 {
        return Err(Error::BlockTooShort {
            block_frames: config.block_frames,
        });
    }
    if config.crossfade_frames > config.block_frames {
        return Err(Error::CrossfadeTooLong {
            crossfade_frames: config.crossfade_frames,
            block_frames: config.block_frames,
        });
    }
    if let Some((switch_penalty, iterations)) = config.planning.global() {
        if !switch_penalty.is_finite() || switch_penalty < 0.0 {
            return Err(Error::InvalidSwitchPenalty);
        }
        if iterations == 0 {
            return Err(Error::ZeroIterations);
        }
    }
    if let Some(sharing) = config.planning.sharing() {
        sharing.validate()?;
    }
    if let Planning::HybridPanned { bases, .. } = config.planning
        && bases > config.budget
    {
        return Err(Error::BasisBudgetExceeded {
            bases,
            budget: config.budget,
        });
    }
    Ok(())
}

/// 预算内的场景原样通过，对象身份保持不变。
fn pass_through(input: &Scene) -> Result<Clustering> {
    Ok(Clustering {
        scene: input.clone(),
        membership: fixed(&input.info())?,
        rounds: 0,
    })
}

/// 原样通过时的成员关系：每个对象全程归入同身份的输出对象。
fn fixed(input: &SceneInfo) -> Result<Membership> {
    let assignments: Vec<Assignment> = input
        .objects()
        .iter()
        .map(|object| Assignment {
            input: object.id(),
            output: object.id(),
        })
        .collect();
    Membership::fixed(&assignments)
}

/// 聚类规划：输出场景的元数据、成员关系和渲染所需的信息，不含 PCM。
///
/// 由 [`plan`] 得到，再用 [`ClusterPlan::renderer`] 按片段渲染输出。
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterPlan {
    output: SceneInfo,
    membership: Membership,
    rounds: usize,
    routing: Routing,
}

#[derive(Debug, Clone, PartialEq)]
enum Routing {
    /// 预算内原样通过：第 `i` 个输出就是第 `i` 个输入。
    Identity,
    Mixed(render::Mixing),
}

impl ClusterPlan {
    /// 输出场景的元数据：对象数不超过预算，顺序即渲染时输出片段的顺序。
    #[must_use]
    pub const fn output(&self) -> &SceneInfo {
        &self.output
    }

    /// 输入对象到输出对象的成员关系，含义同 [`Clustering::membership`]。
    #[must_use]
    pub const fn membership(&self) -> &Membership {
        &self.membership
    }

    /// 全局规划实际执行的分配轮数；逐块规划和原样通过时为 0。
    #[must_use]
    pub const fn rounds(&self) -> usize {
        self.rounds
    }

    /// 规划的输入对象数，即渲染器期望的输入声道数。
    #[must_use]
    pub fn inputs(&self) -> usize {
        plan_inputs(self)
    }

    /// 第 `input` 个输入对象在采样 `sample` 上送到各输出对象的份额，写入 `out`。
    /// `input` 按传给 [`plan`] 的场景对象顺序索引。
    ///
    /// 每项是（输出对象在 [`ClusterPlan::output`] 中的序号，份额）。份额不含对象增益，
    /// 是渲染器乘在有效信号上的系数，包含硬分配的交叉淡化和软分配的块内插值。按输出序号升序，
    /// 份额为零的输出不列出。原样通过时第 `i` 个输入只送到第 `i` 个输出，份额为 1。
    /// `input` 或 `sample` 超出范围时 `out` 为空。
    pub fn shares_at(&self, input: usize, sample: u64, out: &mut Vec<(usize, f64)>) {
        out.clear();
        let frames = self.output.frames();
        match &self.routing {
            Routing::Identity => {
                if input < self.output.objects().len() && sample < frames {
                    out.push((input, 1.0));
                }
            }
            Routing::Mixed(mixing) => mixing.shares_at(input, sample, frames, out),
        }
    }

    /// 从场景开头起渲染输出的渲染器。
    #[must_use]
    pub const fn renderer(&self) -> Renderer<'_> {
        Renderer {
            plan: self,
            cursor: 0,
        }
    }
}

/// 不读 PCM，只用场景元数据和分块能量做聚类规划，算法见[模块文档](self)。
///
/// `energies` 须由同一个场景、以 `config.block_frames` 为块长算出。对象数不超过预算时原样通过，
/// 不使用能量。
///
/// # Errors
///
/// - 参数不合法：同 [`cluster`]。
/// - `energies` 与场景对象数、长度或块长不符：[`Error::ChannelCountMismatch`]、
///   [`Error::FrameCountMismatch`]、[`Error::BlockLengthMismatch`]。
/// - 分析块总能量超出 `f64` 范围：[`Error::EnergyOverflow`]。
pub fn plan(input: &SceneInfo, energies: &Energies, config: ClusterConfig) -> Result<ClusterPlan> {
    plan_with_transition(input, energies, config, SoftTransition::Block)
}

/// 同 [`plan`]，软分配的时序只在逐块规划结束后用于连接元数据和混音份额。
///
/// # Errors
///
/// 同 [`plan`] 和 [`cluster_with_transition`]。
pub fn plan_with_transition(
    input: &SceneInfo,
    energies: &Energies,
    config: ClusterConfig,
    transition: SoftTransition,
) -> Result<ClusterPlan> {
    validate(config)?;
    transition.validate(config)?;
    energies.check(input, config.block_frames)?;
    if input.objects().len() <= config.budget {
        return Ok(ClusterPlan {
            output: input.clone(),
            membership: fixed(input)?,
            rounds: 0,
            routing: Routing::Identity,
        });
    }
    let blocks = analysis::blocks(input, energies)?;
    if let Planning::Panned { sharing } = config.planning {
        let panned = panned::fixed(&blocks, input.objects(), config.budget, sharing)?;
        return soft(input, config, &blocks, &panned, 0, transition);
    }
    let bases = match config.planning {
        Planning::HybridPanned { bases, .. } => {
            panned::native_bases(&blocks, input.objects(), bases)
        }
        _ => Vec::new(),
    };
    let sites: Vec<_> = bases
        .iter()
        .filter_map(|&i| input.objects().get(i))
        .map(|o| o.position().initial())
        .collect();
    let plans = plan::plan(&blocks, config.budget, &sites)?;
    let (plans, rounds) = match config.planning.global() {
        Some((switch_penalty, iterations)) => global::refine(
            &blocks,
            plans,
            config.budget,
            switch_penalty,
            iterations,
            &sites,
        )?,
        None => (plans, 0),
    };
    if let Some(sharing) = config.planning.sharing() {
        let mut panned = panned::soften(&blocks, input.objects(), &plans, sharing);
        panned.use_bases(bases, input.objects());
        return soft(input, config, &blocks, &panned, rounds, transition);
    }
    let (output, membership, mixing) = render::layout(input, config, &blocks, &plans)?;
    Ok(ClusterPlan {
        output,
        membership,
        rounds,
        routing: Routing::Mixed(mixing),
    })
}

/// 由软分配的结果得到聚类规划。
fn soft(
    input: &SceneInfo,
    config: ClusterConfig,
    blocks: &[analysis::Block],
    panned: &panned::Panned,
    rounds: usize,
    transition: SoftTransition,
) -> Result<ClusterPlan> {
    let (output, membership, mixing) =
        render::layout_panned(input, config, blocks, panned, transition)?;
    Ok(ClusterPlan {
        output,
        membership,
        rounds,
        routing: Routing::Mixed(mixing),
    })
}

/// 按片段渲染输出 PCM，见[流式处理](self#流式处理)。
#[derive(Debug, Clone)]
pub struct Renderer<'a> {
    plan: &'a ClusterPlan,
    cursor: u64,
}

impl Renderer<'_> {
    /// 已经渲染的采样数。
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.cursor
    }

    /// 渲染下一个片段。`input` 每个输入对象一段，`output` 每个输出对象一段，
    /// 长度都相同；`output` 的原有内容被覆盖。
    ///
    /// # Errors
    ///
    /// - 声道数与输入或输出对象数不符：[`Error::ChannelCountMismatch`]。
    /// - 各声道长度不同：[`Error::ChunkLengthMismatch`]。
    /// - 累计长度超过场景长度：[`Error::StreamLengthMismatch`]。
    /// - 输出样本不是有限值：[`Error::NonFiniteSample`]，`object` 为输出对象，
    ///   `sample` 为场景内的绝对位置。
    pub fn render(&mut self, input: &[&[f32]], output: &mut [&mut [f32]]) -> Result<()> {
        let plan = self.plan;
        let length = check_chunk(input, plan_inputs(plan))?;
        if output.len() != plan.output.objects().len() {
            return Err(Error::ChannelCountMismatch {
                expected: plan.output.objects().len(),
                actual: output.len(),
            });
        }
        if let Some(slice) = output.iter().find(|slice| slice.len() != length) {
            return Err(Error::ChunkLengthMismatch {
                expected: length,
                actual: slice.len(),
            });
        }
        let frames = plan.output.frames();
        let end = self
            .cursor
            .checked_add(u64::try_from(length).map_err(|_| Error::SamplePositionOverflow)?)
            .ok_or(Error::SamplePositionOverflow)?;
        if end > frames {
            return Err(Error::StreamLengthMismatch {
                expected: frames,
                actual: end,
            });
        }
        match &plan.routing {
            Routing::Identity => {
                for (target, source) in output.iter_mut().zip(input) {
                    target.copy_from_slice(source);
                }
            }
            Routing::Mixed(mixing) => {
                for target in output.iter_mut() {
                    target.fill(0.0);
                }
                render::mix(mixing, frames, self.cursor, input, output);
            }
        }
        for (target, object) in output.iter().zip(plan.output.objects()) {
            if let Some(index) = target.iter().position(|sample| !sample.is_finite()) {
                let index = u64::try_from(index).unwrap_or(u64::MAX);
                return Err(Error::NonFiniteSample {
                    object: object.id(),
                    sample: self.cursor.saturating_add(index),
                });
            }
        }
        self.cursor = end;
        Ok(())
    }
}

/// 渲染器期望的输入声道数。
fn plan_inputs(plan: &ClusterPlan) -> usize {
    match &plan.routing {
        Routing::Identity => plan.output.objects().len(),
        Routing::Mixed(mixing) => mixing.inputs(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::energy::{Energies, EnergyMeter};
    use crate::metric::{geometric_spatial_error, switch_activity};
    use crate::scene::{
        Diffuse, DiffuseTimeline, Extent, ExtentEvent, ExtentTimeline, ObjectId, Position,
        PositionEvent, PositionTimeline, SceneObject,
    };
    use crate::synth::{self, Gating, SynthSpec};

    const SPEC: SynthSpec = SynthSpec {
        sample_rate: 48_000,
        frames: 48_000,
        seed: 0x434C_5553_5445_5221,
        amplitude: 0.25,
    };
    const BLOCK: u64 = 480;

    fn position(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    fn config(budget: usize, block_frames: u64, crossfade_frames: u64) -> ClusterConfig {
        ClusterConfig {
            budget,
            block_frames,
            crossfade_frames,
            planning: Planning::PerBlock,
            diffuse: DiffuseRule::Zero,
        }
    }

    /// 全局规划的配置，迭代轮数上限取 16。
    fn global(
        budget: usize,
        block_frames: u64,
        crossfade_frames: u64,
        penalty: f64,
    ) -> ClusterConfig {
        ClusterConfig {
            planning: Planning::Global {
                switch_penalty: penalty,
                iterations: 16,
            },
            ..config(budget, block_frames, crossfade_frames)
        }
    }

    fn object(id: u64, pcm: Vec<f32>, place: Position) -> SceneObject {
        SceneObject::new(ObjectId(id), pcm, PositionTimeline::fixed(place))
    }

    fn scene(frames: u64, objects: Vec<SceneObject>) -> Scene {
        Scene::new(48_000, frames, objects).expect("测试场景应合法")
    }

    /// 互不相关的噪声对象，各自静止在给定位置。
    fn placed(places: &[Position]) -> Scene {
        let noise =
            synth::coincident(SPEC, places.len(), position(0.0, 0.0, 0.0)).expect("场景应可生成");
        let objects = noise
            .objects()
            .iter()
            .zip(places)
            .map(|(source, place)| {
                SceneObject::new(
                    source.id(),
                    source.pcm().to_vec(),
                    PositionTimeline::fixed(*place),
                )
            })
            .collect();
        scene(SPEC.frames, objects)
    }

    fn output(result: &Clustering, id: u64) -> &SceneObject {
        result.scene.object(ObjectId(id)).expect("输出对象应存在")
    }

    fn slots_of(result: &Clustering, input: u64) -> Vec<u64> {
        result
            .membership
            .outputs_of(ObjectId(input))
            .expect("输入对象应有归属")
            .iter()
            .map(|id| id.0)
            .collect()
    }

    /// 全部输出的有效信号之和应等于全部输入的有效信号之和：求和与交叉淡化都不改变总混音。
    fn assert_mix_preserved(input: &Scene, result: &Clustering) {
        let total = |scene: &Scene| -> Vec<f64> {
            let mut sum = vec![0.0_f64; scene.frames() as usize];
            for object in scene.objects() {
                for (accumulated, sample) in sum.iter_mut().zip(object.pcm()) {
                    *accumulated += f64::from(*sample) * object.gain();
                }
            }
            sum
        };
        for (index, (before, after)) in total(input).iter().zip(total(&result.scene)).enumerate() {
            assert!(
                (before - after).abs() < 1e-5,
                "sample={index} before={before} after={after}"
            );
        }
    }

    #[test]
    fn scene_within_budget_passes_through_unchanged() {
        let input = synth::crossing(SPEC, position(-1.0, 1.0, 0.0), position(1.0, 1.0, 0.0))
            .expect("场景应可生成");
        for budget in [2, 5] {
            let result = cluster(&input, config(budget, BLOCK, 48)).expect("聚类应成功");
            assert_eq!(result.scene, input);
            assert_eq!(slots_of(&result, 0), [0]);
            assert_eq!(slots_of(&result, 1), [1]);
            let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
                .expect("指标应可计算");
            assert_eq!(error.energy_weighted_distance, 0.0);
        }
    }

    /// 给每个对象换上固定尺寸：第 `i` 个对象取 `extents[i % extents.len()]`。
    fn with_extents(scene: &Scene, extents: &[Extent]) -> Scene {
        let objects = scene
            .objects()
            .iter()
            .zip(extents.iter().cycle())
            .map(|(object, extent)| object.clone().with_extent(ExtentTimeline::fixed(*extent)))
            .collect();
        Scene::new(scene.sample_rate(), scene.frames(), objects).expect("场景应合法")
    }

    fn extent(x: f64, y: f64, z: f64) -> Extent {
        Extent::new(x, y, z).expect("测试尺寸应合法")
    }

    #[test]
    fn extent_survives_pass_through_and_identical_member_extents_stay_exact() {
        let wide = extent(0.5, 0.25, 0.0);
        let input = with_extents(
            &placed(&[
                position(-1.0, 0.0, 0.0),
                position(-0.9, 0.0, 0.0),
                position(1.0, 0.0, 0.0),
            ]),
            &[wide],
        );
        let energies = Energies::of(&input, BLOCK).expect("能量应可计算");
        for planning in [
            Planning::PerBlock,
            Planning::Global {
                switch_penalty: 2.0,
                iterations: 8,
            },
        ] {
            let within = ClusterConfig {
                planning,
                ..config(3, BLOCK, 48)
            };
            let result = cluster(&input, within).expect("聚类应成功");
            assert_eq!(result.scene, input);
            let planned = plan(&input.info(), &energies, within).expect("规划应成功");
            assert_eq!(*planned.output(), input.info());

            for budget in [1, 2] {
                let over = ClusterConfig {
                    planning,
                    ..config(budget, BLOCK, 48)
                };
                let result = cluster(&input, over).expect("聚类应成功");
                assert_eq!(result.scene.objects().len(), budget);
                // 成员尺寸都相同，输出原样带上它，没有舍入带来的事件；diffuse 都是 0，输出也是 0。
                for object in result.scene.objects() {
                    assert_eq!(*object.extent(), ExtentTimeline::fixed(wide));
                    assert_eq!(*object.diffuse(), DiffuseTimeline::default());
                }
            }
        }
    }

    #[test]
    fn point_members_give_point_outputs() {
        let input = placed(&[
            position(-1.0, 0.0, 0.0),
            position(0.0, 0.0, 0.0),
            position(1.0, 0.0, 0.0),
        ]);
        for config in plannings(1, BLOCK, 48) {
            let result = cluster(&input, config).expect("聚类应成功");
            for object in result.scene.objects() {
                assert_eq!(*object.extent(), ExtentTimeline::default());
            }
        }
    }

    #[test]
    fn empty_input_yields_an_empty_scene() {
        let input = scene(1_000, Vec::new());
        let result = cluster(&input, config(1, BLOCK, 0)).expect("聚类应成功");
        assert!(result.scene.objects().is_empty());
        assert!(result.membership.rows().is_empty());
        assert_eq!(result.scene.frames(), 1_000);
    }

    #[test]
    fn rejects_invalid_configuration() {
        let input = scene(8, Vec::new());
        assert_eq!(cluster(&input, config(0, 4, 0)), Err(Error::ZeroBudget));
        for block_frames in [0, 1] {
            assert_eq!(
                cluster(&input, config(1, block_frames, 0)),
                Err(Error::BlockTooShort { block_frames })
            );
        }
        assert_eq!(
            cluster(&input, config(1, 4, 5)),
            Err(Error::CrossfadeTooLong {
                crossfade_frames: 5,
                block_frames: 4,
            })
        );
        assert!(cluster(&input, config(1, 4, 4)).is_ok());
    }

    #[test]
    fn coincident_objects_collapse_into_one_output_in_place() {
        let place = position(0.25, 0.5, 0.0);
        let input = synth::coincident(SPEC, 3, place).expect("场景应可生成");
        let result = cluster(&input, config(1, BLOCK, 48)).expect("聚类应成功");

        assert_eq!(result.scene.objects().len(), 1);
        let merged = output(&result, 0);
        assert_eq!(merged.position(), &PositionTimeline::fixed(place));
        let mut expected = vec![0.0_f32; SPEC.frames as usize];
        for object in input.objects() {
            for (sum, sample) in expected.iter_mut().zip(object.pcm()) {
                *sum += *sample;
            }
        }
        assert_eq!(merged.pcm(), expected);

        assert_eq!(result.membership.block_count(), 100);
        assert_eq!(result.membership.switch_count(), 0);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert_eq!(error.energy_weighted_distance, 0.0);
    }

    #[test]
    fn separated_groups_keep_their_places() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(
            16,
            vec![
                object(10, vec![0.5; 16], left),
                object(11, vec![0.25; 16], left),
                object(12, vec![0.5; 16], right),
                object(13, vec![0.25; 16], right),
            ],
        );
        let result = cluster(&input, config(2, 4, 2)).expect("聚类应成功");

        assert_eq!(result.scene.objects().len(), 2);
        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(left)
        );
        assert_eq!(
            output(&result, 1).position(),
            &PositionTimeline::fixed(right)
        );
        assert_eq!(output(&result, 0).pcm(), [0.75; 16]);
        assert_eq!(output(&result, 1).pcm(), [0.75; 16]);
        assert_eq!(slots_of(&result, 10), [0; 4]);
        assert_eq!(slots_of(&result, 11), [0; 4]);
        assert_eq!(slots_of(&result, 12), [1; 4]);
        assert_eq!(slots_of(&result, 13), [1; 4]);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, 4)
            .expect("指标应可计算");
        assert_eq!(error.energy_weighted_distance, 0.0);
    }

    #[test]
    fn budget_bounds_the_output_count_and_error_shrinks_with_it() {
        // 三组紧邻的对象对。
        let input = placed(&[
            position(-1.0, 1.0, 0.0),
            position(-0.9, 1.0, 0.0),
            position(1.0, 1.0, 0.0),
            position(0.9, 1.0, 0.0),
            position(0.0, -1.0, 0.0),
            position(0.0, -0.9, 0.0),
        ]);
        let mut errors = Vec::new();
        for budget in 1..=6 {
            let result = cluster(&input, config(budget, BLOCK, 48)).expect("聚类应成功");
            assert_eq!(result.scene.objects().len(), budget);
            assert_eq!(result.membership.rows().len(), 6);
            assert_mix_preserved(&input, &result);
            let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
                .expect("指标应可计算");
            errors.push(error.energy_weighted_distance);
        }
        let [one, two, three, .., six] = errors.as_slice() else {
            panic!("应有六个结果");
        };
        assert!(*one > 0.9, "one={one}");
        assert!(two < one, "two={two}");
        // 预算为 3 时每对各成一簇，误差约为对内间距的一半。
        assert!(*three < 0.06, "three={three}");
        assert_eq!(*six, 0.0);
    }

    #[test]
    fn quiet_object_joins_the_nearest_loud_cluster() {
        let input = scene(
            8,
            vec![
                object(0, vec![1.0; 8], position(-1.0, 0.0, 0.0)),
                object(1, vec![1.0; 8], position(1.0, 0.0, 0.0)),
                object(2, vec![0.25; 8], position(-0.5, 0.0, 0.0)),
            ],
        );
        let result = cluster(&input, config(2, 4, 0)).expect("聚类应成功");

        assert_eq!(slots_of(&result, 0), [0, 0]);
        assert_eq!(slots_of(&result, 1), [1, 1]);
        assert_eq!(slots_of(&result, 2), [0, 0]);
        assert_eq!(output(&result, 0).pcm(), [1.25; 8]);
        assert_eq!(output(&result, 1).pcm(), [1.0; 8]);
        // 质心按能量加权：(4 × -1 + 0.25 × -0.5) / 4.25。
        let centroid = output(&result, 0).position().position_at(0);
        assert!((centroid.x() - (-4.125 / 4.25)).abs() < 1e-12);
        assert_eq!(
            output(&result, 1).position().position_at(0),
            position(1.0, 0.0, 0.0)
        );
    }

    #[test]
    fn silent_objects_do_not_take_a_slot_or_move_a_cluster() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(
            8,
            vec![
                object(0, vec![0.5; 8], left),
                object(1, vec![0.5; 8], right),
                object(2, vec![0.0; 8], position(0.0, 0.0, 1.0)),
            ],
        );
        let result = cluster(&input, config(2, 4, 0)).expect("聚类应成功");
        assert_eq!(result.scene.objects().len(), 2);
        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(left)
        );
        assert_eq!(
            output(&result, 1).position(),
            &PositionTimeline::fixed(right)
        );
        // 静音对象到两个代表等距，归入靠前的一个。
        assert_eq!(slots_of(&result, 2), [0, 0]);
        assert_eq!(output(&result, 0).pcm(), [0.5; 8]);
    }

    #[test]
    fn silent_scene_stays_silent_within_budget() {
        let input = synth::silent(
            SPEC,
            &[
                position(-1.0, 0.0, 0.0),
                position(1.0, 0.0, 0.0),
                position(0.0, 1.0, 0.0),
                position(0.0, -1.0, 0.0),
            ],
        )
        .expect("场景应可生成");
        let result = cluster(&input, config(2, BLOCK, 48)).expect("聚类应成功");

        assert_eq!(result.scene.objects().len(), 2);
        for object in result.scene.objects() {
            assert!(object.pcm().iter().all(|sample| *sample == 0.0));
            assert!(object.position().events().is_empty());
        }
        assert_eq!(result.membership.block_count(), 100);
        assert_eq!(result.membership.switch_count(), 0);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert_eq!(error.total_energy, 0.0);
    }

    #[test]
    fn crossing_objects_under_a_budget_of_one_sit_at_their_midpoint() {
        let input = synth::crossing(SPEC, position(-1.0, 1.0, 0.0), position(1.0, 1.0, 0.0))
            .expect("场景应可生成");
        let result = cluster(&input, config(1, BLOCK, 48)).expect("聚类应成功");

        assert_eq!(result.scene.objects().len(), 1);
        let merged = output(&result, 0);
        for sample in (0..SPEC.frames).step_by(1_000) {
            let place = merged.position().position_at(sample);
            // 两个对象能量接近，质心停在交叉点附近。
            assert!(place.x().abs() < 0.15, "sample={sample} x={}", place.x());
            assert_eq!(place.y(), 1.0);
        }
        assert_mix_preserved(&input, &result);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert!((error.energy_weighted_distance - 0.5).abs() < 0.02);
    }

    #[test]
    fn output_position_follows_the_moving_centroid_between_block_midpoints() {
        let travelling = SceneObject::new(
            ObjectId(0),
            vec![1.0; 16],
            PositionTimeline::new(
                position(-1.0, 0.0, 0.0),
                vec![PositionEvent {
                    sample: 0,
                    ramp_samples: 16,
                    target: position(1.0, 0.0, 0.0),
                }],
            )
            .expect("时间线应合法"),
        );
        let silent = object(1, vec![0.0; 16], position(0.0, 1.0, 0.0));
        let input = scene(16, vec![travelling, silent]);
        let result = cluster(&input, config(1, 4, 0)).expect("聚类应成功");

        // 块中点 2、6、10、14 处，输出位置等于唯一有声对象的位置。
        let track = output(&result, 0).position();
        for (sample, x) in [
            (0, -0.75),
            (2, -0.75),
            (4, -0.5),
            (6, -0.25),
            (8, 0.0),
            (10, 0.25),
            (14, 0.75),
            (15, 0.75),
        ] {
            assert_eq!(
                track.position_at(sample),
                position(x, 0.0, 0.0),
                "sample={sample}"
            );
        }
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, 4)
            .expect("指标应可计算");
        assert_eq!(error.energy_weighted_distance, 0.0);
    }

    #[test]
    fn slots_stay_put_when_the_loudness_ranking_flips() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let loud_then_quiet = vec![1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5];
        let quiet_then_loud = vec![0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let input = scene(
            8,
            vec![
                object(0, loud_then_quiet.clone(), left),
                object(1, loud_then_quiet, left),
                object(2, quiet_then_loud.clone(), right),
                object(3, quiet_then_loud, right),
            ],
        );
        let result = cluster(&input, config(2, 4, 2)).expect("聚类应成功");

        // 第二块先选出的代表在右侧，但槽位仍按位置对齐。
        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(left)
        );
        assert_eq!(
            output(&result, 1).position(),
            &PositionTimeline::fixed(right)
        );
        assert_eq!(result.membership.switch_count(), 0);
        assert_eq!(
            output(&result, 0).pcm(),
            [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    /// 两个静止的响对象之间有一个较轻的对象从左移到右，在第三块换簇。
    fn handover_scene() -> Scene {
        let wanderer = SceneObject::new(
            ObjectId(2),
            vec![0.25; 16],
            PositionTimeline::new(
                position(-0.8, 0.0, 0.0),
                vec![PositionEvent {
                    sample: 0,
                    ramp_samples: 16,
                    target: position(0.8, 0.0, 0.0),
                }],
            )
            .expect("时间线应合法"),
        );
        scene(
            16,
            vec![
                object(0, vec![1.0; 16], position(-1.0, 0.0, 0.0)),
                object(1, vec![1.0; 16], position(1.0, 0.0, 0.0)),
                wanderer,
            ],
        )
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "sample={index} actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn membership_switch_is_crossfaded_at_the_block_boundary() {
        let input = handover_scene();
        let result = cluster(&input, config(2, 4, 2)).expect("聚类应成功");

        assert_eq!(slots_of(&result, 0), [0, 0, 0, 0]);
        assert_eq!(slots_of(&result, 1), [1, 1, 1, 1]);
        assert_eq!(slots_of(&result, 2), [0, 0, 1, 1]);
        assert_eq!(result.membership.switch_count(), 1);

        // 第 8、9 个样本淡入增益为 1/3、2/3，淡出为其补数。
        let third = 0.25 / 3.0;
        let mut left = vec![1.25_f32; 8];
        left.extend([1.0 + 2.0 * third, 1.0 + third]);
        left.extend([1.0; 6]);
        let mut right = vec![1.0_f32; 8];
        right.extend([1.0 + third, 1.0 + 2.0 * third]);
        right.extend([1.25; 6]);
        assert_close(output(&result, 0).pcm(), &left);
        assert_close(output(&result, 1).pcm(), &right);
        assert_mix_preserved(&input, &result);
    }

    #[test]
    fn sounding_member_with_zero_planning_weight_is_crossfaded_when_it_switches() {
        let input = handover_scene();
        let raw = Energies::of(&input, 4).expect("能量应可计算");
        let mut weights = raw.rows().to_vec();
        weights.last_mut().expect("应有移动对象").fill(0.0);
        let energies = Energies::from_parts(4, input.frames(), raw.rows().to_vec(), weights);
        let pcm: Vec<&[f32]> = input.objects().iter().map(SceneObject::pcm).collect();
        for config in [config(2, 4, 3), global(2, 4, 3, 0.25)] {
            let planned = plan(&input.info(), &energies, config).expect("规划应成功");
            assert_eq!(
                planned.membership().outputs_of(ObjectId(2)),
                Some([ObjectId(0), ObjectId(0), ObjectId(1), ObjectId(1)].as_slice())
            );
            let mut left = [0.0; 16];
            let mut right = [0.0; 16];
            planned
                .renderer()
                .render(&pcm, &mut [&mut left, &mut right])
                .expect("渲染应成功");
            // 淡入增益为 1/4、1/2、3/4，淡出为其补数。
            assert_eq!(
                left.get(8..12),
                Some([1.1875, 1.125, 1.0625, 1.0].as_slice())
            );
            assert_eq!(
                right.get(8..12),
                Some([1.0625, 1.125, 1.1875, 1.25].as_slice())
            );
        }
    }

    #[test]
    fn silent_object_starts_in_its_current_slot_without_crossfade() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        for frames in [5, 8] {
            let mut pulse = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            pulse.truncate(frames);
            let input = scene(
                frames as u64,
                vec![
                    object(0, vec![0.25; frames], left),
                    object(1, pulse.clone(), right),
                    object(2, vec![0.0; frames], position(0.0, 0.0, 0.0)),
                ],
            );
            for crossfade in [0, 2, 4] {
                let result = cluster(&input, config(2, 4, crossfade)).expect("聚类应成功");
                assert_eq!(slots_of(&result, 1), [0, 1]);
                assert_eq!(output(&result, 0).pcm(), vec![0.25; frames]);
                assert_eq!(output(&result, 1).pcm(), pulse);
                assert_mix_preserved(&input, &result);
            }
        }
    }

    #[test]
    fn object_resumes_after_silence_in_its_current_slot_without_crossfade() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let pulse = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let input = scene(
            12,
            vec![
                object(0, vec![0.25; 12], left),
                object(1, pulse.clone(), right),
                object(2, vec![0.0; 12], position(0.0, 0.0, 0.0)),
            ],
        );
        for crossfade in [0, 2, 4] {
            let result = cluster(&input, config(2, 4, crossfade)).expect("聚类应成功");
            assert_eq!(slots_of(&result, 1), [0, 1, 0]);
            assert_eq!(output(&result, 0).pcm(), pulse);
            assert_eq!(output(&result, 1).pcm(), [0.25; 12]);
            assert_mix_preserved(&input, &result);
        }
    }

    #[test]
    fn zero_crossfade_switches_at_the_block_boundary() {
        let input = handover_scene();
        let result = cluster(&input, config(2, 4, 0)).expect("聚类应成功");
        let mut left = vec![1.25_f32; 8];
        left.extend([1.0; 8]);
        let mut right = vec![1.0_f32; 8];
        right.extend([1.25; 8]);
        assert_eq!(output(&result, 0).pcm(), left);
        assert_eq!(output(&result, 1).pcm(), right);
    }

    #[test]
    fn idle_slot_jumps_to_its_new_position_when_reused() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let top = position(0.0, 0.0, 1.0);
        let on = [0.5_f32; 4];
        let off = [0.0_f32; 4];
        let input = scene(
            12,
            vec![
                object(0, [on, on, on].concat(), left),
                object(1, [on, off, off].concat(), right),
                object(2, [off, off, on].concat(), top),
            ],
        );
        let result = cluster(&input, config(2, 4, 0)).expect("聚类应成功");

        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(left)
        );
        // 槽位 1 在第二块闲置，第三块在块起点直接跳到新位置。
        let reused = output(&result, 1).position();
        assert_eq!(reused.initial(), right);
        assert_eq!(
            reused.events(),
            [PositionEvent {
                sample: 8,
                ramp_samples: 0,
                target: top,
            }]
        );
        assert_eq!(reused.position_at(7), right);
        assert_eq!(reused.position_at(8), top);
        assert_eq!(slots_of(&result, 2), [0, 0, 1]);
        assert_eq!(output(&result, 1).pcm(), [on, off, on].concat());
    }

    #[test]
    fn zero_length_scene_over_budget_has_no_outputs() {
        let origin = position(0.0, 0.0, 0.0);
        let input = scene(
            0,
            vec![
                object(0, Vec::new(), origin),
                object(1, Vec::new(), origin),
                object(2, Vec::new(), origin),
            ],
        );
        let result = cluster(&input, config(1, 4, 0)).expect("聚类应成功");
        assert!(result.scene.objects().is_empty());
        assert_eq!(result.membership.rows().len(), 3);
        assert_eq!(result.membership.block_count(), 0);
    }

    #[test]
    fn clustering_is_deterministic() {
        let input = placed(&[
            position(-1.0, 1.0, 0.0),
            position(1.0, 1.0, 0.0),
            position(0.0, -1.0, 0.0),
            position(0.0, 0.0, 1.0),
        ]);
        let first = cluster(&input, config(2, BLOCK, 48)).expect("聚类应成功");
        let second = cluster(&input, config(2, BLOCK, 48)).expect("聚类应成功");
        assert_eq!(first, second);
    }

    #[test]
    fn rejects_invalid_global_planning() {
        let input = scene(8, Vec::new());
        for penalty in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                cluster(&input, global(1, 4, 0, penalty)),
                Err(Error::InvalidSwitchPenalty)
            );
        }
        let no_rounds = ClusterConfig {
            planning: Planning::Global {
                switch_penalty: 1.0,
                iterations: 0,
            },
            ..config(1, 4, 0)
        };
        assert_eq!(cluster(&input, no_rounds), Err(Error::ZeroIterations));
        assert!(cluster(&input, global(1, 4, 0, 0.0)).is_ok());
    }

    #[test]
    fn global_planning_passes_a_scene_within_budget_through() {
        let input = synth::crossing(SPEC, position(-1.0, 1.0, 0.0), position(1.0, 1.0, 0.0))
            .expect("场景应可生成");
        let result = cluster(&input, global(2, BLOCK, 48, 1.0)).expect("聚类应成功");
        assert_eq!(result.scene, input);
        assert_eq!(result.rounds, 0);

        let empty = scene(1_000, Vec::new());
        let result = cluster(&empty, global(1, BLOCK, 0, 1.0)).expect("聚类应成功");
        assert!(result.scene.objects().is_empty());
        assert!(result.membership.rows().is_empty());
    }

    #[test]
    fn global_planning_handles_a_zero_length_scene_over_budget() {
        let origin = position(0.0, 0.0, 0.0);
        let input = scene(
            0,
            vec![object(0, Vec::new(), origin), object(1, Vec::new(), origin)],
        );
        let result = cluster(&input, global(1, 4, 0, 1.0)).expect("聚类应成功");
        assert!(result.scene.objects().is_empty());
        assert_eq!(result.membership.rows().len(), 2);
        assert_eq!(result.membership.block_count(), 0);
    }

    #[test]
    fn global_planning_collapses_coincident_objects_in_place() {
        let place = position(0.25, 0.5, 0.0);
        let input = synth::coincident(SPEC, 3, place).expect("场景应可生成");
        let result = cluster(&input, global(1, BLOCK, 48, 1.0)).expect("聚类应成功");

        assert_eq!(result.scene.objects().len(), 1);
        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(place)
        );
        assert_eq!(result.membership.switch_count(), 0);
        assert!(result.rounds >= 1);
        assert_mix_preserved(&input, &result);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert_eq!(error.energy_weighted_distance, 0.0);
    }

    #[test]
    fn global_planning_keeps_separated_groups_in_place() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(
            16,
            vec![
                object(10, vec![0.5; 16], left),
                object(11, vec![0.25; 16], left),
                object(12, vec![0.5; 16], right),
                object(13, vec![0.25; 16], right),
            ],
        );
        let result = cluster(&input, global(2, 4, 2, 1.0)).expect("聚类应成功");

        assert_eq!(
            output(&result, 0).position(),
            &PositionTimeline::fixed(left)
        );
        assert_eq!(
            output(&result, 1).position(),
            &PositionTimeline::fixed(right)
        );
        assert_eq!(output(&result, 0).pcm(), [0.75; 16]);
        assert_eq!(output(&result, 1).pcm(), [0.75; 16]);
        assert_eq!(result.membership.switch_count(), 0);
    }

    #[test]
    fn global_planning_respects_the_budget_and_preserves_the_mix() {
        let input = placed(&[
            position(-1.0, 1.0, 0.0),
            position(-0.9, 1.0, 0.0),
            position(1.0, 1.0, 0.0),
            position(0.9, 1.0, 0.0),
            position(0.0, -1.0, 0.0),
            position(0.0, -0.9, 0.0),
        ]);
        for budget in 1..=5 {
            for penalty in [0.0, 1.0] {
                let result = cluster(&input, global(budget, BLOCK, 48, penalty)).expect("应成功");
                let outputs = result.scene.objects().len();
                assert!((1..=budget).contains(&outputs), "outputs={outputs}");
                assert_eq!(result.membership.rows().len(), 6);
                assert_mix_preserved(&input, &result);
                geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
                    .expect("成员关系应与输出场景一致");
            }
        }
    }

    #[test]
    fn global_planning_merges_crossing_and_moving_objects_under_a_budget_of_one() {
        let crossing = synth::crossing(SPEC, position(-1.0, 1.0, 0.0), position(1.0, 1.0, 0.0))
            .expect("场景应可生成");
        let result = cluster(&crossing, global(1, BLOCK, 48, 1.0)).expect("聚类应成功");
        assert_eq!(result.scene.objects().len(), 1);
        assert_eq!(result.membership.switch_count(), 0);
        assert_mix_preserved(&crossing, &result);

        // 一个移动对象加一个静音对象：输出跟随唯一有声的对象，误差只剩质心除法的舍入。
        let moving = synth::moving(SPEC, position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0))
            .expect("场景应可生成");
        let mut objects = moving.objects().to_vec();
        objects.push(object(
            9,
            vec![0.0; SPEC.frames as usize],
            position(0.0, 1.0, 0.0),
        ));
        let input = scene(SPEC.frames, objects);
        let result = cluster(&input, global(1, BLOCK, 48, 1.0)).expect("聚类应成功");
        assert_eq!(result.scene.objects().len(), 1);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert!(error.total_energy > 0.0);
        assert!(error.energy_weighted_distance < 1e-12);
    }

    #[test]
    fn global_planning_keeps_a_silent_scene_silent() {
        let input = synth::silent(
            SPEC,
            &[
                position(-1.0, 0.0, 0.0),
                position(1.0, 0.0, 0.0),
                position(0.0, 1.0, 0.0),
                position(0.0, -1.0, 0.0),
            ],
        )
        .expect("场景应可生成");
        let result = cluster(&input, global(2, BLOCK, 48, 1.0)).expect("聚类应成功");

        let outputs = result.scene.objects().len();
        assert!((1..=2).contains(&outputs), "outputs={outputs}");
        for object in result.scene.objects() {
            assert!(object.pcm().iter().all(|sample| *sample == 0.0));
        }
        assert_eq!(result.membership.switch_count(), 0);
        let error = geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
            .expect("指标应可计算");
        assert_eq!(error.total_energy, 0.0);
    }

    #[test]
    fn global_planning_places_a_silent_object_by_geometry() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(
            8,
            vec![
                object(0, vec![0.5; 8], left),
                object(1, vec![0.5; 8], right),
                object(2, vec![0.0; 8], position(0.9, 0.0, 0.0)),
            ],
        );
        let result = cluster(&input, global(2, 4, 0, 1.0)).expect("聚类应成功");
        assert_eq!(slots_of(&result, 0), [0, 0]);
        assert_eq!(slots_of(&result, 1), [1, 1]);
        // 静音对象的能量加权代价恒为零，按等权的几何距离归入右侧。
        assert_eq!(slots_of(&result, 2), [1, 1]);
        assert_eq!(
            output(&result, 1).position(),
            &PositionTimeline::fixed(right)
        );
    }

    #[test]
    fn global_planning_preserves_sounding_positions_around_silent_blocks() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        // 覆盖开头静音、中间静音、结尾静音，以及最后一块不足块长的情况。
        for frames in [13, 14, 16, 17, 20] {
            let mut left_pcm = vec![0.0; frames];
            left_pcm.iter_mut().skip(4).take(4).for_each(|s| *s = 0.5);
            let mut right_pcm = vec![0.0; frames];
            right_pcm.iter_mut().skip(12).take(4).for_each(|s| *s = 0.5);
            let input = scene(
                frames as u64,
                vec![
                    object(0, left_pcm, left),
                    object(1, right_pcm, right),
                    object(2, vec![0.0; frames], position(0.0, 0.0, 0.0)),
                ],
            );
            for penalty in [0.0, 4.0] {
                for crossfade in [0, 2, 4] {
                    let result =
                        cluster(&input, global(1, 4, crossfade, penalty)).expect("聚类应成功");
                    let track = output(&result, 0).position();
                    for sample in 4..8 {
                        assert_eq!(track.position_at(sample), left, "sample={sample}");
                    }
                    for sample in 12..input.frames().min(16) {
                        assert_eq!(track.position_at(sample), right, "sample={sample}");
                    }
                    assert_mix_preserved(&input, &result);
                }
            }
        }
    }

    #[test]
    fn global_planning_retains_silent_slots_without_displacing_an_onset() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let on = [0.5_f32; 4];
        let off = [0.0_f32; 4];
        let input = scene(
            12,
            vec![
                object(0, vec![0.0; 12], left),
                object(1, [off, on, on].concat(), right),
                object(2, vec![0.0; 12], position(0.5, 0.0, 0.0)),
            ],
        );
        for crossfade in [0, 2, 4] {
            let result = cluster(&input, global(2, 4, crossfade, 0.0)).expect("聚类应成功");
            // 槽位 0 只在首块承载静音成员，仍须存在以保持成员关系有效。
            assert_eq!(result.scene.objects().len(), 2);
            assert_eq!(output(&result, 0).pcm(), [0.0; 12]);
            for id in result.membership.rows().iter().flat_map(|row| &row.outputs) {
                assert!(result.scene.object(*id).is_some());
            }
            let track = output(&result, 1).position();
            for sample in 4..12 {
                assert_eq!(track.position_at(sample), right, "sample={sample}");
            }
            assert_mix_preserved(&input, &result);
        }
    }

    /// 两个静止的响对象之间有一个较轻的对象从左移到右，共 16 块；它在第 4 块（下标 3）静音。
    fn gapped_handover_scene() -> Scene {
        let mut pcm = vec![0.25_f32; 64];
        for sample in pcm.iter_mut().skip(12).take(4) {
            *sample = 0.0;
        }
        let wanderer = SceneObject::new(
            ObjectId(2),
            pcm,
            PositionTimeline::new(
                position(-0.8, 0.0, 0.0),
                vec![PositionEvent {
                    sample: 0,
                    ramp_samples: 64,
                    target: position(0.8, 0.0, 0.0),
                }],
            )
            .expect("时间线应合法"),
        );
        scene(
            64,
            vec![
                object(0, vec![1.0; 64], position(-1.0, 0.0, 0.0)),
                object(1, vec![1.0; 64], position(1.0, 0.0, 0.0)),
                wanderer,
            ],
        )
    }

    #[test]
    fn global_planning_moves_a_switch_into_silence() {
        let input = gapped_handover_scene();

        // 逐块规划在对象越过中线时换簇，此时它正在发声。
        let per_block = cluster(&input, config(2, 4, 2)).expect("聚类应成功");
        assert_eq!(slots_of(&per_block, 2), [[0; 8], [1; 8]].concat());

        // 全局规划把换簇提前到静音之后：静音边界上换簇没有代价，也不需要交叉淡化。
        let result = cluster(&input, global(2, 4, 2, 4.0)).expect("聚类应成功");
        assert_eq!(slots_of(&result, 0), [0; 16]);
        assert_eq!(slots_of(&result, 1), [1; 16]);
        assert_eq!(slots_of(&result, 2), [[0; 4].as_slice(), &[1; 12]].concat());
        assert_eq!(result.membership.switch_count(), 1);
        let left = [[1.25_f32; 12].as_slice(), &[1.0; 52]].concat();
        let right = [[1.0_f32; 16].as_slice(), &[1.25; 48]].concat();
        assert_eq!(output(&result, 0).pcm(), left);
        assert_eq!(output(&result, 1).pcm(), right);
        assert_mix_preserved(&input, &result);
    }

    #[test]
    fn global_planning_is_deterministic() {
        let input = gapped_handover_scene();
        let first = cluster(&input, global(2, 4, 2, 0.5)).expect("聚类应成功");
        let second = cluster(&input, global(2, 4, 2, 0.5)).expect("聚类应成功");
        assert_eq!(first, second);
    }

    /// 十二个时断时续的对象沿不同路径移动，共 40 个分析块；段长与块长不对齐，短于、长于一块的静音都有。
    fn gated_scene() -> Scene {
        let spec = SynthSpec {
            frames: 9_600,
            ..SPEC
        };
        let paths: Vec<(Position, Position)> = (0..12_u32)
            .map(|index| {
                let grid = |step: u32| f64::from(index.saturating_mul(step) % 21) / 10.0 - 1.0;
                (
                    position(grid(5), grid(11), 0.0),
                    position(grid(8), grid(13), 0.0),
                )
            })
            .collect();
        let gating = Gating {
            min_sounding_frames: 100,
            max_sounding_frames: 900,
            min_silent_frames: 100,
            max_silent_frames: 900,
        };
        synth::intermittent(spec, &paths, gating).expect("场景应可生成")
    }

    const GATED_BLOCK: u64 = 240;

    /// 输出对象在每个有声块中点的位置应等于它有声成员的能量加权质心。上一块没有有声成员时，
    /// 它从块起点起就在该位置；下一块没有有声成员时，它保持该位置到块末尾。
    fn assert_positions_follow_sounding_members(input: &Scene, result: &Clustering) {
        let block = result.membership.block_frames();
        let bounds = |index: u64| {
            let start = index.saturating_mul(block);
            let end = start.saturating_add(block).min(input.frames());
            (
                start,
                end,
                start.saturating_add(end.saturating_sub(start) / 2),
            )
        };
        // 每块每个输出对象：有声成员的加权坐标和与总权重。
        let mut sums: BTreeMap<(u64, ObjectId), [f64; 4]> = BTreeMap::new();
        for row in result.membership.rows() {
            let object = input.object(row.input).expect("输入对象应存在");
            let chunks = object.pcm().chunks(block as usize);
            for ((index, chunk), owner) in (0_u64..).zip(chunks).zip(&row.outputs) {
                let energy = object.energy(chunk).expect("测试能量应有限");
                if energy > 0.0 {
                    let (_, _, middle) = bounds(index);
                    let place = object.position().position_at(middle);
                    let [x, y, z, weight] = sums.entry((index, *owner)).or_insert([0.0; 4]);
                    *x += energy * place.x();
                    *y += energy * place.y();
                    *z += energy * place.z();
                    *weight += energy;
                }
            }
        }
        assert!(!sums.is_empty(), "场景应有有声块");
        for ((index, owner), [x, y, z, weight]) in &sums {
            let (start, end, middle) = bounds(*index);
            let centroid = position(
                (x / weight).clamp(-1.0, 1.0),
                (y / weight).clamp(-1.0, 1.0),
                (z / weight).clamp(-1.0, 1.0),
            );
            let track = output(result, owner.0).position();
            let check = |sample: u64, what: &str| {
                let distance = track.position_at(sample).distance(centroid);
                assert!(
                    distance < 1e-9,
                    "block={index} output={} {what} sample={sample} distance={distance}",
                    owner.0
                );
            };
            check(middle, "middle");
            let sounding =
                |index: Option<u64>| index.is_some_and(|index| sums.contains_key(&(index, *owner)));
            if !sounding(index.checked_sub(1)) {
                check(start, "onset");
            }
            if !sounding(index.checked_add(1)) {
                check(end.saturating_sub(1), "tail");
            }
        }
    }

    /// 输出对象在每个有声块中点的某项属性应等于它有声成员该属性的能量加权平均，成员取值相同时等于该值。
    /// 起音和尾部的保持规则与位置相同，见 [`assert_positions_follow_sounding_members`]。
    /// `of` 给出对象在某个采样位置上该属性的各分量。
    fn assert_blend_follows_sounding_members<const N: usize>(
        input: &Scene,
        result: &Clustering,
        name: &str,
        of: impl Fn(&SceneObject, u64) -> [f64; N],
    ) {
        let block = result.membership.block_frames();
        let bounds = |index: u64| {
            let start = index.saturating_mul(block);
            let end = start.saturating_add(block).min(input.frames());
            (
                start,
                end,
                start.saturating_add(end.saturating_sub(start) / 2),
            )
        };
        // 每块每个输出对象：有声成员的加权分量和、总权重，以及成员取值是否全部相同。
        type Blend<const N: usize> = ([f64; N], f64, Option<[f64; N]>, bool);
        let mut sums: BTreeMap<(u64, ObjectId), Blend<N>> = BTreeMap::new();
        for row in result.membership.rows() {
            let object = input.object(row.input).expect("输入对象应存在");
            let chunks = object.pcm().chunks(block as usize);
            for ((index, chunk), owner) in (0_u64..).zip(chunks).zip(&row.outputs) {
                let energy = object.energy(chunk).expect("测试能量应有限");
                if energy > 0.0 {
                    let (_, _, middle) = bounds(index);
                    let value = of(object, middle);
                    let (parts, weight, first, uniform) = sums
                        .entry((index, *owner))
                        .or_insert(([0.0; N], 0.0, None, true));
                    *uniform &= first.is_none_or(|first| first == value);
                    *first = first.or(Some(value));
                    for (sum, part) in parts.iter_mut().zip(value) {
                        *sum += energy * part;
                    }
                    *weight += energy;
                }
            }
        }
        assert!(!sums.is_empty(), "场景应有有声块");
        for ((index, owner), (parts, weight, first, uniform)) in &sums {
            let (start, end, middle) = bounds(*index);
            let expected = match first {
                Some(value) if *uniform => *value,
                _ => parts.map(|sum| (sum / weight).clamp(0.0, 1.0)),
            };
            let track = output(result, owner.0);
            let check = |sample: u64, what: &str| {
                let actual = of(track, sample);
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(actual, expected)| (actual - expected).abs() < 1e-9),
                    "{name} block={index} output={} {what} sample={sample} actual={actual:?} expected={expected:?}",
                    owner.0
                );
            };
            check(middle, "middle");
            let sounding =
                |index: Option<u64>| index.is_some_and(|index| sums.contains_key(&(index, *owner)));
            if !sounding(index.checked_sub(1)) {
                check(start, "onset");
            }
            if !sounding(index.checked_add(1)) {
                check(end.saturating_sub(1), "tail");
            }
        }
    }

    /// 尺寸按 [`assert_blend_follows_sounding_members`] 跟随有声成员；diffuse 按 `rule`：
    /// [`DiffuseRule::Zero`] 时输出全程为 0，[`DiffuseRule::Blend`] 时与尺寸一样跟随有声成员。
    fn assert_attributes_follow_sounding_members(
        input: &Scene,
        result: &Clustering,
        rule: DiffuseRule,
    ) {
        assert_blend_follows_sounding_members(input, result, "extent", |object, sample| {
            let extent = object.extent().at(sample);
            [extent.x(), extent.y(), extent.z()]
        });
        match rule {
            DiffuseRule::Zero | DiffuseRule::NativeBases => {
                for object in result.scene.objects() {
                    assert_eq!(*object.diffuse(), DiffuseTimeline::default());
                }
            }
            DiffuseRule::Blend => {
                assert_blend_follows_sounding_members(
                    input,
                    result,
                    "diffuse",
                    |object, sample| [object.diffuse().at(sample).value()],
                );
            }
        }
    }

    /// 给每个对象换上固定的尺寸和 diffuse，两者按不同的周期轮换，组合出各种取值。
    fn with_attributes(scene: &Scene) -> Scene {
        let diffuses = [0.0, 1.0, 0.5].map(|value| Diffuse::new(value).expect("diffuse 应合法"));
        let objects = scene
            .objects()
            .iter()
            .zip(sizes().iter().cycle())
            .zip(diffuses.iter().cycle())
            .map(|((object, extent), diffuse)| {
                object
                    .clone()
                    .with_extent(ExtentTimeline::fixed(*extent))
                    .with_diffuse(DiffuseTimeline::fixed(*diffuse))
            })
            .collect();
        Scene::new(scene.sample_rate(), scene.frames(), objects).expect("场景应合法")
    }

    /// 合成场景用的几种尺寸，含点声源和三轴不同的尺寸。
    fn sizes() -> [Extent; 4] {
        [
            Extent::POINT,
            extent(0.25, 0.25, 0.25),
            extent(1.0, 0.5, 0.0),
            extent(0.75, 0.75, 0.75),
        ]
    }

    /// 两种规划在不同惩罚下的配置，每种都配上两种 diffuse 规则。
    fn plannings(budget: usize, block_frames: u64, crossfade_frames: u64) -> Vec<ClusterConfig> {
        let mut configs = vec![config(budget, block_frames, crossfade_frames)];
        for penalty in [0.0, 0.5, 4.0, 32.0] {
            configs.push(global(budget, block_frames, crossfade_frames, penalty));
        }
        configs
            .into_iter()
            .flat_map(|config| {
                [DiffuseRule::Zero, DiffuseRule::Blend]
                    .map(|diffuse| ClusterConfig { diffuse, ..config })
            })
            .collect()
    }

    #[test]
    fn intermittent_scene_keeps_the_rendering_invariants() {
        let input = with_attributes(&gated_scene());
        for budget in [1, 3, 5] {
            for crossfade in [0, 48, GATED_BLOCK] {
                for config in plannings(budget, GATED_BLOCK, crossfade) {
                    let result = cluster(&input, config).expect("聚类应成功");
                    let outputs = result.scene.objects().len();
                    assert!((1..=budget).contains(&outputs), "{config:?}");
                    assert_eq!(result.membership.block_count(), 40);
                    assert_mix_preserved(&input, &result);
                    assert_positions_follow_sounding_members(&input, &result);
                    assert_attributes_follow_sounding_members(&input, &result, config.diffuse);
                    // 成员关系引用的输出对象都存在。
                    geometric_spatial_error(&input, &result.scene, &result.membership, GATED_BLOCK)
                        .expect("成员关系应与输出场景一致");
                }
            }
        }
    }

    #[test]
    fn continuous_scenes_keep_the_position_invariant() {
        let input = with_attributes(&placed(&[
            position(-1.0, 1.0, 0.0),
            position(-0.9, 1.0, 0.0),
            position(1.0, 1.0, 0.0),
            position(0.9, 1.0, 0.0),
            position(0.0, -1.0, 0.0),
        ]));
        for config in plannings(2, BLOCK, 48) {
            let result = cluster(&input, config).expect("聚类应成功");
            assert_positions_follow_sounding_members(&input, &result);
            assert_attributes_follow_sounding_members(&input, &result, config.diffuse);
        }
        for config in plannings(2, 4, 2) {
            let result = cluster(&gapped_handover_scene(), config).expect("聚类应成功");
            assert_positions_follow_sounding_members(&gapped_handover_scene(), &result);
        }
    }

    #[test]
    fn a_large_penalty_moves_switches_out_of_sounding_blocks() {
        // 针对这一固定输入的回归断言，不是由构造保证的性质。
        let input = gated_scene();
        let sounding = |config: ClusterConfig| {
            let result = cluster(&input, config).expect("聚类应成功");
            switch_activity(&input, &result.membership)
                .expect("统计应成功")
                .sounding_switches
        };
        let per_block = sounding(config(4, GATED_BLOCK, 48));
        let gentle = sounding(global(4, GATED_BLOCK, 48, 0.5));
        let strict = sounding(global(4, GATED_BLOCK, 48, 32.0));
        assert!(per_block > 0, "per_block={per_block}");
        assert!(gentle < per_block, "gentle={gentle} per_block={per_block}");
        assert!(strict < gentle, "strict={strict} gentle={gentle}");
    }

    /// 把每个对象的增益乘进 PCM，得到增益为 1 的等价场景。
    fn baked(input: &Scene) -> Scene {
        let objects = input
            .objects()
            .iter()
            .map(|object| {
                let pcm = object
                    .pcm()
                    .iter()
                    .map(|sample| (f64::from(*sample) * object.gain()) as f32)
                    .collect();
                SceneObject::new(object.id(), pcm, object.position().clone())
            })
            .collect();
        scene(input.frames(), objects)
    }

    /// 时断时续的场景，各对象带不同的增益；增益都是 2 的幂或零，乘法没有舍入。
    fn gained_scene() -> Scene {
        let gains = [0.5, 1.0, 2.0, 4.0, 0.25, 0.0];
        let objects = gated_scene()
            .objects()
            .iter()
            .zip(gains.iter().cycle())
            .map(|(object, gain)| object.clone().with_gain(*gain))
            .collect();
        scene(9_600, objects)
    }

    #[test]
    fn object_gain_is_equivalent_to_scaling_the_pcm() {
        let scaled = gained_scene();
        let plain = baked(&scaled);
        assert_ne!(scaled, plain);
        for budget in [1, 4] {
            for config in plannings(budget, GATED_BLOCK, 48) {
                let result = cluster(&scaled, config).expect("聚类应成功");
                assert_eq!(result, cluster(&plain, config).expect("聚类应成功"));
                // 增益已经乘进求和，输出对象的增益为 1。
                assert!(result.scene.objects().iter().all(|o| o.gain() == 1.0));
                assert_mix_preserved(&scaled, &result);
                assert_positions_follow_sounding_members(&scaled, &result);
            }
        }
        // 增益确实改变了结果：与忽略增益的场景相比，输出不同。
        let ignored = scene(
            9_600,
            scaled
                .objects()
                .iter()
                .map(|object| object.clone().with_gain(1.0))
                .collect(),
        );
        assert_ne!(
            cluster(&scaled, config(4, GATED_BLOCK, 48)).expect("聚类应成功"),
            cluster(&ignored, config(4, GATED_BLOCK, 48)).expect("聚类应成功")
        );
    }

    #[test]
    fn pass_through_keeps_object_gains() {
        let input = gained_scene();
        for config in plannings(12, GATED_BLOCK, 48) {
            let result = cluster(&input, config).expect("聚类应成功");
            assert_eq!(result.scene, input);
        }
    }

    #[test]
    fn gain_outside_f32_range_can_produce_finite_pcm() {
        for (pcm, gain) in [(1e-40_f32, 1e40), (1e38_f32, 1e-46), (0.0, f64::MAX)] {
            let input = scene(
                4,
                vec![
                    SceneObject::new(
                        ObjectId(0),
                        vec![pcm; 4],
                        PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
                    )
                    .with_gain(gain),
                    SceneObject::new(
                        ObjectId(1),
                        vec![0.0; 4],
                        PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
                    ),
                ],
            );
            let expected = (f64::from(pcm) * gain) as f32;
            for config in plannings(1, 2, 0) {
                let result = cluster(&input, config).expect("有效信号可由 f32 表示");
                assert_eq!(output(&result, 0).pcm(), [expected; 4]);
            }
        }
    }

    #[test]
    fn unrepresentable_energy_and_output_samples_return_structured_errors() {
        let object = |id, gain| {
            SceneObject::new(
                ObjectId(id),
                vec![1.0; 2],
                PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
            )
            .with_gain(gain)
        };
        for config in plannings(1, 2, 0) {
            assert_eq!(
                cluster(&scene(2, vec![object(0, f64::MAX), object(1, 0.0)]), config),
                Err(Error::EnergyOverflow {
                    object: ObjectId(0)
                })
            );
            assert_eq!(
                cluster(&scene(2, vec![object(0, 7e153), object(1, 7e153)]), config),
                Err(Error::EnergyOverflow {
                    object: ObjectId(1)
                })
            );
            // 能量有限，但求和后的输出样本无法由 f32 表示。
            assert_eq!(
                cluster(&scene(2, vec![object(0, 1e40), object(1, 0.0)]), config),
                Err(Error::NonFiniteSample {
                    object: ObjectId(0),
                    sample: 0
                })
            );
        }
    }

    /// 以给定片段长度做两遍流式处理，返回输出场景。
    fn streamed(
        input: &Scene,
        config: ClusterConfig,
        weighting: Weighting,
        chunk: usize,
    ) -> (Scene, ClusterPlan) {
        streamed_with_transition(input, config, weighting, chunk, SoftTransition::Block)
    }

    fn streamed_with_transition(
        input: &Scene,
        config: ClusterConfig,
        weighting: Weighting,
        chunk: usize,
        transition: SoftTransition,
    ) -> (Scene, ClusterPlan) {
        let info = input.info();
        let frames = usize::try_from(input.frames()).expect("测试长度可寻址");
        let slices = |start: usize, end: usize| -> Vec<&[f32]> {
            input
                .objects()
                .iter()
                .map(|object| object.pcm().get(start..end).expect("范围合法"))
                .collect()
        };
        let mut meter = EnergyMeter::with_weighting(&info, config.block_frames, weighting)
            .expect("分析参数应合法");
        let mut start = 0;
        while start < frames {
            let end = start.saturating_add(chunk).min(frames);
            meter.push(&slices(start, end)).expect("片段合法");
            start = end;
        }
        let energies = meter.finish().expect("长度完整");
        let plan = plan_with_transition(&info, &energies, config, transition).expect("规划应成功");
        let count = plan.output().objects().len();
        let mut outputs = vec![Vec::with_capacity(frames); count];
        let mut renderer = plan.renderer();
        let mut buffers = vec![vec![0.0_f32; chunk]; count];
        let mut start = 0;
        while start < frames {
            let end = start.saturating_add(chunk).min(frames);
            let length = end.saturating_sub(start);
            let mut targets: Vec<&mut [f32]> = buffers
                .iter_mut()
                .map(|buffer| buffer.get_mut(..length).expect("缓冲足够"))
                .collect();
            renderer
                .render(&slices(start, end), &mut targets)
                .expect("渲染应成功");
            for (output, buffer) in outputs.iter_mut().zip(&buffers) {
                output.extend_from_slice(buffer.get(..length).expect("缓冲足够"));
            }
            start = end;
        }
        assert_eq!(renderer.position(), input.frames());
        let scene = Scene::from_parts(plan.output().clone(), outputs).expect("输出场景应合法");
        (scene, plan)
    }

    #[test]
    fn streaming_in_any_chunks_matches_whole_scene_clustering_bit_for_bit() {
        let input = gated_scene();
        for weighting in [
            Weighting::Energy,
            Weighting::PerceptualBroadband(crate::weighting::Broadband::CANDIDATE),
        ] {
            for config in plannings(4, GATED_BLOCK, 24) {
                let whole = cluster_with(&input, config, weighting).expect("聚类应成功");
                for chunk in [1_usize, 23, 239, 240, 241, 1_000, 9_600] {
                    let (scene, plan) = streamed(&input, config, weighting, chunk);
                    assert_eq!(scene, whole.scene, "weighting={weighting} chunk={chunk}");
                    for (actual, expected) in scene.objects().iter().zip(whole.scene.objects()) {
                        assert!(
                            actual
                                .pcm()
                                .iter()
                                .zip(expected.pcm())
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "weighting={weighting} chunk={chunk} object={:?}",
                            actual.id()
                        );
                    }
                    assert_eq!(*plan.membership(), whole.membership);
                    assert_eq!(plan.rounds(), whole.rounds);
                }
            }
        }
        // 预算内原样通过，输出就是输入。
        let config = config(input.objects().len(), GATED_BLOCK, 24);
        let (scene, plan) = streamed(&input, config, Weighting::Energy, 333);
        assert_eq!(scene, input);
        assert_eq!(plan.rounds(), 0);
    }

    #[test]
    fn streaming_rejects_mismatched_energies_and_chunks() {
        let input = gated_scene();
        let info = input.info();
        let energies = Energies::of(&input, GATED_BLOCK).expect("能量应可计算");
        let wrong = config(4, GATED_BLOCK * 2, 0);
        assert_eq!(
            plan(&info, &energies, wrong),
            Err(Error::BlockLengthMismatch {
                expected: GATED_BLOCK * 2,
                actual: GATED_BLOCK
            })
        );
        assert_eq!(
            plan(&info, &energies, config(0, GATED_BLOCK, 0)),
            Err(Error::ZeroBudget)
        );
        let plan = plan(&info, &energies, config(4, GATED_BLOCK, 24)).expect("规划应成功");
        let zeros = vec![0.0_f32; 8];
        let mut out = vec![vec![0.0_f32; 8]; plan.output().objects().len()];
        let mut renderer = plan.renderer();
        let inputs: Vec<&[f32]> = (0..input.objects().len())
            .map(|_| zeros.as_slice())
            .collect();
        let fewer = inputs.get(1..).expect("应有对象");
        let mut targets: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(
            renderer.render(fewer, &mut targets),
            Err(Error::ChannelCountMismatch {
                expected: input.objects().len(),
                actual: input.objects().len().saturating_sub(1)
            })
        );
        let mut short = [0.0_f32; 7];
        if let Some(first) = targets.first_mut() {
            *first = &mut short;
        }
        assert_eq!(
            renderer.render(&inputs, &mut targets),
            Err(Error::ChunkLengthMismatch {
                expected: 8,
                actual: 7
            })
        );
        let long = vec![0.0_f32; 9_601];
        let longer: Vec<&[f32]> = (0..input.objects().len())
            .map(|_| long.as_slice())
            .collect();
        let mut buffers = vec![vec![0.0_f32; 9_601]; plan.output().objects().len()];
        let mut targets: Vec<&mut [f32]> = buffers.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(
            renderer.render(&longer, &mut targets),
            Err(Error::StreamLengthMismatch {
                expected: 9_600,
                actual: 9_601
            })
        );
        assert_eq!(renderer.position(), 0);
    }

    /// 不滤波、不平滑，只做幂律压缩的感知权重。
    fn power_law(exponent: f64) -> Weighting {
        Weighting::PerceptualBroadband(crate::weighting::Broadband {
            prefilter: None,
            exponent,
            attack_ms: 0.0,
            release_ms: 0.0,
        })
    }

    /// 幅度恒定、位置固定的对象；有效能量之比就是幅度平方之比。
    fn constant(places: &[(f64, f32)], frames: u64) -> Scene {
        let length = usize::try_from(frames).expect("长度可表示");
        let objects = places
            .iter()
            .zip(0_u64..)
            .map(|((x, amplitude), id)| {
                SceneObject::new(
                    ObjectId(id),
                    vec![*amplitude; length],
                    PositionTimeline::fixed(position(*x, 0.0, 0.0)),
                )
            })
            .collect();
        scene(frames, objects)
    }

    #[test]
    fn power_law_moves_the_merged_centroid_towards_the_quiet_object() {
        // 相差 20 dB 的两个静止对象并成一个：轻对象在质心里的占比由 1/101 变为 1/(1 + 100^0.3)。
        let input = constant(&[(-1.0, 0.5), (1.0, 0.05)], 4_800);
        for (exponent, share) in [(1.0, 1.0 / 101.0), (0.3, 1.0 / (1.0 + 100.0_f64.powf(0.3)))] {
            for planning in [Planning::PerBlock, global(1, BLOCK, 48, 2.0).planning] {
                let config = ClusterConfig {
                    planning,
                    ..config(1, 480, 48)
                };
                let result = cluster_with(&input, config, power_law(exponent)).expect("聚类应成功");
                let x = output(&result, 0).position().initial().x();
                let expected = -1.0 + 2.0 * share;
                assert!(
                    (x - expected).abs() < 1e-6,
                    "γ={exponent} x={x} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn design_document_example_of_three_merged_objects() {
        // 设计文档 4.2 节：x = (-1, 0, 1)，能量比 4:10:1，固定并成一个簇。
        let amplitude = |energy: f64| (0.01 * energy).sqrt() as f32;
        let input = constant(
            &[
                (-1.0, amplitude(4.0)),
                (0.0, amplitude(10.0)),
                (1.0, amplitude(1.0)),
            ],
            4_800,
        );
        for (exponent, centroid, distance) in [(1.0, -0.2, 0.426_667), (0.3, -0.114_325, 0.386_685)]
        {
            let result =
                cluster_with(&input, config(1, 480, 48), power_law(exponent)).expect("聚类应成功");
            let x = output(&result, 0).position().initial().x();
            assert!((x - centroid).abs() < 1e-5, "γ={exponent} x={x}");
            // 几何空间误差仍按原始能量加权。
            let error = geometric_spatial_error(&input, &result.scene, &result.membership, 480)
                .expect("指标应可计算");
            assert!(
                (error.energy_weighted_distance - distance).abs() < 1e-5,
                "γ={exponent} distance={}",
                error.energy_weighted_distance
            );
        }
    }

    #[test]
    fn zero_planning_weight_falls_back_to_raw_energy_while_sounding() {
        // 第 3 块的规划权重全为零，但两个对象都有声。这一块里后一个对象更响：按原始能量加权的质心在
        // x = (-0.25 + 1) / 1.25 = 0.6；不加权的平均是 0，保持上一块的位置则是 -0.6。
        let mut louder = vec![0.25_f32; 2_400];
        if let Some(block) = louder.get_mut(1_440..1_920) {
            block.fill(1.0);
        }
        let input = scene(
            2_400,
            vec![
                SceneObject::new(
                    ObjectId(0),
                    vec![0.5; 2_400],
                    PositionTimeline::fixed(position(-1.0, 0.0, 0.0)),
                ),
                SceneObject::new(
                    ObjectId(1),
                    louder,
                    PositionTimeline::fixed(position(1.0, 0.0, 0.0)),
                ),
            ],
        );
        let raw = Energies::of(&input, 480).expect("能量应可计算");
        let mut weights = raw.rows().to_vec();
        for row in &mut weights {
            if let Some(weight) = row.get_mut(3) {
                *weight = 0.0;
            }
        }
        let energies = Energies::from_parts(480, 2_400, raw.rows().to_vec(), weights);
        for planning in [Planning::PerBlock, global(1, 480, 48, 2.0).planning] {
            let config = ClusterConfig {
                planning,
                ..config(1, 480, 48)
            };
            let planned = plan(&input.info(), &energies, config).expect("规划应成功");
            let track = planned
                .output()
                .objects()
                .first()
                .expect("应有输出对象")
                .position();
            let x = track.position_at(1_680).x();
            assert!((x - 0.6).abs() < 1e-9, "{planning:?} x={x}");
            // 其余块的质心在 x = (-0.25 + 0.0625) / 0.3125 = -0.6。
            let x = track.position_at(1_200).x();
            assert!((x + 0.6).abs() < 1e-9, "{planning:?} x={x}");
        }
    }

    #[test]
    fn perceptual_weighting_is_checked_even_within_budget() {
        let input = constant(&[(0.0, 0.5)], 480);
        let invalid = power_law(0.0);
        assert_eq!(
            cluster_with(&input, config(4, 240, 0), invalid).err(),
            Some(Error::InvalidWeighting)
        );
    }

    /// 固定簇平移的配置。
    fn panned(
        budget: usize,
        block_frames: u64,
        crossfade_frames: u64,
        neighbours: usize,
        rolloff: f64,
        law: f64,
    ) -> ClusterConfig {
        ClusterConfig {
            planning: Planning::Panned {
                sharing: Sharing::Distance {
                    neighbours,
                    rolloff,
                    law,
                },
            },
            ..config(budget, block_frames, crossfade_frames)
        }
    }

    #[test]
    fn panned_planning_streams_bit_for_bit_with_fixed_positions() {
        let input = with_attributes(&gated_scene());
        for (neighbours, rolloff, law) in [(1, 1.0, 1.0), (2, 1.0, 2.0), (3, 2.0, 1.0)] {
            for diffuse in [DiffuseRule::Zero, DiffuseRule::Blend] {
                let config = ClusterConfig {
                    diffuse,
                    ..panned(4, GATED_BLOCK, 24, neighbours, rolloff, law)
                };
                let whole = cluster(&input, config).expect("聚类应成功");
                let outputs = whole.scene.objects().len();
                assert!((1..=4).contains(&outputs), "{config:?}");
                for object in whole.scene.objects() {
                    assert!(object.position().is_constant(), "{config:?}");
                }
                geometric_spatial_error(&input, &whole.scene, &whole.membership, GATED_BLOCK)
                    .expect("成员关系应与输出场景一致");
                for chunk in [1_usize, 239, 241, 9_600] {
                    let (scene, plan) = streamed(&input, config, Weighting::Energy, chunk);
                    assert_eq!(scene, whole.scene, "chunk={chunk} {config:?}");
                    assert_eq!(*plan.membership(), whole.membership);
                }
            }
        }
    }

    #[test]
    fn fixed_cluster_centroid_survives_weights_whose_sum_exceeds_f64() {
        let place = position(0.25, 0.0, 0.0);
        let input = scene(
            4,
            vec![
                object(0, vec![1.0, 1.0, 0.0, 0.0], place).with_gain(8e153),
                object(1, vec![0.0, 0.0, 1.0, 1.0], place).with_gain(8e153),
            ],
        );
        let energies = Energies::of(&input, 2).expect("各块能量有限");
        let planned =
            plan(&input.info(), &energies, panned(1, 2, 0, 1, 1.0, 1.0)).expect("规划应成功");
        let [output] = planned.output().objects() else {
            panic!("应有一个槽位");
        };
        assert_eq!(output.position().position_at(0), place);
    }

    #[test]
    fn panning_normalizes_each_sample_of_the_transition_including_a_short_tail() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let track = PositionTimeline::new(
            left,
            vec![
                PositionEvent {
                    sample: 5,
                    ramp_samples: 0,
                    target: right,
                },
                PositionEvent {
                    sample: 10,
                    ramp_samples: 0,
                    target: left,
                },
            ],
        )
        .expect("轨迹应合法");
        let input = scene(
            13,
            vec![
                SceneObject::new(ObjectId(0), vec![1.0; 13], track).with_gain(0.5),
                object(1, vec![0.0; 13], left),
                object(2, vec![0.0; 13], right),
            ],
        );
        for law in [1.0, 1.5, 2.0] {
            let config = panned(2, 5, 0, 2, 1.0, law);
            let whole = cluster(&input, config).expect("聚类应成功");
            let [a, b] = whole.scene.objects() else {
                panic!("应有两个槽位");
            };
            for (frame, (a, b)) in a.pcm().iter().zip(b.pcm()).enumerate() {
                let sum = f64::from(*a).powf(law) + f64::from(*b).powf(law);
                assert!(
                    (sum - 0.5_f64.powf(law)).abs() < 1e-7,
                    "law={law} frame={frame}"
                );
                if frame == 7 || frame == 11 {
                    assert_eq!(a, b);
                    assert!(*a > 0.0);
                }
            }
            for chunk in [1, 4, 6] {
                let (actual, _) = streamed(&input, config, Weighting::Energy, chunk);
                assert_eq!(actual, whole.scene);
                for (actual, expected) in actual.objects().iter().zip(whole.scene.objects()) {
                    assert!(
                        actual
                            .pcm()
                            .iter()
                            .zip(expected.pcm())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn panned_attributes_follow_both_fading_members_at_the_midpoint() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let moving = |id, from, target| {
            let track = PositionTimeline::new(
                from,
                vec![PositionEvent {
                    sample: 5,
                    ramp_samples: 0,
                    target,
                }],
            )
            .expect("轨迹应合法");
            SceneObject::new(ObjectId(id), vec![1.0; 10], track)
        };
        let diffuse = Diffuse::new(1.0).expect("diffuse 应合法");
        let input = scene(
            10,
            vec![
                moving(0, left, right),
                moving(1, right, left)
                    .with_extent(ExtentTimeline::fixed(extent(1.0, 1.0, 1.0)))
                    .with_diffuse(DiffuseTimeline::fixed(diffuse)),
                object(2, vec![0.0; 10], position(0.0, 0.0, 0.0)),
            ],
        );
        for config in [
            panned(2, 5, 0, 2, 1.0, 1.0),
            global_panned(2, 5, 0.0, 2, 1.0, 1.0),
        ] {
            let result = cluster(
                &input,
                ClusterConfig {
                    diffuse: DiffuseRule::Blend,
                    ..config
                },
            )
            .expect("聚类应成功");
            assert_eq!(result.scene.objects().len(), 2);
            for output in result.scene.objects() {
                assert_eq!(output.extent().at(7), extent(0.5, 0.5, 0.5));
                assert_eq!(output.diffuse().at(7).value(), 0.5);
            }
        }
    }

    #[test]
    fn global_panning_keeps_the_position_of_a_slot_that_only_fades_out() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let track = PositionTimeline::new(
            left,
            vec![PositionEvent {
                sample: 5,
                ramp_samples: 0,
                target: right,
            }],
        )
        .expect("轨迹应合法");
        let size = extent(1.0, 1.0, 1.0);
        let extents = ExtentTimeline::new(
            Extent::POINT,
            vec![ExtentEvent {
                sample: 5,
                ramp_samples: 0,
                target: size,
            }],
        )
        .expect("尺寸轨迹应合法");
        let input = scene(
            15,
            vec![
                SceneObject::new(
                    ObjectId(0),
                    [[1.0; 10].as_slice(), &[0.0; 5]].concat(),
                    track,
                )
                .with_extent(extents),
                object(1, [[1.0; 5].as_slice(), &[0.0; 10]].concat(), right),
                object(2, vec![0.0; 15], right),
            ],
        );
        let result = cluster(&input, global_panned(2, 5, 0.0, 2, 1.0, 1.0)).expect("聚类应成功");
        let fading = result
            .scene
            .objects()
            .iter()
            .find(|output| output.position().initial() == left)
            .expect("应保留左槽位");
        assert_eq!(fading.pcm().get(7), Some(&0.5));
        assert_eq!(fading.position().at(7), left);
        assert_eq!(fading.extent().at(7), size);
        assert_eq!(fading.pcm().get(10..), Some([0.0; 5].as_slice()));
        assert_eq!(fading.position().at(14), left);
        assert_eq!(fading.extent().at(14), size);
    }

    /// 三个轮流发声的静止对象：左、右各响一段，中间的对象最后响。
    fn taking_turns() -> Scene {
        let segment = |level: f32, turn: usize| -> Vec<f32> {
            (0..24_usize)
                .map(|frame| if frame / 8 == turn { level } else { 0.0 })
                .collect()
        };
        scene(
            24,
            vec![
                object(0, segment(1.0, 0), position(-1.0, 0.0, 0.0)),
                object(1, segment(1.0, 1), position(1.0, 0.0, 0.0)),
                object(2, segment(0.5, 2), position(0.0, 0.0, 0.0)),
            ],
        )
    }

    #[test]
    fn panned_planning_splits_an_object_between_clusters_at_unit_power() {
        let input = taking_turns();
        let energy = |pcm: &[f32]| -> f64 { pcm.iter().map(|s| f64::from(*s).powi(2)).sum() };
        let input_energy: f64 = input.objects().iter().map(|o| energy(o.pcm())).sum();

        let result = cluster(&input, panned(2, 4, 2, 2, 1.0, 2.0)).expect("聚类应成功");
        assert_eq!(result.scene.objects().len(), 2);
        let output_energy: f64 = result.scene.objects().iter().map(|o| energy(o.pcm())).sum();
        assert!((output_energy / input_energy - 1.0).abs() < 1e-6);
        // 中间的对象在两个簇里都有份额。
        for object in result.scene.objects() {
            let tail = object.pcm().get(16..).expect("长度足够");
            assert!(tail.iter().all(|sample| *sample > 0.0));
        }

        // 按幅度归一时输出之和与输入相同。
        let amplitude = cluster(&input, panned(2, 4, 2, 2, 1.0, 1.0)).expect("聚类应成功");
        assert_mix_preserved(&input, &amplitude);

        // 只取最近的一个簇时就是固定簇上的硬分配，幅度之和守恒。
        let hard = cluster(&input, panned(2, 4, 2, 1, 1.0, 2.0)).expect("聚类应成功");
        assert_mix_preserved(&input, &hard);
        let silent = hard
            .scene
            .objects()
            .iter()
            .filter(|object| {
                object
                    .pcm()
                    .get(16..)
                    .is_some_and(|tail| tail.iter().all(|sample| *sample == 0.0))
            })
            .count();
        assert_eq!(silent, 1);
    }

    /// 全局规划加软分配的配置。
    fn global_panned(
        budget: usize,
        block_frames: u64,
        penalty: f64,
        neighbours: usize,
        rolloff: f64,
        law: f64,
    ) -> ClusterConfig {
        ClusterConfig {
            planning: Planning::GlobalPanned {
                switch_penalty: penalty,
                iterations: 16,
                sharing: Sharing::Distance {
                    neighbours,
                    rolloff,
                    law,
                },
            },
            ..config(budget, block_frames, 0)
        }
    }

    #[test]
    fn native_basis_stays_at_its_authored_state_while_remaining_slot_tracks_motion() {
        let left = position(-0.9, 1.0, 0.3);
        let extent = Extent::new(0.15, 0.15, 0.15).expect("合法尺寸");
        let diffuse = Diffuse::new(1.0).expect("合法 diffuse");
        let mut levels = vec![0.75; 35];
        levels.get_mut(8..15).expect("静音段").fill(0.0);
        levels.get_mut(24..).expect("弱声段").fill(0.0001);
        let a = object(91, levels, left)
            .with_extent(ExtentTimeline::fixed(extent))
            .with_diffuse(DiffuseTimeline::fixed(diffuse));
        let moving = PositionTimeline::new(
            position(0.0, -1.0, 0.0),
            vec![PositionEvent {
                sample: 0,
                ramp_samples: 34,
                target: position(1.0, -0.1, 1.0),
            }],
        )
        .expect("合法轨迹");
        let scene = scene(
            35,
            vec![
                a,
                SceneObject::new(ObjectId(7), vec![0.75; 35], moving),
                object(3, vec![0.002; 35], position(-0.3, 0.0, 0.0)),
            ],
        );
        let sharing = Sharing::Distance {
            neighbours: 2,
            rolloff: 2.0,
            law: 1.0,
        };
        let cfg = ClusterConfig {
            planning: Planning::HybridPanned {
                switch_penalty: 2.0,
                iterations: 16,
                sharing,
                bases: 1,
            },
            diffuse: DiffuseRule::NativeBases,
            ..config(2, 8, 2)
        };
        let timing = SoftTransition::Handoff {
            frames: 2,
            min_distance: 0.3,
        };
        let whole =
            cluster_with_transition(&scene, cfg, Weighting::Energy, timing).expect("可聚类");
        for chunk in [1, 7, 13] {
            let (out, plan) =
                streamed_with_transition(&scene, cfg, Weighting::Energy, chunk, timing);
            assert_eq!(out, whole.scene);
            let [base, dynamic] = out.objects() else {
                panic!("应有一个基底、一个动态槽")
            };
            assert_eq!(base.position(), &PositionTimeline::fixed(left));
            assert_eq!(base.extent(), &ExtentTimeline::fixed(extent));
            assert_eq!(base.diffuse(), &DiffuseTimeline::fixed(diffuse));
            assert!(!dynamic.position().is_constant());
            let mut sends = Vec::new();
            for sample in 0..35 {
                plan.shares_at(0, sample, &mut sends);
                assert_eq!(sends, [(0, 1.0)]);
            }
        }

        let ordinary = global_panned(2, 8, 2.0, 2, 2.0, 1.0);
        let bases = |n| ClusterConfig {
            planning: Planning::HybridPanned {
                switch_penalty: 2.0,
                iterations: 16,
                sharing,
                bases: n,
            },
            ..ordinary
        };
        assert_eq!(cluster(&scene, bases(0)), cluster(&scene, ordinary));
        assert_eq!(
            cluster(&scene, bases(3)),
            Err(Error::BasisBudgetExceeded {
                bases: 3,
                budget: 2
            })
        );
        let zero = cluster(&scene, bases(1)).expect("显式置零");
        assert!(
            zero.scene
                .objects()
                .iter()
                .all(|o| o.diffuse() == &DiffuseTimeline::default())
        );
    }

    #[test]
    fn fixed_native_budget_preserves_static_routes_and_honors_explicit_point_output() {
        let origin = position(0.0, 0.0, 0.0);
        let wide = Extent::new(0.8, 0.0, 0.0).expect("合法尺寸");
        let mut left = vec![0.1; 19];
        left.get_mut(0..8).expect("前两块").fill(0.75);
        let input = scene(
            19,
            vec![
                object(1, vec![1.0; 19], origin).with_extent(ExtentTimeline::fixed(wide)),
                object(2, left, position(-0.8, 0.0, 0.0)),
                object(3, vec![0.5; 19], position(0.8, 0.0, 0.0)),
                object(4, vec![0.0; 19], position(0.0, -1.0, 0.0)),
            ],
        );
        for keep_extent in [false, true] {
            let sharing = Sharing::Barycentric {
                candidates: 3,
                locality: 0.0,
                spread: Some(Spread {
                    scale: 1.0,
                    keep_extent,
                }),
            };
            let cfg = ClusterConfig {
                planning: Planning::HybridPanned {
                    switch_penalty: 2.0,
                    iterations: 8,
                    sharing,
                    bases: 3,
                },
                ..config(3, 4, 1)
            };
            let (out, plan) = streamed(&input, cfg, Weighting::Energy, 3);
            assert!(out.objects().iter().all(|o| o.position().is_constant()
                && o.extent().is_constant()
                && o.diffuse().is_constant()));
            let base = out.objects().first().expect("中心槽");
            assert_eq!(
                base.extent().initial(),
                if keep_extent { wide } else { Extent::POINT }
            );
            let mut initial = Vec::new();
            plan.shares_at(0, 0, &mut initial);
            if keep_extent {
                assert_eq!(initial, [(0, 1.0)]);
            } else {
                assert_eq!(initial.len(), 3);
            }
            let mut actual = Vec::new();
            for sample in 1..input.frames() {
                plan.shares_at(0, sample, &mut actual);
                assert_eq!(initial, actual);
            }
        }
    }

    #[test]
    fn global_panned_planning_streams_bit_for_bit_and_follows_global_rounds() {
        let input = with_attributes(&gated_scene());
        for (neighbours, rolloff, law) in [(1, 1.0, 1.0), (2, 2.0, 1.0), (3, 1.0, 2.0)] {
            for diffuse in [DiffuseRule::Zero, DiffuseRule::Blend] {
                let config = ClusterConfig {
                    diffuse,
                    ..global_panned(4, GATED_BLOCK, 0.5, neighbours, rolloff, law)
                };
                let whole = cluster(&input, config).expect("聚类应成功");
                let hard = cluster(&input, global(4, GATED_BLOCK, 0, 0.5)).expect("聚类应成功");
                assert_eq!(whole.rounds, hard.rounds);
                assert_eq!(whole.scene.objects().len(), hard.scene.objects().len());
                geometric_spatial_error(&input, &whole.scene, &whole.membership, GATED_BLOCK)
                    .expect("成员关系应与输出场景一致");
                if law == 1.0 {
                    assert_mix_preserved(&input, &whole);
                }
                for chunk in [1_usize, 239, 241, 9_600] {
                    let (scene, plan) = streamed(&input, config, Weighting::Energy, chunk);
                    assert_eq!(scene, whole.scene, "chunk={chunk} {config:?}");
                    assert_eq!(*plan.membership(), whole.membership);
                    assert_eq!(plan.rounds(), whole.rounds);
                }
            }
        }
    }

    #[test]
    fn timed_panning_streams_with_silence_and_short_tail_without_changing_assignments() {
        let input = with_attributes(&gated_scene());
        let block = GATED_BLOCK + 1;
        for law in [1.0, 1.5, 2.0] {
            let config = ClusterConfig {
                diffuse: DiffuseRule::Blend,
                ..global_panned(4, block, 2.0, 3, 1.0, law)
            };
            let base = cluster(&input, config).expect("基线合法");
            for timing in [
                SoftTransition::Fade { frames: 0 },
                SoftTransition::Fade { frames: block },
                SoftTransition::Handoff {
                    frames: 24,
                    min_distance: 0.0,
                },
                SoftTransition::Handoff {
                    frames: block,
                    min_distance: 0.3,
                },
            ] {
                let whole = cluster_with_transition(&input, config, Weighting::Energy, timing)
                    .expect("交接合法");
                assert_eq!(
                    (&whole.membership, whole.rounds),
                    (&base.membership, base.rounds)
                );
                if timing == (SoftTransition::Fade { frames: block }) {
                    assert_eq!(base, whole);
                }
                for chunk in [1, 257] {
                    let (scene, _) =
                        streamed_with_transition(&input, config, Weighting::Energy, chunk, timing);
                    assert_eq!(scene, whole.scene, "{timing:?} {law} {chunk}");
                }
            }
        }
    }

    #[test]
    fn transition_validation_also_applies_before_identity_routing() {
        let input = scene(2, vec![object(0, vec![0.5; 2], position(0.0, 0.0, 0.0))]);
        let config = global_panned(1, 4, 2.0, 2, 2.0, 1.0);
        for (frames, min_distance) in [(0, 0.3), (1, -0.1), (1, f64::NAN), (1, f64::INFINITY)] {
            assert_eq!(
                cluster_with_transition(
                    &input,
                    config,
                    Weighting::Energy,
                    SoftTransition::Handoff {
                        frames,
                        min_distance
                    }
                ),
                Err(Error::InvalidSoftTransition)
            );
        }
        assert!(matches!(
            cluster_with_transition(
                &input,
                config,
                Weighting::Energy,
                SoftTransition::Fade { frames: 5 }
            ),
            Err(Error::CrossfadeTooLong { .. })
        ));
        assert_eq!(
            cluster_with_transition(
                &input,
                ClusterConfig {
                    planning: Planning::PerBlock,
                    ..config
                },
                Weighting::Energy,
                SoftTransition::Fade { frames: 1 }
            ),
            Err(Error::InvalidSoftTransition)
        );
    }

    #[test]
    fn amplitude_law_preserves_the_mix_with_fixed_clusters() {
        let input = gated_scene();
        for neighbours in [2, 3] {
            let result = cluster(&input, panned(4, GATED_BLOCK, 0, neighbours, 1.0, 1.0))
                .expect("聚类应成功");
            assert_mix_preserved(&input, &result);
        }
    }

    fn barycentric_plans(candidates: usize, locality: f64) -> [Planning; 2] {
        spread_plans(candidates, locality, None)
    }

    fn spread_plans(candidates: usize, locality: f64, spread: Option<Spread>) -> [Planning; 2] {
        let sharing = Sharing::Barycentric {
            candidates,
            locality,
            spread,
        };
        [
            Planning::Panned { sharing },
            Planning::GlobalPanned {
                switch_penalty: 2.0,
                iterations: 64,
                sharing,
            },
        ]
    }

    const SPREAD_PROBE_BLOCK: usize = 128;

    fn assert_spread_probe_gains_stay_stable(
        anchors: &[(f64, f64)],
        extent: ExtentTimeline,
        balance_left: bool,
    ) {
        const FRAMES: usize = 4 * SPREAD_PROBE_BLOCK;
        let mut anchor_pcm = vec![0.5; FRAMES];
        for block in anchor_pcm.as_chunks_mut::<SPREAD_PROBE_BLOCK>().0 {
            block
                .iter_mut()
                .rev()
                .take(2)
                .for_each(|sample| *sample = 0.0);
        }
        let pulse = |offset_from_end| {
            let mut pcm = vec![0.0; FRAMES];
            for block in pcm.as_chunks_mut::<SPREAD_PROBE_BLOCK>().0 {
                *block
                    .iter_mut()
                    .rev()
                    .nth(offset_from_end)
                    .expect("块尾应存在") = 0.5;
            }
            pcm
        };
        let mut objects: Vec<_> = anchors
            .iter()
            .enumerate()
            .map(|(index, &(x, y))| object(index as u64, anchor_pcm.clone(), position(x, y, 0.0)))
            .collect();
        if balance_left {
            // 与中心探测对象等能量，固定左簇的质心在 x = -0.5。
            objects.push(object(99, pulse(1), position(-1.0, 0.0, 0.0)));
        }
        // 探测对象独占每块的最后一个采样，从输出 PCM 直接读取各槽位的增益。
        objects.push(object(100, pulse(0), position(0.0, 0.0, 0.0)).with_extent(extent));
        let input = scene(FRAMES as u64, objects);
        let slots = anchors.len();
        let spread = Spread {
            scale: 1.0,
            keep_extent: true,
        };
        for planning in spread_plans(slots, 0.5, Some(spread)) {
            let result = cluster(
                &input,
                ClusterConfig {
                    planning,
                    ..config(slots, SPREAD_PROBE_BLOCK as u64, 0)
                },
            )
            .expect("聚类应成功");
            assert_eq!(result.scene.objects().len(), slots);
            for output in result.scene.objects() {
                assert!(output.position().is_constant());
                let blocks = output.pcm().as_chunks::<SPREAD_PROBE_BLOCK>().0;
                let mut samples = blocks.iter().filter_map(|block| block.last());
                let first = samples.next().expect("输出应有第一个块");
                for sample in samples {
                    assert!(
                        (first - sample).abs() < 0.0005,
                        "{planning:?}, {:?}, {first} -> {sample}",
                        output.position().initial()
                    );
                }
            }
        }
    }

    #[test]
    fn spread_keeps_static_shares_when_the_centre_has_tied_projections() {
        let anchors = [(-0.5, 0.0), (0.5, 0.0), (0.0, 0.5), (0.0, -0.5)];
        let extent = ExtentTimeline::fixed(extent(0.0, 0.5, 0.0));
        assert_spread_probe_gains_stay_stable(&anchors, extent, true);
    }

    #[test]
    fn spread_preserves_lateral_shares_when_an_orthogonal_axis_nears_zero() {
        let anchors = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let extent = ExtentTimeline::new(
            extent(1.0, 0.0, 0.0),
            vec![ExtentEvent {
                sample: SPREAD_PROBE_BLOCK as u64,
                ramp_samples: SPREAD_PROBE_BLOCK as u64,
                target: extent(1.0, 0.0001, 0.0),
            }],
        )
        .expect("测试尺寸时间线应合法");
        assert_spread_probe_gains_stay_stable(&anchors, extent, false);
    }

    #[test]
    fn spread_streams_bit_for_bit_preserves_the_mix_and_controls_extents() {
        let input = with_attributes(&gated_scene());
        assert!(
            input
                .objects()
                .iter()
                .any(|object| object.extent().at(0) != Extent::POINT)
        );
        for keep_extent in [true, false] {
            let spread = Spread {
                scale: 0.5,
                keep_extent,
            };
            for planning in spread_plans(6, 0.5, Some(spread)) {
                let config = ClusterConfig {
                    planning,
                    ..config(4, GATED_BLOCK, 0)
                };
                let whole = cluster(&input, config).expect("聚类应成功");
                assert_mix_preserved(&input, &whole);
                let has_extent = whole
                    .scene
                    .objects()
                    .iter()
                    .any(|object| *object.extent() != ExtentTimeline::fixed(Extent::POINT));
                assert_eq!(has_extent, keep_extent);
                for chunk in [1_usize, 241, 9_600] {
                    let (scene, plan) = streamed(&input, config, Weighting::Energy, chunk);
                    assert_eq!(scene, whole.scene, "chunk={chunk} {config:?}");
                    assert_eq!(*plan.membership(), whole.membership);
                    assert!(
                        scene
                            .objects()
                            .iter()
                            .zip(whole.scene.objects())
                            .flat_map(|(actual, expected)| actual.pcm().iter().zip(expected.pcm()))
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                let within = ClusterConfig {
                    budget: input.objects().len(),
                    ..config
                };
                assert_eq!(cluster(&input, within).expect("应原样通过").scene, input);
            }
        }
        // 展开改变了份额：与不展开的结果不同。
        let [_, spread] = spread_plans(
            6,
            0.5,
            Some(Spread {
                scale: 0.5,
                keep_extent: true,
            }),
        );
        let [_, plain] = barycentric_plans(6, 0.5);
        let with = cluster(
            &input,
            ClusterConfig {
                planning: spread,
                ..config(4, GATED_BLOCK, 0)
            },
        );
        let without = cluster(
            &input,
            ClusterConfig {
                planning: plain,
                ..config(4, GATED_BLOCK, 0)
            },
        );
        assert_ne!(with, without);
        for scale in [0.0, -1.0, 2.5, f64::NAN] {
            let sharing = Sharing::Barycentric {
                candidates: 6,
                locality: 0.5,
                spread: Some(Spread {
                    scale,
                    keep_extent: true,
                }),
            };
            assert_eq!(sharing.validate(), Err(Error::InvalidPanning), "{scale}");
        }
    }

    #[test]
    fn barycentric_streaming_matches_whole_scene_and_preserves_the_mix() {
        let input = with_attributes(&gated_scene());
        for candidates in [1, 6] {
            for planning in barycentric_plans(candidates, 0.5) {
                let config = ClusterConfig {
                    planning,
                    diffuse: DiffuseRule::Blend,
                    ..config(4, GATED_BLOCK, 0)
                };
                let whole = cluster(&input, config).expect("聚类应成功");
                assert!((1..=4).contains(&whole.scene.objects().len()));
                assert_mix_preserved(&input, &whole);
                for chunk in [1, 241, 9_600] {
                    let (output, plan) = streamed(&input, config, Weighting::Energy, chunk);
                    assert_eq!(output, whole.scene, "chunk={chunk} {config:?}");
                    assert_eq!(*plan.membership(), whole.membership);
                    assert_eq!(plan.rounds(), whole.rounds);
                    for (actual, expected) in output.objects().iter().zip(whole.scene.objects()) {
                        assert!(
                            actual
                                .pcm()
                                .iter()
                                .zip(expected.pcm())
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn barycentric_ties_keep_the_previous_mix_across_a_square() {
        const FRAMES_PER_BLOCK: usize = 1_024;
        const FRAMES: usize = 4 * FRAMES_PER_BLOCK;
        let mut anchor_pcm = vec![0.5; FRAMES];
        for block in anchor_pcm.as_chunks_mut::<FRAMES_PER_BLOCK>().0 {
            block
                .get_mut((FRAMES_PER_BLOCK - 4)..)
                .expect("块末应存在")
                .fill(0.0);
        }
        let corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
        let mut objects: Vec<_> = corners
            .into_iter()
            .enumerate()
            .map(|(index, (x, y))| object(index as u64, anchor_pcm.clone(), position(x, y, 0.0)))
            .collect();

        // 四个等能量探测对象让簇保持对称。它们先在四角发声，再在中心附近轻微移动。
        // 每个对象独占块尾的一个采样，可以从输出 PCM 直接读出该对象的实际份额。
        for (index, (x, y)) in [(1.0, -1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .into_iter()
            .enumerate()
        {
            let mut pcm = vec![0.0; FRAMES];
            for block in pcm.as_chunks_mut::<FRAMES_PER_BLOCK>().0 {
                *block.iter_mut().rev().nth(index).expect("探测采样应存在") = 0.5;
            }
            let events = (1_usize..4)
                .map(|block| PositionEvent {
                    sample: block.saturating_mul(FRAMES_PER_BLOCK) as u64,
                    ramp_samples: 0,
                    target: position(
                        x * 1e-6,
                        if block % 2 == 1 { -y * 1e-6 } else { y * 1e-6 },
                        0.0,
                    ),
                })
                .collect();
            let track = PositionTimeline::new(position(x, y, 0.0), events).expect("轨迹应合法");
            objects.push(SceneObject::new(
                ObjectId(4_u64.saturating_add(index as u64)),
                pcm,
                track,
            ));
        }
        let input = scene(FRAMES as u64, objects);
        for planning in barycentric_plans(4, 0.5) {
            let result = cluster(
                &input,
                ClusterConfig {
                    planning,
                    ..config(4, FRAMES_PER_BLOCK as u64, 96)
                },
            )
            .expect("聚类应成功");
            assert_eq!(result.scene.objects().len(), 4);
            for output in result.scene.objects() {
                let block_ends: Vec<_> = output
                    .pcm()
                    .as_chunks::<FRAMES_PER_BLOCK>()
                    .0
                    .iter()
                    .skip(1)
                    .filter_map(|block| block.last())
                    .collect();
                assert_eq!(block_ends.len(), 3);
                assert!(
                    block_ends.windows(2).all(|pair| {
                        matches!(pair, [before, after] if (**before - **after).abs() < 0.001)
                    }),
                    "{planning:?}, {block_ends:?}"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_barycentric_parameters_in_both_entry_points() {
        let input = taking_turns();
        let info = input.info();
        let energies = Energies::of(&input, 4).expect("能量应合法");
        for (candidates, locality) in [
            (0, 0.0),
            (Sharing::MAX_CANDIDATES + 1, 0.0),
            (4, -1.0),
            (4, f64::NAN),
            (4, f64::INFINITY),
        ] {
            for planning in barycentric_plans(candidates, locality) {
                let config = ClusterConfig {
                    planning,
                    ..config(2, 4, 0)
                };
                assert_eq!(cluster(&input, config).err(), Some(Error::InvalidPanning));
                assert_eq!(
                    plan(&info, &energies, config).err(),
                    Some(Error::InvalidPanning)
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_panning() {
        let input = taking_turns();
        for (neighbours, rolloff, law) in [
            (0, 1.0, 1.0),
            (2, 0.0, 1.0),
            (2, -1.0, 1.0),
            (2, f64::NAN, 1.0),
            (2, 1.0, 0.5),
            (2, 1.0, 3.0),
            (2, 1.0, f64::NAN),
        ] {
            assert_eq!(
                cluster(&input, panned(2, 4, 2, neighbours, rolloff, law)),
                Err(Error::InvalidPanning)
            );
            assert_eq!(
                cluster(&input, global_panned(2, 4, 1.0, neighbours, rolloff, law)),
                Err(Error::InvalidPanning)
            );
        }
    }

    /// 规划的全部形式：逐块与全局硬分配、固定簇与动态簇上的距离平移和重心坐标。
    fn every_planning(
        budget: usize,
        block_frames: u64,
        crossfade_frames: u64,
    ) -> Vec<ClusterConfig> {
        let distance = Sharing::Distance {
            neighbours: 2,
            rolloff: 2.0,
            law: 1.0,
        };
        let barycentric = Sharing::Barycentric {
            candidates: 4,
            locality: 0.5,
            spread: None,
        };
        let mut configs = vec![
            config(budget, block_frames, crossfade_frames),
            global(budget, block_frames, crossfade_frames, 2.0),
            panned(budget, block_frames, crossfade_frames, 2, 1.0, 1.5),
        ];
        for sharing in [distance, barycentric] {
            configs.push(ClusterConfig {
                planning: Planning::Panned { sharing },
                ..config(budget, block_frames, crossfade_frames)
            });
            configs.push(ClusterConfig {
                planning: Planning::GlobalPanned {
                    switch_penalty: 2.0,
                    iterations: 16,
                    sharing,
                },
                ..config(budget, block_frames, crossfade_frames)
            });
        }
        configs
    }

    #[test]
    fn shares_match_the_rendered_gain_of_a_unit_signal() {
        let input = gated_scene();
        let info = input.info();
        let frames = usize::try_from(input.frames()).expect("测试长度可寻址");
        let energies = Energies::of(&input, GATED_BLOCK).expect("能量应可计算");
        let mut configs = every_planning(4, GATED_BLOCK, 48);
        configs.push(config(4, GATED_BLOCK, 0));
        configs.push(config(4, GATED_BLOCK, GATED_BLOCK));
        configs.push(config(input.objects().len(), GATED_BLOCK, 48));
        let ones = vec![1.0_f32; frames];
        let zeros = vec![0.0_f32; frames];
        let mut shares = Vec::new();
        let timed = global_panned(4, GATED_BLOCK, 2.0, 3, 1.0, 1.5);
        let cases = configs
            .into_iter()
            .map(|config| (config, SoftTransition::Block))
            .chain([
                (timed, SoftTransition::Fade { frames: 24 }),
                (
                    timed,
                    SoftTransition::Handoff {
                        frames: 24,
                        min_distance: 0.0,
                    },
                ),
            ]);
        for (config, timing) in cases {
            let plan = plan_with_transition(&info, &energies, config, timing).expect("规划应成功");
            assert_eq!(plan.inputs(), input.objects().len());
            let count = plan.output().objects().len();
            for probe in [0, 5, 11] {
                let sources: Vec<&[f32]> = (0..input.objects().len())
                    .map(|index| {
                        if index == probe {
                            &ones[..]
                        } else {
                            &zeros[..]
                        }
                    })
                    .collect();
                let mut buffers = vec![vec![0.0_f32; frames]; count];
                let mut targets: Vec<&mut [f32]> =
                    buffers.iter_mut().map(Vec::as_mut_slice).collect();
                plan.renderer()
                    .render(&sources, &mut targets)
                    .expect("渲染应成功");
                for (sample, frame) in (0_u64..).zip(0..frames) {
                    plan.shares_at(probe, sample, &mut shares);
                    assert!(shares.is_sorted_by_key(|(slot, _)| *slot));
                    let mut expected = vec![0.0_f32; count];
                    for (slot, share) in &shares {
                        *expected.get_mut(*slot).expect("份额指向存在的输出") = *share as f32;
                    }
                    let actual: Vec<f32> = buffers
                        .iter()
                        .map(|buffer| *buffer.get(frame).expect("帧在范围内"))
                        .collect();
                    assert_eq!(actual, expected, "{config:?} 输入 {probe} 采样 {sample}");
                }
            }
            plan.shares_at(0, input.frames(), &mut shares);
            assert!(shares.is_empty());
            plan.shares_at(input.objects().len(), 0, &mut shares);
            assert!(shares.is_empty());
        }
    }
}
