//! 评价基线：空间误差的几何基线，以及换簇活动的统计。
//!
//! **状态：几何与计数基线，待按文献修订。** 这些指标只用于在第一批聚类算法之间建立可比较的数值，
//! 不代表感知质量。
//!
//! # 空间误差
//!
//! [`geometric_spatial_error`]：给定输入场景、输出场景和一份[成员关系](crate::membership)，把输入对象的 PCM 按
//! `block_frames` 切块。对每个输入对象 `i` 的每个块 `b`，取
//!
//! - `e(i, b)`：该块内有效信号的能量，即样本平方和乘以对象增益的平方；
//! - `d(i, b)`：块中点采样位置上，输入对象位置与它此刻所属输出对象位置之间的欧氏距离。
//!
//! 指标为能量加权的平均距离 `Σ e·d / Σ e`，单位是归一化房间坐标，取值 `[0, 2√3]`。
//! 总能量为零时距离记为 0，调用方可通过 [`SpatialError::total_energy`] 区分这种情况。
//!
//! 块中点取 `start + len / 2`（整数除法）；末尾不足一块的部分按实际长度计算。
//! 评价块长与成员关系自身的块长相互独立，归属按块中点采样位置查询。
//!
//! # 换簇活动
//!
//! [`switch_activity`]：把输入对象的 PCM 按成员关系自身的块长切块，统计相邻块之间归属的变化。
//!
//! - **换簇次数**：输入时长内归属发生变化的次数，对全部已登记的输入对象求和。
//! - **有声换簇次数**：其中前后两块都有非零样本的次数。只有这些换簇把正在发声的信号从一个输出对象
//!   移到另一个；前一块静音的换簇不需要交叉淡化，后一块静音的换簇没有可闻内容。
//! - **换簇能量**：对每次换簇取前后两块能量中较小的一个，再求和。能量的定义与空间误差相同。它与输入总能量之比
//!   粗略表示有多大比例的信号经历了换簇。
//!
//! 这三项都是计数，是工程选择，不出自文献。它们不判断换簇是否可闻：两个输出对象位置接近时，
//! 换簇几乎没有空间上的变化，这里仍然计入。
//!
//! # 位置漂移
//!
//! [`position_drift`]：输入对象本身没有动、它在输出里的位置却在动的程度。空间误差是时间平均，
//! 一段恒定的偏差和一段来回摆动的偏差可以给出相同的数值，听感却不同；这项指标只看偏差随时间的变化。
//!
//! 输入对象的 PCM 按 `block_frames` 切块。对每个输入对象 `i` 的每个块 `b`，在块中点采样 `m` 上取
//!
//! - **有效位置** `q(i, b)`：[`ClusterPlan::shares_at`] 给出该对象此刻送到各输出对象的份额 `s_k`，
//!   以 `s_k²` 为权对输出对象此刻的位置求加权平均。份额不含对象增益，包含交叉淡化和块内插值；
//!   硬分配在淡化区以外只有一个输出，有效位置就是所属输出对象的位置。
//! - **偏移** `e(i, b) = q(i, b) − p(i, m)`：有效位置减去输入对象此刻的位置，是三维向量。
//!   输入对象自身的移动不计入偏移。
//! - **漂移步长** `|e(i, b) − e(i, b − 1)|`：相邻两块都计入时，偏移向量变化的长度。
//!
//! 块内有效信号的均方值不低于电平底限（[`DriftConfig::floor_dbfs`]，相对满幅 1.0）的块才计入；
//! 两个计入的块之间隔着未计入的块时不算步长。份额全为零的块不计入。
//!
//! 汇总以对象块为单位**等权**：平均偏移是全部计入块的 `|e|` 的算术平均，平均步长是全部步长的算术平均。
//! 这是有意的选择：按能量加权时，安静段的偏差几乎没有权重，而一个对象变轻时失去自己的输出对象、
//! 被并进响的对象里，正是漂移的一个来源。另外报告按能量加权的平均步长作为对照，每个步长的权重是
//! 前后两块能量中较小的一个，与换簇能量相同。各对象的统计单独列出，同序于输入场景。
//!
//! 单位是归一化房间坐标。以 `s_k²` 加权对应能量矢量，按幅度加权的结果在份额不等时略有不同。
//! 这些都是工程选择，不出自文献。几何上的有效位置不等于渲染后的声像：同一信号的几份副本经渲染器
//! 平移到扬声器后相干叠加，结果取决于渲染器的平移规则，两级平移一般不等于一次平移到有效位置。
//!
//! # 来源与局限
//!
//! 指标的形式是聚类失真，即各对象到所属簇位置的加权距离之和。Tsingos、Gallo 与 Drettakis
//! 的 *Perceptual Audio Rendering of Complex Virtual Environments*（SIGGRAPH 2004）
//! 用同一形式的总聚类误差比较聚类方法，但其度量以听者为中心、按响度加权。本实现改用房间坐标的
//! 欧氏距离并按能量加权，这两点是工程选择。已知局限：
//!
//! - 不含响度、空间掩蔽或任何听觉模型，也不考虑渲染布局。
//! - 只看输出对象的位置，不检查输出 PCM 是否真的是成员的混合。
//! - 成员关系是硬分配，不能表达按比例分配的成员，也不计入交叉淡化期间的过渡。
//! - 输入对象彼此相关时，各自的能量之和不等于它们在混合信号中的能量贡献。
//!
//! 感知驱动的指标在比较分组方法时另行引入，并与本基线并列报告。
//!
//! # 流式处理
//!
//! 三项指标只用到输入对象的分块能量和各对象的位置，用不到 PCM。[`switch_activity_of`]、
//! [`geometric_spatial_error_of`] 与 [`position_drift_of`] 直接使用[分块能量](crate::energy)和场景元数据，
//! 适合 PCM 不在内存里的场合；以场景为参数的三个函数先算出分块能量再调用它们，结果相同。

use std::collections::BTreeMap;

use crate::cluster::ClusterPlan;
use crate::energy::{Energies, EnergyMeter};
use crate::error::{Error, Result};
use crate::membership::{Membership, MembershipRow, output_in};
use crate::scene::{ObjectId, ObjectInfo, Scene, SceneInfo};

/// [`switch_activity`] 的结果，定义见[模块文档](self#换簇活动)。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SwitchActivity {
    /// 相邻成员块之间归属发生变化的次数。
    pub switches: usize,
    /// 其中前后两块都有非零样本的次数。
    pub sounding_switches: usize,
    /// 各次换簇前后两块能量中较小者之和。
    pub switched_energy: f64,
    /// 输入总能量，即成员关系覆盖的全部输入对象的有效信号能量之和。
    pub total_energy: f64,
}

/// 统计换簇活动，定义见[模块文档](self#换簇活动)。
///
/// 最后一个成员块的归属沿用到场景末尾，超出输入时长的成员块不参与统计。
/// 成员关系里没有登记或没有任何成员块的输入对象不参与统计。
///
/// # Errors
///
/// - 成员关系引用了不存在的输入对象：[`Error::UnknownInputObject`]。
/// - 有效能量或累计能量超出 `f64` 范围：[`Error::EnergyOverflow`]。
pub fn switch_activity(input: &Scene, membership: &Membership) -> Result<SwitchActivity> {
    let mut activity = SwitchActivity::default();
    for row in membership.rows() {
        let object = input
            .object(row.input)
            .ok_or(Error::UnknownInputObject { object: row.input })?;
        if row.outputs.is_empty() {
            continue;
        }
        // 仅计量本行实际覆盖的对象；未登记或没有成员块的对象不读 PCM，也不检查其能量。
        let info = SceneInfo::new(input.sample_rate(), input.frames(), vec![object.info()])?;
        let mut meter = EnergyMeter::new(&info, membership.block_frames())?;
        meter.push(&[object.pcm()])?;
        let energies = meter.finish()?;
        let blocks = energies.rows().first().map_or(&[][..], Vec::as_slice);
        accumulate_switches(&mut activity, row, blocks)?;
    }
    Ok(activity)
}

/// 由分块能量统计换簇活动，结果与 [`switch_activity`] 相同。
///
/// `energies` 的块长须等于成员关系的块长；成员关系只有一块或没有块时不可能换簇，块长不限。
///
/// # Errors
///
/// - `energies` 与场景对象数或长度不符：[`Error::ChannelCountMismatch`]、[`Error::FrameCountMismatch`]。
/// - 块长不符：[`Error::BlockLengthMismatch`]。
/// - 其余同 [`switch_activity`]。
pub fn switch_activity_of(
    input: &SceneInfo,
    energies: &Energies,
    membership: &Membership,
) -> Result<SwitchActivity> {
    let block_frames = if membership.block_count() > 1 {
        membership.block_frames()
    } else {
        energies.block_frames()
    };
    energies.check(input, block_frames)?;
    let mut activity = SwitchActivity::default();
    for row in membership.rows() {
        let index = input
            .index_of(row.input)
            .ok_or(Error::UnknownInputObject { object: row.input })?;
        let blocks = energies.rows().get(index).map_or(&[][..], Vec::as_slice);
        accumulate_switches(&mut activity, row, blocks)?;
    }
    Ok(activity)
}

/// 两个入口共用的按行统计。没有任何成员块时不参与统计。
fn accumulate_switches(
    activity: &mut SwitchActivity,
    row: &MembershipRow,
    blocks: &[f64],
) -> Result<()> {
    let Some(last) = row.outputs.last() else {
        return Ok(());
    };
    // 与 Membership::output_at 一致：显式成员块结束后继续沿用最后一个归属。
    let owners = row.outputs.iter().chain(std::iter::repeat(last));
    let mut previous: Option<(ObjectId, f64)> = None;
    for (energy, owner) in blocks.iter().copied().zip(owners) {
        activity.total_energy += energy;
        if !activity.total_energy.is_finite() {
            return Err(Error::EnergyOverflow { object: row.input });
        }
        if let Some((before, earlier)) = previous
            && before != *owner
        {
            activity.switches = activity.switches.saturating_add(1);
            if earlier > 0.0 && energy > 0.0 {
                activity.sounding_switches = activity.sounding_switches.saturating_add(1);
            }
            activity.switched_energy += earlier.min(energy);
        }
        previous = Some((*owner, energy));
    }
    Ok(())
}

/// [`geometric_spatial_error`] 的结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialError {
    /// 能量加权的平均距离；总能量为零时为 0。
    pub energy_weighted_distance: f64,
    /// 参与加权的输入总能量，即全部输入对象的有效信号能量之和。
    pub total_energy: f64,
}

/// 计算几何基线空间误差，定义见[模块文档](self#空间误差)。
///
/// # Errors
///
/// - `block_frames` 为零：[`Error::ZeroBlockLength`]。
/// - 两个场景的采样率或长度不同：[`Error::SampleRateMismatch`]、[`Error::FrameCountMismatch`]。
/// - 成员关系引用了不存在的对象：[`Error::UnknownInputObject`]、[`Error::UnknownOutputObject`]。
/// - 某个带有样本的输入对象没有归属：[`Error::UnassignedObject`]。
/// - 有效能量或累计能量超出 `f64` 范围：[`Error::EnergyOverflow`]。
pub fn geometric_spatial_error(
    input: &Scene,
    output: &Scene,
    membership: &Membership,
    block_frames: u64,
) -> Result<SpatialError> {
    if block_frames == 0 {
        return Err(Error::ZeroBlockLength);
    }
    let (input_info, output_info) = (input.info(), output.info());
    check_scenes(&input_info, &output_info, membership)?;
    let energies = Energies::of(input, block_frames)?;
    geometric_spatial_error_of(&input_info, &energies, &output_info, membership)
}

/// 由分块能量计算几何基线空间误差，结果与 [`geometric_spatial_error`] 相同；评价块长即能量的块长。
///
/// # Errors
///
/// - `energies` 与输入场景对象数或长度不符：[`Error::ChannelCountMismatch`]、[`Error::FrameCountMismatch`]。
/// - 其余同 [`geometric_spatial_error`]。
pub fn geometric_spatial_error_of(
    input: &SceneInfo,
    energies: &Energies,
    output: &SceneInfo,
    membership: &Membership,
) -> Result<SpatialError> {
    check_scenes(input, output, membership)?;
    let block_frames = energies.block_frames();
    energies.check(input, block_frames)?;
    let targets: BTreeMap<ObjectId, &ObjectInfo> = output
        .objects()
        .iter()
        .map(|object| (object.id(), object))
        .collect();

    let mut energy_weighted_distance = 0.0_f64;
    let mut total = 0.0_f64;
    for (object, blocks) in input.objects().iter().zip(energies.rows()) {
        let id = object.id();
        let unassigned = Error::UnassignedObject { object: id };
        let outputs = membership.outputs_of(id);

        let mut start = 0_u64;
        for energy in blocks.iter().copied() {
            let length = block_frames.min(input.frames().saturating_sub(start));
            let middle = start
                .checked_add(length / 2)
                .ok_or(Error::SamplePositionOverflow)?;
            let owner = outputs
                .and_then(|outputs| output_in(outputs, membership.block_frames(), middle))
                .ok_or(unassigned)?;
            if energy > 0.0 {
                let target = targets
                    .get(&owner)
                    .ok_or(Error::UnknownOutputObject { object: owner })?;
                let distance = object
                    .position()
                    .position_at(middle)
                    .distance(target.position().position_at(middle));
                total += energy;
                if !total.is_finite() {
                    return Err(Error::EnergyOverflow { object: id });
                }
                // 直接更新加权均值，避免有限总能量乘以距离时中间溢出。
                energy_weighted_distance +=
                    (distance - energy_weighted_distance) * (energy / total);
            }
            start = start
                .checked_add(length)
                .ok_or(Error::SamplePositionOverflow)?;
        }
    }

    Ok(SpatialError {
        energy_weighted_distance,
        total_energy: total,
    })
}

/// [`position_drift`] 的参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftConfig {
    /// 电平底限，单位 dBFS：评价块内有效信号的均方值相对满幅 1.0 低于它时，该块不计入。
    /// 换算成均方值后必须是有限正数。
    pub floor_dbfs: f64,
}

impl Default for DriftConfig {
    /// 底限取 −60 dBFS。
    fn default() -> Self {
        Self { floor_dbfs: -60.0 }
    }
}

/// 一个输入对象的位置漂移，定义见[模块文档](self#位置漂移)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectDrift {
    /// 输入对象。
    pub input: ObjectId,
    /// 计入的块数。
    pub audible_blocks: usize,
    /// 计入块的偏移长度的算术平均；没有计入的块时为 0。
    pub mean_offset: f64,
    /// 计入块的最大偏移长度。
    pub max_offset: f64,
    /// 步长数，即前后两块都计入的相邻块对数。
    pub steps: usize,
    /// 步长的算术平均；没有步长时为 0。
    pub mean_step: f64,
    /// 最大步长。
    pub max_step: f64,
}

/// [`position_drift`] 的结果，定义见[模块文档](self#位置漂移)。
#[derive(Debug, Clone, PartialEq)]
pub struct PositionDrift {
    /// 各输入对象的统计，与输入场景的对象同序。
    pub objects: Vec<ObjectDrift>,
    /// 全部对象计入的块数之和。
    pub audible_blocks: usize,
    /// 全部计入块的偏移长度的算术平均，各块等权。
    pub mean_offset: f64,
    /// 全部对象的步长数之和。
    pub steps: usize,
    /// 全部步长的算术平均，各步长等权。
    pub mean_step: f64,
    /// 按前后两块能量中较小者加权的平均步长。
    pub energy_weighted_step: f64,
}

/// 计算位置漂移，定义见[模块文档](self#位置漂移)。
///
/// `plan` 须由同一个场景按相同的对象顺序规划得到。评价块长 `block_frames` 与规划的块长相互独立。
///
/// # Errors
///
/// - `block_frames` 为零：[`Error::ZeroBlockLength`]。
/// - 其余同 [`position_drift_of`]。
pub fn position_drift(
    input: &Scene,
    plan: &ClusterPlan,
    block_frames: u64,
    config: DriftConfig,
) -> Result<PositionDrift> {
    if block_frames == 0 {
        return Err(Error::ZeroBlockLength);
    }
    let energies = Energies::of(input, block_frames)?;
    position_drift_of(&input.info(), &energies, plan, config)
}

/// 由分块能量计算位置漂移，结果与 [`position_drift`] 相同；评价块长即能量的块长。
///
/// `energies` 和 `plan` 须使用 `input` 的场景对象顺序。
///
/// # Errors
///
/// - 电平底限不合法：[`Error::InvalidFloor`]。
/// - 规划输出与输入场景的采样率或长度不同：[`Error::SampleRateMismatch`]、[`Error::FrameCountMismatch`]。
/// - 规划的输入对象数与场景不符：[`Error::ChannelCountMismatch`]。
/// - 规划的输入对象身份或顺序与场景不符时返回 [`Error::PlanInputMismatch`]。
/// - `energies` 与输入场景对象数或长度不符：[`Error::ChannelCountMismatch`]、[`Error::FrameCountMismatch`]。
/// - 累计能量超出 `f64` 范围：[`Error::EnergyOverflow`]。
pub fn position_drift_of(
    input: &SceneInfo,
    energies: &Energies,
    plan: &ClusterPlan,
    config: DriftConfig,
) -> Result<PositionDrift> {
    let floor = 10.0_f64.powf(config.floor_dbfs / 10.0);
    if !config.floor_dbfs.is_finite() || !floor.is_finite() || floor <= 0.0 {
        return Err(Error::InvalidFloor);
    }
    let output = plan.output();
    if input.sample_rate() != output.sample_rate() {
        return Err(Error::SampleRateMismatch {
            input: input.sample_rate(),
            output: output.sample_rate(),
        });
    }
    if input.frames() != output.frames() {
        return Err(Error::FrameCountMismatch {
            input: input.frames(),
            output: output.frames(),
        });
    }
    if plan.inputs() != input.objects().len() {
        return Err(Error::ChannelCountMismatch {
            expected: plan.inputs(),
            actual: input.objects().len(),
        });
    }
    for (index, (row, object)) in plan
        .membership()
        .rows()
        .iter()
        .zip(input.objects())
        .enumerate()
    {
        if row.input != object.id() {
            return Err(Error::PlanInputMismatch {
                index,
                expected: row.input,
                actual: object.id(),
            });
        }
    }
    let block_frames = energies.block_frames();
    energies.check(input, block_frames)?;

    let mut shares = Vec::new();
    let mut objects = Vec::with_capacity(input.objects().len());
    let mut offsets = Mean::default();
    let mut steps = Mean::default();
    let mut weighted = 0.0_f64;
    let mut weight = 0.0_f64;
    for (index, (object, blocks)) in input.objects().iter().zip(energies.rows()).enumerate() {
        let mut drift = ObjectDrift {
            input: object.id(),
            audible_blocks: 0,
            mean_offset: 0.0,
            max_offset: 0.0,
            steps: 0,
            mean_step: 0.0,
            max_step: 0.0,
        };
        let mut own_offsets = Mean::default();
        let mut own_steps = Mean::default();
        let mut previous: Option<([f64; 3], f64)> = None;
        let mut start = 0_u64;
        for energy in blocks.iter().copied() {
            let length = block_frames.min(input.frames().saturating_sub(start));
            let middle = start
                .checked_add(length / 2)
                .ok_or(Error::SamplePositionOverflow)?;
            start = start
                .checked_add(length)
                .ok_or(Error::SamplePositionOverflow)?;
            let audible = energy > 0.0 && energy / length as f64 >= floor;
            let offset = if audible {
                plan.shares_at(index, middle, &mut shares);
                effective_position(output, &shares, middle).map(|place| {
                    let own = object.position().position_at(middle);
                    [place[0] - own.x(), place[1] - own.y(), place[2] - own.z()]
                })
            } else {
                None
            };
            let Some(offset) = offset else {
                previous = None;
                continue;
            };
            let length_of =
                |vector: [f64; 3]| vector.iter().map(|value| value * value).sum::<f64>().sqrt();
            let distance = length_of(offset);
            drift.audible_blocks = drift.audible_blocks.saturating_add(1);
            drift.max_offset = drift.max_offset.max(distance);
            own_offsets.push(distance);
            offsets.push(distance);
            if let Some((before, before_energy)) = previous {
                let step = length_of([
                    offset[0] - before[0],
                    offset[1] - before[1],
                    offset[2] - before[2],
                ]);
                drift.steps = drift.steps.saturating_add(1);
                drift.max_step = drift.max_step.max(step);
                own_steps.push(step);
                steps.push(step);
                let pair = energy.min(before_energy);
                weight += pair;
                if !weight.is_finite() {
                    return Err(Error::EnergyOverflow {
                        object: object.id(),
                    });
                }
                if weight > 0.0 {
                    // 直接更新加权均值，避免有限总能量乘以步长时中间溢出。
                    weighted += (step - weighted) * (pair / weight);
                }
            }
            previous = Some((offset, energy));
        }
        drift.mean_offset = own_offsets.value;
        drift.mean_step = own_steps.value;
        objects.push(drift);
    }

    Ok(PositionDrift {
        objects,
        audible_blocks: offsets.count,
        mean_offset: offsets.value,
        steps: steps.count,
        mean_step: steps.value,
        energy_weighted_step: weighted,
    })
}

/// 以份额平方为权的输出对象位置加权平均；份额全为零时为 `None`。
fn effective_position(
    output: &SceneInfo,
    shares: &[(usize, f64)],
    sample: u64,
) -> Option<[f64; 3]> {
    let mut sum = [0.0_f64; 3];
    let mut total = 0.0_f64;
    for (slot, share) in shares.iter().copied() {
        let weight = share * share;
        let Some(target) = output.objects().get(slot) else {
            continue;
        };
        if weight > 0.0 {
            let place = target.position().position_at(sample);
            total += weight;
            for (sum, value) in sum.iter_mut().zip([place.x(), place.y(), place.z()]) {
                *sum += weight * value;
            }
        }
    }
    (total > 0.0).then(|| sum.map(|value| value / total))
}

/// 逐项更新的算术平均。
#[derive(Default)]
struct Mean {
    value: f64,
    count: usize,
}

impl Mean {
    fn push(&mut self, sample: f64) {
        self.count = self.count.saturating_add(1);
        self.value += (sample - self.value) / self.count as f64;
    }
}

/// 两个场景的采样率与长度一致，成员关系只引用存在的对象。
fn check_scenes(input: &SceneInfo, output: &SceneInfo, membership: &Membership) -> Result<()> {
    if input.sample_rate() != output.sample_rate() {
        return Err(Error::SampleRateMismatch {
            input: input.sample_rate(),
            output: output.sample_rate(),
        });
    }
    if input.frames() != output.frames() {
        return Err(Error::FrameCountMismatch {
            input: input.frames(),
            output: output.frames(),
        });
    }
    for row in membership.rows() {
        if input.index_of(row.input).is_none() {
            return Err(Error::UnknownInputObject { object: row.input });
        }
        if let Some(unknown) = row
            .outputs
            .iter()
            .find(|id| output.index_of(**id).is_none())
        {
            return Err(Error::UnknownOutputObject { object: *unknown });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{ClusterConfig, DiffuseRule, Planning, Sharing, plan};
    use crate::membership::{Assignment, MembershipRow};
    use crate::scene::{Position, PositionTimeline, SceneObject};
    use crate::synth::{self, SynthSpec};

    const SPEC: SynthSpec = SynthSpec {
        sample_rate: 48_000,
        frames: 48_000,
        seed: 20_261_116,
        amplitude: 0.5,
    };
    const BLOCK: u64 = 480;

    fn position(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    fn fixed(id: u64, level: f32, frames: usize, place: Position) -> SceneObject {
        SceneObject::new(
            ObjectId(id),
            vec![level; frames],
            PositionTimeline::fixed(place),
        )
    }

    fn scene(frames: u64, objects: Vec<SceneObject>) -> Scene {
        Scene::new(48_000, frames, objects).expect("测试场景应合法")
    }

    /// 全程不变的成员关系，每对为（输入，输出）。
    fn members(pairs: &[(u64, u64)]) -> Membership {
        let assignments: Vec<Assignment> = pairs
            .iter()
            .map(|(input, output)| Assignment {
                input: ObjectId(*input),
                output: ObjectId(*output),
            })
            .collect();
        Membership::fixed(&assignments).expect("成员关系应合法")
    }

    /// 只关心位置的输出场景：每个位置一个静音对象。
    fn targets(frames: u64, places: &[Position]) -> Scene {
        synth::silent(SynthSpec { frames, ..SPEC }, places).expect("输出场景应可生成")
    }

    #[test]
    fn identity_mapping_has_zero_error() {
        let a = position(-1.0, 1.0, 0.0);
        let b = position(1.0, 1.0, 0.0);
        let input = synth::crossing(SPEC, a, b).expect("场景应可生成");
        let result = geometric_spatial_error(&input, &input, &members(&[(0, 0), (1, 1)]), BLOCK)
            .expect("指标应可计算");
        assert_eq!(result.energy_weighted_distance, 0.0);
        assert!(result.total_energy > 0.0);
    }

    #[test]
    fn merging_coincident_objects_in_place_has_zero_error() {
        let place = position(0.25, 0.5, 0.0);
        let input = synth::coincident(SPEC, 3, place).expect("场景应可生成");
        let output = targets(SPEC.frames, &[place]);
        let result =
            geometric_spatial_error(&input, &output, &members(&[(0, 0), (1, 0), (2, 0)]), BLOCK)
                .expect("指标应可计算");
        assert_eq!(result.energy_weighted_distance, 0.0);
    }

    #[test]
    fn equal_energy_objects_merged_at_their_midpoint() {
        let input = scene(
            8,
            vec![
                fixed(0, 1.0, 8, position(-1.0, 0.0, 0.0)),
                fixed(1, 1.0, 8, position(1.0, 0.0, 0.0)),
            ],
        );
        let output = targets(8, &[position(0.0, 0.0, 0.0)]);
        let result = geometric_spatial_error(&input, &output, &members(&[(0, 0), (1, 0)]), 4)
            .expect("指标应可计算");
        assert_eq!(result.energy_weighted_distance, 1.0);
        assert_eq!(result.total_energy, 16.0);
    }

    #[test]
    fn distance_is_weighted_by_energy() {
        // 输出放在对象 0 处：对象 0 距离 0、能量 8；对象 1 距离 2、能量 8 × 0.25。
        let input = scene(
            8,
            vec![
                fixed(0, 1.0, 8, position(-1.0, 0.0, 0.0)),
                fixed(1, 0.5, 8, position(1.0, 0.0, 0.0)),
            ],
        );
        let output = targets(8, &[position(-1.0, 0.0, 0.0)]);
        let result = geometric_spatial_error(&input, &output, &members(&[(0, 0), (1, 0)]), 8)
            .expect("指标应可计算");
        assert_eq!(result.total_energy, 10.0);
        assert_eq!(result.energy_weighted_distance, 0.4);
    }

    #[test]
    fn keeping_objects_apart_beats_merging_them() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(8, vec![fixed(0, 1.0, 8, left), fixed(1, 1.0, 8, right)]);
        let output = targets(8, &[left, right]);
        let separate = geometric_spatial_error(&input, &output, &members(&[(0, 0), (1, 1)]), 4)
            .expect("指标应可计算");
        let swapped = geometric_spatial_error(&input, &output, &members(&[(0, 1), (1, 0)]), 4)
            .expect("指标应可计算");
        assert_eq!(separate.energy_weighted_distance, 0.0);
        assert_eq!(swapped.energy_weighted_distance, 2.0);
    }

    #[test]
    fn membership_is_looked_up_per_block() {
        // 对象在左侧；前半段归入左侧输出，后半段归入右侧输出。
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let input = scene(8, vec![fixed(0, 1.0, 8, left)]);
        let output = targets(8, &[left, right]);
        let membership = Membership::new(
            4,
            vec![MembershipRow {
                input: ObjectId(0),
                outputs: vec![ObjectId(0), ObjectId(1)],
            }],
        )
        .expect("成员关系应合法");
        let result =
            geometric_spatial_error(&input, &output, &membership, 2).expect("指标应可计算");
        assert_eq!(result.total_energy, 8.0);
        assert_eq!(result.energy_weighted_distance, 1.0);
    }

    #[test]
    fn silent_and_empty_inputs_report_zero_energy() {
        let place = position(1.0, 0.0, 0.0);
        let silent = synth::silent(SPEC, &[place]).expect("场景应可生成");
        let far = targets(SPEC.frames, &[position(-1.0, 0.0, 0.0)]);
        let result = geometric_spatial_error(&silent, &far, &members(&[(0, 0)]), BLOCK)
            .expect("指标应可计算");
        assert_eq!(result.energy_weighted_distance, 0.0);
        assert_eq!(result.total_energy, 0.0);

        let empty = scene(SPEC.frames, Vec::new());
        let result =
            geometric_spatial_error(&empty, &far, &members(&[]), BLOCK).expect("指标应可计算");
        assert_eq!(result.energy_weighted_distance, 0.0);
        assert_eq!(result.total_energy, 0.0);
    }

    #[test]
    fn crossing_objects_merged_at_the_crossing_point() {
        // 两个对象沿 X 轴匀速对向扫过 [-1, 1]，到静止中点的平均距离是 1/2。
        let a = position(-1.0, 1.0, 0.0);
        let b = position(1.0, 1.0, 0.0);
        let input = synth::crossing(SPEC, a, b).expect("场景应可生成");
        let output = targets(SPEC.frames, &[position(0.0, 1.0, 0.0)]);
        let result = geometric_spatial_error(&input, &output, &members(&[(0, 0), (1, 0)]), BLOCK)
            .expect("指标应可计算");
        assert!((result.energy_weighted_distance - 0.5).abs() < 0.01);
    }

    #[test]
    fn moving_object_against_following_and_static_targets() {
        let from = position(-1.0, 0.0, 0.0);
        let to = position(1.0, 0.0, 0.0);
        let input = synth::moving(SPEC, from, to).expect("场景应可生成");

        // 输出沿同一轨迹移动：误差为零。
        let following = geometric_spatial_error(&input, &input, &members(&[(0, 0)]), BLOCK)
            .expect("指标应可计算");
        assert_eq!(following.energy_weighted_distance, 0.0);

        // 输出停在起点：平均距离是路径长度的一半。
        let parked = geometric_spatial_error(
            &input,
            &targets(SPEC.frames, &[from]),
            &members(&[(0, 0)]),
            BLOCK,
        )
        .expect("指标应可计算");
        assert!((parked.energy_weighted_distance - 1.0).abs() < 0.01);
    }

    #[test]
    fn partial_and_oversized_blocks_are_supported() {
        let input = scene(10, vec![fixed(0, 1.0, 10, position(1.0, 0.0, 0.0))]);
        let output = targets(10, &[position(0.0, 0.0, 0.0)]);
        for block in [1, 3, 4, 10, 11, u64::MAX] {
            let result = geometric_spatial_error(&input, &output, &members(&[(0, 0)]), block)
                .expect("指标应可计算");
            assert_eq!(result.total_energy, 10.0);
            assert_eq!(result.energy_weighted_distance, 1.0);
        }
    }

    #[test]
    fn rejects_zero_block_length() {
        let input = scene(4, Vec::new());
        assert_eq!(
            geometric_spatial_error(&input, &input, &members(&[]), 0),
            Err(Error::ZeroBlockLength)
        );
    }

    #[test]
    fn rejects_mismatched_scenes() {
        let input = scene(4, Vec::new());
        let other_rate = Scene::new(44_100, 4, Vec::new()).expect("测试场景应合法");
        let other_length = scene(5, Vec::new());
        assert_eq!(
            geometric_spatial_error(&input, &other_rate, &members(&[]), 4),
            Err(Error::SampleRateMismatch {
                input: 48_000,
                output: 44_100,
            })
        );
        assert_eq!(
            geometric_spatial_error(&input, &other_length, &members(&[]), 4),
            Err(Error::FrameCountMismatch {
                input: 4,
                output: 5,
            })
        );
    }

    #[test]
    fn rejects_invalid_membership() {
        let place = position(0.0, 0.0, 0.0);
        let input = scene(4, vec![fixed(0, 1.0, 4, place), fixed(1, 1.0, 4, place)]);
        let output = targets(4, &[place]);
        let run =
            |pairs: &[(u64, u64)]| geometric_spatial_error(&input, &output, &members(pairs), 4);
        assert_eq!(
            run(&[(0, 0), (1, 0), (9, 0)]),
            Err(Error::UnknownInputObject {
                object: ObjectId(9)
            })
        );
        assert_eq!(
            run(&[(0, 0), (1, 3)]),
            Err(Error::UnknownOutputObject {
                object: ObjectId(3)
            })
        );
        assert_eq!(
            run(&[(0, 0)]),
            Err(Error::UnassignedObject {
                object: ObjectId(1)
            })
        );
    }

    #[test]
    fn object_without_membership_blocks_is_unassigned() {
        let place = position(0.0, 0.0, 0.0);
        let input = scene(4, vec![fixed(0, 1.0, 4, place)]);
        let output = targets(4, &[place]);
        let membership = Membership::new(
            4,
            vec![MembershipRow {
                input: ObjectId(0),
                outputs: Vec::new(),
            }],
        )
        .expect("成员关系应合法");
        assert_eq!(
            geometric_spatial_error(&input, &output, &membership, 4),
            Err(Error::UnassignedObject {
                object: ObjectId(0)
            })
        );
    }

    /// 每行给出一个输入对象在各成员块内的归属，块长为 4。
    fn blocked(rows: &[(u64, &[u64])]) -> Membership {
        let rows = rows
            .iter()
            .map(|(input, outputs)| MembershipRow {
                input: ObjectId(*input),
                outputs: outputs.iter().copied().map(ObjectId).collect(),
            })
            .collect();
        Membership::new(4, rows).expect("成员关系应合法")
    }

    fn levels(id: u64, blocks: &[f32]) -> SceneObject {
        let pcm = blocks.iter().flat_map(|level| [*level; 4]).collect();
        SceneObject::new(
            ObjectId(id),
            pcm,
            PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
        )
    }

    #[test]
    fn switch_activity_separates_sounding_switches_from_silent_ones() {
        // 每块 4 个样本，能量为 4 × 电平²。
        let input = scene(
            20,
            vec![
                // 全程发声，换簇两次：能量 min(4, 1) 与 min(1, 1)。
                levels(0, &[1.0, 0.5, 0.5, 0.5, 0.5]),
                // 换簇都紧邻静音：一次换出到静音块，一次从静音块换入。
                levels(1, &[1.0, 0.0, 0.0, 1.0, 1.0]),
                // 不换簇。
                levels(2, &[1.0, 1.0, 1.0, 1.0, 1.0]),
            ],
        );
        let membership = blocked(&[
            (0, &[0, 1, 0, 0, 0]),
            (1, &[0, 1, 1, 0, 0]),
            (2, &[2, 2, 2, 2, 2]),
        ]);
        let activity = switch_activity(&input, &membership).expect("统计应成功");
        assert_eq!(activity.switches, 4);
        assert_eq!(activity.switches, membership.switch_count());
        assert_eq!(activity.sounding_switches, 2);
        assert_eq!(activity.switched_energy, 1.0 + 1.0);
        assert_eq!(activity.total_energy, 8.0 + 12.0 + 20.0);
    }

    #[test]
    fn switch_activity_holds_the_last_membership_block() {
        // 最后一块可以完整或不足一块；隐式延续与显式重复归属应得到相同统计。
        for frames in [10_u32, 12] {
            let input = scene(
                u64::from(frames),
                vec![fixed(0, 1.0, frames as usize, position(0.0, 0.0, 0.0))],
            );
            let held = switch_activity(&input, &blocked(&[(0, &[0, 1])])).expect("统计应成功");
            let explicit =
                switch_activity(&input, &blocked(&[(0, &[0, 1, 1])])).expect("统计应成功");
            assert_eq!(held, explicit);
            assert_eq!(
                held,
                SwitchActivity {
                    switches: 1,
                    sounding_switches: 1,
                    switched_energy: 4.0,
                    total_energy: f64::from(frames),
                }
            );

            let single = switch_activity(&input, &blocked(&[(0, &[0])])).expect("统计应成功");
            let fixed = switch_activity(&input, &members(&[(0, 0)])).expect("统计应成功");
            assert_eq!(single, fixed);
        }
    }

    #[test]
    fn switch_activity_ignores_membership_blocks_outside_the_scene() {
        let membership = blocked(&[(0, &[0, 0, 1, 2])]);
        let input = scene(10, vec![fixed(0, 1.0, 10, position(0.0, 0.0, 0.0))]);
        assert_eq!(
            switch_activity(&input, &membership).expect("统计应成功"),
            SwitchActivity {
                switches: 1,
                sounding_switches: 1,
                switched_energy: 2.0,
                total_energy: 10.0,
            }
        );

        let empty = scene(0, vec![fixed(0, 1.0, 0, position(0.0, 0.0, 0.0))]);
        let without_blocks = blocked(&[(0, &[])]);
        for (input, membership) in [(&empty, &membership), (&input, &without_blocks)] {
            assert_eq!(
                switch_activity(input, membership).expect("统计应成功"),
                SwitchActivity {
                    switches: 0,
                    sounding_switches: 0,
                    switched_energy: 0.0,
                    total_energy: 0.0,
                }
            );
        }
    }

    #[test]
    fn switch_activity_handles_fixed_empty_and_partial_memberships() {
        let input = scene(10, vec![fixed(0, 1.0, 10, position(0.0, 0.0, 0.0))]);

        let none = switch_activity(&input, &members(&[(0, 0)])).expect("统计应成功");
        assert_eq!(none.switches, 0);
        assert_eq!(none.switched_energy, 0.0);
        assert_eq!(none.total_energy, 10.0);

        // 最后一块只有 2 个样本。
        let partial = switch_activity(&input, &blocked(&[(0, &[0, 0, 1])])).expect("统计应成功");
        assert_eq!(partial.switches, 1);
        assert_eq!(partial.sounding_switches, 1);
        assert_eq!(partial.switched_energy, 2.0);

        // 没有登记的对象不参与统计。
        let empty = switch_activity(&input, &members(&[])).expect("统计应成功");
        assert_eq!(empty.switches, 0);
        assert_eq!(empty.total_energy, 0.0);

        assert_eq!(
            switch_activity(&input, &members(&[(7, 0)])),
            Err(Error::UnknownInputObject {
                object: ObjectId(7)
            })
        );
    }

    #[test]
    fn switch_activity_does_not_measure_uncovered_objects() {
        let place = position(0.0, 0.0, 0.0);
        let input = scene(
            4,
            vec![
                fixed(0, 1.0, 4, place).with_gain(0.5),
                fixed(1, 1.0, 4, place).with_gain(f64::MAX),
            ],
        );
        assert_eq!(
            switch_activity(&input, &members(&[(0, 3)])),
            Ok(SwitchActivity {
                total_energy: 1.0,
                ..SwitchActivity::default()
            })
        );
        for membership in [members(&[]), blocked(&[(1, &[])])] {
            assert_eq!(
                switch_activity(&input, &membership),
                Ok(SwitchActivity::default())
            );
        }
        // 登记后仍须报告溢出；空行中的未知身份也仍须校验。
        assert_eq!(
            switch_activity(&input, &members(&[(1, 3)])),
            Err(Error::EnergyOverflow {
                object: ObjectId(1)
            })
        );
        assert_eq!(
            switch_activity(&input, &blocked(&[(9, &[])])),
            Err(Error::UnknownInputObject {
                object: ObjectId(9)
            })
        );
    }

    #[test]
    fn metrics_weight_by_the_effective_signal() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        // 同一组有效信号的两种写法：增益放在元数据里，或预先乘进 PCM。
        let scaled = scene(
            8,
            vec![
                fixed(0, 0.25, 8, left).with_gain(4.0),
                fixed(1, 1.0, 8, right).with_gain(0.5),
                fixed(2, 1.0, 8, right).with_gain(0.0),
            ],
        );
        let baked = scene(
            8,
            vec![
                fixed(0, 1.0, 8, left),
                fixed(1, 0.5, 8, right),
                fixed(2, 0.0, 8, right),
            ],
        );
        let output = targets(8, &[left]);
        let membership = blocked(&[(0, &[0, 0]), (1, &[0, 0]), (2, &[0, 0])]);
        let error = geometric_spatial_error(&scaled, &output, &membership, 4).expect("应可计算");
        assert_eq!(
            error,
            geometric_spatial_error(&baked, &output, &membership, 4).expect("应可计算")
        );
        // 对象 0 距离 0、能量 8；对象 1 距离 2、能量 2；对象 2 没有能量。
        assert_eq!(error.total_energy, 10.0);
        assert_eq!(error.energy_weighted_distance, 0.4);

        let switching = blocked(&[(0, &[0, 1]), (1, &[1, 0]), (2, &[0, 1])]);
        let activity = switch_activity(&scaled, &switching).expect("统计应成功");
        assert_eq!(
            activity,
            switch_activity(&baked, &switching).expect("统计应成功")
        );
        assert_eq!(
            activity,
            SwitchActivity {
                switches: 3,
                sounding_switches: 2,
                switched_energy: 4.0 + 1.0,
                total_energy: 10.0,
            }
        );
    }

    #[test]
    fn finite_effective_energy_survives_extreme_gain_scaling() {
        let left = position(-1.0, 0.0, 0.0);
        let output = targets(2, &[position(1.0, 0.0, 0.0)]);
        let membership = members(&[(0, 0)]);
        for (pcm, gain) in [(1e-30_f32, 1e160), (1e38_f32, 1e-170), (1.0, 7e153)] {
            let input = scene(2, vec![fixed(0, pcm, 2, left).with_gain(gain)]);
            let effective = f64::from(pcm) * gain;
            let expected = 2.0 * effective * effective;
            let error = geometric_spatial_error(&input, &output, &membership, 2)
                .expect("有效能量可由 f64 表示");
            assert!(error.total_energy.is_finite());
            assert!((error.total_energy / expected - 1.0).abs() < 1e-12);
            assert_eq!(error.energy_weighted_distance, 2.0);
            let activity = switch_activity(&input, &membership).expect("统计应成功");
            assert!((activity.total_energy / expected - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn silent_pcm_with_a_large_gain_still_has_zero_energy() {
        let place = position(0.0, 0.0, 0.0);
        let input = scene(4, vec![fixed(0, 0.0, 4, place).with_gain(f64::MAX)]);
        let membership = Membership::new(
            2,
            vec![MembershipRow {
                input: ObjectId(0),
                outputs: vec![ObjectId(0), ObjectId(1)],
            }],
        )
        .expect("成员关系应合法");
        assert_eq!(
            switch_activity(&input, &membership).expect("统计应成功"),
            SwitchActivity {
                switches: 1,
                sounding_switches: 0,
                switched_energy: 0.0,
                total_energy: 0.0,
            }
        );
    }

    #[test]
    fn energy_overflow_is_reported_for_blocks_and_scene_totals() {
        let place = position(0.0, 0.0, 0.0);
        let output = targets(2, &[place]);
        // 单个样本平方溢出、对象块内求和溢出，以及跨对象累计溢出。
        for (input, membership, object) in [
            (
                scene(2, vec![fixed(0, 1.0, 2, place).with_gain(f64::MAX)]),
                members(&[(0, 0)]),
                ObjectId(0),
            ),
            (
                scene(2, vec![fixed(0, 1.0, 2, place).with_gain(1e154)]),
                members(&[(0, 0)]),
                ObjectId(0),
            ),
            (
                scene(
                    2,
                    vec![
                        fixed(0, 1.0, 2, place).with_gain(7e153),
                        fixed(1, 1.0, 2, place).with_gain(7e153),
                    ],
                ),
                members(&[(0, 0), (1, 0)]),
                ObjectId(1),
            ),
        ] {
            assert_eq!(
                switch_activity(&input, &membership),
                Err(Error::EnergyOverflow { object })
            );
            // 单样本分析块同时覆盖跨块累计溢出的路径。
            for block in [1, 2] {
                assert_eq!(
                    geometric_spatial_error(&input, &output, &membership, block),
                    Err(Error::EnergyOverflow { object })
                );
            }
        }
    }

    #[test]
    fn energy_based_metrics_match_the_scene_versions() {
        let paths = [
            (position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)),
            (position(0.0, -1.0, 0.0), position(0.0, 1.0, 0.0)),
            (position(0.0, 0.0, 0.0), position(0.0, 0.0, 1.0)),
        ];
        let gating = synth::Gating {
            min_sounding_frames: 200,
            max_sounding_frames: 2_000,
            min_silent_frames: 200,
            max_silent_frames: 2_000,
        };
        let input = synth::intermittent(SPEC, &paths, gating).expect("合成场景应合法");
        let config = crate::cluster::ClusterConfig {
            budget: 2,
            block_frames: BLOCK,
            crossfade_frames: 16,
            planning: crate::cluster::Planning::PerBlock,
            diffuse: crate::cluster::DiffuseRule::Zero,
        };
        let result = crate::cluster::cluster(&input, config).expect("聚类应成功");
        let energies = Energies::of(&input, BLOCK).expect("能量应可计算");
        let (input_info, output_info) = (input.info(), result.scene.info());
        assert_eq!(
            switch_activity_of(&input_info, &energies, &result.membership),
            switch_activity(&input, &result.membership)
        );
        assert_eq!(
            geometric_spatial_error_of(&input_info, &energies, &output_info, &result.membership),
            geometric_spatial_error(&input, &result.scene, &result.membership, BLOCK)
        );
        let coarse = Energies::of(&input, BLOCK * 2).expect("能量应可计算");
        assert_eq!(
            switch_activity_of(&input_info, &coarse, &result.membership),
            Err(Error::BlockLengthMismatch {
                expected: BLOCK,
                actual: BLOCK * 2
            })
        );
        // 全程不变的成员关系不可能换簇，能量的块长不限。
        let fixed = members(&[(0, 0), (1, 0), (2, 0)]);
        let activity = switch_activity_of(&input_info, &energies, &fixed).expect("统计应成功");
        assert_eq!(activity.switches, 0);
        let whole = switch_activity(&input, &fixed).expect("统计应成功");
        assert!((activity.total_energy / whole.total_energy - 1.0).abs() < 1e-12);
    }

    fn drift_config(budget: usize, block_frames: u64, planning: Planning) -> ClusterConfig {
        ClusterConfig {
            budget,
            block_frames,
            crossfade_frames: 0,
            planning,
            diffuse: DiffuseRule::Zero,
        }
    }

    fn planned(input: &Scene, config: ClusterConfig) -> ClusterPlan {
        let energies = Energies::of(input, config.block_frames).expect("能量应可计算");
        plan(&input.info(), &energies, config).expect("规划应成功")
    }

    /// 安静的对象 0 在左侧全程发声；响的对象 1 在右侧，只在第 0、2 块发声。块长 4。
    fn pulled_scene() -> Scene {
        let loud: Vec<f32> = (0..16_usize)
            .map(|frame| if (frame / 4) % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        scene(
            16,
            vec![
                fixed(0, 0.1, 16, position(-1.0, 0.0, 0.0)),
                SceneObject::new(
                    ObjectId(1),
                    loud,
                    PositionTimeline::fixed(position(1.0, 0.0, 0.0)),
                ),
            ],
        )
    }

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= 1e-6 * expected.abs().max(1.0)
    }

    #[test]
    fn pass_through_has_no_drift_even_for_moving_objects() {
        let input = synth::crossing(SPEC, position(-1.0, 1.0, 0.0), position(1.0, -1.0, 0.5))
            .expect("场景应可生成");
        let plan = planned(&input, drift_config(2, BLOCK, Planning::PerBlock));
        let drift =
            position_drift(&input, &plan, BLOCK, DriftConfig::default()).expect("指标应可计算");
        assert_eq!(drift.audible_blocks, 200);
        assert_eq!(drift.steps, 198);
        assert_eq!(drift.mean_offset, 0.0);
        assert_eq!(drift.mean_step, 0.0);
        assert_eq!(drift.energy_weighted_step, 0.0);
        assert!(drift.objects.iter().all(|object| object.max_offset == 0.0));
    }

    #[test]
    fn a_quiet_object_is_pulled_back_and_forth_by_a_dynamic_cluster() {
        let input = pulled_scene();
        let plan = planned(&input, drift_config(1, 4, Planning::PerBlock));
        let drift = position_drift(&input, &plan, 4, DriftConfig::default()).expect("指标应可计算");
        // 对象 1 发声时质心在 (0.01 × (−1) + 1) / 1.01，对象 0 被拉到那里；对象 1 静音时质心回到对象 0。
        let centroid = (1.0 - 0.01) / 1.01;
        let pulled = centroid + 1.0;
        let quiet = *drift.objects.first().expect("对象应有统计");
        assert_eq!(quiet.input, ObjectId(0));
        assert_eq!((quiet.audible_blocks, quiet.steps), (4, 3));
        assert!(close(quiet.mean_offset, pulled / 2.0));
        assert!(close(quiet.max_offset, pulled));
        assert!(close(quiet.mean_step, pulled));
        assert!(close(quiet.max_step, pulled));
        // 对象 1 隔块发声，没有相邻的计入块。
        let loud = *drift.objects.get(1).expect("对象应有统计");
        assert_eq!((loud.audible_blocks, loud.steps), (2, 0));
        assert!(close(loud.mean_offset, 1.0 - centroid));
        assert_eq!(loud.mean_step, 0.0);
        assert_eq!((drift.audible_blocks, drift.steps), (6, 3));
        assert!(close(
            drift.mean_offset,
            (2.0 * pulled + 2.0 * (1.0 - centroid)) / 6.0
        ));
        assert!(close(drift.mean_step, pulled));
        assert!(close(drift.energy_weighted_step, pulled));
    }

    #[test]
    fn a_fixed_cluster_offsets_the_quiet_object_without_drift() {
        let input = pulled_scene();
        let sharing = Sharing::Distance {
            neighbours: 1,
            rolloff: 1.0,
            law: 1.0,
        };
        let plan = planned(&input, drift_config(1, 4, Planning::Panned { sharing }));
        let drift = position_drift(&input, &plan, 4, DriftConfig::default()).expect("指标应可计算");
        let quiet = *drift.objects.first().expect("对象应有统计");
        assert_eq!((quiet.audible_blocks, quiet.steps), (4, 3));
        assert!(quiet.mean_offset > 0.0);
        assert!(close(quiet.max_offset, quiet.mean_offset));
        assert_eq!(quiet.mean_step, 0.0);
        assert_eq!(drift.mean_step, 0.0);
    }

    #[test]
    fn effective_position_uses_squared_shares() {
        let output = targets(4, &[position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)]).info();
        let [x, y, z] = effective_position(&output, &[(0, 0.75), (1, 0.25)], 2)
            .expect("有非零份额时应有有效位置");
        assert!(close(x, -0.8));
        assert_eq!([y, z], [0.0, 0.0]);
    }

    #[test]
    fn blocks_below_the_floor_are_left_out() {
        let input = pulled_scene();
        let plan = planned(&input, drift_config(1, 4, Planning::PerBlock));
        // 对象 0 的均方值是 0.01，即 −20 dBFS；底限 −10 dBFS 时只剩对象 1 的两块。
        let drift = position_drift(&input, &plan, 4, DriftConfig { floor_dbfs: -10.0 })
            .expect("指标应可计算");
        assert_eq!(
            drift.objects.first().expect("对象应有统计").audible_blocks,
            0
        );
        assert_eq!(
            drift.objects.first().expect("对象应有统计").mean_offset,
            0.0
        );
        assert_eq!((drift.audible_blocks, drift.steps), (2, 0));
        assert_eq!(drift.energy_weighted_step, 0.0);
        // 恰好等于底限的块计入。
        let drift = position_drift(&input, &plan, 4, DriftConfig { floor_dbfs: -20.0 })
            .expect("指标应可计算");
        assert_eq!(
            drift.objects.first().expect("对象应有统计").audible_blocks,
            4
        );
    }

    #[test]
    fn evaluation_blocks_are_independent_of_planning_blocks_and_streaming_matches() {
        let input = pulled_scene();
        let plan = planned(&input, drift_config(1, 4, Planning::PerBlock));
        let energies = Energies::of(&input, 8).expect("能量应可计算");
        let streamed = position_drift_of(&input.info(), &energies, &plan, DriftConfig::default())
            .expect("指标应可计算");
        let whole = position_drift(&input, &plan, 8, DriftConfig::default()).expect("指标应可计算");
        assert_eq!(streamed, whole);
        // 评价块长 8 时块中点在采样 4 和 12，都落在对象 1 静音的规划块里。
        assert_eq!(
            whole.objects.first().expect("对象应有统计").audible_blocks,
            2
        );
        assert_eq!(whole.mean_step, 0.0);
    }

    #[test]
    fn position_drift_rejects_invalid_input() {
        let input = pulled_scene();
        let plan = planned(&input, drift_config(1, 4, Planning::PerBlock));
        assert_eq!(
            position_drift(&input, &plan, 0, DriftConfig::default()),
            Err(Error::ZeroBlockLength)
        );
        for floor_dbfs in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -4_000.0,
            4_000.0,
        ] {
            assert_eq!(
                position_drift(&input, &plan, 4, DriftConfig { floor_dbfs }),
                Err(Error::InvalidFloor),
                "{floor_dbfs}"
            );
        }
        let shorter = scene(8, vec![fixed(0, 0.1, 8, position(-1.0, 0.0, 0.0))]);
        assert_eq!(
            position_drift(&shorter, &plan, 4, DriftConfig::default()),
            Err(Error::FrameCountMismatch {
                input: 8,
                output: 16
            })
        );
        let single = scene(16, vec![fixed(0, 0.1, 16, position(-1.0, 0.0, 0.0))]);
        assert_eq!(
            position_drift(&single, &plan, 4, DriftConfig::default()),
            Err(Error::ChannelCountMismatch {
                expected: 2,
                actual: 1
            })
        );
        let other = Energies::of(&single, 4).expect("能量应可计算");
        assert!(matches!(
            position_drift_of(&input.info(), &other, &plan, DriftConfig::default()),
            Err(Error::ChannelCountMismatch { .. })
        ));
    }

    #[test]
    fn position_drift_rejects_reordered_inputs() {
        let input = pulled_scene();
        let reordered = scene(
            input.frames(),
            input.objects().iter().rev().cloned().collect(),
        );
        let info = reordered.info();
        let energies = Energies::of(&reordered, 4).expect("能量应可计算");
        let config = DriftConfig::default();
        let expected = Err(Error::PlanInputMismatch {
            index: 0,
            expected: ObjectId(0),
            actual: ObjectId(1),
        });
        // 混合规划和直通规划的路由都按原输入顺序索引。
        for budget in [1, 2] {
            let plan = planned(&input, drift_config(budget, 4, Planning::PerBlock));
            assert_eq!(position_drift_of(&info, &energies, &plan, config), expected);
            assert_eq!(position_drift(&reordered, &plan, 4, config), expected);
        }
    }
}
