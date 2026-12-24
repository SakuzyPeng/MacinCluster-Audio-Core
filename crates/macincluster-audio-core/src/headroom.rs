//! 净空：把超满幅的对象衰减到上限以内，并用对象增益补回。
//!
//! 聚类把成员直接求和，输出样本可能超过标称满幅，而定点的母版容器放不下这样的样本。
//! [`fit`] 逐对象处理：采样峰值不超过上限的对象原样保留；超过的对象把 PCM 整体衰减，
//! 并把增益放大同样的倍数。对象的有效信号 `pcm × gain` 因此不变，渲染结果和节目响度也不变。
//!
//! 系数对每个对象全程不变，所以不会让电平随时间起伏；只衰减，不放大。
//! 这一步独立于聚类，对任何场景都可以使用。
//!
//! 它的目的只是让样本能存进定点容器，所以按采样峰值判断就够了：容器保存的是样本值本身。
//! 采样点之间的真峰值关系到渲染之后的重建信号，而这一步不改变有效信号，对它没有影响。
//!
//! # 目标格式的增益范围
//!
//! 补回的增益要写进目标格式，而各格式能表示的增益不同，由 [`Compensation`] 说明。
//! 记对象原有增益为 `g`、采样峰值为 `p`，把峰值压到上限 `c` 至少需要把增益提高到 `g × p / c`。
//!
//! - [`Compensation::Unbounded`]：增益正好取这个值。
//! - [`Compensation::Limited`]：同上，但这个值超过 `max` 时报错。
//! - [`Compensation::Steps`]：增益取不小于这个值的最小一档 `G`，PCM 乘以 `g / G`。
//!   写进目标格式的增益正好是 `G`，有效信号不受量化影响；代价是 PCM 比必要的多衰减不到一档。
//!   所需的值超过最大一档时报错。
//!
//! 超出范围时返回 [`Error::CompensationUnavailable`]，不悄悄改变电平，
//! 由调用方改用别的办法，例如全节目统一衰减；后者会改变节目响度，这里不提供。
//! 约束只作用于被处理的对象：没有超限的对象原样保留，即使它原有的增益不在给定档位上。
//! 范围判断精确比较 `p × g` 与 `c × G`，避免中间除法的舍入误判最大档位。
//! 连续增益必要时向上舍入到可用的 `f64` 值。
//!
//! # 流式处理
//!
//! [`fit`] 需要整段 PCM。PCM 不在内存里时分两步：先用 [`peak`] 按片段求出各对象的采样峰值，
//! 再由 [`prepare`] 决定系数，然后用 [`HeadroomPlan::apply`] 按片段缩放。
//! 两种做法的结果逐位相同。
//!
//! 缩放后转回 `f32` 会有舍入误差。若回转后的 PCM 相对误差超过 `f32::EPSILON`，
//! 返回 [`Error::HeadroomPrecisionLoss`]；零增益对象不作此检查。
//! 衰减系数无法由有限 `f64` 表示时返回 [`Error::HeadroomAttenuationOverflow`]。
//!
//! 本 crate 不内置任何格式的档位表。作为例子，AC-4 的 OAMD 对象增益以 1 dB 为一档，
//! 最大 +15 dB，即线性约 5.6234，对应的档位是 `10^(n/20)`，`n` 取 1 到 15；另有静音表示，0 dB 可由默认增益表示。
//! 依据是 ETSI TS 103 190-2 V1.3.1 §6.3.9.7 的表 101、102，已按规范原文核对，
//! 与 [MacinDecode-AC4-Core](https://github.com/SakuzyPeng/MacinDecode-AC4-Core) 对 `object_gain_value` 码值的解释一致。
//!
//! # 来源与局限
//!
//! 做法是工程选择，不出自文献。已知局限：
//!
//! - 衰减后的 PCM 在写入定点容器时分辨率相应降低，衰减 `2^n` 倍约损失 `n` 位。
//! - 没有增益的声道（如 bed）不能这样处理；当前场景模型里也没有这类声道。

use crate::error::{Error, Result};
use crate::scene::{ObjectId, ObjectInfo, Scene, SceneInfo, SceneObject};
use crate::synth::buffer;

/// 目标格式允许的对象增益，含义见[模块文档](self#目标格式的增益范围)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Compensation<'a> {
    /// 增益可取任意值。
    Unbounded,
    /// 增益可取不超过 `max` 的任意值；`max` 须为有限正数。
    Limited {
        /// 允许的最大线性增益。
        max: f64,
    },
    /// 增益只能取给定的线性值，须为有限正数并严格升序。
    Steps(&'a [f64]),
}

impl Compensation<'_> {
    fn validate(self) -> Result<()> {
        let valid = |gain: f64| gain.is_finite() && gain > 0.0;
        let acceptable = match self {
            Self::Unbounded => true,
            Self::Limited { max } => valid(max),
            Self::Steps(steps) => {
                steps.iter().all(|step| valid(*step))
                    && steps.iter().zip(steps.iter().skip(1)).all(|(a, b)| a < b)
            }
        };
        if acceptable {
            Ok(())
        } else {
            Err(Error::InvalidCompensation)
        }
    }

    /// 能把峰值压到上限的可用增益；没有时为 `None`。调用方已排除零增益。
    fn gain_for(self, gain: f64, peak: f32, ceiling: f32) -> Option<f64> {
        let input = positive_product_key(f64::from(peak), gain);
        let enough = |candidate| input <= positive_product_key(f64::from(ceiling), candidate);
        let mut required = (gain * (f64::from(peak) / f64::from(ceiling))).min(f64::MAX);
        // 除法再乘法可能向下舍入；用精确比较将连续增益调到足够的可表示值。
        while required.is_finite() && !enough(required) {
            required = required.next_up();
        }
        match self {
            Self::Unbounded => Some(required),
            Self::Limited { max } => enough(max).then_some(required.min(max)),
            Self::Steps(steps) => steps.iter().copied().find(|step| enough(*step)),
        }
    }
}

/// 有限正数乘积的精确排序键。两个 53 位有效数的乘积最多 106 位，能放进 `u128`。
/// 有效数左移到最高位后，先比较调整后的指数，再比较有效数即可，无浮点舍入或溢出。
#[expect(
    clippy::arithmetic_side_effects,
    reason = "有效数各不超过 53 位，指数取自 11 位字段，乘积和指数运算均不会溢出"
)]
fn positive_product_key(a: f64, b: f64) -> (i32, u128) {
    debug_assert!(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0);
    let parts = |value: f64| {
        let bits = value.to_bits();
        let exponent = (bits >> 52) as i32;
        let fraction = bits & ((1_u64 << 52) - 1);
        let significand = if exponent == 0 {
            fraction
        } else {
            fraction | (1_u64 << 52)
        };
        (exponent.max(1) - 1075, u128::from(significand))
    };
    let (a_exponent, a_significand) = parts(a);
    let (b_exponent, b_significand) = parts(b);
    let product = a_significand * b_significand;
    let shift = product.leading_zeros();
    (a_exponent + b_exponent - shift as i32, product << shift)
}

/// [`fit`] 的结果。
#[derive(Debug, Clone, PartialEq)]
pub struct Headroom {
    /// 处理后的场景，对象的身份、位置和顺序与输入一致。
    pub scene: Scene,
    /// 每个对象的处理记录，顺序与场景对象一致。
    pub objects: Vec<ObjectHeadroom>,
}

/// 一个对象的净空处理记录。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectHeadroom {
    /// 对象身份。
    pub id: ObjectId,
    /// 处理前 PCM 的采样峰值，即样本绝对值的最大值。
    pub peak: f32,
    /// PCM 被除以的系数，同时也是增益被乘以的系数；未处理的对象为 1。
    /// 按档位补偿时它可能略大于把峰值压到上限所需的值。
    pub attenuation: f64,
}

/// 一段 PCM 的采样峰值，即样本绝对值的最大值。按片段求出后取最大值，与整段一次求出相同。
/// 含非有限样本时返回正无穷，使跨片段取最大值仍保留错误，由 [`prepare`] 拒绝。
/// [`HeadroomPlan::apply`] 另行校验样本并报告其绝对位置。
#[must_use]
pub fn peak(pcm: &[f32]) -> f32 {
    pcm.iter()
        .try_fold(0.0_f32, |peak, sample| {
            sample.is_finite().then(|| peak.max(sample.abs()))
        })
        .unwrap_or(f32::INFINITY)
}

/// 一个对象的缩放方式。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scaling {
    /// PCM 乘以的系数。
    scale: f64,
    /// PCM 被除以的系数，用于回转检查。
    attenuation: f64,
    /// 是否检查回转误差；零增益对象不检查。
    checked: bool,
}

/// 为一个对象决定处理方式：处理记录、缩放方式（不处理时为 `None`）和处理后的增益。
fn decide(
    object: &ObjectInfo,
    peak: f32,
    ceiling: f32,
    compensation: Compensation<'_>,
) -> Result<(ObjectHeadroom, Option<Scaling>, f64)> {
    let id = object.id();
    if !peak.is_finite() || peak < 0.0 {
        return Err(Error::InvalidPeak { object: id });
    }
    if peak <= ceiling {
        let record = ObjectHeadroom {
            id,
            peak,
            attenuation: 1.0,
        };
        return Ok((record, None, object.gain()));
    }
    // 零增益对象只衰减 PCM；其他对象按实际授予的增益计算缩放系数。
    let needed = f64::from(peak) / f64::from(ceiling);
    let granted = if object.gain() == 0.0 {
        0.0
    } else {
        compensation
            .gain_for(object.gain(), peak, ceiling)
            .ok_or(Error::CompensationUnavailable { object: id })?
    };
    if !granted.is_finite() {
        return Err(Error::InvalidGain { object: id });
    }
    let (attenuation, scale) = if object.gain() == 0.0 {
        (needed, f64::from(ceiling) / f64::from(peak))
    } else {
        (granted / object.gain(), object.gain() / granted)
    };
    if !attenuation.is_finite() {
        return Err(Error::HeadroomAttenuationOverflow { object: id });
    }
    let record = ObjectHeadroom {
        id,
        peak,
        attenuation,
    };
    let scaling = Scaling {
        scale,
        attenuation,
        checked: object.gain() > 0.0,
    };
    Ok((record, Some(scaling), granted))
}

/// 按缩放方式处理一段 PCM，`start` 是这一段在场景内的起点。
fn scale(scaling: Scaling, ceiling: f32, id: ObjectId, start: u64, pcm: &mut [f32]) -> Result<()> {
    for (index, sample) in pcm.iter_mut().enumerate() {
        // 钳制只吸收缩放与转回 f32 时的舍入。回转检查在原 PCM 的量级上计算，
        // 避免直接比较有效信号时被极小或极大的对象增益掩盖误差。
        let fitted = ((f64::from(*sample) * scaling.scale) as f32).clamp(-ceiling, ceiling);
        let restored = f64::from(fitted) * scaling.attenuation;
        let tolerance = f64::from(sample.abs()) * f64::from(f32::EPSILON);
        if scaling.checked && (restored - f64::from(*sample)).abs() > tolerance {
            let index = u64::try_from(index).unwrap_or(u64::MAX);
            return Err(Error::HeadroomPrecisionLoss {
                object: id,
                sample: start.saturating_add(index),
            });
        }
        *sample = fitted;
    }
    Ok(())
}

fn check(ceiling: f32, compensation: Compensation<'_>) -> Result<()> {
    if !(ceiling > 0.0 && ceiling <= 1.0) {
        return Err(Error::InvalidCeiling);
    }
    compensation.validate()
}

/// 把场景里采样峰值超过 `ceiling` 的对象衰减到 `ceiling` 以内，并按 `compensation`
/// 允许的增益补回，做法见[模块文档](self)。
///
/// # Errors
///
/// - `ceiling` 不在 `(0, 1]` 内：[`Error::InvalidCeiling`]。
/// - `compensation` 的参数不合法：[`Error::InvalidCompensation`]。
/// - 某个对象所需的增益超出 `compensation` 允许的范围：[`Error::CompensationUnavailable`]。
/// - 补回后的增益溢出为非有限值：[`Error::InvalidGain`]。
/// - 衰减系数超出有限 `f64` 范围：[`Error::HeadroomAttenuationOverflow`]。
/// - 非零增益对象的 PCM 缩放、回转误差超过 `f32::EPSILON`：[`Error::HeadroomPrecisionLoss`]。
/// - 输出缓冲无法分配：[`Error::FrameCountTooLarge`]。
pub fn fit(scene: &Scene, ceiling: f32, compensation: Compensation<'_>) -> Result<Headroom> {
    check(ceiling, compensation)?;
    let mut objects = Vec::new();
    let mut records = Vec::new();
    for object in scene.objects() {
        let (record, scaling, granted) =
            decide(&object.info(), peak(object.pcm()), ceiling, compensation)?;
        records.push(record);
        let Some(scaling) = scaling else {
            objects.push(object.clone());
            continue;
        };
        let (mut pcm, _) = buffer(scene.frames())?;
        pcm.extend_from_slice(object.pcm());
        scale(scaling, ceiling, object.id(), 0, &mut pcm)?;
        objects.push(
            SceneObject::new(object.id(), pcm, object.position().clone())
                .with_gain(granted)
                .with_extent(object.extent().clone())
                .with_diffuse(object.diffuse().clone()),
        );
    }
    Ok(Headroom {
        scene: Scene::new(scene.sample_rate(), scene.frames(), objects)?,
        objects: records,
    })
}

/// 流式净空处理的系数，由 [`prepare`] 得到。
#[derive(Debug, Clone, PartialEq)]
pub struct HeadroomPlan {
    ceiling: f32,
    scene: SceneInfo,
    objects: Vec<ObjectHeadroom>,
    scalings: Vec<Option<Scaling>>,
}

impl HeadroomPlan {
    /// 处理后的场景元数据：增益已补回，其余与输入相同。
    #[must_use]
    pub const fn scene(&self) -> &SceneInfo {
        &self.scene
    }

    /// 每个对象的处理记录，顺序与场景对象一致。
    #[must_use]
    pub fn objects(&self) -> &[ObjectHeadroom] {
        &self.objects
    }

    /// 处理第 `index` 个对象从 `start` 起的一段 PCM。未超限的对象原样保留。
    ///
    /// # Errors
    ///
    /// - `index` 超出对象数：[`Error::ChannelCountMismatch`]。
    /// - 片段超出场景长度：[`Error::StreamLengthMismatch`]；结束位置溢出：[`Error::SamplePositionOverflow`]。
    /// - 样本不是有限值：[`Error::NonFiniteSample`]，`sample` 为场景内的绝对位置。
    /// - 回转误差超过 `f32::EPSILON`：[`Error::HeadroomPrecisionLoss`]，`sample` 为场景内的绝对位置。
    pub fn apply(&self, index: usize, start: u64, pcm: &mut [f32]) -> Result<()> {
        let (Some(scaling), Some(record)) = (self.scalings.get(index), self.objects.get(index))
        else {
            return Err(Error::ChannelCountMismatch {
                expected: self.objects.len(),
                actual: index.saturating_add(1),
            });
        };
        let length = u64::try_from(pcm.len()).map_err(|_| Error::SamplePositionOverflow)?;
        let end = start
            .checked_add(length)
            .ok_or(Error::SamplePositionOverflow)?;
        if end > self.scene.frames() {
            return Err(Error::StreamLengthMismatch {
                expected: self.scene.frames(),
                actual: end,
            });
        }
        if let Some(index) = pcm.iter().position(|sample| !sample.is_finite()) {
            let offset = u64::try_from(index).map_err(|_| Error::SamplePositionOverflow)?;
            return Err(Error::NonFiniteSample {
                object: record.id,
                sample: start.saturating_add(offset),
            });
        }
        match scaling {
            Some(scaling) => scale(*scaling, self.ceiling, record.id, start, pcm),
            None => Ok(()),
        }
    }
}

/// 由各对象的采样峰值决定净空处理的系数，规则与 [`fit`] 相同。
///
/// # Errors
///
/// - `peaks` 的个数不等于对象数：[`Error::ChannelCountMismatch`]。
/// - 峰值不是有限非负数：[`Error::InvalidPeak`]。
/// - 其余同 [`fit`]，只是没有 PCM 方面的错误；回转误差由 [`HeadroomPlan::apply`] 报告。
pub fn prepare(
    scene: &SceneInfo,
    peaks: &[f32],
    ceiling: f32,
    compensation: Compensation<'_>,
) -> Result<HeadroomPlan> {
    check(ceiling, compensation)?;
    if peaks.len() != scene.objects().len() {
        return Err(Error::ChannelCountMismatch {
            expected: scene.objects().len(),
            actual: peaks.len(),
        });
    }
    let mut objects = Vec::with_capacity(peaks.len());
    let mut records = Vec::with_capacity(peaks.len());
    let mut scalings = Vec::with_capacity(peaks.len());
    for (object, peak) in scene.objects().iter().zip(peaks) {
        let (record, scaling, granted) = decide(object, *peak, ceiling, compensation)?;
        objects.push(object.clone().with_gain(granted));
        records.push(record);
        scalings.push(scaling);
    }
    Ok(HeadroomPlan {
        ceiling,
        scene: SceneInfo::new(scene.sample_rate(), scene.frames(), objects)?,
        objects: records,
        scalings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{ClusterConfig, Planning, cluster};
    use crate::scene::{
        Diffuse, DiffuseTimeline, Extent, ExtentEvent, ExtentTimeline, Position, PositionTimeline,
    };
    use crate::synth::{self, SynthSpec};

    fn position(x: f64) -> Position {
        Position::new(x, 0.0, 0.0).expect("测试位置应合法")
    }

    fn object(id: u64, pcm: &[f32], gain: f64) -> SceneObject {
        SceneObject::new(
            ObjectId(id),
            pcm.to_vec(),
            PositionTimeline::fixed(position(0.5)),
        )
        .with_gain(gain)
    }

    fn scene(frames: u64, objects: Vec<SceneObject>) -> Scene {
        Scene::new(48_000, frames, objects).expect("测试场景应合法")
    }

    /// 全部对象的有效信号之和。
    fn rendered(scene: &Scene) -> Vec<f64> {
        let mut sum = vec![0.0_f64; scene.frames() as usize];
        for object in scene.objects() {
            for (accumulated, sample) in sum.iter_mut().zip(object.pcm()) {
                *accumulated += f64::from(*sample) * object.gain();
            }
        }
        sum
    }

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "sample={index} actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn objects_within_the_ceiling_are_left_untouched() {
        let input = scene(
            4,
            vec![
                object(0, &[0.5, -1.0, 0.25, 0.0], 1.0),
                object(1, &[0.0; 4], 3.0),
            ],
        );
        let result = fit(&input, 1.0, Compensation::Unbounded).expect("净空处理应成功");
        assert_eq!(result.scene, input);
        assert_eq!(
            result.objects,
            [
                ObjectHeadroom {
                    id: ObjectId(0),
                    peak: 1.0,
                    attenuation: 1.0,
                },
                ObjectHeadroom {
                    id: ObjectId(1),
                    peak: 0.0,
                    attenuation: 1.0,
                },
            ]
        );
    }

    #[test]
    fn loud_objects_are_attenuated_and_compensated_by_gain() {
        let input = scene(
            4,
            vec![
                object(7, &[2.0, -4.0, 1.0, 0.0], 1.0),
                object(3, &[0.5, 0.5, 0.5, 0.5], 1.0),
                // 已有增益与衰减系数相乘。
                object(5, &[-2.0, 0.5, 0.0, 1.0], 0.25),
            ],
        );
        let result = fit(&input, 1.0, Compensation::Unbounded).expect("净空处理应成功");

        let loud = result.scene.object(ObjectId(7)).expect("对象应存在");
        assert_eq!(loud.pcm(), [0.5, -1.0, 0.25, 0.0]);
        assert_eq!(loud.gain(), 4.0);
        assert_eq!(loud.position(), &PositionTimeline::fixed(position(0.5)));
        // 没有超限的对象逐位不变，对象顺序也不变。
        assert_eq!(result.scene.objects().get(1), input.objects().get(1));
        let scaled = result.scene.object(ObjectId(5)).expect("对象应存在");
        assert_eq!(scaled.pcm(), [-1.0, 0.25, 0.0, 0.5]);
        assert_eq!(scaled.gain(), 0.5);

        let records: Vec<(u64, f32, f64)> = result
            .objects
            .iter()
            .map(|record| (record.id.0, record.peak, record.attenuation))
            .collect();
        assert_eq!(records, [(7, 4.0, 4.0), (3, 0.5, 1.0), (5, 2.0, 2.0)]);
        assert_eq!(rendered(&result.scene), rendered(&input));
    }

    #[test]
    fn a_lower_ceiling_bounds_every_sample() {
        let input = scene(5, vec![object(0, &[0.9, -0.3, 0.7, -0.9, 0.1], 1.0)]);
        for ceiling in [0.5_f32, 0.7, 0.123, 0.899] {
            let result = fit(&input, ceiling, Compensation::Unbounded).expect("净空处理应成功");
            let fitted = result.scene.object(ObjectId(0)).expect("对象应存在");
            assert!(
                fitted.pcm().iter().all(|sample| sample.abs() <= ceiling),
                "ceiling={ceiling} pcm={:?}",
                fitted.pcm()
            );
            // 峰值样本正好落在上限上。
            assert_eq!(fitted.pcm().first(), Some(&ceiling));
            assert_eq!(fitted.pcm().get(3), Some(&-ceiling));
            assert_close(&rendered(&result.scene), &rendered(&input));
        }
        // 上限不低于峰值时不处理。
        assert_eq!(
            fit(&input, 0.9, Compensation::Unbounded)
                .expect("净空处理应成功")
                .scene,
            input
        );
    }

    #[test]
    fn rejects_an_invalid_ceiling() {
        let input = scene(1, vec![object(0, &[0.5], 1.0)]);
        for ceiling in [0.0, -0.5, 1.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                fit(&input, ceiling, Compensation::Unbounded),
                Err(Error::InvalidCeiling)
            );
        }
        assert!(fit(&input, f32::MIN_POSITIVE, Compensation::Unbounded).is_ok());
    }

    #[test]
    fn compensating_gain_must_stay_finite() {
        let input = scene(1, vec![object(0, &[2.0], f64::MAX)]);
        assert_eq!(
            fit(&input, 1.0, Compensation::Unbounded),
            Err(Error::InvalidGain {
                object: ObjectId(0)
            })
        );
    }

    #[test]
    fn empty_silent_and_zero_length_scenes_pass_through() {
        let empty = scene(8, Vec::new());
        let result = fit(&empty, 1.0, Compensation::Unbounded).expect("净空处理应成功");
        assert_eq!(result.scene, empty);
        assert!(result.objects.is_empty());

        let silent = scene(4, vec![object(0, &[0.0; 4], 1.0)]);
        assert_eq!(
            fit(&silent, 0.5, Compensation::Unbounded)
                .expect("净空处理应成功")
                .scene,
            silent
        );

        let zero_length = scene(0, vec![object(0, &[], 2.0)]);
        let result = fit(&zero_length, 0.5, Compensation::Unbounded).expect("净空处理应成功");
        assert_eq!(result.scene, zero_length);
        assert_eq!(result.objects.first().map(|record| record.peak), Some(0.0));
    }

    #[test]
    fn a_clustered_scene_fits_full_scale_without_changing_the_mix() {
        let spec = SynthSpec {
            sample_rate: 48_000,
            frames: 4_800,
            seed: 0x4845_4144_524F_4F4D,
            amplitude: 0.9,
        };
        let input = synth::coincident(spec, 4, position(0.0)).expect("场景应可生成");
        for planning in [
            Planning::PerBlock,
            Planning::Global {
                switch_penalty: 1.0,
                iterations: 8,
            },
        ] {
            let config = ClusterConfig {
                budget: 1,
                block_frames: 240,
                crossfade_frames: 24,
                planning,
                diffuse: crate::cluster::DiffuseRule::Zero,
            };
            let clustered = cluster(&input, config).expect("聚类应成功");
            let result =
                fit(&clustered.scene, 1.0, Compensation::Unbounded).expect("净空处理应成功");

            // 四个接近满幅的对象求和后超过满幅。
            let record = result.objects.first().expect("应有一个输出对象");
            assert!(record.peak > 1.0, "peak={}", record.peak);
            assert_eq!(record.attenuation, f64::from(record.peak));
            let fitted = result.scene.objects().first().expect("应有一个输出对象");
            assert_eq!(fitted.gain(), record.attenuation);
            assert!(fitted.pcm().iter().all(|sample| sample.abs() <= 1.0));
            assert!(fitted.pcm().iter().any(|sample| sample.abs() == 1.0));
            assert_close(&rendered(&result.scene), &rendered(&input));
        }
    }

    /// 以 1 dB 为一档、最大 +15 dB 的增益档位，即 `10^(n/20)`，`n` 取 1 到 15。
    const DECIBEL_STEPS: [f64; 15] = [
        1.1220184543019633,
        1.2589254117941673,
        1.4125375446227544,
        1.5848931924611136,
        1.7782794100389228,
        1.9952623149688795,
        2.2387211385683394,
        2.51188643150958,
        2.8183829312644537,
        3.1622776601683795,
        3.548133892335755,
        3.9810717055349722,
        4.466835921509632,
        5.011872336272722,
        5.623413251903491,
    ];

    #[test]
    fn stepped_compensation_rounds_the_gain_up_to_the_next_step() {
        // 峰值 2.0 需要约 6.02 dB，取 7 dB 一档。
        let input = scene(4, vec![object(0, &[2.0, -1.0, 0.5, 0.0], 1.0)]);
        let result = fit(&input, 1.0, Compensation::Steps(&DECIBEL_STEPS)).expect("应成功");
        let seven_decibels = DECIBEL_STEPS.get(6).copied().expect("应有第七档");
        let fitted = result.scene.objects().first().expect("对象应存在");
        assert_eq!(fitted.gain(), seven_decibels);
        assert_eq!(
            result.objects.first().map(|record| record.attenuation),
            Some(seven_decibels)
        );
        // 多衰减的部分不到一档：峰值落在上限以下 1 dB 以内。
        let peak = fitted.pcm().iter().fold(0.0_f32, |p, s| p.max(s.abs()));
        let one_decibel = DECIBEL_STEPS.first().copied().expect("应有第一档");
        assert!(
            f64::from(peak) <= 1.0 && f64::from(peak) * one_decibel > 1.0,
            "peak={peak}"
        );
        assert_close(&rendered(&result.scene), &rendered(&input));
    }

    #[test]
    fn stepped_compensation_applies_to_the_resulting_gain() {
        let steps = [2.0, 4.0];
        let input = scene(
            2,
            vec![
                // 所需增益正好落在一档上，不多衰减。
                object(0, &[2.0, -1.0], 1.0),
                // 所需增益 2.5，取 4。
                object(1, &[2.5, 0.5], 1.0),
                // 原有增益 0.75，所需总增益 1.5，取 2。
                object(2, &[2.0, 1.0], 0.75),
                // 没有超限的对象原样保留，即使增益不在档位上。
                object(3, &[1.0, 0.5], 3.0),
                // 增益为零的对象只衰减 PCM。
                object(4, &[8.0, 4.0], 0.0),
            ],
        );
        let result = fit(&input, 1.0, Compensation::Steps(&steps)).expect("应成功");
        let fitted: Vec<(Vec<f32>, f64)> = result
            .scene
            .objects()
            .iter()
            .map(|object| (object.pcm().to_vec(), object.gain()))
            .collect();
        assert_eq!(
            fitted,
            [
                (vec![1.0, -0.5], 2.0),
                (vec![0.625, 0.125], 4.0),
                (vec![0.75, 0.375], 2.0),
                (vec![1.0, 0.5], 3.0),
                (vec![1.0, 0.5], 0.0),
            ]
        );
        let attenuations: Vec<f64> = result.objects.iter().map(|r| r.attenuation).collect();
        assert_eq!(attenuations, [2.0, 4.0, 2.0 / 0.75, 1.0, 8.0]);
        assert_eq!(rendered(&result.scene), rendered(&input));
    }

    #[test]
    fn compensation_beyond_the_allowed_range_is_an_error() {
        let unavailable = Err(Error::CompensationUnavailable {
            object: ObjectId(9),
        });
        let quiet = scene(1, vec![object(9, &[1.0], 1.0)]);
        let loud = scene(1, vec![object(9, &[5.6], 1.0)]);
        let too_loud = scene(1, vec![object(9, &[5.7], 1.0)]);

        // +15 dB 约为 5.6234。
        let steps = Compensation::Steps(&DECIBEL_STEPS);
        let result = fit(&loud, 1.0, steps).expect("应成功");
        assert_eq!(
            result.scene.objects().first().map(SceneObject::gain),
            DECIBEL_STEPS.last().copied()
        );
        assert_eq!(fit(&too_loud, 1.0, steps), unavailable);
        // 上限越低，需要的增益越大。
        assert_eq!(fit(&loud, 0.5, steps), unavailable);

        // 档位表为空时，任何需要补偿的对象都无法处理。
        let none = Compensation::Steps(&[]);
        assert_eq!(fit(&quiet, 1.0, none).expect("应成功").scene, quiet);
        assert_eq!(fit(&loud, 1.0, none), unavailable);

        // 已有增益计入所需的总增益。
        let boosted = scene(1, vec![object(9, &[2.0], 4.0)]);
        assert_eq!(fit(&boosted, 1.0, steps), unavailable);
        assert!(fit(&boosted, 1.0, Compensation::Limited { max: 8.0 }).is_ok());
        assert_eq!(
            fit(&boosted, 1.0, Compensation::Limited { max: 7.9 }),
            unavailable
        );
    }

    #[test]
    fn limited_compensation_matches_unbounded_within_its_range() {
        let input = scene(
            3,
            vec![
                object(0, &[1.7, -0.3, 0.9], 1.0),
                object(1, &[0.2, 0.4, -0.6], 1.0),
            ],
        );
        let unbounded = fit(&input, 0.9, Compensation::Unbounded).expect("应成功");
        let needed = unbounded
            .scene
            .objects()
            .first()
            .map(SceneObject::gain)
            .expect("对象应存在");
        // 上限正好等于所需增益时仍然可用。
        for max in [needed, 2.0, f64::MAX] {
            assert_eq!(
                fit(&input, 0.9, Compensation::Limited { max }),
                Ok(unbounded.clone())
            );
        }
        assert_eq!(
            fit(&input, 0.9, Compensation::Limited { max: 1.5 }),
            Err(Error::CompensationUnavailable {
                object: ObjectId(0)
            })
        );
    }

    #[test]
    fn exact_capacity_is_accepted_without_skipping_a_step() {
        for (peak, gain, ceiling, max) in [
            (3.5, 1.5625, 0.78125, 7.0_f64),
            (11.5, 0.32090129970101444, 0.65625, 5.623413251903491),
        ] {
            let input = scene(2, vec![object(9, &[peak, -peak], gain)]);
            let steps = [max.next_down(), max, max * 2.0];
            for compensation in [Compensation::Limited { max }, Compensation::Steps(&steps)] {
                let result = fit(&input, ceiling, compensation).expect("恰好够用的增益应可用");
                let fitted = result.scene.objects().first().expect("对象应存在");
                assert_eq!(fitted.gain(), max);
                assert_eq!(fitted.pcm(), [ceiling, -ceiling]);
                assert_eq!(rendered(&result.scene), rendered(&input));
            }

            // 比实际所需增益小一个 ULP 时确实不够，不能用容差放行。
            let below = max.next_down();
            for compensation in [
                Compensation::Limited { max: below },
                Compensation::Steps(&[below]),
            ] {
                assert_eq!(
                    fit(&input, ceiling, compensation),
                    Err(Error::CompensationUnavailable {
                        object: ObjectId(9)
                    })
                );
            }
        }
    }

    #[test]
    fn compensation_handles_extreme_gain_capacity_without_product_overflow_or_underflow() {
        for gain in [f64::from_bits(1), f64::MAX / 2.0] {
            let input = scene(2, vec![object(9, &[0.5, -0.5], gain)]);
            let max = gain * 2.0;
            for compensation in [
                Compensation::Unbounded,
                Compensation::Limited { max },
                Compensation::Steps(&[max]),
            ] {
                let result = fit(&input, 0.25, compensation).expect("增益恰好够用");
                let fitted = result.scene.objects().first().expect("对象应存在");
                assert_eq!(fitted.gain(), max);
                assert_eq!(fitted.pcm(), [0.25, -0.25]);
                assert_eq!(rendered(&result.scene), rendered(&input));
            }
            for compensation in [
                Compensation::Limited { max: gain },
                Compensation::Steps(&[gain]),
            ] {
                assert_eq!(
                    fit(&input, 0.25, compensation),
                    Err(Error::CompensationUnavailable {
                        object: ObjectId(9)
                    })
                );
            }
        }
        let input = scene(1, vec![object(9, &[f32::MAX], f64::MAX)]);
        for compensation in [
            Compensation::Limited { max: f64::MAX },
            Compensation::Steps(&[f64::MAX]),
        ] {
            assert_eq!(
                fit(&input, 1.0, compensation),
                Err(Error::CompensationUnavailable {
                    object: ObjectId(9)
                })
            );
        }
    }

    #[test]
    fn continuous_compensation_rounds_a_subnormal_gain_up_when_needed() {
        let input = scene(1, vec![object(0, &[1.25], f64::from_bits(1))]);
        for compensation in [
            Compensation::Unbounded,
            Compensation::Limited {
                max: f64::from_bits(2),
            },
        ] {
            let result = fit(&input, 1.0, compensation).expect("下一可表示增益应可用");
            let fitted = result.scene.objects().first().expect("对象应存在");
            assert_eq!(fitted.gain(), f64::from_bits(2));
            assert_eq!(fitted.pcm(), [0.625]);
            assert_eq!(result.objects.first().map(|r| r.attenuation), Some(2.0));
        }
    }

    #[test]
    fn intermediate_gain_overflow_does_not_hide_a_representable_result() {
        let input = scene(1, vec![object(0, &[4.5], 3.495514428898947e307)]);
        for compensation in [
            Compensation::Unbounded,
            Compensation::Limited { max: f64::MAX },
            Compensation::Steps(&[f64::MAX]),
        ] {
            let result = fit(&input, 0.875, compensation).expect("最大有限增益仍够用");
            let fitted = result.scene.objects().first().expect("对象应存在");
            assert_eq!(fitted.gain(), f64::MAX);
            assert_eq!(fitted.pcm(), [0.875]);
            let actual = rendered(&result.scene);
            let expected = rendered(&input);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert!((actual / expected - 1.0).abs() < f64::from(f32::EPSILON));
            }
        }
    }

    #[test]
    fn rejects_scaling_that_loses_pcm_relative_precision() {
        let input = scene(3, vec![object(9, &[0.0, 2.0, -1.0], 1.0)]);
        // 1e100 把 PCM 清零，1e45 仍留下非零次正规数，但相对误差也远超 f32 精度。
        for gain in [1e100, 1e45] {
            assert_eq!(
                fit(&input, 1.0, Compensation::Steps(&[gain])),
                Err(Error::HeadroomPrecisionLoss {
                    object: ObjectId(9),
                    sample: 1,
                })
            );
        }

        // 检查每个样本，不能只看对象峰值；连续补偿也可能让安静样本下溢。
        let input = scene(2, vec![object(9, &[2.0, -f32::from_bits(1)], 1.0)]);
        for compensation in [
            Compensation::Unbounded,
            Compensation::Limited { max: 2.0 },
            Compensation::Steps(&[2.0]),
        ] {
            assert_eq!(
                fit(&input, 1.0, compensation),
                Err(Error::HeadroomPrecisionLoss {
                    object: ObjectId(9),
                    sample: 1,
                })
            );
        }
    }

    #[test]
    fn exact_subnormal_pcm_and_muted_objects_remain_supported() {
        let input = scene(
            3,
            vec![object(
                0,
                &[f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.0],
                1.0,
            )],
        );
        let ceiling = f32::from_bits(1);
        let gain = f64::from(f32::MIN_POSITIVE) / f64::from(ceiling);
        for compensation in [Compensation::Unbounded, Compensation::Steps(&[gain])] {
            let result = fit(&input, ceiling, compensation).expect("精确的次正规 PCM 应保留");
            let fitted = result.scene.objects().first().expect("对象应存在");
            assert_eq!(fitted.pcm(), [ceiling, -ceiling, 0.0]);
            assert_eq!(rendered(&result.scene), rendered(&input));
        }

        let muted = scene(2, vec![object(9, &[2.0, -f32::from_bits(1)], 0.0)]);
        let result = fit(&muted, 1.0, Compensation::Steps(&[])).expect("静音对象无需补偿");
        let fitted = result.scene.objects().first().expect("对象应存在");
        assert_eq!(fitted.gain(), 0.0);
        assert_eq!(fitted.pcm(), [1.0, -0.0]);
        assert_eq!(rendered(&result.scene), rendered(&muted));
    }

    #[test]
    fn rejects_an_unrepresentable_attenuation() {
        let input = scene(1, vec![object(9, &[2.0], f64::from_bits(1))]);
        assert_eq!(
            fit(&input, 1.0, Compensation::Steps(&[2.0])),
            Err(Error::HeadroomAttenuationOverflow {
                object: ObjectId(9)
            })
        );
    }

    #[test]
    fn rejects_invalid_compensation_parameters() {
        // 即使没有对象需要处理，参数也要合法。
        let input = scene(1, vec![object(0, &[0.5], 1.0)]);
        for max in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                fit(&input, 1.0, Compensation::Limited { max }),
                Err(Error::InvalidCompensation)
            );
        }
        let invalid: [&[f64]; 6] = [
            &[0.0],
            &[-1.0, 2.0],
            &[f64::NAN],
            &[2.0, f64::INFINITY],
            &[2.0, 2.0],
            &[2.0, 1.5],
        ];
        for steps in invalid {
            assert_eq!(
                fit(&input, 1.0, Compensation::Steps(steps)),
                Err(Error::InvalidCompensation),
                "steps={steps:?}"
            );
        }
        assert!(fit(&input, 1.0, Compensation::Steps(&[0.5, 1.0, 2.0])).is_ok());
    }

    #[test]
    fn a_clustered_scene_fits_full_scale_on_a_decibel_grid() {
        let spec = SynthSpec {
            sample_rate: 48_000,
            frames: 4_800,
            seed: 0x4845_4144_524F_4F4D,
            amplitude: 0.9,
        };
        let input = synth::coincident(spec, 4, position(0.0)).expect("场景应可生成");
        let config = ClusterConfig {
            budget: 1,
            block_frames: 240,
            crossfade_frames: 24,
            planning: Planning::PerBlock,
            diffuse: crate::cluster::DiffuseRule::Zero,
        };
        let clustered = cluster(&input, config).expect("聚类应成功");
        let result =
            fit(&clustered.scene, 1.0, Compensation::Steps(&DECIBEL_STEPS)).expect("应成功");

        let record = result.objects.first().expect("应有一个输出对象");
        assert!(record.peak > 1.0, "peak={}", record.peak);
        let fitted = result.scene.objects().first().expect("应有一个输出对象");
        // 增益落在档位上，并且是够用的最小一档。
        let index = DECIBEL_STEPS
            .iter()
            .position(|step| *step == fitted.gain())
            .expect("增益应在档位上");
        assert!(fitted.gain() >= f64::from(record.peak));
        let lower = index
            .checked_sub(1)
            .and_then(|below| DECIBEL_STEPS.get(below));
        assert!(lower.is_none_or(|step| *step < f64::from(record.peak)));
        assert!(fitted.pcm().iter().all(|sample| sample.abs() <= 1.0));
        assert_close(&rendered(&result.scene), &rendered(&input));
    }

    #[test]
    fn streaming_steps_match_fit_bit_for_bit() {
        let input = scene(
            6,
            vec![
                object(7, &[2.0, -4.0, 1.0, 0.0, 3.0, -0.5], 1.0),
                object(3, &[0.5; 6], 1.0),
                object(5, &[-2.0, 0.5, 0.0, 1.0, 1.5, 0.25], 0.25),
                object(9, &[3.0, 0.0, -3.0, 0.0, 1.0, 2.0], 0.0),
            ],
        );
        let steps = [1.5, 2.0, 4.0, 8.0];
        for compensation in [Compensation::Unbounded, Compensation::Steps(&steps)] {
            let whole = fit(&input, 0.9, compensation).expect("净空处理应成功");
            for split in [1_usize, 2, 4, 6] {
                let mut peaks = vec![0.0_f32; input.objects().len()];
                for (peak_value, object) in peaks.iter_mut().zip(input.objects()) {
                    for chunk in object.pcm().chunks(split) {
                        *peak_value = peak_value.max(peak(chunk));
                    }
                }
                let plan = prepare(&input.info(), &peaks, 0.9, compensation).expect("应可准备");
                assert_eq!(plan.objects(), whole.objects.as_slice());
                assert_eq!(*plan.scene(), whole.scene.info());
                for (index, (object, expected)) in input
                    .objects()
                    .iter()
                    .zip(whole.scene.objects())
                    .enumerate()
                {
                    let mut pcm = object.pcm().to_vec();
                    let mut start = 0_u64;
                    for chunk in pcm.chunks_mut(split) {
                        plan.apply(index, start, chunk).expect("片段应可处理");
                        start += chunk.len() as u64;
                    }
                    assert_eq!(pcm, expected.pcm(), "split={split} index={index}");
                }
            }
        }
    }

    #[test]
    fn invalid_samples_remain_visible_when_combining_chunk_peaks() {
        assert_eq!(peak(&[]), 0.0);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for pcm in [[bad, 0.5, -0.75], [0.5, bad, -0.75], [0.5, -0.75, bad]] {
                assert_eq!(peak(&pcm), f32::INFINITY);
                for size in [1, 2, 3] {
                    let combined = pcm.chunks(size).map(peak).fold(0.0_f32, f32::max);
                    assert_eq!(combined, f32::INFINITY);
                }
            }
        }
    }

    #[test]
    fn prepare_rejects_invalid_peaks_even_for_muted_objects() {
        let steps = [1.0, 2.0, 4.0];
        for gain in [0.0, 1.0] {
            let input = scene(
                2,
                vec![object(3, &[0.0; 2], 1.0), object(7, &[0.0; 2], gain)],
            );
            for compensation in [
                Compensation::Unbounded,
                Compensation::Limited { max: 4.0 },
                Compensation::Steps(&steps),
                Compensation::Steps(&[]),
            ] {
                for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
                    assert_eq!(
                        prepare(&input.info(), &[0.0, invalid], 1.0, compensation),
                        Err(Error::InvalidPeak {
                            object: ObjectId(7)
                        }),
                        "gain={gain} peak={invalid} compensation={compensation:?}"
                    );
                }
                assert!(prepare(&input.info(), &[0.0, -0.0], 1.0, compensation).is_ok());
            }
        }
    }

    #[test]
    fn apply_rejects_non_finite_samples_before_modifying_the_chunk() {
        for gain in [0.0, 1.0] {
            let input = scene(8, vec![object(7, &[0.0; 8], gain)]);
            for peak in [0.5, 2.0] {
                let plan = prepare(&input.info(), &[peak], 1.0, Compensation::Unbounded)
                    .expect("峰值合法");
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut pcm = [0.5, bad, 0.25];
                    let before = pcm.map(f32::to_bits);
                    assert_eq!(
                        plan.apply(0, 2, &mut pcm),
                        Err(Error::NonFiniteSample {
                            object: ObjectId(7),
                            sample: 3
                        })
                    );
                    assert_eq!(pcm.map(f32::to_bits), before);
                }
            }
        }
    }

    #[test]
    fn apply_checks_chunk_bounds_and_position_overflow() {
        let input = scene(2, vec![object(7, &[0.0; 2], 1.0)]);
        for peak in [0.5, 2.0] {
            let plan =
                prepare(&input.info(), &[peak], 1.0, Compensation::Unbounded).expect("峰值合法");
            assert_eq!(plan.apply(0, 2, &mut []), Ok(()));
            assert_eq!(
                plan.apply(0, 1, &mut [0.5; 2]),
                Err(Error::StreamLengthMismatch {
                    expected: 2,
                    actual: 3
                })
            );
            assert_eq!(
                plan.apply(0, 3, &mut []),
                Err(Error::StreamLengthMismatch {
                    expected: 2,
                    actual: 3
                })
            );
            assert_eq!(
                plan.apply(0, u64::MAX, &mut [0.5]),
                Err(Error::SamplePositionOverflow)
            );
        }
    }

    #[test]
    fn streaming_steps_reject_mismatched_input() {
        let input = scene(2, vec![object(1, &[2.0, 0.0], 1.0)]);
        assert_eq!(
            prepare(&input.info(), &[], 1.0, Compensation::Unbounded),
            Err(Error::ChannelCountMismatch {
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(
            prepare(&input.info(), &[2.0], 0.0, Compensation::Unbounded),
            Err(Error::InvalidCeiling)
        );
        assert_eq!(
            prepare(
                &input.info(),
                &[2.0],
                1.0,
                Compensation::Limited { max: 1.5 }
            ),
            Err(Error::CompensationUnavailable {
                object: ObjectId(1)
            })
        );
        let plan = prepare(&input.info(), &[2.0], 1.0, Compensation::Unbounded).expect("应可准备");
        assert_eq!(
            plan.apply(1, 0, &mut [0.0]),
            Err(Error::ChannelCountMismatch {
                expected: 1,
                actual: 2
            })
        );
    }

    #[test]
    fn attenuated_objects_keep_their_extent_and_diffuse() {
        let extent = ExtentTimeline::new(
            Extent::new(0.2, 0.4, 0.0).expect("尺寸应合法"),
            vec![ExtentEvent {
                sample: 1,
                ramp_samples: 2,
                target: Extent::POINT,
            }],
        )
        .expect("尺寸时间线应合法");
        let diffuse = DiffuseTimeline::fixed(Diffuse::new(1.0).expect("diffuse 应合法"));
        let input = scene(
            4,
            vec![
                object(0, &[2.0, -4.0, 1.0, 0.0], 1.0)
                    .with_extent(extent.clone())
                    .with_diffuse(diffuse.clone()),
                object(1, &[0.5; 4], 1.0)
                    .with_extent(extent.clone())
                    .with_diffuse(diffuse.clone()),
            ],
        );
        let whole = fit(&input, 1.0, Compensation::Unbounded).expect("净空处理应成功");
        assert_eq!(whole.scene.objects().len(), 2);
        assert!(
            whole
                .objects
                .first()
                .is_some_and(|record| record.attenuation > 1.0)
        );
        for object in whole.scene.objects() {
            assert_eq!(*object.extent(), extent);
            assert_eq!(*object.diffuse(), diffuse);
        }
        let plan =
            prepare(&input.info(), &[4.0, 0.5], 1.0, Compensation::Unbounded).expect("应可准备");
        assert_eq!(*plan.scene(), whole.scene.info());
    }
}
