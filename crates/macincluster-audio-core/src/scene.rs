//! 最小场景输入类型与校验。
//!
//! 一个 [`Scene`] 由若干 [`SceneObject`] 组成，每个对象携带调用方给定的身份、单声道 PCM、增益，
//! 以及位置、尺寸和 diffuse 三条时间线。所有时间均为整数采样坐标。构造函数完成全部校验，因此已构造的值总是合法的。
//!
//! 当前建模位置、尺寸和 diffuse 三项渲染属性。区域约束、吸附、bed 与 LFE 等随研究用例加入。
//!
//! # 坐标约定
//!
//! 位置使用房间归一化笛卡尔坐标：X 向右、Y 向前、Z 向上，各轴取值 `[-1, 1]`。
//! 这是工程选择，与 ADM 的 Cartesian 对象坐标及 Atmos 母版的房间坐标同向，便于后端适配。
//!
//! # 尺寸约定
//!
//! [`Extent`] 是对象沿 X、Y、Z 三个轴的尺寸，各轴取值 `[0, 1]`；三轴都为 0 时是点声源，这也是缺省值。
//! 三个分量依次对应 ADM Cartesian 对象的 `width`、`depth`、`height`，以及 DAMF 的 `size3D`。
//! 本库只保存和插值尺寸，不解释它的听感，尺寸怎样展开声像由渲染器决定。
//!
//! # diffuse 约定
//!
//! [`Diffuse`] 是 `[0, 1]` 内的标量，缺省为 0，对应 ADM 对象块的 `diffuse`。它与 DAMF 的 `decorr`
//! 不视为同一个量，本库不在两者之间换算。和尺寸一样，本库只保存和插值它，怎样渲染由渲染器决定。
//!
//! # 时间线事件语义
//!
//! 位置、尺寸和 diffuse 都用 [`Timeline`] 表示。[`TimelineEvent`] 采用“目标值 + 过渡时长”模型：事件在 `sample`
//! 处开始，从该时刻的实际值线性过渡到 `target`，历时 `ramp_samples`；`ramp_samples` 为 0 表示在
//! `sample` 处立即跳变。前一个过渡尚未结束时到达的新事件，从当时的插值出发。同一采样点的事件按传入顺序执行，
//! 因而跳变可以成为该采样点后续过渡的起点。各条时间线互相独立，一条的事件不打断另一条的过渡。
//! 各分量分别线性插值，这是工程选择。

use std::collections::BTreeSet;

use crate::error::{Error, Result};

/// 调用方给定的对象身份。它在一个场景内唯一，不表示轨道号或顺序。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u64);

/// 位置与尺寸的坐标轴。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

/// 房间归一化笛卡尔位置，各轴在 `[-1, 1]` 内且为有限值。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    x: f64,
    y: f64,
    z: f64,
}

impl Position {
    /// 校验并构造位置。
    ///
    /// # Errors
    ///
    /// 任一分量非有限时返回 [`Error::PositionNotFinite`]，超出 `[-1, 1]` 时返回
    /// [`Error::PositionOutOfRange`]。
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self> {
        for (axis, value) in [(Axis::X, x), (Axis::Y, y), (Axis::Z, z)] {
            if !value.is_finite() {
                return Err(Error::PositionNotFinite { axis });
            }
            if !(-1.0..=1.0).contains(&value) {
                return Err(Error::PositionOutOfRange { axis });
            }
        }
        Ok(Self { x, y, z })
    }

    #[must_use]
    pub const fn x(self) -> f64 {
        self.x
    }

    #[must_use]
    pub const fn y(self) -> f64 {
        self.y
    }

    #[must_use]
    pub const fn z(self) -> f64 {
        self.z
    }

    /// 到另一位置的欧氏距离，单位为归一化房间坐标。
    #[must_use]
    pub fn distance(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// 对象尺寸，各轴在 `[0, 1]` 内且为有限值，约定见[模块文档](self#尺寸约定)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extent {
    x: f64,
    y: f64,
    z: f64,
}

impl Extent {
    /// 点声源：三轴尺寸都为 0。
    pub const POINT: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// 校验并构造尺寸。
    ///
    /// # Errors
    ///
    /// 任一分量非有限时返回 [`Error::ExtentNotFinite`]，超出 `[0, 1]` 时返回
    /// [`Error::ExtentOutOfRange`]。
    pub fn new(x: f64, y: f64, z: f64) -> Result<Self> {
        for (axis, value) in [(Axis::X, x), (Axis::Y, y), (Axis::Z, z)] {
            if !value.is_finite() {
                return Err(Error::ExtentNotFinite { axis });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::ExtentOutOfRange { axis });
            }
        }
        Ok(Self { x, y, z })
    }

    /// X 轴（宽）尺寸。
    #[must_use]
    pub const fn x(self) -> f64 {
        self.x
    }

    /// Y 轴（深）尺寸。
    #[must_use]
    pub const fn y(self) -> f64 {
        self.y
    }

    /// Z 轴（高）尺寸。
    #[must_use]
    pub const fn z(self) -> f64 {
        self.z
    }

    /// 三轴尺寸都为 0。
    #[must_use]
    pub fn is_point(self) -> bool {
        self == Self::POINT
    }
}

/// diffuse，取值 `[0, 1]` 且为有限值，约定见[模块文档](self#diffuse-约定)。
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Diffuse(f64);

impl Diffuse {
    /// 不扩散：diffuse 为 0。
    pub const NONE: Self = Self(0.0);

    /// 校验并构造 diffuse。
    ///
    /// # Errors
    ///
    /// 非有限值或超出 `[0, 1]` 时返回 [`Error::InvalidDiffuse`]。
    pub fn new(value: f64) -> Result<Self> {
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(Error::InvalidDiffuse)
        }
    }

    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// diffuse 为 0。
    #[must_use]
    pub fn is_none(self) -> bool {
        self.0 == 0.0
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Position {}
    impl Sealed for super::Extent {}
    impl Sealed for super::Diffuse {}
}

/// 可以放进 [`Timeline`] 的属性值，即 [`Position`]、[`Extent`] 和 [`Diffuse`]。本 trait 是密封的，只由本模块实现。
pub trait Interpolate: sealed::Sealed + Copy + PartialEq {
    /// 向 `target` 线性插值；结果钳制在合法范围内以吸收舍入。
    ///
    /// # Errors
    ///
    /// `fraction` 非有限或超出 `[0, 1]` 时返回 [`Error::InvalidInterpolationFraction`]。
    fn lerp(self, target: Self, fraction: f64) -> Result<Self>;
}

impl Interpolate for Position {
    fn lerp(self, target: Self, fraction: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(Error::InvalidInterpolationFraction);
        }
        let mix = |from: f64, to: f64| (from + (to - from) * fraction).clamp(-1.0, 1.0);
        Ok(Self {
            x: mix(self.x, target.x),
            y: mix(self.y, target.y),
            z: mix(self.z, target.z),
        })
    }
}

impl Interpolate for Extent {
    fn lerp(self, target: Self, fraction: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(Error::InvalidInterpolationFraction);
        }
        let mix = |from: f64, to: f64| (from + (to - from) * fraction).clamp(0.0, 1.0);
        Ok(Self {
            x: mix(self.x, target.x),
            y: mix(self.y, target.y),
            z: mix(self.z, target.z),
        })
    }
}

impl Interpolate for Diffuse {
    fn lerp(self, target: Self, fraction: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(Error::InvalidInterpolationFraction);
        }
        Ok(Self(
            (self.0 + (target.0 - self.0) * fraction).clamp(0.0, 1.0),
        ))
    }
}

/// 一次时间线更新，语义见[模块文档](self#时间线事件语义)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimelineEvent<T> {
    /// 事件开始的绝对采样位置。
    pub sample: u64,
    /// 过渡时长；0 表示立即跳变。
    pub ramp_samples: u64,
    /// 过渡结束时到达的值。
    pub target: T,
}

/// 一次位置更新。
pub type PositionEvent = TimelineEvent<Position>;

/// 一次尺寸更新。
pub type ExtentEvent = TimelineEvent<Extent>;

/// 一次 diffuse 更新。
pub type DiffuseEvent = TimelineEvent<Diffuse>;

/// 一个对象某项属性的时间线，包含初始值和按采样位置不减的事件。同点事件按传入顺序执行。
#[derive(Debug, Clone, PartialEq)]
pub struct Timeline<T> {
    initial: T,
    events: Vec<TimelineEvent<T>>,
    segments: Vec<Segment<T>>,
}

/// 位置时间线。
pub type PositionTimeline = Timeline<Position>;

/// 尺寸时间线。
pub type ExtentTimeline = Timeline<Extent>;

/// diffuse 时间线。
pub type DiffuseTimeline = Timeline<Diffuse>;

impl<T: Interpolate> Timeline<T> {
    /// 全程不变的时间线。
    #[must_use]
    pub const fn fixed(initial: T) -> Self {
        Self {
            initial,
            events: Vec::new(),
            segments: Vec::new(),
        }
    }

    /// 校验并构造时间线。
    ///
    /// # Errors
    ///
    /// 事件采样位置倒退时返回 [`Error::EventOutOfOrder`]；`sample + ramp_samples`
    /// 溢出时返回 [`Error::RampOverflow`]。
    pub fn new(initial: T, events: Vec<TimelineEvent<T>>) -> Result<Self> {
        let mut previous: Option<u64> = None;
        let mut segments = Vec::with_capacity(events.len());
        let mut segment = Segment {
            start: 0,
            ramp: 0,
            from: initial,
            to: initial,
        };
        for (index, event) in events.iter().enumerate() {
            if previous.is_some_and(|sample| event.sample < sample) {
                return Err(Error::EventOutOfOrder { index });
            }
            if event.sample.checked_add(event.ramp_samples).is_none() {
                return Err(Error::RampOverflow { index });
            }
            segment = Segment {
                start: event.sample,
                ramp: event.ramp_samples,
                from: segment.at(event.sample),
                to: event.target,
            };
            segments.push(segment);
            previous = Some(event.sample);
        }
        Ok(Self {
            initial,
            events,
            segments,
        })
    }

    #[must_use]
    pub const fn initial(&self) -> T {
        self.initial
    }

    #[must_use]
    pub fn events(&self) -> &[TimelineEvent<T>] {
        &self.events
    }

    /// 全部事件的目标都等于初始值，因而值全程不变。
    #[must_use]
    pub fn is_constant(&self) -> bool {
        self.events.iter().all(|event| event.target == self.initial)
    }

    /// 给定采样位置上的实际值。
    ///
    /// 构造时预计算过渡段，查询通过二分查找定位，时间复杂度为 O(log n)。
    #[must_use]
    pub fn at(&self, sample: u64) -> T {
        self.segment_at(sample)
            .map_or(self.initial, |segment| segment.at(sample))
    }

    /// 给定采样位置上、执行该采样点的全部事件之前的值。
    ///
    /// 先前的过渡仍推进到 `sample`，因此这不是 `sample - 1` 的值。
    /// 用于导出时间线时辨认同点跳变；时间复杂度为 O(log n)。
    #[must_use]
    pub fn before_events_at(&self, sample: u64) -> T {
        let end = self
            .segments
            .partition_point(|segment| segment.start < sample);
        self.segments
            .get(..end)
            .and_then(|segments| segments.last())
            .map_or(self.initial, |segment| segment.at(sample))
    }

    /// 执行 `sample` 处的全部事件之后，在 `sample` 处仍在进行的过渡的终点；没有进行中的过渡时为 `None`。
    ///
    /// 过渡在 `[sample, sample + ramp_samples)` 内算作进行中，起止值相同的过渡也算。
    /// 供后端判断目标格式能否表示这条时间线；时间复杂度为 O(log n)。
    #[must_use]
    pub fn ramp_target_at(&self, sample: u64) -> Option<T> {
        self.segment_at(sample)
            .filter(|segment| sample.saturating_sub(segment.start) < segment.ramp)
            .map(|segment| segment.to)
    }

    /// 执行 `sample` 处的全部事件之后生效的过渡段。
    fn segment_at(&self, sample: u64) -> Option<&Segment<T>> {
        let end = self
            .segments
            .partition_point(|segment| segment.start <= sample);
        self.segments
            .get(..end)
            .and_then(|segments| segments.last())
    }
}

impl Timeline<Position> {
    /// 给定采样位置上的实际位置，同 [`Timeline::at`]。
    #[must_use]
    pub fn position_at(&self, sample: u64) -> Position {
        self.at(sample)
    }

    /// 给定采样位置上、执行该采样点的全部事件之前的位置，同 [`Timeline::before_events_at`]。
    #[must_use]
    pub fn position_before_events_at(&self, sample: u64) -> Position {
        self.before_events_at(sample)
    }
}

impl Default for Timeline<Extent> {
    /// 全程为点声源的尺寸时间线。
    fn default() -> Self {
        Self::fixed(Extent::POINT)
    }
}

impl Default for Timeline<Diffuse> {
    /// 全程为 0 的 diffuse 时间线。
    fn default() -> Self {
        Self::fixed(Diffuse::NONE)
    }
}

/// 当前生效的过渡段。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Segment<T> {
    start: u64,
    ramp: u64,
    from: T,
    to: T,
}

impl<T: Interpolate> Segment<T> {
    fn at(self, sample: u64) -> T {
        let elapsed = sample.saturating_sub(self.start);
        if elapsed >= self.ramp {
            return self.to;
        }
        // 此分支内 ramp > elapsed >= 0，除数非零；u64 转 f64 仍有限且不逆序，比例在 [0, 1] 内。
        self.from
            .lerp(self.to, elapsed as f64 / self.ramp as f64)
            .expect("整数时间线的插值比例应合法")
    }
}

/// 一个音频对象：身份、单声道 PCM、增益，以及位置、尺寸和 diffuse 时间线。
///
/// PCM 为 normalized `f32`，`1.0` 是标称满幅。增益是全程不变的线性系数，默认为 1；
/// 尺寸默认全程为点声源，diffuse 默认全程为 0。
/// **对象渲染出来的信号是 `pcm × gain`**，聚类和评价都按这个有效信号计算。
/// 随时间变化的增益不在当前表示范围内，需要由调用方先乘进 PCM。
///
/// 对象本身不校验 PCM 和增益；长度、有限性与增益范围由 [`Scene::new`] 统一检查。
#[derive(Debug, Clone, PartialEq)]
pub struct SceneObject {
    id: ObjectId,
    pcm: Vec<f32>,
    gain: f64,
    position: PositionTimeline,
    extent: ExtentTimeline,
    diffuse: DiffuseTimeline,
}

impl SceneObject {
    /// 增益为 1、全程为点声源的对象。
    #[must_use]
    pub const fn new(id: ObjectId, pcm: Vec<f32>, position: PositionTimeline) -> Self {
        Self {
            id,
            pcm,
            gain: 1.0,
            position,
            extent: ExtentTimeline::fixed(Extent::POINT),
            diffuse: DiffuseTimeline::fixed(Diffuse::NONE),
        }
    }

    /// 把增益换成 `gain`。
    #[must_use]
    pub fn with_gain(mut self, gain: f64) -> Self {
        self.gain = gain;
        self
    }

    /// 把尺寸时间线换成 `extent`。
    #[must_use]
    pub fn with_extent(mut self, extent: ExtentTimeline) -> Self {
        self.extent = extent;
        self
    }

    /// 把 diffuse 时间线换成 `diffuse`。
    #[must_use]
    pub fn with_diffuse(mut self, diffuse: DiffuseTimeline) -> Self {
        self.diffuse = diffuse;
        self
    }

    /// 线性增益。
    #[must_use]
    pub const fn gain(&self) -> f64 {
        self.gain
    }

    /// 一段 PCM 的有效能量。先乘增益再平方，避免单独计算增益平方时提前溢出或下溢。
    /// `chunk` 应取自本对象的 PCM；能量无法由有限 `f64` 表示时返回结构化错误。
    /// 生产代码经 [`crate::energy::EnergyMeter`] 累加，这里保留作测试参照。
    #[cfg(test)]
    pub(crate) fn energy(&self, chunk: &[f32]) -> Result<f64> {
        let sum: f64 = chunk
            .iter()
            .map(|sample| {
                let effective = f64::from(*sample) * self.gain;
                effective * effective
            })
            .sum();
        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::EnergyOverflow { object: self.id })
        }
    }

    #[must_use]
    pub const fn id(&self) -> ObjectId {
        self.id
    }

    #[must_use]
    pub fn pcm(&self) -> &[f32] {
        &self.pcm
    }

    #[must_use]
    pub const fn position(&self) -> &PositionTimeline {
        &self.position
    }

    #[must_use]
    pub const fn extent(&self) -> &ExtentTimeline {
        &self.extent
    }

    #[must_use]
    pub const fn diffuse(&self) -> &DiffuseTimeline {
        &self.diffuse
    }
}

/// 一段连续的对象音频场景。
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    sample_rate: u32,
    frames: u64,
    objects: Vec<SceneObject>,
}

impl Scene {
    /// 校验并构造场景。空对象列表与零长度都是合法输入。
    ///
    /// # Errors
    ///
    /// - 采样率为零：[`Error::ZeroSampleRate`]。
    /// - 对象身份重复：[`Error::DuplicateObjectId`]。
    /// - 对象 PCM 长度不等于 `frames`：[`Error::PcmLengthMismatch`]。
    /// - PCM 含非有限值：[`Error::NonFiniteSample`]。
    /// - 增益不是有限的非负数：[`Error::InvalidGain`]。
    /// - 位置、尺寸或 diffuse 事件不在 `[0, frames)` 内：[`Error::EventBeyondScene`]。
    pub fn new(sample_rate: u32, frames: u64, objects: Vec<SceneObject>) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::ZeroSampleRate);
        }
        let mut seen = BTreeSet::new();
        for object in &objects {
            let id = object.id;
            if !seen.insert(id) {
                return Err(Error::DuplicateObjectId { object: id });
            }
            let actual = u64::try_from(object.pcm.len()).unwrap_or(u64::MAX);
            if actual != frames {
                return Err(Error::PcmLengthMismatch {
                    object: id,
                    expected: frames,
                    actual,
                });
            }
            if let Some(index) = object.pcm.iter().position(|sample| !sample.is_finite()) {
                return Err(Error::NonFiniteSample {
                    object: id,
                    sample: u64::try_from(index).unwrap_or(u64::MAX),
                });
            }
            if !object.gain.is_finite() || object.gain < 0.0 {
                return Err(Error::InvalidGain { object: id });
            }
            check_events(id, object, frames)?;
        }
        Ok(Self {
            sample_rate,
            frames,
            objects,
        })
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// 场景长度，单位为采样。
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    #[must_use]
    pub fn objects(&self) -> &[SceneObject] {
        &self.objects
    }

    /// 按身份查找对象。
    #[must_use]
    pub fn object(&self, id: ObjectId) -> Option<&SceneObject> {
        self.objects.iter().find(|object| object.id == id)
    }
}

impl SceneObject {
    /// 去掉 PCM 后的元数据。
    #[must_use]
    pub fn info(&self) -> ObjectInfo {
        ObjectInfo {
            id: self.id,
            gain: self.gain,
            position: self.position.clone(),
            extent: self.extent.clone(),
            diffuse: self.diffuse.clone(),
        }
    }
}

impl Scene {
    /// 去掉 PCM 后的元数据，对象顺序不变。
    #[must_use]
    pub fn info(&self) -> SceneInfo {
        SceneInfo {
            sample_rate: self.sample_rate,
            frames: self.frames,
            objects: self.objects.iter().map(SceneObject::info).collect(),
        }
    }

    /// 由元数据和各对象的 PCM 组成场景，`pcm` 与 `info` 的对象一一对应。
    ///
    /// # Errors
    ///
    /// PCM 条数与对象数不同时返回 [`Error::ChannelCountMismatch`]；其余同 [`Scene::new`]。
    pub fn from_parts(info: SceneInfo, pcm: Vec<Vec<f32>>) -> Result<Self> {
        if pcm.len() != info.objects.len() {
            return Err(Error::ChannelCountMismatch {
                expected: info.objects.len(),
                actual: pcm.len(),
            });
        }
        let objects = info
            .objects
            .into_iter()
            .zip(pcm)
            .map(|(object, pcm)| SceneObject {
                id: object.id,
                pcm,
                gain: object.gain,
                position: object.position,
                extent: object.extent,
                diffuse: object.diffuse,
            })
            .collect();
        Self::new(info.sample_rate, info.frames, objects)
    }
}

/// 带有三条时间线的对象：[`SceneObject`] 和 [`ObjectInfo`]。
trait Timelines {
    fn timelines(&self) -> (&PositionTimeline, &ExtentTimeline, &DiffuseTimeline);
}

impl Timelines for SceneObject {
    fn timelines(&self) -> (&PositionTimeline, &ExtentTimeline, &DiffuseTimeline) {
        (&self.position, &self.extent, &self.diffuse)
    }
}

impl Timelines for ObjectInfo {
    fn timelines(&self) -> (&PositionTimeline, &ExtentTimeline, &DiffuseTimeline) {
        (&self.position, &self.extent, &self.diffuse)
    }
}

/// 三条时间线的事件都须落在 `[0, frames)` 内；依次查位置、尺寸和 diffuse。
fn check_events(id: ObjectId, object: &impl Timelines, frames: u64) -> Result<()> {
    let (position, extent, diffuse) = object.timelines();
    let samples = position.events.iter().map(|event| event.sample);
    let mut samples = samples
        .chain(extent.events.iter().map(|event| event.sample))
        .chain(diffuse.events.iter().map(|event| event.sample));
    match samples.find(|sample| *sample >= frames) {
        Some(sample) => Err(Error::EventBeyondScene {
            object: id,
            sample,
            frames,
        }),
        None => Ok(()),
    }
}

/// 一个对象去掉 PCM 后的元数据：身份、增益，以及位置、尺寸和 diffuse 时间线。
///
/// 流式处理时场景的 PCM 不在内存里，规划和评价只用这些元数据和[分块能量](crate::energy)。
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectInfo {
    id: ObjectId,
    gain: f64,
    position: PositionTimeline,
    extent: ExtentTimeline,
    diffuse: DiffuseTimeline,
}

impl ObjectInfo {
    /// 增益为 1、全程为点声源的对象。
    #[must_use]
    pub const fn new(id: ObjectId, position: PositionTimeline) -> Self {
        Self {
            id,
            gain: 1.0,
            position,
            extent: ExtentTimeline::fixed(Extent::POINT),
            diffuse: DiffuseTimeline::fixed(Diffuse::NONE),
        }
    }

    /// 把增益换成 `gain`。
    #[must_use]
    pub fn with_gain(mut self, gain: f64) -> Self {
        self.gain = gain;
        self
    }

    /// 把尺寸时间线换成 `extent`。
    #[must_use]
    pub fn with_extent(mut self, extent: ExtentTimeline) -> Self {
        self.extent = extent;
        self
    }

    /// 把 diffuse 时间线换成 `diffuse`。
    #[must_use]
    pub fn with_diffuse(mut self, diffuse: DiffuseTimeline) -> Self {
        self.diffuse = diffuse;
        self
    }

    #[must_use]
    pub const fn id(&self) -> ObjectId {
        self.id
    }

    /// 线性增益。
    #[must_use]
    pub const fn gain(&self) -> f64 {
        self.gain
    }

    #[must_use]
    pub const fn position(&self) -> &PositionTimeline {
        &self.position
    }

    #[must_use]
    pub const fn extent(&self) -> &ExtentTimeline {
        &self.extent
    }

    #[must_use]
    pub const fn diffuse(&self) -> &DiffuseTimeline {
        &self.diffuse
    }
}

/// 一段场景去掉 PCM 后的元数据。PCM 由调用方按片段流式提供。
#[derive(Debug, Clone, PartialEq)]
pub struct SceneInfo {
    sample_rate: u32,
    frames: u64,
    objects: Vec<ObjectInfo>,
}

impl SceneInfo {
    /// 校验并构造场景元数据。空对象列表与零长度都是合法输入。
    ///
    /// # Errors
    ///
    /// 与 [`Scene::new`] 相同，只是没有 PCM 方面的检查：
    ///
    /// - 采样率为零：[`Error::ZeroSampleRate`]。
    /// - 对象身份重复：[`Error::DuplicateObjectId`]。
    /// - 增益不是有限的非负数：[`Error::InvalidGain`]。
    /// - 位置、尺寸或 diffuse 事件不在 `[0, frames)` 内：[`Error::EventBeyondScene`]。
    pub fn new(sample_rate: u32, frames: u64, objects: Vec<ObjectInfo>) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::ZeroSampleRate);
        }
        let mut seen = BTreeSet::new();
        for object in &objects {
            let id = object.id;
            if !seen.insert(id) {
                return Err(Error::DuplicateObjectId { object: id });
            }
            if !object.gain.is_finite() || object.gain < 0.0 {
                return Err(Error::InvalidGain { object: id });
            }
            check_events(id, object, frames)?;
        }
        Ok(Self {
            sample_rate,
            frames,
            objects,
        })
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// 场景长度，单位为采样。
    #[must_use]
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    #[must_use]
    pub fn objects(&self) -> &[ObjectInfo] {
        &self.objects
    }

    /// 按身份查找对象的下标。
    #[must_use]
    pub fn index_of(&self, id: ObjectId) -> Option<usize> {
        self.objects.iter().position(|object| object.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    fn object(id: u64, pcm: Vec<f32>) -> SceneObject {
        SceneObject::new(
            ObjectId(id),
            pcm,
            PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
        )
    }

    #[test]
    fn position_rejects_non_finite_and_out_of_range_components() {
        assert_eq!(
            Position::new(f64::NAN, 0.0, 0.0),
            Err(Error::PositionNotFinite { axis: Axis::X })
        );
        assert_eq!(
            Position::new(0.0, f64::INFINITY, 0.0),
            Err(Error::PositionNotFinite { axis: Axis::Y })
        );
        assert_eq!(
            Position::new(0.0, 0.0, 1.000_001),
            Err(Error::PositionOutOfRange { axis: Axis::Z })
        );
        assert!(Position::new(-1.0, 1.0, 0.0).is_ok());
    }

    #[test]
    fn public_interpolation_rejects_invalid_fractions() {
        let origin = position(0.0, 0.0, 0.0);
        let full = extent(1.0, 1.0, 1.0);
        for fraction in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -f64::EPSILON,
            1.0 + f64::EPSILON,
        ] {
            for target in [origin, position(1.0, -1.0, 0.5)] {
                assert_eq!(
                    origin.lerp(target, fraction),
                    Err(Error::InvalidInterpolationFraction)
                );
            }
            for target in [Extent::POINT, full] {
                assert_eq!(
                    Extent::POINT.lerp(target, fraction),
                    Err(Error::InvalidInterpolationFraction)
                );
            }
        }
    }

    #[test]
    fn public_interpolation_preserves_endpoints_and_valid_components() {
        let from = position(-1.0, 0.0, 1.0);
        let to = position(1.0, -1.0, 0.0);
        assert_eq!(from.lerp(to, 0.0), Ok(from));
        assert_eq!(from.lerp(to, 1.0), Ok(to));
        assert_eq!(from.lerp(to, 0.25), Ok(position(-0.5, -0.25, 0.75)));

        let from = extent(0.0, 1.0, 0.5);
        let to = extent(1.0, 0.0, 0.25);
        assert_eq!(from.lerp(to, 0.0), Ok(from));
        assert_eq!(from.lerp(to, 1.0), Ok(to));
        assert_eq!(from.lerp(to, 0.25), Ok(extent(0.25, 0.75, 0.4375)));
    }

    #[test]
    fn distance_is_euclidean() {
        let a = position(-1.0, 0.0, 0.0);
        let b = position(1.0, 0.0, 0.0);
        assert_eq!(a.distance(b), 2.0);
        assert_eq!(a.distance(a), 0.0);
        assert_eq!(
            position(0.0, 0.6, 0.0).distance(position(0.0, 0.0, 0.8)),
            1.0
        );
    }

    #[test]
    fn fixed_timeline_never_moves() {
        let timeline = PositionTimeline::fixed(position(0.25, -0.5, 1.0));
        assert_eq!(timeline.position_at(0), position(0.25, -0.5, 1.0));
        assert_eq!(timeline.position_at(u64::MAX), position(0.25, -0.5, 1.0));
    }

    #[test]
    fn zero_ramp_jumps_at_the_event_sample() {
        let timeline = PositionTimeline::new(
            position(-1.0, 0.0, 0.0),
            vec![PositionEvent {
                sample: 100,
                ramp_samples: 0,
                target: position(1.0, 0.0, 0.0),
            }],
        )
        .expect("时间线应合法");
        assert_eq!(timeline.position_at(99), position(-1.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(100), position(1.0, 0.0, 0.0));
    }

    #[test]
    fn ramp_interpolates_linearly_then_holds() {
        let timeline = PositionTimeline::new(
            position(-1.0, 0.0, 0.0),
            vec![PositionEvent {
                sample: 100,
                ramp_samples: 200,
                target: position(1.0, 0.0, 0.0),
            }],
        )
        .expect("时间线应合法");
        assert_eq!(timeline.position_at(100), position(-1.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(150), position(-0.5, 0.0, 0.0));
        assert_eq!(timeline.position_at(200), position(0.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(300), position(1.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(10_000), position(1.0, 0.0, 0.0));
    }

    #[test]
    fn event_during_a_ramp_starts_from_the_interpolated_position() {
        let timeline = PositionTimeline::new(
            position(-1.0, 0.0, 0.0),
            vec![
                PositionEvent {
                    sample: 0,
                    ramp_samples: 200,
                    target: position(1.0, 0.0, 0.0),
                },
                PositionEvent {
                    sample: 100,
                    ramp_samples: 100,
                    target: position(0.0, 1.0, 0.0),
                },
            ],
        )
        .expect("时间线应合法");
        // 第二个事件到达时第一个过渡走到一半，位置为原点。
        assert_eq!(timeline.position_at(100), position(0.0, 0.0, 0.0));
        assert_eq!(timeline.position_at(150), position(0.0, 0.5, 0.0));
        assert_eq!(timeline.position_at(200), position(0.0, 1.0, 0.0));
    }

    #[test]
    fn dense_timeline_supports_random_access_across_interrupted_ramps_and_jumps() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let top = position(0.0, 1.0, 0.0);
        let mut events: Vec<_> = (0..1_024_u64)
            .flat_map(|cycle| {
                let start = cycle * 32;
                [
                    PositionEvent {
                        sample: start + 8,
                        ramp_samples: 16,
                        target: right,
                    },
                    PositionEvent {
                        sample: start + 16,
                        ramp_samples: 4,
                        target: top,
                    },
                    PositionEvent {
                        sample: start + 24,
                        ramp_samples: 0,
                        target: left,
                    },
                ]
            })
            .collect();
        events.push(PositionEvent {
            sample: u64::MAX - 8,
            ramp_samples: 8,
            target: right,
        });
        let timeline = PositionTimeline::new(left, events.clone()).expect("时间线应合法");
        assert_eq!(timeline.initial(), left);
        assert_eq!(timeline.events(), events);
        assert_eq!(timeline.position_at(u64::MAX), right);
        assert_eq!(timeline.position_at(u64::MAX - 4), position(0.0, 0.0, 0.0));

        for cycle in [1_023, 0, 511, 3, 1_022, 1] {
            for (offset, expected) in [
                (31, left),
                (24, left),
                (23, top),
                (20, top),
                (18, position(0.0, 0.5, 0.0)),
                (16, position(0.0, 0.0, 0.0)),
                (12, position(-0.5, 0.0, 0.0)),
                (8, left),
                (7, left),
                (0, left),
            ] {
                let sample = cycle * 32 + offset;
                assert_eq!(timeline.position_at(sample), expected, "sample={sample}");
            }
        }
    }

    #[test]
    fn empty_timeline_matches_fixed_timeline() {
        let place = position(0.25, -0.5, 1.0);
        let timeline = PositionTimeline::new(place, Vec::new()).expect("空时间线应合法");
        assert_eq!(timeline, PositionTimeline::fixed(place));
        assert_eq!(timeline.position_at(0), place);
        assert_eq!(timeline.position_at(u64::MAX), place);
    }

    #[test]
    fn same_sample_jump_sets_the_origin_of_the_next_ramp() {
        let origin = position(0.0, 1.0, 0.0);
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        for start in [0, 10, u64::MAX - 4] {
            let events = vec![
                PositionEvent {
                    sample: start,
                    ramp_samples: 0,
                    target: left,
                },
                PositionEvent {
                    sample: start,
                    ramp_samples: 4,
                    target: right,
                },
            ];
            let timeline = PositionTimeline::new(origin, events.clone()).expect("同点事件应合法");
            assert_eq!(timeline.events(), events);
            // 逆序查询也必须保留同点跳变所确定的过渡起点。
            assert_eq!(timeline.position_at(start + 4), right);
            assert_eq!(timeline.position_at(start + 2), position(0.0, 0.0, 0.0));
            assert_eq!(timeline.position_at(start), left);
            assert_eq!(timeline.position_before_events_at(start), origin);
            if let Some(before) = start.checked_sub(1) {
                assert_eq!(timeline.position_at(before), origin);
            }
        }
    }

    #[test]
    fn position_before_events_advances_the_previous_ramp_to_the_requested_sample() {
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let timeline = PositionTimeline::new(
            left,
            vec![
                PositionEvent {
                    sample: 0,
                    ramp_samples: 8,
                    target: right,
                },
                PositionEvent {
                    sample: 4,
                    ramp_samples: 0,
                    target: left,
                },
                PositionEvent {
                    sample: 4,
                    ramp_samples: 4,
                    target: right,
                },
            ],
        )
        .expect("时间线应合法");
        assert_eq!(timeline.position_before_events_at(0), left);
        assert_eq!(
            timeline.position_before_events_at(4),
            position(0.0, 0.0, 0.0)
        );
        assert_eq!(timeline.position_at(4), left);
        for sample in [1, 3, 5, 8, u64::MAX] {
            assert_eq!(
                timeline.position_before_events_at(sample),
                timeline.position_at(sample)
            );
        }
        assert_eq!(
            PositionTimeline::fixed(left).position_before_events_at(u64::MAX),
            left
        );
    }

    #[test]
    fn same_sample_events_follow_input_order() {
        let origin = position(0.0, 0.0, 0.0);
        let left = position(-1.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let event = |ramp_samples, target| PositionEvent {
            sample: 10,
            ramp_samples,
            target,
        };
        let timeline = PositionTimeline::new(
            origin,
            vec![
                event(4, left),
                event(0, right),
                event(4, left),
                event(4, origin),
            ],
        )
        .expect("同点过渡、跳变与替换应合法");
        assert_eq!(timeline.position_at(9), origin);
        assert_eq!(timeline.position_at(10), right);
        assert_eq!(timeline.position_at(12), position(0.5, 0.0, 0.0));
        assert_eq!(timeline.position_at(14), origin);

        let timeline = PositionTimeline::new(origin, vec![event(0, left), event(0, right)])
            .expect("同点连续跳变应合法");
        assert_eq!(timeline.position_at(9), origin);
        assert_eq!(timeline.position_at(10), right);
        assert_eq!(timeline.position_at(11), right);
    }

    #[test]
    fn timeline_rejects_unordered_events_and_ramp_overflow() {
        let event = |sample, ramp_samples| PositionEvent {
            sample,
            ramp_samples,
            target: position(0.0, 0.0, 0.0),
        };
        assert_eq!(
            PositionTimeline::new(
                position(0.0, 0.0, 0.0),
                vec![event(10, 0), event(10, 0), event(9, 0)]
            ),
            Err(Error::EventOutOfOrder { index: 2 })
        );
        assert_eq!(
            PositionTimeline::new(position(0.0, 0.0, 0.0), vec![event(10, 0), event(5, 0)]),
            Err(Error::EventOutOfOrder { index: 1 })
        );
        assert_eq!(
            PositionTimeline::new(position(0.0, 0.0, 0.0), vec![event(2, u64::MAX)]),
            Err(Error::RampOverflow { index: 0 })
        );
        assert_eq!(
            PositionTimeline::new(
                position(0.0, 0.0, 0.0),
                vec![event(u64::MAX, 0), event(u64::MAX, 1)]
            ),
            Err(Error::RampOverflow { index: 1 })
        );
    }

    #[test]
    fn empty_scene_and_zero_length_scene_are_valid() {
        let empty = Scene::new(48_000, 1_000, Vec::new()).expect("空场景应合法");
        assert!(empty.objects().is_empty());
        assert_eq!(empty.frames(), 1_000);

        let zero_length = Scene::new(48_000, 0, vec![object(7, Vec::new())]).expect("零长度应合法");
        assert_eq!(zero_length.objects().len(), 1);
        assert!(zero_length.object(ObjectId(7)).is_some());
        assert!(zero_length.object(ObjectId(8)).is_none());
    }

    #[test]
    fn scene_rejects_zero_sample_rate() {
        assert_eq!(Scene::new(0, 0, Vec::new()), Err(Error::ZeroSampleRate));
    }

    #[test]
    fn scene_rejects_length_mismatch() {
        assert_eq!(
            Scene::new(48_000, 4, vec![object(3, vec![0.0; 3])]),
            Err(Error::PcmLengthMismatch {
                object: ObjectId(3),
                expected: 4,
                actual: 3,
            })
        );
    }

    #[test]
    fn scene_rejects_non_finite_samples() {
        assert_eq!(
            Scene::new(48_000, 3, vec![object(1, vec![0.0, f32::NAN, 0.0])]),
            Err(Error::NonFiniteSample {
                object: ObjectId(1),
                sample: 1,
            })
        );
        assert_eq!(
            Scene::new(48_000, 2, vec![object(1, vec![0.0, f32::NEG_INFINITY])]),
            Err(Error::NonFiniteSample {
                object: ObjectId(1),
                sample: 1,
            })
        );
    }

    #[test]
    fn scene_rejects_duplicate_ids() {
        assert_eq!(
            Scene::new(48_000, 1, vec![object(5, vec![0.0]), object(5, vec![0.0])]),
            Err(Error::DuplicateObjectId {
                object: ObjectId(5)
            })
        );
    }

    #[test]
    fn scene_rejects_events_beyond_its_length() {
        let timeline = PositionTimeline::new(
            position(0.0, 0.0, 0.0),
            vec![PositionEvent {
                sample: 4,
                ramp_samples: 0,
                target: position(1.0, 0.0, 0.0),
            }],
        )
        .expect("时间线应合法");
        let moving = SceneObject::new(ObjectId(2), vec![0.0; 4], timeline);
        assert_eq!(
            Scene::new(48_000, 4, vec![moving]),
            Err(Error::EventBeyondScene {
                object: ObjectId(2),
                sample: 4,
                frames: 4,
            })
        );
    }

    #[test]
    fn overrange_samples_are_accepted() {
        // 超过标称满幅的有限值是合法输入；是否削波由后端决定。
        assert!(Scene::new(48_000, 2, vec![object(1, vec![1.5, -2.0])]).is_ok());
    }

    #[test]
    fn gain_defaults_to_one_and_can_be_replaced() {
        let plain = object(0, vec![0.5, -0.5]);
        assert_eq!(plain.gain(), 1.0);
        assert_eq!(plain.energy(plain.pcm()), Ok(0.5));

        let scaled = object(0, vec![0.5, -0.5]).with_gain(4.0);
        assert_eq!(scaled.gain(), 4.0);
        assert_eq!(scaled.pcm(), plain.pcm());
        // 有效能量按增益的平方缩放。
        assert_eq!(scaled.energy(scaled.pcm()), Ok(8.0));
        assert_ne!(scaled, plain);

        let scene = Scene::new(48_000, 2, vec![scaled]).expect("场景应合法");
        assert_eq!(scene.objects().first().map(SceneObject::gain), Some(4.0));
        // 零增益合法，对象等同于静音。
        let muted = object(1, vec![0.5, -0.5]).with_gain(0.0);
        assert_eq!(muted.energy(muted.pcm()), Ok(0.0));
        assert!(Scene::new(48_000, 2, vec![muted]).is_ok());
    }

    #[test]
    fn scene_rejects_invalid_gain() {
        for gain in [-0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                Scene::new(48_000, 1, vec![object(4, vec![0.0]).with_gain(gain)]),
                Err(Error::InvalidGain {
                    object: ObjectId(4)
                })
            );
        }
    }

    #[test]
    fn info_drops_pcm_and_round_trips_through_parts() {
        let moving = PositionTimeline::new(
            position(0.0, 0.0, 0.0),
            vec![PositionEvent {
                sample: 1,
                ramp_samples: 2,
                target: position(1.0, 0.0, 0.0),
            }],
        )
        .expect("时间线应合法");
        let scene = Scene::new(
            48_000,
            4,
            vec![
                SceneObject::new(ObjectId(3), vec![0.5; 4], moving).with_gain(0.25),
                SceneObject::new(
                    ObjectId(1),
                    vec![0.0; 4],
                    PositionTimeline::fixed(position(0.0, 1.0, 0.0)),
                ),
            ],
        )
        .expect("场景应合法");
        let info = scene.info();
        assert_eq!(info.sample_rate(), 48_000);
        assert_eq!(info.frames(), 4);
        let first = info.objects().first().expect("应有对象");
        assert_eq!(first.id(), ObjectId(3));
        assert_eq!(first.gain(), 0.25);
        assert_eq!(
            first.position(),
            scene.objects().first().expect("应有对象").position()
        );
        assert_eq!(info.index_of(ObjectId(1)), Some(1));
        assert_eq!(info.index_of(ObjectId(2)), None);
        assert_eq!(
            SceneInfo::new(48_000, 4, info.objects().to_vec()),
            Ok(info.clone())
        );
        let pcm = scene.objects().iter().map(|o| o.pcm().to_vec()).collect();
        assert_eq!(Scene::from_parts(info.clone(), pcm), Ok(scene));
        assert_eq!(
            Scene::from_parts(info, vec![vec![0.0; 4]]),
            Err(Error::ChannelCountMismatch {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn info_validation_matches_the_scene_without_pcm_checks() {
        let still = |id| {
            ObjectInfo::new(
                ObjectId(id),
                PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
            )
        };
        assert_eq!(SceneInfo::new(0, 4, vec![]), Err(Error::ZeroSampleRate));
        assert_eq!(
            SceneInfo::new(48_000, 4, vec![still(1), still(1)]),
            Err(Error::DuplicateObjectId {
                object: ObjectId(1)
            })
        );
        for gain in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                SceneInfo::new(48_000, 4, vec![still(2).with_gain(gain)]),
                Err(Error::InvalidGain {
                    object: ObjectId(2)
                })
            );
        }
        let late = PositionTimeline::new(
            position(0.0, 0.0, 0.0),
            vec![PositionEvent {
                sample: 4,
                ramp_samples: 0,
                target: position(1.0, 0.0, 0.0),
            }],
        )
        .expect("时间线应合法");
        assert_eq!(
            SceneInfo::new(48_000, 4, vec![ObjectInfo::new(ObjectId(5), late)]),
            Err(Error::EventBeyondScene {
                object: ObjectId(5),
                sample: 4,
                frames: 4
            })
        );
        assert!(SceneInfo::new(48_000, 0, vec![]).is_ok());
    }

    fn extent(x: f64, y: f64, z: f64) -> Extent {
        Extent::new(x, y, z).expect("测试尺寸应合法")
    }

    #[test]
    fn extent_rejects_non_finite_and_out_of_range_components() {
        assert_eq!(
            Extent::new(f64::NAN, 0.0, 0.0),
            Err(Error::ExtentNotFinite { axis: Axis::X })
        );
        assert_eq!(
            Extent::new(0.0, f64::INFINITY, 0.0),
            Err(Error::ExtentNotFinite { axis: Axis::Y })
        );
        assert_eq!(
            Extent::new(0.0, 0.0, 1.000_001),
            Err(Error::ExtentOutOfRange { axis: Axis::Z })
        );
        assert_eq!(
            Extent::new(-0.1, 0.0, 0.0),
            Err(Error::ExtentOutOfRange { axis: Axis::X })
        );
        let full = extent(0.0, 1.0, 0.5);
        assert_eq!([full.x(), full.y(), full.z()], [0.0, 1.0, 0.5]);
        assert!(!full.is_point());
        assert!(extent(0.0, 0.0, 0.0).is_point());
        assert!(Extent::POINT.is_point());
    }

    #[test]
    fn extent_timeline_follows_the_same_event_semantics() {
        let small = extent(0.25, 0.25, 0.25);
        let large = extent(1.0, 0.75, 0.25);
        let timeline = ExtentTimeline::new(
            Extent::POINT,
            vec![
                ExtentEvent {
                    sample: 10,
                    ramp_samples: 0,
                    target: small,
                },
                ExtentEvent {
                    sample: 10,
                    ramp_samples: 8,
                    target: large,
                },
            ],
        )
        .expect("尺寸时间线应合法");
        assert_eq!(timeline.at(9), Extent::POINT);
        assert_eq!(timeline.before_events_at(10), Extent::POINT);
        assert_eq!(timeline.at(10), small);
        assert_eq!(timeline.at(14), extent(0.625, 0.5, 0.25));
        assert_eq!(timeline.at(18), large);
        assert_eq!(timeline.at(u64::MAX), large);
        assert!(!timeline.is_constant());
        assert_eq!(
            ExtentTimeline::default(),
            ExtentTimeline::fixed(Extent::POINT)
        );
    }

    #[test]
    fn ramp_target_reports_transitions_in_progress() {
        let origin = position(0.0, 0.0, 0.0);
        let right = position(1.0, 0.0, 0.0);
        let event = |sample, ramp_samples, target| PositionEvent {
            sample,
            ramp_samples,
            target,
        };
        let timeline = PositionTimeline::new(
            origin,
            vec![event(0, 4, right), event(6, 0, origin), event(8, 2, origin)],
        )
        .expect("时间线应合法");
        assert_eq!(timeline.ramp_target_at(0), Some(right));
        assert_eq!(timeline.ramp_target_at(3), Some(right));
        assert_eq!(timeline.ramp_target_at(4), None);
        assert_eq!(timeline.ramp_target_at(6), None);
        // 起止值相同的过渡也算进行中。
        assert_eq!(timeline.ramp_target_at(8), Some(origin));
        assert_eq!(timeline.ramp_target_at(9), Some(origin));
        assert_eq!(timeline.ramp_target_at(10), None);
        assert_eq!(PositionTimeline::fixed(origin).ramp_target_at(0), None);
    }

    #[test]
    fn constant_timelines_only_target_their_initial_value() {
        let place = extent(0.3, 0.3, 0.3);
        let event = |target| ExtentEvent {
            sample: 4,
            ramp_samples: 2,
            target,
        };
        assert!(ExtentTimeline::fixed(place).is_constant());
        assert!(
            ExtentTimeline::new(place, vec![event(place)])
                .expect("时间线应合法")
                .is_constant()
        );
        assert!(
            !ExtentTimeline::new(place, vec![event(Extent::POINT)])
                .expect("时间线应合法")
                .is_constant()
        );
    }

    #[test]
    fn scene_carries_and_validates_extent() {
        let late = ExtentTimeline::new(
            Extent::POINT,
            vec![ExtentEvent {
                sample: 4,
                ramp_samples: 0,
                target: extent(0.5, 0.5, 0.5),
            }],
        )
        .expect("时间线应合法");
        assert_eq!(
            Scene::new(
                48_000,
                4,
                vec![object(6, vec![0.0; 4]).with_extent(late.clone())]
            ),
            Err(Error::EventBeyondScene {
                object: ObjectId(6),
                sample: 4,
                frames: 4,
            })
        );
        let still = ObjectInfo::new(
            ObjectId(6),
            PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
        );
        assert_eq!(
            SceneInfo::new(48_000, 4, vec![still.with_extent(late.clone())]),
            Err(Error::EventBeyondScene {
                object: ObjectId(6),
                sample: 4,
                frames: 4,
            })
        );

        let plain = object(6, vec![0.0; 5]);
        assert_eq!(*plain.extent(), ExtentTimeline::default());
        let sized = plain.with_extent(late.clone());
        let scene = Scene::new(48_000, 5, vec![sized]).expect("场景应合法");
        let info = scene.info();
        assert_eq!(info.objects().first().map(ObjectInfo::extent), Some(&late));
        let pcm = vec![vec![0.0; 5]];
        assert_eq!(Scene::from_parts(info, pcm), Ok(scene));
    }

    #[test]
    fn diffuse_is_validated_and_interpolated() {
        for value in [f64::NAN, f64::INFINITY, -0.25, 1.000_001] {
            assert_eq!(Diffuse::new(value), Err(Error::InvalidDiffuse));
        }
        let half = Diffuse::new(0.5).expect("diffuse 应合法");
        assert_eq!(half.value(), 0.5);
        assert!(!half.is_none());
        assert!(Diffuse::NONE.is_none());
        let full = Diffuse::new(1.0).expect("diffuse 应合法");
        let timeline = DiffuseTimeline::new(
            Diffuse::NONE,
            vec![DiffuseEvent {
                sample: 4,
                ramp_samples: 8,
                target: full,
            }],
        )
        .expect("时间线应合法");
        assert_eq!(timeline.at(3), Diffuse::NONE);
        assert_eq!(timeline.at(8), half);
        assert_eq!(timeline.at(12), full);
        assert_eq!(
            DiffuseTimeline::default(),
            DiffuseTimeline::fixed(Diffuse::NONE)
        );
        assert_eq!(
            Diffuse::NONE.lerp(full, 1.5),
            Err(Error::InvalidInterpolationFraction)
        );
    }

    #[test]
    fn scene_carries_and_validates_diffuse() {
        let late = DiffuseTimeline::new(
            Diffuse::NONE,
            vec![DiffuseEvent {
                sample: 4,
                ramp_samples: 0,
                target: Diffuse::new(1.0).expect("diffuse 应合法"),
            }],
        )
        .expect("时间线应合法");
        let beyond = Error::EventBeyondScene {
            object: ObjectId(8),
            sample: 4,
            frames: 4,
        };
        assert_eq!(
            Scene::new(
                48_000,
                4,
                vec![object(8, vec![0.0; 4]).with_diffuse(late.clone())]
            ),
            Err(beyond)
        );
        let still = ObjectInfo::new(
            ObjectId(8),
            PositionTimeline::fixed(position(0.0, 0.0, 0.0)),
        );
        assert_eq!(
            SceneInfo::new(48_000, 4, vec![still.with_diffuse(late.clone())]),
            Err(beyond)
        );
        let plain = object(8, vec![0.0; 5]);
        assert_eq!(*plain.diffuse(), DiffuseTimeline::default());
        let scene =
            Scene::new(48_000, 5, vec![plain.with_diffuse(late.clone())]).expect("场景应合法");
        let info = scene.info();
        assert_eq!(info.objects().first().map(ObjectInfo::diffuse), Some(&late));
        assert_eq!(Scene::from_parts(info, vec![vec![0.0; 5]]), Ok(scene));
    }
}
