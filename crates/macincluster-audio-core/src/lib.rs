//! 对象音频聚类与场景简化研究核心。
//!
//! 目标是根据调用方的对象预算，将对象 PCM、元数据和采样时间线转换为较少的空间对象。
//!
//! 处理以离线为主：规划可以使用任意远的前后文。整段场景可以一次放进内存（[`Scene`]），
//! 也可以只把元数据放进内存（[`SceneInfo`]），PCM 分两遍按片段送入，
//! 见[流式处理](mod@cluster#流式处理)。当前提供可重复的输入、聚类规划和评价基线：
//!
//! - [`scene`]：最小场景输入类型与校验，对象带 PCM、增益、位置、尺寸和 diffuse，使用整数采样时间线。
//! - [`energy`]：每个对象在每个分析块内的有效能量，是流式处理的第一遍。
//! - [`synth`]：重合、交叉、移动、静音与时断时续五类可重复的合成场景。
//! - [`mod@cluster`]：逐块和全局硬分配，以及固定簇和动态簇上的软分配实验。
//! - [`headroom`]：把超满幅的对象衰减到上限以内，并用对象增益补回。
//! - [`membership`]：输入对象到输出对象的按块成员关系。
//! - [`metric`]：空间误差的几何基线、换簇活动的统计和位置漂移，待按文献修订。
//! - [`weighting`]：分析块的规划权重：未加权能量，或感知响度加权的第一步。
//! - [`error`]：结构化错误。
//!
//! 数据类型与接口随研究用例演进，目前不作稳定性承诺。本 crate 不读写任何容器格式，
//! 也不依赖编码或渲染实现；格式映射由后端适配器负责。

#![forbid(unsafe_code)]

pub mod cluster;
pub mod energy;
pub mod error;
pub mod headroom;
pub mod membership;
pub mod metric;
pub mod scene;
pub mod synth;
pub mod weighting;

pub use cluster::{
    ClusterConfig, ClusterPlan, Clustering, DiffuseRule, Planning, Renderer, Sharing,
    SoftTransition, Spread, cluster, cluster_with, cluster_with_transition, plan,
    plan_with_transition,
};
pub use energy::{Energies, EnergyMeter};
pub use error::{Error, Result};
pub use headroom::{Compensation, Headroom, HeadroomPlan, ObjectHeadroom};
pub use membership::{Assignment, Membership, MembershipRow};
pub use metric::{
    DriftConfig, ObjectDrift, PositionDrift, SpatialError, SwitchActivity, geometric_spatial_error,
    geometric_spatial_error_of, position_drift, position_drift_of, switch_activity,
    switch_activity_of,
};
pub use scene::{
    Axis, Diffuse, DiffuseEvent, DiffuseTimeline, Extent, ExtentEvent, ExtentTimeline, Interpolate,
    ObjectId, ObjectInfo, Position, PositionEvent, PositionTimeline, Scene, SceneInfo, SceneObject,
    Timeline, TimelineEvent,
};
pub use synth::{Gating, SynthSpec};
pub use weighting::{Broadband, Prefilter, RLB_HIGHPASS_HZ, Weighting};
