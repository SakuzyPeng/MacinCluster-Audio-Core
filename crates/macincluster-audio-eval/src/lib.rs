//! 参考渲染评价：把原始母版和处理后的母版交给同一个渲染器，比较两份扬声器信号。
//!
//! 聚类算法自己的评价量（空间误差、换簇活动）与规划目标同源，不能单独说明听感。这里提供一条与
//! 成员关系无关的评价路径：
//!
//! 1. [`render`](mod@render)：用 [MacinRender ADM Core](https://github.com/SakuzyPeng/MacinRender-ADM-Core)
//!    的离线渲染，把 ADM 母版渲染成 7.1.4 扬声器信号。
//! 2. [`compare`](mod@compare)：比较两份渲染，给出波形残差、按频带和声道统计的能量误差与电平误差。
//!
//! 参考路径从原始母版出发，保留原始床声道、对象尺寸和 diffuse；待测路径渲染写回后的母版。
//! 对照母版保留尺寸和 diffuse。聚类输出的尺寸取成员的能量加权平均，diffuse 默认取零，
//! 选用 `DiffuseRule::Blend` 时取成员的能量加权平均。比较结果同时包含聚类和属性变化的影响。
//! 把不聚类、只写回的母版作为对照，并在“忽略尺寸”的条件下再比一次，可以把它们分开，见 [`Condition`]。
//!
//! # 与主工作区的关系
//!
//! 本 crate 是独立的工作区，有自己的 `Cargo.lock`。渲染器经 git 依赖固定在一个提交上，
//! 它的依赖树和六条 `[patch.crates-io]` 不进入主工作区；核心库和适配器都不依赖本 crate。
//! 检查命令需要在本目录下运行。
//!
//! # 局限
//!
//! - 渲染器的输出不等于任何一款产品的输出。结论只对所用的后端和 7.1.4 布局成立。
//! - 指标都是信号域的统计，没有听觉模型，不能直接说明可闻性。
//! - 参考渲染要求输入是渲染器支持的 ADM 母版；Triple Balance 后端只接受笛卡尔对象和
//!   标准 7.1.2 床，非零尺寸要求 48 kHz。

pub mod compare;
pub mod error;
pub mod render;

pub use compare::{ChannelEnergy, Comparator, CompareConfig, Comparison, compare_files};
pub use error::{Error, Result};
pub use render::{Condition, render};
