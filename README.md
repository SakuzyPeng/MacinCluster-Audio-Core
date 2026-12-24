# MacinCluster Audio Core

把**几十个空间音频对象合并成给定数量以内的对象**，并量测合并造成的空间误差、时间不连续和处理成本。
核心库只处理 PCM、元数据和整数采样时间线，不依赖任何文件格式；另有一个适配器可以直接读写 Atmos 母版（ADM BWF 和 DAMF）。

> 这是研究项目：公共 API 不作稳定性承诺，缺省算法不含听觉模型，受控听音实验尚未开始。
> 处理以离线为主，输入是整段母版，不适合实时场景。

本文只讲用途、上手和构建。模块职责见[架构](docs/ARCHITECTURE.md)，量测数据和实验结论见[文档](#文档)。

## 目录

- [能用它做什么](#能用它做什么)
- [快速上手](#快速上手)
- [聚类方式怎么选](#聚类方式怎么选)
- [目前的结果](#目前的结果)
- [已知限制](#已知限制)
- [从源码构建](#从源码构建)
- [文档](#文档)
- [相关项目](#相关项目)
- [许可证](#许可证)

## 能用它做什么

- **按预算聚类**：给定输出对象数上限，得到合并后的 PCM、位置、尺寸和 diffuse 时间线，以及每个输入对象归入哪个输出对象。
  对象数不超过预算时场景原样通过。
- **母版进、母版出**：读入 ADM BWF 或 DAMF 母版，聚类后写成标准 ADM、Logic RF64 或两种 DAMF，一次可以写出多种配置。
- **处理长母版**：聚类、净空和评价都有两遍流式接口，整段音频不必放进内存。约 200 秒的 37 路母版写回时峰值内存为 138 MiB。
- **避免超满幅**：把超限对象的 PCM 衰减到上限以内，并用对象增益补回，有效信号不变；增益可以限定为目标格式的档位。
- **评价结果**：几何空间误差、换簇活动和位置漂移三项基线，以及用参考渲染器比较聚类前后的 7.1.4 扬声器信号。
- **重复实验**：内置重合、交叉、移动、静音和时断时续五类合成场景，由种子完全决定，不需要任何媒体文件。

## 快速上手

以下命令在仓库根目录运行。第一条不需要媒体文件，输出两个合成场景在各种预算下的误差和耗时：

```bash
cargo run --release --locked --example baseline
```

把一份母版压到 20 个对象，写成新的 ADM BWF：

```bash
cargo run --release --locked -p macincluster-audio-atmos --example cluster_master -- \
    --budget 20 INPUT.wav --adm OUTPUT.wav
```

有声的全带床声道缺省作为静止对象参与聚类并占用预算，LFE 原样写回。加 `--omit-bed` 让床声道原样写回，预算只给对象；
把 `--adm OUTPUT.wav` 换成 `--metrics-only` 则只输出指标。全部参数见[母版写回](docs/MASTER_WRITEBACK.md)。

作为库使用：

```rust
use macincluster_audio_core::{
    ClusterConfig, Compensation, DiffuseRule, Error, Planning, Position, SynthSpec, cluster,
    headroom, synth,
};

fn main() -> Result<(), Error> {
    // 两路噪声沿各自的路径交叉移动，压到 1 个输出对象。
    let scene = synth::crossing(
        SynthSpec {
            sample_rate: 48_000,
            frames: 48_000,
            seed: 1,
            amplitude: 0.5,
        },
        Position::new(-1.0, 1.0, 0.0)?,
        Position::new(1.0, 1.0, 0.0)?,
    )?;
    let clustering = cluster(
        &scene,
        ClusterConfig {
            budget: 1,
            block_frames: 1_024,
            crossfade_frames: 96,
            planning: Planning::Global {
                switch_penalty: 2.0,
                iterations: 64,
            },
            diffuse: DiffuseRule::Zero,
        },
    )?;
    // 超满幅的对象衰减到上限以内，衰减量写进对象增益。
    let fitted = headroom::fit(&clustering.scene, 1.0, Compensation::Unbounded)?;
    println!(
        "{} -> {}",
        scene.objects().len(),
        fitted.scene.objects().len()
    );
    Ok(())
}
```

各 crate 尚未发布到 crates.io。

## 聚类方式怎么选

下表的参数用于 `cluster_master` 和 `reference_eval` 两个例程。

| 方式 | 参数 | 适合 | 代价 |
| --- | --- | --- | --- |
| **全局规划**（例程缺省） | `--penalty λ`，缺省 2 | 一般用途，在整条时间线上权衡空间误差和换簇 | 安静的余音可能在几个输出对象之间切换 |
| 逐块规划 | `--per-block` | 只作对照基线 | 换簇次数最多 |
| 动态簇软分配（实验） | `--soft bary:6:0.5` | 优先降低 Triple Balance 忽略尺寸时的空间能量误差 | 静止声源的声像可能漂移，EAR 下误差可能增加 |
| 固定簇软分配（实验） | `--panned 2:2:1` | 对象位置固定、声像稳定优先 | 多数条件下空间误差高于全局规划 |

为动态簇消除漂移做过的短淡化、局部交接和固定基底方案已经停试，依据见[停试记录](docs/VIRTUAL_IMAGE_DRIFT.md#停试记录)。
例程里仍保留 `--transition` 和 `--bases`，用于复现那些实验。

## 目前的结果

两份位置固定的密集母版压到 15 和 20 个对象后，用 MacinRender 的 Triple Balance 后端渲染成 7.1.4，
与未聚类的对照比较。数值是忽略对象尺寸时的空间能量误差，越低越好：

| 方式 | 49 路，预算 15 | 49 路，预算 20 | 37 路，预算 15 | 37 路，预算 20 |
| --- | ---: | ---: | ---: | ---: |
| 全局规划，惩罚 2 | 10.43% | 6.32% | 3.44% | 0.96% |
| 固定簇 `2:2:1` | 9.90% | 8.16% | 6.15% | 2.15% |
| 动态簇 `2:2:1` | 9.50% | 5.75% | 2.96% | 0.81% |
| 动态簇 `bary:6:0.5` | 8.66% | 5.14% | 2.91% | 0.78% |

- **空间误差低不等于声像稳定。** 在上表四组对照中，动态簇 `bary:6:0.5` 的误差最低。49 路母版上有动态簇人声漂移的试听反馈，固定簇的漂移步长为零。
  见[位置漂移](docs/POSITION_DRIFT.md)。
- **感知权重没有一致的收益。** K-weighting、幂律压缩等处理在两份母版上结论不一，缺省仍用未加权能量。
  见[感知权重消融](docs/WEIGHTING_ABLATION.md)。
- **联合求解簇的轨迹和发送份额有初步进展。** 同一份 49 路母版的联合规划结果，听者反馈人声稳定；
  目前只是评价 crate 里的 Python 试件。见[联合求解](docs/JOINT_RESPONSE_FIT.md)。
  在管弦 37→20 和移动鼓组 9→4 的[跨素材对照](docs/JOINT_RESPONSE_FIT.md#管弦与移动鼓组)中，联合规划比重心软分配降低了 TB 点声源空间误差和有声区间的响应误差步长，EAR 下的空间误差则更高。
  用几何轨迹初始化后，管弦的 TB 空间误差进一步下降，移动鼓组则上升。

实验条件、尺寸与 diffuse 的影响和另一渲染后端（EAR）的数据见[参考渲染评价](docs/REFERENCE_EVALUATION.md)
和[软分配实验](docs/SOFT_ASSIGNMENT.md)。

## 已知限制

- **指标不能说明可闻性。** 现有指标是几何量或信号域统计，没有响度和掩蔽模型；试听只有零散反馈。
- **真实素材覆盖窄。** 上表的两份密集母版位置都固定。另测的移动鼓组只有 9 个对象，尚未覆盖大量对象同时移动的真实母版。
- **测试母版不公开。** 真实母版的数字无法由外部逐数复算；合成场景的数字除耗时外可以逐位复现。
- **部分渲染属性不进入场景。** 目前承载位置、尺寸、diffuse 和增益，区域、吸附等属性写回时取缺省值。
- **聚类输出的 diffuse 缺省为 0**，尺寸取有声成员的能量加权平均；预算内原样通过的对象保留原值。
- **DAMF 没有原生 diffuse**，输出对象带非零 diffuse 时写 DAMF 会在创建输出之前报错。
- **部分过渡写不进 ADM。** 当前格式库一个块只有一个过渡标记，无法表示时返回结构化错误；聚类生成的时间线不受影响。
- **写出的母版尚未在 Dolby 工具里验证。** 目前用 MacinRender 渲染核对，部分版本在 Logic Pro 里试听过。
- **感知权重的预滤波**只接受 48 kHz 和 96 kHz。

## 从源码构建

需要 Rust 1.98，`rust-toolchain.toml` 已锁定版本，rustup 会自动安装。CI 在 Linux x86-64 上运行，
部分实验在 macOS（Apple 芯片）上完成，Windows 未经验证。

```bash
cargo build --release --locked --workspace
```

主工作区的检查，测试不需要媒体文件：

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

参考渲染评价是独立的工作区，上面的命令不覆盖它。首次构建会经 git 获取渲染器：

```bash
cd crates/macincluster-audio-eval
cargo fmt -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

其中的 Python 例程需要 Python 3.11 或以上版本、NumPy、SciPy 和 soundfile，在同一目录运行它们的测试（CI 不包含这一项）：

```bash
python3 -m unittest discover -s tests
```

实验产物放在 `artifacts/`，母版放在 `media/`，两者都被 Git 忽略，不要提交真实媒体。

## 文档

**使用与设计**

| 文档 | 内容 |
| --- | --- |
| [架构](docs/ARCHITECTURE.md) | 场景接口、各模块职责和目录结构 |
| [母版写回](docs/MASTER_WRITEBACK.md) | `cluster_master` 的参数、资源占用、写回精度和 ADM 限制 |
| [编码后端对接](docs/CODEC_INTEGRATION.md) | 以 AC-4 为例的更新块与共享定时约束 |

**量测与实验记录**

| 文档 | 内容 |
| --- | --- |
| [量测](docs/MEASUREMENTS.md) | 合成场景与真实母版的几何量测、静音门限实验 |
| [参考渲染评价](docs/REFERENCE_EVALUATION.md) | 渲染条件与指标定义、聚类的影响、尺寸与 diffuse |
| [感知权重消融](docs/WEIGHTING_ABLATION.md) | K-weighting、包络平滑和幂律压缩的单项对照 |
| [软分配实验](docs/SOFT_ASSIGNMENT.md) | 固定簇、动态簇、重心坐标和尺寸展开 |
| [位置漂移](docs/POSITION_DRIFT.md) | 漂移指标的定义、量测和动态簇的可表示范围 |
| [32 路压到 15 个对象](docs/JOINT_RESPONSE_15.md) | `master-g` 的联合规划、重心软分配与双耳对照 |

**研究方案**

| 文档 | 状态 |
| --- | --- |
| [心理声学与感知响度模型](docs/PSYCHOACOUSTIC_MODEL.md) | 草案，第一步（宽带感知权重）已实现 |
| [动态簇虚拟声像漂移](docs/VIRTUAL_IMAGE_DRIFT.md) | 已归档，含停试记录 |
| [联合求解载体轨迹与发送份额](docs/JOINT_RESPONSE_FIT.md) | 离线研究试件 |

参与开发前请看 [AGENTS.md](AGENTS.md) 里的约定。算法来源限于公开论文、公开标准和通用算法，不使用专利内容。

## 相关项目

| 项目 | 用途 |
| --- | --- |
| [MacinFormat-ADM-Core](https://github.com/SakuzyPeng/MacinFormat-ADM-Core) | 提供 `macin-atmos`，适配器用它解析和写出 ADM BWF 与 DAMF |
| [MacinRender-ADM-Core](https://github.com/SakuzyPeng/MacinRender-ADM-Core) | 参考渲染器，只有评价 crate 依赖，固定在一个提交上 |

## 许可证

本项目采用 [MIT License](LICENSE)。

Dolby、Dolby Atmos 等名称是各自权利人的商标，本文只用来说明格式和测试环境。本项目与 Dolby Laboratories 没有关联。
