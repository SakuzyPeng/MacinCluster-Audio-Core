# 母版写回

```bash
cargo run --release --locked -p macincluster-audio-atmos --example cluster_master -- \
    [--budget N] [--per-block | [--penalty λ] [--soft SHARING [--bases N]] | --panned SHARING] \
    [--omit-bed] [--ac4-steps] [--diffuse-blend | --diffuse-native] [--weighting SPEC] \
    [--transition MODE] [--handoff-report] \
    [--drift-floor-dbfs DBFS]... [--drift-object LABEL]... \
    INPUT (--metrics-only | (--adm PATH | --logic PATH | --damf DIR | --damf-3dof DIR)...)
```

读入一份母版，聚类后写成新的母版，可以一次写出多种配置。默认预算 15、全局规划、换簇惩罚 2，
全带床声道作为静止对象参与聚类。`--omit-bed` 让全带床声道原样写回、预算只给对象；
`--ac4-steps` 让补回的增益取 1 dB 一档、最高 +15 dB。分析块与交叉淡化与量测例程相同。
`--panned` 使用固定簇，`--soft` 使用全局规划的动态簇，缺省均在整个分析块内过渡。
动态消漂研究中的短淡化、局部交接和固定基底路线已停试。`--transition`、`--handoff-report`、`--bases` 和 `--diffuse-native` 的实验条件、量测与完整母版试听结论见[停试记录](VIRTUAL_IMAGE_DRIFT.md#停试记录)。
距离平移写作 `N[:ROLLOFF[:LAW]]`，滚降和归一指数缺省为 1。重心坐标写作 `bary[:K[:ALPHA[:SCALE[/point]]]]`，
候选簇数 `K` 须在 `1..=12` 内，缺省为 6，局部性权重 `ALPHA` 须为非负的有限数，缺省为 0。
给定 `(0, 2]` 内的 `SCALE` 可启用尺寸展开，`/point` 将聚类生成的对象设为点声源。预算内原样通过并保留尺寸。
`--weighting` 选择规划权重，写法见[感知权重消融](WEIGHTING_ABLATION.md)。`--metrics-only` 只读取母版并输出指标，不写文件；
`--drift-floor-dbfs` 和 `--drift-object` 控制漂移指标的输出，见[位置漂移](POSITION_DRIFT.md)。
`--panned` 和 `--soft` 下的 `dominant_` 指标按主簇计算。参考渲染的比较结果见[软分配实验](SOFT_ASSIGNMENT.md)。

全程流式处理，默认依次扫描静音床声道、计算分块能量、计算输出峰值并写回，最多读四遍音频。
`--omit-bed` 跳过静音扫描，`--metrics-only` 省去后两遍。以下为[六份量测母版](MEASUREMENTS.md#真实母版量测)上的结果。

| 样本 | 参数 | 输出 | 写出 | 补偿 | 耗时（秒） | 峰值内存（MiB） |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `master-b` | 预算 15 | 15 | ADM 与 DAMF | 无 | 20.3 | 138 |
| `master-a` | 预算 15 | 15 | ADM | 无 | 9.2 | 92 |
| `master-a` | 预算 6，床声道原样写回 | 6 | ADM | 无 | 7.6 | 78 |
| `master-c` | 预算 4，AC-4 档位 | 4 | ADM | 3 个对象，最多 1 dB | 8.8 | 45 |
| `master-d` | 预算 4 | 4 | Logic RF64 | 1 个对象，0.47 dB | 3.7 | 40 |
| `master-e` | 预算 1，逐块，AC-4 档位 | 1 | ADM | 1 个对象，4 dB | 1.7 | 25 |
| `master-f` | 预算 15（原样通过） | 1 | DAMF | 无 | 0.3 | 22 |

峰值内存取进程的 `VmHWM`，耗时是单次运行的总时间，都量测于与[合成场景](MEASUREMENTS.md#合成场景)相同的机器。`master-b`
整段读进内存的量测例程峰值约 3.7 GiB，这里是 138 MiB。流式时内存里是一个片段（65536 帧）的音频缓冲、
元数据和规划用的数据；后者随母版时长增长：分块能量、分析块和逐块的成员关系每块每对象各一项，
全局规划另有每块每槽位一个回溯标记。

写出的母版都能读回。其中四份（`master-e`、`master-c`、`master-d`，以及床声道原样写回的 `master-a`）读回后，
与整段内存处理（聚类加净空）的结果逐样本核对过：

- 有效信号的差异不超过 24 位量化的半个最低位；补偿后恰好等于 +1.0 的样本被量化器夹到 8388607，
  差一个最低位。
- 位置的差异在 10⁻¹² 量级，来自 ADM 文本的数值往返。
- LFE 逐位相同。

这四次核对用的是临时程序，没有进仓库。仓库里的集成测试在小母版上做同样的核对，覆盖 ADM、DAMF、
床声道原样写回、原样通过和不覆盖已有文件，以及尺寸在四种格式里、diffuse 在两种 ADM 格式里的写回。
写出的母版有位置、尺寸、diffuse 和增益，其余属性取缺省值；聚类后的输出对象带成员尺寸的加权平均，
diffuse 缺省为 0（`--diffuse-blend` 改为加权平均）。
DAMF 没有原生 diffuse，输出对象带非零 diffuse 时，写 DAMF 会在创建任何输出之前报错。
它们能被 MacinRender ADM Core 的两个扬声器后端渲染，结果见[参考渲染评价](REFERENCE_EVALUATION.md)；在 Dolby 工具里尚未验证。

当前格式库 `macin-atmos 0.2.0` 写 ADM 时按块写出，一个块只有一个过渡标记，同时作用于位置、尺寸和 diffuse。
它无法在 ADM 中保留首采样上的过渡起点，以及同点跳变后接过渡的独立起点；一项属性正在过渡时，
另一项属性的跳变也会被写成过渡。目标含 ADM 或 Logic 时，适配器在创建任何输出之前返回
`UnsupportedAdmPositionRamp`、`UnsupportedAdmExtentRamp` 或 `UnsupportedAdmDiffuseRamp`，给出对象和采样位置；
前两种时间线可写成 DAMF，带 diffuse 的没有替代格式。普通过渡、各项属性在块起点都连续的过渡、无作用的跳变
以及被后续同点跳变覆盖的过渡仍可写入 ADM。聚类输出的时间线都在块中点或恢复发声的块起点变化，总能写成 ADM。
