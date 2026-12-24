//! 端到端评价：聚类并写回一份母版，再用参考渲染器比较原始母版与写回母版。
//!
//! ```text
//! cargo run --release --locked --example reference_eval -- \
//!     [--budget N] [--per-block | [--penalty λ] [--soft SHARING [--bases N]] | --panned SHARING] \
//!     [--omit-bed] [--diffuse-blend | --diffuse-native] [--transition MODE] [--keep] INPUT WORKDIR
//! ```
//!
//! 在 `WORKDIR` 里写出两份母版：`control.wav` 不聚类、只经过读取和写回，`clustered.wav` 是聚类结果。
//! `WORKDIR` 必须尚不存在；父目录会自动创建。重复评价请使用新的目录。
//! 然后在每种渲染条件下渲染原始母版和这两份母版，输出三行比较：
//!
//! - `control`：对照母版对原始母版，反映写回仍会丢失的属性或增益包络解释差异。
//!   尺寸和 diffuse 随对象写回，不在其中。
//! - `clustered`：聚类母版对原始母版，是端到端的总误差。
//! - `cluster`：聚类母版对对照母版。结果包含聚类、尺寸合并以及所选 diffuse 规则在该渲染条件下的影响。
//!
//! 渲染器拒绝某份写回母版时（例如 Triple Balance 只接受 diffuse 为 0 或 1，聚类输出的加权平均
//! 可能落在中间），该条件下的相应行记为 `unsupported` 并给出原因，其余条件照常比较。
//!
//! `--panned SHARING` 在固定簇上软分配，`--soft SHARING` 在全局规划的簇上软分配。
//! `SHARING` 可写作 `N[:ROLLOFF[:LAW]]`（距离平移，滚降与归一指数缺省为 1）
//! 或 `bary[:K[:ALPHA[:SCALE[/point]]]]`（重心坐标，候选簇数 `1..=12`，缺省 `K=6`、`ALPHA=0`）。
//! `--bases N` 在总预算中自动选至多 N 个原生静止位置，其余槽位继续动态规划。
//! `--diffuse-native` 保留这些基底的原始 diffuse，其他生成槽位为 0。
//! `SCALE` 在 `(0, 2]` 内时启用尺寸展开，可加 `/point` 将聚类生成的对象设为点声源。预算内原样通过并保留尺寸。
//! 默认预算 15、全局规划、换簇惩罚 2，全带床声道作为静止对象参与聚类，聚类输出的 diffuse 为 0
//! （`--diffuse-blend` 改为成员的加权平均）；分析块与交叉淡化同
//! `cluster_master`。渲染出的 WAVE 在比较后删除，加 `--keep` 保留。
//!
//! 写出母版后先输出聚类规划的位置漂移（`drift:` 与 `drift_top:` 两行，底限 −60 dBFS），它只看规划，
//! 不经过渲染，定义见核心库 `metric` 模块的“位置漂移”一节。
//!
//! 各列含义见 `macincluster_audio_eval::compare` 的模块文档。两个后端都应用对象增益，
//! 固定源增益和写回时的净空补偿增益都进入渲染。源增益包络已烘焙进 PCM 时，两个后端的
//! 插值尚不能保证等价：对原始母版的比较标为 `gain-envelope-unverified`，不能作为已验证的
//! 端到端误差；两份写回母版之间的 `cluster` 比较不受此限制。

use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use macincluster_audio_atmos::{Bed, LossPolicy, Options, Profile, Source, Target};
use macincluster_audio_core::{
    ClusterConfig, ClusterPlan, Compensation, DiffuseRule, DriftConfig, Planning, SoftTransition,
    Weighting, headroom, plan, plan_with_transition, position_drift_of,
};
use macincluster_audio_eval::{CompareConfig, Comparison, Condition, compare_files, render};
use mradm_engine::request::code;

#[path = "../../macincluster-audio-atmos/examples/support/drift.rs"]
mod drift;
#[path = "../../macincluster-audio-atmos/examples/support/planning.rs"]
mod planning;
use planning::{PlanningOptions, sharing};

const BLOCK_FRAMES: u64 = 1_024;
const CROSSFADE_FRAMES: u64 = 96;

type Outcome<T> = Result<T, Box<dyn Error>>;

struct Arguments {
    budget: usize,
    planning: Planning,
    transition: SoftTransition,
    bed: Bed,
    diffuse: DiffuseRule,
    weighting: Weighting,
    keep: bool,
    input: PathBuf,
    work: PathBuf,
}

fn arguments() -> Outcome<Arguments> {
    let usage = "usage: reference_eval [--budget N] [--per-block | [--penalty λ] [--soft SHARING [--bases N]] | --panned SHARING] [--omit-bed] \
                 [--diffuse-blend | --diffuse-native] [--weighting SPEC] [--transition MODE] [--keep] INPUT WORKDIR";
    let mut budget = 15;
    let mut planning = PlanningOptions::default();
    let mut transition = SoftTransition::Block;
    let mut bed = Bed::StaticObjects;
    let mut diffuse = DiffuseRule::Zero;
    let mut weighting = Weighting::Energy;
    let mut keep = false;
    let mut paths = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().ok_or(usage);
        match argument.as_str() {
            "--budget" => budget = value()?.parse()?,
            "--per-block" => planning.per_block = true,
            "--penalty" => planning.penalty = Some(value()?.parse()?),
            "--panned" => planning.fixed = Some(sharing(&value()?)?),
            "--soft" => planning.soft = Some(sharing(&value()?)?),
            "--bases" => planning.bases = Some(value()?.parse()?),
            "--transition" => transition = planning::transition(&value()?)?,
            "--omit-bed" => bed = Bed::Omit,
            "--diffuse-blend" => diffuse = DiffuseRule::Blend,
            "--diffuse-native" => diffuse = DiffuseRule::NativeBases,
            "--weighting" => weighting = value()?.parse()?,
            "--keep" => keep = true,
            _ if !argument.starts_with("--") => paths.push(PathBuf::from(argument)),
            _ => return Err(usage.into()),
        }
    }
    let planning = planning.resolve()?;
    let mut paths = paths.into_iter();
    match (paths.next(), paths.next(), paths.next()) {
        (Some(input), Some(work), None) => Ok(Arguments {
            budget,
            planning,
            transition,
            bed,
            diffuse,
            weighting,
            keep,
            input,
            work,
        }),
        _ => Err(usage.into()),
    }
}

/// 独占创建本次输出目录，保证随后只会清理本次生成的文件。
fn create_workdir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "cannot create new work directory {}: {error}",
                path.display()
            ),
        )
    })
}

/// 一份写回的母版：输出对象数，以及带净空补偿增益的对象数和最大增益。
struct Written {
    path: PathBuf,
    objects: usize,
    compensated: usize,
    max_gain_db: f64,
}

/// 按规划写回一份 ADM 母版。
fn write(source: &Source, planned: &ClusterPlan, path: PathBuf) -> Outcome<Written> {
    let peaks = source.peaks(planned)?;
    let fitted = headroom::prepare(planned.output(), &peaks, 1.0, Compensation::Unbounded)?;
    let gains: Vec<f64> = fitted
        .objects()
        .iter()
        .map(|record| record.attenuation)
        .filter(|gain| *gain != 1.0)
        .collect();
    source.write(
        planned,
        &fitted,
        &[Target {
            path: path.clone(),
            profile: Profile::Standard,
        }],
    )?;
    Ok(Written {
        path,
        objects: planned.output().objects().len(),
        compensated: gains.len(),
        max_gain_db: 20.0 * gains.iter().copied().fold(1.0_f64, f64::max).log10(),
    })
}

fn row(
    output: &mut impl Write,
    condition: Condition,
    variant: &str,
    result: &Comparison,
    gain_envelope_unverified: bool,
) -> io::Result<()> {
    let note = if gain_envelope_unverified {
        "gain-envelope-unverified"
    } else {
        "-"
    };
    let residual = if condition.coherent() {
        format!("{:>9.2}", result.residual_db)
    } else {
        format!("{:>9}", "-")
    };
    let lfe = result
        .lfe_residual_db
        .map_or_else(|| "-".to_owned(), |value| format!("{value:.1}"));
    writeln!(
        output,
        "{:<9} {:<9} {:>8.3} {residual} {:>8.5} {:>8.5} {:>8.3} {:>8} {note}",
        condition.label(),
        variant,
        result.level_delta_db,
        result.spatial_energy_error,
        result.downmix_energy_error,
        result.level_error_db,
        lfe,
    )
}

fn main() -> Outcome<()> {
    run(arguments()?, &mut io::stdout().lock())
}

/// 写回母版可渲染时返回 true。仅后端明确不支持的条件可以跳过。
fn render_variant(
    input: &Path,
    path: &Path,
    condition: Condition,
    variant: &str,
    output: &mut impl Write,
) -> macincluster_audio_eval::Result<bool> {
    match render(input, path, condition) {
        Ok(_) => Ok(true),
        Err(macincluster_audio_eval::Error::Render(error)) if error.code == code::UNSUPPORTED => {
            writeln!(
                output,
                "{:<9} {:<9} unsupported: {}",
                condition.label(),
                variant,
                error.message
            )?;
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

fn run(arguments: Arguments, output: &mut impl Write) -> Outcome<()> {
    create_workdir(&arguments.work)?;
    let started = Instant::now();
    let source = Source::open(
        &arguments.input,
        Options {
            loss_policy: LossPolicy::Allow,
            bed: arguments.bed,
        },
    )?;
    let info = source.info();
    let config = ClusterConfig {
        budget: arguments.budget,
        block_frames: BLOCK_FRAMES,
        crossfade_frames: CROSSFADE_FRAMES,
        planning: arguments.planning,
        diffuse: arguments.diffuse,
    };
    let energies = source.weighted_energies(BLOCK_FRAMES, arguments.weighting)?;
    // 对照：预算不小于信号数，原样通过。
    let identity = plan(
        info,
        &energies,
        ClusterConfig {
            budget: info.objects().len().max(1),
            ..config
        },
    )?;
    let clustered = plan_with_transition(info, &energies, config, arguments.transition)?;
    let drift_config = DriftConfig::default();
    let drift = position_drift_of(info, &energies, &clustered, drift_config)?;
    let control = write(&source, &identity, arguments.work.join("control.wav"))?;
    let clustered = write(&source, &clustered, arguments.work.join("clustered.wav"))?;
    let report = source.report();
    // 53c1fdf 的两个后端都把 jumpPosition=1 的增益当成瞬时跳变，即使有正插值长度。
    // 按包络烘焙记录保守标记：它也包含瞬时增益和激活状态切换，暂不区分。
    let gain_envelope_unverified = !report.baked_gain.is_empty();
    // 固定非单位增益仍保留在场景对象上，可以直接比较；这里只统计源增益数。
    let source_gain = report.baked_gain.len().saturating_add(
        info.objects()
            .iter()
            .filter(|object| object.gain() != 1.0)
            .count(),
    );
    writeln!(
        output,
        "input={} sources={} sized={} source_gain={} bed={:?} budget={} planning={:?} diffuse={:?} weighting={} transition={:?}",
        arguments.input.display(),
        info.objects().len(),
        report.sized.len(),
        source_gain,
        arguments.bed,
        config.budget,
        config.planning,
        config.diffuse,
        arguments.weighting,
        arguments.transition,
    )?;
    for (variant, written) in [("control", &control), ("clustered", &clustered)] {
        writeln!(
            output,
            "{variant}: objects={} compensated={} max_gain_db={:.2}",
            written.objects, written.compensated, written.max_gain_db,
        )?;
    }
    drift::report(output, drift_config, &drift, &[])?;
    let compare = CompareConfig::default();
    writeln!(
        output,
        "layout={} hop={} floor_dbfs={} written_seconds={:.1}",
        macincluster_audio_eval::render::LAYOUT,
        compare.hop,
        compare.floor_dbfs,
        started.elapsed().as_secs_f64(),
    )?;
    writeln!(
        output,
        "condition variant   level_db  residual  spatial  downmix level_err lfe_resid note"
    )?;
    for condition in Condition::ALL {
        let mark = Instant::now();
        let name = |variant: &str| {
            arguments
                .work
                .join(format!("{variant}-{}.wav", condition.label()))
        };
        let reference = name("reference");
        render(&arguments.input, &reference, condition)?;
        let mut rendered = Vec::new();
        for (variant, written) in [("control", &control), ("clustered", &clustered)] {
            let path = name(variant);
            if !render_variant(&written.path, &path, condition, variant, output)? {
                continue;
            }
            row(
                output,
                condition,
                variant,
                &compare_files(&reference, &path, compare)?,
                gain_envelope_unverified,
            )?;
            rendered.push(path);
        }
        // 两份写回母版在同一后端都可渲染时才有 cluster 比较。
        if let [control_path, clustered_path] = rendered.as_slice() {
            row(
                output,
                condition,
                "cluster",
                &compare_files(control_path, clustered_path, compare)?,
                false,
            )?;
        } else {
            writeln!(output, "{:<9} cluster   unsupported", condition.label())?;
        }
        if !arguments.keep {
            for path in &rendered {
                fs::remove_file(path)?;
            }
            fs::remove_file(&reference)?;
        }
        eprintln!(
            "{} rendered and compared in {:.1} s",
            condition.label(),
            mark.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use macin_atmos::{
        Gain, MasterSpec, MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock, TrackId,
    };

    fn master(path: &Path) {
        gained_master(path, 0.25, 0.5, 0.125, &[]);
    }

    fn gained_master(
        path: &Path,
        object_gain: f64,
        block_gain: f64,
        amplitude: f32,
        updates: &[ObjectUpdate],
    ) {
        let objects = (1..=2)
            .map(|id| {
                let mut object = ObjectSpec::new(TrackId(id), format!("object {id}"));
                object.initial.position = [-0.5, 1.0, 0.0];
                object.initial.gain = Gain::Linear(block_gain);
                if object_gain != 1.0 {
                    object.adm.elements.push(macin_atmos::AdmElement {
                        name: "gain".into(),
                        text: object_gain.to_string(),
                        ..Default::default()
                    });
                }
                object
            })
            .collect();
        let mut writer = MasterWriter::create(
            path,
            MasterSpec {
                sample_rate: 48_000,
                objects,
                ..MasterSpec::default()
            },
        )
        .expect("应能创建测试母版");
        writer.schedule_updates(updates).expect("应能提交更新");
        let pcm: Vec<f32> = (0_usize..8_192)
            .flat_map(|frame| {
                (0..12).map(move |channel| {
                    if channel < 10 {
                        0.0
                    } else if frame.checked_rem(64).unwrap_or(0) < 32 {
                        amplitude
                    } else {
                        -amplitude
                    }
                })
            })
            .collect();
        writer
            .write_block(PcmBlock::F32Interleaved(&pcm), &[])
            .expect("应能写入音频");
        writer.finish().expect("应能提交母版");
    }

    fn arguments(input: PathBuf, work: PathBuf) -> Arguments {
        Arguments {
            budget: 1,
            planning: Planning::PerBlock,
            transition: SoftTransition::Block,
            bed: Bed::StaticObjects,
            diffuse: DiffuseRule::Zero,
            weighting: Weighting::Energy,
            keep: false,
            input,
            work,
        }
    }

    #[test]
    fn an_output_directory_containing_the_input_is_rejected_without_deletion() {
        // 覆盖两份写回母版和一个稍后才会生成的参考渲染文件名。
        for name in ["control.wav", "clustered.wav", "reference-ear.wav"] {
            let work = tempfile::tempdir().expect("应能创建测试目录");
            let input = work.path().join(name);
            master(&input);
            let original = fs::read(&input).expect("应能读取输入");
            let sentinel = work.path().join("keep.txt");
            fs::write(&sentinel, b"keep").expect("应能写入已有文件");
            let error = run(
                arguments(input.clone(), work.path().to_owned()),
                &mut Vec::new(),
            )
            .expect_err("已有目录必须被拒绝");
            assert_eq!(
                error.downcast_ref::<io::Error>().map(io::Error::kind),
                Some(io::ErrorKind::AlreadyExists),
            );
            assert_eq!(fs::read(&input).expect("输入仍在"), original);
            assert_eq!(fs::read(&sentinel).expect("已有文件仍在"), b"keep");
        }
    }

    #[test]
    fn variant_output_io_errors_fail_the_evaluation() {
        let root = tempfile::tempdir().expect("应能创建测试目录");
        let input = root.path().join("input.wav");
        master(&input);
        let path = root.path().join("clustered-tb-point.wav");
        fs::create_dir(&path).expect("应能占用渲染目标路径");
        let mut report = Vec::new();
        let result = render_variant(
            &input,
            &path,
            Condition::TripleBalancePoint,
            "clustered",
            &mut report,
        );
        assert!(
            matches!(result, Err(macincluster_audio_eval::Error::Render(e)) if e.code == code::IO_ERROR)
        );
        assert!(report.is_empty());
    }

    #[test]
    fn blend_is_reported_and_only_the_unsupported_comparison_is_skipped() {
        let root = tempfile::tempdir().expect("应能创建测试目录");
        let input = root.path().join("input.wav");
        let updates = [1, 2].map(|id| ObjectUpdate {
            track: TrackId(id),
            sample: 0,
            ramp_samples: Some(0),
            patch: ObjectPatch {
                extent: Some(Some(macin_atmos::Extent::Uniform(0.5))),
                diffuse: Some(if id == 1 { 1.0 } else { 0.0 }),
                ..ObjectPatch::default()
            },
        });
        gained_master(&input, 1.0, 1.0, 0.125, &updates);
        let mut args = arguments(input, root.path().join("evaluation"));
        args.diffuse = DiffuseRule::Blend;
        let mut output = Vec::new();
        run(args, &mut output).expect("支持的条件应完成比较");
        let report = String::from_utf8(output).expect("报告是 UTF-8");
        assert!(report.contains("diffuse=Blend"));
        let skipped: Vec<_> = report
            .lines()
            .filter(|line| line.contains("unsupported"))
            .map(|line| line.split_whitespace().take(2).collect::<Vec<_>>())
            .collect();
        assert_eq!(
            skipped,
            [["tb-size", "clustered"], ["tb-size", "cluster"]],
            "{report}"
        );
        assert!(
            report
                .lines()
                .any(|line| line.split_whitespace().take(2).eq(["ear", "cluster"]))
        );
    }

    #[test]
    fn fixed_object_gains_are_rendered_by_every_backend() {
        let root = tempfile::tempdir().expect("应能创建测试目录");
        let input = root.path().join("input.wav");
        master(&input);
        let work = root.path().join("runs/evaluation");
        let mut output = Vec::new();
        run(arguments(input, work.clone()), &mut output).expect("应能完成评价");
        let report = String::from_utf8(output).expect("报告是 UTF-8");
        assert!(report.contains("source_gain=2"), "{report}");
        assert!(report.contains("diffuse=Zero"), "{report}");
        assert!(!report.contains("gain-envelope-unverified"), "{report}");
        for condition in Condition::ALL {
            let rows: Vec<_> = report
                .lines()
                .filter(|line| line.starts_with(condition.label()))
                .collect();
            assert_eq!(rows.len(), 3, "{report}");
            // 两个同位对象的有效信号无损相加：对照、聚类与原始母版的渲染能量分布都相同。
            for row in rows {
                assert_eq!(row.split_whitespace().nth(4), Some("0.00000"), "{row}");
                assert_eq!(row.split_whitespace().nth(2), Some("0.000"), "{row}");
            }
            for variant in ["reference", "control", "clustered"] {
                assert!(
                    !work
                        .join(format!("{variant}-{}.wav", condition.label()))
                        .exists()
                );
            }
        }
        assert!(work.join("control.wav").is_file());
        assert!(work.join("clustered.wav").is_file());
    }

    #[test]
    fn baked_gain_envelopes_are_flagged_only_when_comparing_to_the_source() {
        let root = tempfile::tempdir().expect("应能创建测试目录");
        let input = root.path().join("input.wav");
        let updates: Vec<_> = (1..=2)
            .map(|id| ObjectUpdate {
                track: TrackId(id),
                sample: 2_048,
                ramp_samples: Some(2_048),
                patch: ObjectPatch {
                    gain: Some(Gain::Linear(0.25)),
                    ..ObjectPatch::default()
                },
            })
            .collect();
        gained_master(&input, 1.0, 1.0, 0.125, &updates);
        let mut output = Vec::new();
        run(
            arguments(input, root.path().join("evaluation")),
            &mut output,
        )
        .expect("应能完成评价");
        let report = String::from_utf8(output).expect("报告是 UTF-8");
        for condition in Condition::ALL {
            let rows: Vec<_> = report
                .lines()
                .filter(|line| line.starts_with(condition.label()))
                .collect();
            assert_eq!(rows.len(), 3, "{report}");
            for row in rows {
                let spatial: f64 = row
                    .split_whitespace()
                    .nth(4)
                    .expect("应有空间误差")
                    .parse()
                    .expect("空间误差是数值");
                if row.split_whitespace().nth(1) == Some("cluster") {
                    // 两份写回母版都烘焙了同一个增益包络，合并同位对象仍无损。
                    assert_eq!(spatial, 0.0, "{row}");
                    assert_eq!(row.split_whitespace().last(), Some("-"), "{row}");
                } else {
                    // 两个后端都将带 interpolationLength 的 jumpPosition=1 当成跳变。
                    // 只有增益发生渐变，无尺寸、无运动；这里的误差不是聚类造成的。
                    assert!(spatial > 0.1, "{row}");
                    assert_eq!(
                        row.split_whitespace().last(),
                        Some("gain-envelope-unverified"),
                        "{row}",
                    );
                }
            }
        }
    }

    #[test]
    fn headroom_compensation_remains_comparable() {
        let root = tempfile::tempdir().expect("应能创建测试目录");
        let input = root.path().join("input.wav");
        // 两个同位对象相加后峰值为 1.5，写回必须施加净空补偿。
        gained_master(&input, 1.0, 1.0, 0.75, &[]);
        let mut output = Vec::new();
        run(
            arguments(input, root.path().join("evaluation")),
            &mut output,
        )
        .expect("应能完成评价");
        let report = String::from_utf8(output).expect("报告是 UTF-8");
        assert!(
            report.contains("clustered: objects=1 compensated=1"),
            "{report}"
        );
        // 两个同位对象合并到原处：有偏移为零、没有漂移。
        assert!(
            report.contains("drift: floor_dbfs=-60 ")
                && report.contains(" mean_offset=0.000000 mean_step=0.000000 "),
            "{report}"
        );
        assert!(report.contains("drift_top: track"), "{report}");
        assert!(!report.contains("gain-envelope-unverified"), "{report}");
        for condition in Condition::ALL {
            let rows: Vec<_> = report
                .lines()
                .filter(|line| line.starts_with(condition.label()))
                .collect();
            assert_eq!(rows.len(), 3, "{report}");
            for row in rows {
                let level: f64 = row
                    .split_whitespace()
                    .nth(2)
                    .expect("应有电平差")
                    .parse()
                    .expect("电平差是数值");
                assert!(level.abs() < 0.001, "{row}");
                assert_eq!(row.split_whitespace().nth(4), Some("0.00000"), "{row}");
            }
        }
    }
}
