//! 母版进、母版出：读取 ADM BWF 或 DAMF 母版，聚类后写成新的母版。
//!
//! ```text
//! cargo run --release --locked -p macincluster-audio-atmos --example cluster_master -- \
//!     [--budget N] [--per-block | [--penalty λ] [--soft SHARING [--bases N]] | --panned SHARING] \
//!     [--omit-bed] [--ac4-steps] [--diffuse-blend | --diffuse-native] [--weighting SPEC] [--transition MODE] [--handoff-report] \
//!     [--drift-floor-dbfs DBFS]... [--drift-object LABEL]... \
//!     INPUT (--metrics-only | (--adm PATH | --logic PATH | --damf DIR | --damf-3dof DIR)...)
//! ```
//!
//! 扩展名为 `.atmos` 的输入按 DAMF 清单读取，其余按 ADM BWF 读取，读取使用 `LossPolicy::Allow`。
//! 默认预算 15、全局规划、换簇惩罚 2、全带床声道作为静止对象参与聚类。`--panned SHARING` 在固定簇上软分配，
//! `--soft SHARING` 在全局规划的簇上软分配。`SHARING` 可写作 `N[:ROLLOFF[:LAW]]`（距离平移，滚降与归一指数
//! 缺省为 1）或 `bary[:K[:ALPHA[:SCALE[/point]]]]`（重心坐标，候选簇数 `1..=12`，缺省 `K=6`、`ALPHA=0`）。
//! `--bases N` 在总预算中自动选至多 N 个原生静止位置，其余槽位继续动态规划。
//! `--diffuse-native` 保留这些基底的原始 diffuse，其他生成槽位为 0。
//! `SCALE` 在 `(0, 2]` 内时启用尺寸展开，可加 `/point` 将聚类生成的对象设为点声源。预算内原样通过并保留尺寸。
//! 两种软分配下，`dominant_` 前缀的几何误差和换簇统计只反映主簇。
//! 位置漂移按实际份额计算，定义见核心库 `metric` 模块的“位置漂移”一节。
//! `--drift-floor-dbfs` 可重复，缺省为 −60 dBFS。`--drift-object` 可重复，标签形如 `track11` 或 `bed-C`。
//! `--omit-bed` 让床声道原样写回，预算只给对象；`--ac4-steps` 让补回的增益取 1 dB 一档、最高 +15 dB；
//! `--diffuse-blend` 让聚类输出的 diffuse 取成员的加权平均，缺省为 0，见 `DiffuseRule`。
//! 全程流式处理。写回模式读取四遍（静音床声道扫描、分块能量、峰值、写回），`--metrics-only` 只执行前两遍。

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use macincluster_audio_atmos::{Bed, LossPolicy, Options, Profile, Source, Target};
use macincluster_audio_core::{
    ClusterConfig, Compensation, DiffuseRule, DriftConfig, Planning, SoftTransition, Weighting,
    geometric_spatial_error_of, headroom, plan, plan_with_transition, position_drift_of,
    switch_activity_of,
};

#[path = "support/drift.rs"]
mod drift;
#[path = "support/handoff.rs"]
mod handoff;
#[path = "support/planning.rs"]
mod planning;
use planning::{PlanningOptions, sharing};

const BLOCK_FRAMES: u64 = 1_024;
const CROSSFADE_FRAMES: u64 = 96;
const MAX_STEP_DB: i32 = 15;

type Outcome<T> = Result<T, Box<dyn Error>>;

struct Arguments {
    budget: usize,
    planning: Planning,
    transition: SoftTransition,
    handoff_report: bool,
    bed: Bed,
    steps: bool,
    diffuse: DiffuseRule,
    weighting: Weighting,
    input: PathBuf,
    targets: Vec<Target>,
    drift_floors: Vec<DriftConfig>,
    drift_objects: Vec<String>,
}

fn arguments() -> Outcome<Arguments> {
    let usage = "usage: cluster_master [--budget N] [--per-block | [--penalty λ] [--soft SHARING [--bases N]] | --panned SHARING] [--omit-bed] \
                 [--ac4-steps] [--diffuse-blend | --diffuse-native] [--weighting SPEC] [--transition MODE] [--handoff-report] \
                 [--drift-floor-dbfs DBFS]... [--drift-object LABEL]... \
                 INPUT (--metrics-only | (--adm PATH | --logic PATH | --damf DIR | --damf-3dof DIR)...)";
    let mut budget = 15;
    let mut planning = PlanningOptions::default();
    let mut transition = SoftTransition::Block;
    let mut handoff_report = false;
    let mut bed = Bed::StaticObjects;
    let mut steps = false;
    let mut diffuse = DiffuseRule::Zero;
    let mut weighting = Weighting::Energy;
    let mut input = None;
    let mut targets = Vec::new();
    let mut metrics_only = false;
    let mut drift_floors = Vec::new();
    let mut drift_objects = Vec::new();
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
            "--handoff-report" => handoff_report = true,
            "--omit-bed" => bed = Bed::Omit,
            "--ac4-steps" => steps = true,
            "--diffuse-blend" => diffuse = DiffuseRule::Blend,
            "--diffuse-native" => diffuse = DiffuseRule::NativeBases,
            "--weighting" => weighting = value()?.parse()?,
            "--metrics-only" => metrics_only = true,
            "--drift-floor-dbfs" => drift_floors.push(DriftConfig {
                floor_dbfs: value()?.parse()?,
            }),
            "--drift-object" => drift_objects.push(value()?),
            "--adm" | "--logic" | "--damf" | "--damf-3dof" => {
                let profile = match argument.as_str() {
                    "--adm" => Profile::Standard,
                    "--logic" => Profile::Logic,
                    "--damf" => Profile::DamfHome,
                    _ => Profile::DamfThreeDof,
                };
                targets.push(Target {
                    path: value()?.into(),
                    profile,
                });
            }
            _ if input.is_none() && !argument.starts_with("--") => input = Some(argument.into()),
            _ => return Err(usage.into()),
        }
    }
    let planning = planning.resolve()?;
    if drift_floors.is_empty() {
        drift_floors.push(DriftConfig::default());
    }
    match input {
        Some(input) if metrics_only == targets.is_empty() => Ok(Arguments {
            budget,
            planning,
            transition,
            handoff_report,
            bed,
            steps,
            diffuse,
            weighting,
            input,
            targets,
            drift_floors,
            drift_objects,
        }),
        _ => Err(usage.into()),
    }
}

/// 本进程的峰值常驻内存，单位 MiB；读不到时为 `None`（只在 Linux 上可用）。
fn peak_memory() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1_024.0)
}

fn main() -> Outcome<()> {
    let arguments = arguments()?;
    let config = ClusterConfig {
        budget: arguments.budget,
        block_frames: BLOCK_FRAMES,
        crossfade_frames: CROSSFADE_FRAMES,
        planning: arguments.planning,
        diffuse: arguments.diffuse,
    };
    let options = Options {
        loss_policy: LossPolicy::Allow,
        bed: arguments.bed,
    };
    let ac4: Vec<f64> = (1..=MAX_STEP_DB)
        .map(|decibels| 10.0_f64.powf(f64::from(decibels) / 20.0))
        .collect();
    let compensation = if arguments.steps {
        Compensation::Steps(&ac4)
    } else {
        Compensation::Unbounded
    };
    let soft = matches!(
        config.planning,
        Planning::Panned { .. } | Planning::GlobalPanned { .. } | Planning::HybridPanned { .. }
    );
    let crossfade_frames = match arguments.transition {
        SoftTransition::Fade { frames } => frames,
        _ if soft => BLOCK_FRAMES,
        _ => CROSSFADE_FRAMES,
    };
    println!(
        "input={} budget={} planning={:?} diffuse={:?} weighting={} bed={:?} compensation={} block_frames={BLOCK_FRAMES} \
         crossfade_frames={crossfade_frames} transition={:?}",
        arguments.input.display(),
        config.budget,
        config.planning,
        config.diffuse,
        arguments.weighting,
        arguments.bed,
        if arguments.steps {
            "ac4_steps"
        } else {
            "unbounded"
        },
        arguments.transition,
    );

    let started = Instant::now();
    let source = Source::open(&arguments.input, options)?;
    let opened = started.elapsed().as_secs_f64();
    let info = source.info();
    let selected = arguments
        .drift_objects
        .iter()
        .map(|label| {
            info.objects()
                .iter()
                .position(|object| drift::label(object.id()) == *label)
                .ok_or_else(|| format!("drift object {label:?} is missing from the input scene"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let report = source.report();
    let labels: Vec<&str> = report.bed.iter().map(|channel| channel.label()).collect();
    println!(
        "sources={} frames={} seconds={:.2} bed_objects={} baked_gain={} sized={} reader_losses={}",
        info.objects().len(),
        info.frames(),
        info.frames() as f64 / f64::from(info.sample_rate()),
        if labels.is_empty() {
            "-".to_owned()
        } else {
            labels.join(",")
        },
        report.baked_gain.len(),
        report.sized.len(),
        report.diagnostics.len(),
    );

    let mark = Instant::now();
    let energies = source.weighted_energies(BLOCK_FRAMES, arguments.weighting)?;
    let analysed = mark.elapsed().as_secs_f64();
    let mark = Instant::now();
    let planned = plan_with_transition(info, &energies, config, arguments.transition)?;
    let planning = mark.elapsed().as_secs_f64();
    let error =
        geometric_spatial_error_of(info, &energies, planned.output(), planned.membership())?;
    let activity = switch_activity_of(info, &energies, planned.membership())?;
    let switched = if activity.total_energy > 0.0 {
        activity.switched_energy / activity.total_energy
    } else {
        0.0
    };
    let prefix = if soft { "dominant_" } else { "" };
    println!(
        "outputs={} rounds={} {prefix}spatial_error={:.6} {prefix}switches={} {prefix}switched={:.6}",
        planned.output().objects().len(),
        planned.rounds(),
        error.energy_weighted_distance,
        activity.switches,
        switched,
    );
    for config in arguments.drift_floors {
        let drift = position_drift_of(info, &energies, &planned, config)?;
        drift::report(&mut std::io::stdout().lock(), config, &drift, &selected)?;
    }
    if arguments.handoff_report {
        let baseline = if arguments.transition == SoftTransition::Block {
            None
        } else {
            Some(plan(info, &energies, config)?)
        };
        handoff::report(
            info,
            &energies,
            baseline.as_ref().unwrap_or(&planned),
            &planned,
            &selected,
        )?;
    }
    if arguments.targets.is_empty() {
        return Ok(());
    }

    let mark = Instant::now();
    let peaks = source.peaks(&planned)?;
    let measured = mark.elapsed().as_secs_f64();
    let fitted = headroom::prepare(planned.output(), &peaks, 1.0, compensation)?;
    let compensated: Vec<f64> = fitted
        .objects()
        .iter()
        .filter(|record| record.attenuation != 1.0)
        .map(|record| record.attenuation)
        .collect();
    println!(
        "output_peak={:.6} compensated_objects={} max_gain_db={:.2}",
        peaks.iter().copied().fold(0.0_f32, f32::max),
        compensated.len(),
        20.0 * compensated.iter().copied().fold(1.0_f64, f64::max).log10(),
    );

    let mark = Instant::now();
    let reports = source.write(&planned, &fitted, &arguments.targets)?;
    let written = mark.elapsed().as_secs_f64();
    for (target, report) in arguments.targets.iter().zip(&reports) {
        println!(
            "wrote {} profile={:?} channels={} frames={} losses={}",
            target.path.display(),
            target.profile,
            report.channels,
            report.frames,
            report.diagnostics.len(),
        );
    }
    println!(
        "seconds: open={opened:.2} energies={analysed:.2} plan={planning:.2} peaks={measured:.2} \
         write={written:.2} total={:.2}",
        started.elapsed().as_secs_f64()
    );
    if let Some(memory) = peak_memory() {
        println!("peak_memory_mib={memory:.1}");
    }
    Ok(())
}
