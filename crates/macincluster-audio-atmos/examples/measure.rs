//! 真实母版量测：读取 ADM BWF 或 DAMF 母版，跑逐块与全局两种规划并打印评价结果。
//!
//! ```text
//! cargo run --release --locked -p macincluster-audio-atmos --example measure -- \
//!     [--omit-bed] [--weighting SPEC] MASTER...
//! ```
//!
//! 扩展名为 `.atmos` 的路径按 DAMF 清单读取，其余按 ADM BWF 读取。读取使用 `LossPolicy::Allow`，
//! 被丢弃的字段按名称计数打印。默认把全带床声道当作静止对象；`--omit-bed` 只保留对象。
//! `--weighting` 选择规划权重，写法见 `Weighting` 的 `FromStr`，缺省为 `energy`；评价指标总按原始能量计算。
//! `fit` 一列表示输出能否用 1 dB 一档、最高 +15 dB 的增益补偿压回满幅以内。
//! 除耗时外，各列对同一份输入是确定的。

use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

use macincluster_audio_atmos::{Bed, LossPolicy, Master, Options, read_adm, read_damf};
use macincluster_audio_core::{
    ClusterConfig, Compensation, Planning, Scene, Weighting, cluster_with, geometric_spatial_error,
    headroom, switch_activity,
};

const BLOCK_FRAMES: u64 = 1_024;
const CROSSFADE_FRAMES: u64 = 96;
const BUDGETS: [usize; 7] = [1, 2, 4, 8, 15, 20, 32];
const GLOBAL_BUDGETS: [usize; 2] = [15, 20];
const SWITCH_PENALTIES: [f64; 3] = [0.5, 2.0, 8.0];
const ITERATIONS: usize = 64;
const MAX_STEP_DB: i32 = 15;

type Outcome<T> = Result<T, Box<dyn Error>>;

fn main() -> Outcome<()> {
    let usage = "usage: measure [--omit-bed] [--weighting SPEC] MASTER...";
    let mut bed = Bed::StaticObjects;
    let mut weighting = Weighting::Energy;
    let mut paths = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--omit-bed" => bed = Bed::Omit,
            "--weighting" => weighting = arguments.next().ok_or(usage)?.parse()?,
            _ => paths.push(argument),
        }
    }
    if paths.is_empty() {
        return Err(usage.into());
    }
    let steps: Vec<f64> = (1..=MAX_STEP_DB)
        .map(|decibels| 10.0_f64.powf(f64::from(decibels) / 20.0))
        .collect();
    println!(
        "block_frames={BLOCK_FRAMES} crossfade_frames={CROSSFADE_FRAMES} iterations={ITERATIONS} \
         bed={bed:?} loss_policy=Allow weighting={weighting}"
    );
    for path in paths {
        println!();
        report(Path::new(&path), bed, weighting, &steps)?;
    }
    Ok(())
}

fn report(path: &Path, bed: Bed, weighting: Weighting, steps: &[f64]) -> Outcome<()> {
    let options = Options {
        loss_policy: LossPolicy::Allow,
        bed,
    };
    let started = Instant::now();
    let master = if path
        .extension()
        .is_some_and(|extension| extension == "atmos")
    {
        read_damf(path, options)?
    } else {
        read_adm(path, options)?
    };
    let loaded = started.elapsed().as_secs_f64() * 1_000.0;
    describe(path, &master, loaded);

    let input = &master.scene;
    let sources = input.objects().len();
    println!("planning=per_block");
    println!("budget outputs spatial_error switches sounding switched     peak fit cluster_ms");
    for budget in BUDGETS.into_iter().filter(|budget| *budget < sources) {
        let (result, elapsed) = run(input, budget, Planning::PerBlock, weighting, steps)?;
        println!(
            "{budget:>6} {:>7} {:>13.6} {:>8} {:>8} {:>8.6} {:>8.6} {:>3} {elapsed:>10.2}",
            result.outputs,
            result.error,
            result.switches,
            result.sounding,
            result.switched,
            result.peak,
            result.fit,
        );
    }
    println!("planning=global");
    println!(
        "budget penalty outputs spatial_error switches sounding switched rounds     peak fit cluster_ms"
    );
    for budget in GLOBAL_BUDGETS
        .into_iter()
        .filter(|budget| *budget < sources)
    {
        for switch_penalty in SWITCH_PENALTIES {
            let planning = Planning::Global {
                switch_penalty,
                iterations: ITERATIONS,
            };
            let (result, elapsed) = run(input, budget, planning, weighting, steps)?;
            println!(
                "{budget:>6} {switch_penalty:>7.1} {:>7} {:>13.6} {:>8} {:>8} {:>8.6} {:>6} {:>8.6} {:>3} {elapsed:>10.2}",
                result.outputs,
                result.error,
                result.switches,
                result.sounding,
                result.switched,
                result.rounds,
                result.peak,
                result.fit,
            );
        }
    }
    Ok(())
}

fn describe(path: &Path, master: &Master, loaded: f64) {
    let scene = &master.scene;
    let report = &master.report;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("?");
    let objects = scene.objects().len().saturating_sub(report.bed.len());
    let seconds = scene.frames() as f64 / f64::from(scene.sample_rate());
    println!(
        "file={name} sample_rate={} frames={} seconds={seconds:.2} load_ms={loaded:.0}",
        scene.sample_rate(),
        scene.frames(),
    );
    let labels = |channels: &[macincluster_audio_atmos::BedChannel]| {
        let labels: Vec<&str> = channels.iter().map(|channel| channel.label()).collect();
        if labels.is_empty() {
            "-".to_owned()
        } else {
            labels.join(",")
        }
    };
    let moving = scene
        .objects()
        .iter()
        .filter(|object| !object.position().events().is_empty())
        .count();
    println!(
        "sources={} objects={objects} bed={} silent_bed={} moving={moving} baked_gain={} sized={}",
        scene.objects().len(),
        labels(&report.bed),
        labels(&report.silent_bed),
        report.baked_gain.len(),
        report.sized.len(),
    );
    let peak = scene
        .objects()
        .iter()
        .flat_map(|object| {
            let gain = object.gain();
            object
                .pcm()
                .iter()
                .map(move |sample| (f64::from(*sample) * gain).abs())
        })
        .fold(0.0_f64, f64::max);
    let lfe = master
        .lfe
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    let mut losses: BTreeMap<&str, usize> = BTreeMap::new();
    for diagnostic in &report.diagnostics {
        let count = losses.entry(diagnostic.field).or_default();
        *count = count.saturating_add(1);
    }
    println!("input_peak={peak:.6} lfe_peak={lfe:.6} reader_losses={losses:?}");
}

struct Measurement {
    outputs: usize,
    error: f64,
    switches: usize,
    sounding: usize,
    switched: f64,
    rounds: usize,
    peak: f32,
    fit: &'static str,
}

fn run(
    input: &Scene,
    budget: usize,
    planning: Planning,
    weighting: Weighting,
    steps: &[f64],
) -> Outcome<(Measurement, f64)> {
    let config = ClusterConfig {
        budget,
        block_frames: BLOCK_FRAMES,
        crossfade_frames: CROSSFADE_FRAMES,
        planning,
        diffuse: macincluster_audio_core::DiffuseRule::Zero,
    };
    let started = Instant::now();
    let result = cluster_with(input, config, weighting)?;
    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
    let error = geometric_spatial_error(input, &result.scene, &result.membership, BLOCK_FRAMES)?;
    let activity = switch_activity(input, &result.membership)?;
    let switched = if activity.total_energy > 0.0 {
        activity.switched_energy / activity.total_energy
    } else {
        0.0
    };
    let peak = headroom::fit(&result.scene, 1.0, Compensation::Unbounded)?
        .objects
        .iter()
        .fold(0.0_f32, |peak, record| peak.max(record.peak));
    let fit = match headroom::fit(&result.scene, 1.0, Compensation::Steps(steps)) {
        Ok(_) => "ok",
        Err(macincluster_audio_core::Error::CompensationUnavailable { .. }) => "no",
        Err(error) => return Err(error.into()),
    };
    let measurement = Measurement {
        outputs: result.scene.objects().len(),
        error: error.energy_weighted_distance,
        switches: activity.switches,
        sounding: activity.sounding_switches,
        switched,
        rounds: result.rounds,
        peak,
        fit,
    };
    Ok((measurement, elapsed))
}
