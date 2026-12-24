//! 聚类量测：逐块规划与全局规划的空间误差、换簇活动与处理耗时。
//!
//! ```bash
//! cargo run --release --locked --example baseline
//! ```
//!
//! 输入由下方常量完全决定，共两个场景，都是 `OBJECTS` 个互不相关的等幅白噪声对象，各自在整个时长内
//! 从一个伪随机位置匀速移动到另一个伪随机位置，位置取房间的上半空间：
//!
//! - `continuous`：全部对象全程发声。
//! - `intermittent`：同样的路径和噪声，各对象按 `GATING` 的时长范围交替发声与静音。
//!
//! 每个场景输出两张表：逐块规划在各预算下的结果；全局规划在 `GLOBAL_BUDGETS` 的预算下、
//! 换簇惩罚取 `SWITCH_PENALTIES` 各值时的结果。`sounding` 是前后两块都有声的换簇次数，
//! `switched` 是换簇能量占输入总能量的比例，`rounds` 是实际执行的分配轮数，
//! `peak` 是聚类输出里最大的采样峰值，量测于净空步骤之前，超过 1 即超满幅。
//! 除耗时外的各列可逐位重复；耗时取决于机器与构建配置，报告时需注明两者。

use std::time::Instant;

use macincluster_audio_core::{
    ClusterConfig, Compensation, Error, Gating, Planning, Position, PositionEvent,
    PositionTimeline, Scene, SceneObject, SynthSpec, cluster, geometric_spatial_error, headroom,
    switch_activity, synth,
};

const OBJECTS: usize = 64;
const SAMPLE_RATE: u32 = 48_000;
const FRAMES: u64 = 240_000;
const SEED: u64 = 0x4241_5345_4C49_4E45;
const AMPLITUDE: f32 = 0.1;
const BLOCK_FRAMES: u64 = 1_024;
const CROSSFADE_FRAMES: u64 = 96;
const BUDGETS: [usize; 7] = [1, 4, 8, 15, 20, 32, 64];
/// 全局规划量测的预算，取编码后端的两档对象数目标。
const GLOBAL_BUDGETS: [usize; 2] = [15, 20];
const SWITCH_PENALTIES: [f64; 5] = [0.0, 0.5, 2.0, 8.0, 32.0];
const ITERATIONS: usize = 64;
/// 时断时续场景的段长：发声与静音都在 0.1 秒到 1 秒之间。
const GATING: Gating = Gating {
    min_sounding_frames: 4_800,
    max_sounding_frames: 48_000,
    min_silent_frames: 4_800,
    max_silent_frames: 48_000,
};

fn main() -> Result<(), Error> {
    let spec = SynthSpec {
        sample_rate: SAMPLE_RATE,
        frames: FRAMES,
        seed: SEED,
        amplitude: AMPLITUDE,
    };
    let paths = paths()?;
    println!(
        "objects={OBJECTS} sample_rate={SAMPLE_RATE} frames={FRAMES} seed={SEED:#x} \
         amplitude={AMPLITUDE} block_frames={BLOCK_FRAMES} crossfade_frames={CROSSFADE_FRAMES}"
    );
    report("continuous", &continuous(spec, &paths)?)?;
    println!(
        "gating: sounding={}..={} silent={}..={}",
        GATING.min_sounding_frames,
        GATING.max_sounding_frames,
        GATING.min_silent_frames,
        GATING.max_silent_frames,
    );
    report("intermittent", &synth::intermittent(spec, &paths, GATING)?)?;
    Ok(())
}

/// 输出一个场景的两张表。
fn report(name: &str, input: &Scene) -> Result<(), Error> {
    println!("scene={name} planning=per_block");
    println!("budget outputs spatial_error switches sounding switched peak cluster_ms");
    for budget in BUDGETS {
        let (result, elapsed) = run(input, budget, Planning::PerBlock)?;
        println!(
            "{budget:>6} {:>7} {:>13.6} {:>8} {:>8} {:>8.6} {:>8.6} {elapsed:>10.2}",
            result.outputs,
            result.error,
            result.switches,
            result.sounding,
            result.switched,
            result.peak,
        );
    }

    println!("scene={name} planning=global iterations={ITERATIONS}");
    println!(
        "budget penalty outputs spatial_error switches sounding switched rounds peak cluster_ms"
    );
    for budget in GLOBAL_BUDGETS {
        for switch_penalty in SWITCH_PENALTIES {
            let planning = Planning::Global {
                switch_penalty,
                iterations: ITERATIONS,
            };
            let (result, elapsed) = run(input, budget, planning)?;
            println!(
                "{budget:>6} {switch_penalty:>7.1} {:>7} {:>13.6} {:>8} {:>8} {:>8.6} {:>6} {:>8.6} {elapsed:>10.2}",
                result.outputs,
                result.error,
                result.switches,
                result.sounding,
                result.switched,
                result.rounds,
                result.peak,
            );
        }
    }
    Ok(())
}

struct Measurement {
    outputs: usize,
    error: f64,
    switches: usize,
    sounding: usize,
    switched: f64,
    rounds: usize,
    peak: f32,
}

/// 聚类一次并量测，返回结果和聚类耗时（毫秒）。
fn run(input: &Scene, budget: usize, planning: Planning) -> Result<(Measurement, f64), Error> {
    let config = ClusterConfig {
        budget,
        block_frames: BLOCK_FRAMES,
        crossfade_frames: CROSSFADE_FRAMES,
        planning,
        diffuse: macincluster_audio_core::DiffuseRule::Zero,
    };
    let started = Instant::now();
    let result = cluster(input, config)?;
    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
    let error = geometric_spatial_error(input, &result.scene, &result.membership, BLOCK_FRAMES)?;
    let activity = switch_activity(input, &result.membership)?;
    let switched = if activity.total_energy > 0.0 {
        activity.switched_energy / activity.total_energy
    } else {
        0.0
    };
    // 净空步骤的记录里有每个输出对象的采样峰值。
    let peak = headroom::fit(&result.scene, 1.0, Compensation::Unbounded)?
        .objects
        .iter()
        .fold(0.0_f32, |peak, record| peak.max(record.peak));
    let measurement = Measurement {
        outputs: result.scene.objects().len(),
        error: error.energy_weighted_distance,
        switches: activity.switches,
        sounding: activity.sounding_switches,
        switched,
        rounds: result.rounds,
        peak,
    };
    Ok((measurement, elapsed))
}

/// 每个对象的起点与终点，由 `SEED` 决定。
fn paths() -> Result<Vec<(Position, Position)>, Error> {
    let mut state = SEED;
    let mut place = || -> Result<Position, Error> {
        let x = coordinate(&mut state);
        let y = coordinate(&mut state);
        let z = coordinate(&mut state).abs();
        Position::new(x, y, z)
    };
    (0..OBJECTS).map(|_| Ok((place()?, place()?))).collect()
}

/// 全程发声的场景：与时断时续的场景使用同样的噪声和路径，只是没有门限。
fn continuous(spec: SynthSpec, paths: &[(Position, Position)]) -> Result<Scene, Error> {
    let noise = synth::coincident(spec, paths.len(), Position::new(0.0, 0.0, 0.0)?)?;
    let objects = noise
        .objects()
        .iter()
        .zip(paths)
        .map(|(source, (from, to))| {
            let timeline = PositionTimeline::new(
                *from,
                vec![PositionEvent {
                    sample: 0,
                    ramp_samples: FRAMES,
                    target: *to,
                }],
            )?;
            Ok(SceneObject::new(
                source.id(),
                source.pcm().to_vec(),
                timeline,
            ))
        })
        .collect::<Result<Vec<SceneObject>, Error>>()?;
    Scene::new(SAMPLE_RATE, FRAMES, objects)
}

/// SplitMix64 的下一个输出，映射到 `[-1, 1)`。
fn coordinate(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let z = z ^ (z >> 31);
    let level = u32::try_from(z >> 40).unwrap_or(u32::MAX);
    (f64::from(level) - 8_388_608.0) / 8_388_608.0
}
