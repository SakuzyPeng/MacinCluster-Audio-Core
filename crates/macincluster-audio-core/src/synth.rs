//! 可重复的合成输入场景。
//!
//! 五个生成器分别覆盖重合、交叉、移动、静音与时断时续，供算法测试和评价基线使用。场景完全由
//! [`SynthSpec`] 与各函数的参数决定，不读取文件，也不依赖系统随机源或平台数学库，
//! 因此同一组参数在任何平台上产生逐位相同的 PCM。
//!
//! # 信号来源
//!
//! 有声对象使用均匀分布白噪声，均方根为 `amplitude / √3`。噪声由 SplitMix64 生成
//! （Sebastiano Vigna 的公有领域参考实现，常量取自该实现）：取每个输出的高 24 位，
//! 映射到 `[-1, 1)` 后乘以幅度。场景种子经同一生成器派生出每个对象各自的起始状态，
//! 对象之间因此互不相关。选用白噪声、24 位分辨率和这一派生方式都是工程选择。
//!
//! 时断时续的对象在同一噪声上加硬门限：静音段的样本恰好为零，段与段之间没有淡入淡出。
//! 每个对象的段长序列来自另一条独立派生的 SplitMix64 序列，在给定范围内近似均匀
//! （取模有可忽略的偏差）。硬门限会产生真实素材里少见的突变边沿，
//! 这里只用它来检验算法对静音段的处理，不用于听音。
//!
//! 对象身份等于它在场景中的下标。

use crate::error::{Error, Result};
use crate::scene::{ObjectId, Position, PositionEvent, PositionTimeline, Scene, SceneObject};

/// SplitMix64 的状态增量。
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// 24 位量化的半量程，即 2^23。
const HALF_SCALE: f64 = 8_388_608.0;
/// 门限序列与噪声序列的种子偏移，使两者互不相关；取值是 ASCII 的 "GATE"。
const GATE_SALT: u64 = 0x4741_5445;

/// 合成场景的公共参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SynthSpec {
    /// 采样率，必须非零。
    pub sample_rate: u32,
    /// 场景长度，单位为采样。
    pub frames: u64,
    /// 噪声种子。
    pub seed: u64,
    /// 噪声峰值幅度，取 `[0, 1]` 内的有限值。
    pub amplitude: f32,
}

/// 重合：`count` 个互不相关的有声对象静止在同一位置。
///
/// # Errors
///
/// 参数不合法时返回与 [`Scene::new`] 相同的错误，或 [`Error::InvalidAmplitude`]、
/// [`Error::FrameCountTooLarge`]、[`Error::ObjectCountTooLarge`]。
pub fn coincident(spec: SynthSpec, count: usize, position: Position) -> Result<Scene> {
    validate_amplitude(spec.amplitude)?;
    let mut objects = Vec::new();
    for index in 0..count {
        let id = object_id(index, count)?;
        objects.push(SceneObject::new(
            id,
            noise(spec, id.0)?,
            PositionTimeline::fixed(position),
        ));
    }
    Scene::new(spec.sample_rate, spec.frames, objects)
}

/// 交叉：两个有声对象在整个场景时长内匀速对向移动，对象 0 从 `a` 到 `b`，对象 1 从 `b` 到 `a`。
/// 两者在场景中点处位置重合。
///
/// # Errors
///
/// 同 [`coincident`]。
pub fn crossing(spec: SynthSpec, a: Position, b: Position) -> Result<Scene> {
    let objects = vec![
        SceneObject::new(ObjectId(0), noise(spec, 0)?, sweep(spec.frames, a, b)?),
        SceneObject::new(ObjectId(1), noise(spec, 1)?, sweep(spec.frames, b, a)?),
    ];
    Scene::new(spec.sample_rate, spec.frames, objects)
}

/// 移动：一个有声对象在整个场景时长内从 `from` 匀速移动到 `to`。
///
/// # Errors
///
/// 同 [`coincident`]。
pub fn moving(spec: SynthSpec, from: Position, to: Position) -> Result<Scene> {
    let objects = vec![SceneObject::new(
        ObjectId(0),
        noise(spec, 0)?,
        sweep(spec.frames, from, to)?,
    )];
    Scene::new(spec.sample_rate, spec.frames, objects)
}

/// 静音：每个给定位置上放一个全零对象。`spec` 的种子与幅度不参与生成。
///
/// # Errors
///
/// 参数不合法时返回与 [`Scene::new`] 相同的错误，或 [`Error::FrameCountTooLarge`]、
/// [`Error::ObjectCountTooLarge`]。
pub fn silent(spec: SynthSpec, positions: &[Position]) -> Result<Scene> {
    let mut objects = Vec::new();
    for (index, position) in positions.iter().enumerate() {
        let (mut pcm, length) = buffer(spec.frames)?;
        pcm.resize(length, 0.0);
        objects.push(SceneObject::new(
            object_id(index, positions.len())?,
            pcm,
            PositionTimeline::fixed(*position),
        ));
    }
    Scene::new(spec.sample_rate, spec.frames, objects)
}

/// 时断时续对象的发声段与静音段时长范围，单位为采样，两端都包含在内。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gating {
    /// 发声段的最短时长，必须非零。
    pub min_sounding_frames: u64,
    /// 发声段的最长时长，不小于最短时长。
    pub max_sounding_frames: u64,
    /// 静音段的最短时长，必须非零。
    pub min_silent_frames: u64,
    /// 静音段的最长时长，不小于最短时长。
    pub max_silent_frames: u64,
}

/// 时断时续：每条路径上放一个对象，在整个场景时长内从路径起点匀速移动到终点，
/// 并按 `gating` 给定的时长范围交替发声与静音。每个对象以发声还是静音开头也是伪随机的。
///
/// # Errors
///
/// 同 [`coincident`]；时长范围不合法时返回 [`Error::InvalidGating`]。
pub fn intermittent(
    spec: SynthSpec,
    paths: &[(Position, Position)],
    gating: Gating,
) -> Result<Scene> {
    validate_amplitude(spec.amplitude)?;
    let ranges = [
        (gating.min_sounding_frames, gating.max_sounding_frames),
        (gating.min_silent_frames, gating.max_silent_frames),
    ];
    if ranges.iter().any(|(min, max)| *min == 0 || min > max) {
        return Err(Error::InvalidGating);
    }
    let mut objects = Vec::new();
    for (index, (from, to)) in paths.iter().enumerate() {
        let id = object_id(index, paths.len())?;
        let mut pcm = noise(spec, id.0)?;
        gate(&mut pcm, spec.seed, id.0, gating);
        objects.push(SceneObject::new(id, pcm, sweep(spec.frames, *from, *to)?));
    }
    Scene::new(spec.sample_rate, spec.frames, objects)
}

/// 把对象 `stream` 的静音段清零。段长序列的起始状态与 [`noise`] 的派生方式相同，种子另加偏移。
fn gate(pcm: &mut [f32], seed: u64, stream: u64, gating: Gating) {
    let mut state = mix(seed
        .wrapping_add(GATE_SALT)
        .wrapping_add(GAMMA.wrapping_mul(stream.wrapping_add(1))));
    let mut next = || {
        state = state.wrapping_add(GAMMA);
        mix(state)
    };
    let mut sounding = next() >> 63 == 1;
    let mut start = 0_usize;
    while start < pcm.len() {
        let (min, max) = if sounding {
            (gating.min_sounding_frames, gating.max_sounding_frames)
        } else {
            (gating.min_silent_frames, gating.max_silent_frames)
        };
        // 范围覆盖全部 u64 时取值个数溢出，此时直接使用原始输出。
        let draw = next();
        let length = max.saturating_sub(min).checked_add(1).map_or(draw, |span| {
            min.saturating_add(draw.checked_rem(span).unwrap_or(draw))
        });
        let end = usize::try_from(length)
            .ok()
            .and_then(|length| start.checked_add(length))
            .map_or(pcm.len(), |end| end.min(pcm.len()));
        if !sounding && let Some(segment) = pcm.get_mut(start..end) {
            segment.fill(0.0);
        }
        start = end;
        sounding = !sounding;
    }
}

fn validate_amplitude(amplitude: f32) -> Result<()> {
    if !amplitude.is_finite() || !(0.0..=1.0).contains(&amplitude) {
        return Err(Error::InvalidAmplitude);
    }
    Ok(())
}

fn object_id(index: usize, count: usize) -> Result<ObjectId> {
    u64::try_from(index)
        .map(ObjectId)
        .map_err(|_| Error::ObjectCountTooLarge { count })
}

/// 覆盖整个场景时长的匀速移动；零长度场景没有可放置事件的采样位置，退化为静止在起点。
fn sweep(frames: u64, from: Position, to: Position) -> Result<PositionTimeline> {
    if frames == 0 {
        return Ok(PositionTimeline::fixed(from));
    }
    PositionTimeline::new(
        from,
        vec![PositionEvent {
            sample: 0,
            ramp_samples: frames,
            target: to,
        }],
    )
}

/// 分配可容纳 `frames` 个样本的空缓冲并返回样本数，分配失败时返回错误而不是中止进程。
pub(crate) fn buffer(frames: u64) -> Result<(Vec<f32>, usize)> {
    let too_large = Error::FrameCountTooLarge { frames };
    let length = usize::try_from(frames).map_err(|_| too_large)?;
    let mut pcm = Vec::new();
    pcm.try_reserve_exact(length).map_err(|_| too_large)?;
    Ok((pcm, length))
}

/// SplitMix64 的输出混合函数。
const fn mix(state: u64) -> u64 {
    let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 对象 `stream` 的白噪声。起始状态是以场景种子播种的 SplitMix64 的第 `stream + 1` 个输出。
fn noise(spec: SynthSpec, stream: u64) -> Result<Vec<f32>> {
    validate_amplitude(spec.amplitude)?;
    let amplitude = f64::from(spec.amplitude);
    let (mut pcm, length) = buffer(spec.frames)?;
    let mut state = mix(spec
        .seed
        .wrapping_add(GAMMA.wrapping_mul(stream.wrapping_add(1))));
    for _ in 0..length {
        state = state.wrapping_add(GAMMA);
        // 右移 40 位后只剩高 24 位，必然落在 u32 内。
        let level = u32::try_from(mix(state) >> 40).unwrap_or(u32::MAX);
        let unit = (f64::from(level) - HALF_SCALE) / HALF_SCALE;
        pcm.push((unit * amplitude) as f32);
    }
    Ok(pcm)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: SynthSpec = SynthSpec {
        sample_rate: 48_000,
        frames: 48_000,
        seed: 0x4D41_4349_4E43_4C55,
        amplitude: 0.5,
    };

    fn position(x: f64, y: f64, z: f64) -> Position {
        Position::new(x, y, z).expect("测试位置应合法")
    }

    fn energy(pcm: &[f32]) -> f64 {
        pcm.iter()
            .map(|sample| f64::from(*sample) * f64::from(*sample))
            .sum()
    }

    fn correlation(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        dot / (energy(a) * energy(b)).sqrt()
    }

    #[test]
    fn splitmix64_matches_the_reference_sequence() {
        // 种子 0 的前三个输出，来自 Vigna 的参考实现。
        let mut state = 0_u64;
        let mut next = || {
            state = state.wrapping_add(GAMMA);
            mix(state)
        };
        assert_eq!(next(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(next(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(next(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn noise_is_reproducible_and_seed_dependent() {
        let first = noise(SPEC, 0).expect("噪声应可生成");
        let again = noise(SPEC, 0).expect("噪声应可生成");
        let other_seed = noise(
            SynthSpec {
                seed: SPEC.seed.wrapping_add(1),
                ..SPEC
            },
            0,
        )
        .expect("噪声应可生成");
        assert_eq!(first, again);
        assert_ne!(first, other_seed);
    }

    #[test]
    fn noise_respects_amplitude_and_has_uniform_power() {
        let pcm = noise(SPEC, 0).expect("噪声应可生成");
        assert_eq!(pcm.len(), 48_000);
        assert!(pcm.iter().all(|sample| sample.abs() <= 0.5));
        // 均匀分布的均方为 amplitude² / 3。
        let mean_square = energy(&pcm) / 48_000.0;
        let expected = 0.25 / 3.0;
        assert!((mean_square - expected).abs() < expected * 0.02);
        let mean: f64 = pcm.iter().map(|sample| f64::from(*sample)).sum::<f64>() / 48_000.0;
        assert!(mean.abs() < 0.01);
    }

    #[test]
    fn noise_rejects_invalid_amplitude() {
        for amplitude in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert_eq!(
                noise(SynthSpec { amplitude, ..SPEC }, 0),
                Err(Error::InvalidAmplitude)
            );
        }
    }

    #[test]
    fn coincident_objects_share_a_position_and_are_uncorrelated() {
        let place = position(0.5, 1.0, 0.0);
        let scene = coincident(SPEC, 3, place).expect("场景应可生成");
        assert_eq!(scene.objects().len(), 3);
        for (index, object) in scene.objects().iter().enumerate() {
            assert_eq!(object.id(), ObjectId(index as u64));
            assert_eq!(object.position().position_at(0), place);
            assert_eq!(object.position().position_at(47_999), place);
            assert!(energy(object.pcm()) > 0.0);
        }
        let pcm: Vec<&[f32]> = scene.objects().iter().map(SceneObject::pcm).collect();
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            let (Some(a), Some(b)) = (pcm.get(a), pcm.get(b)) else {
                panic!("应有三个对象");
            };
            assert!(correlation(a, b).abs() < 0.02);
        }
    }

    #[test]
    fn coincident_with_zero_objects_is_an_empty_scene() {
        let scene = coincident(SPEC, 0, position(0.0, 0.0, 0.0)).expect("场景应可生成");
        assert!(scene.objects().is_empty());
        assert_eq!(scene.frames(), 48_000);
    }

    #[test]
    fn coincident_rejects_invalid_amplitude_for_empty_and_nonempty_scenes() {
        let place = position(0.0, 0.0, 0.0);
        for amplitude in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.1] {
            for frames in [0, 4] {
                for count in [0, 1] {
                    let spec = SynthSpec {
                        amplitude,
                        frames,
                        ..SPEC
                    };
                    assert_eq!(coincident(spec, count, place), Err(Error::InvalidAmplitude));
                }
            }
        }
    }

    #[test]
    fn crossing_objects_swap_ends_and_meet_at_the_midpoint() {
        let left = position(-1.0, 1.0, 0.0);
        let right = position(1.0, 1.0, 0.0);
        let scene = crossing(SPEC, left, right).expect("场景应可生成");
        let (Some(first), Some(second)) = (scene.object(ObjectId(0)), scene.object(ObjectId(1)))
        else {
            panic!("应有两个对象");
        };
        assert_eq!(first.position().position_at(0), left);
        assert_eq!(second.position().position_at(0), right);
        let middle = position(0.0, 1.0, 0.0);
        assert_eq!(first.position().position_at(24_000), middle);
        assert_eq!(second.position().position_at(24_000), middle);
        // 过渡在场景末尾才到达终点，最后一个样本处仍差一步。
        assert!(first.position().position_at(47_999).distance(right) < 1e-4);
        assert!(second.position().position_at(47_999).distance(left) < 1e-4);
        assert!(correlation(first.pcm(), second.pcm()).abs() < 0.02);
    }

    #[test]
    fn moving_object_travels_at_constant_speed() {
        let from = position(-1.0, -1.0, 0.0);
        let to = position(1.0, 1.0, 1.0);
        let scene = moving(SPEC, from, to).expect("场景应可生成");
        let Some(object) = scene.object(ObjectId(0)) else {
            panic!("应有一个对象");
        };
        assert_eq!(scene.objects().len(), 1);
        assert_eq!(object.position().position_at(0), from);
        assert_eq!(
            object.position().position_at(12_000),
            position(-0.5, -0.5, 0.25)
        );
        assert_eq!(
            object.position().position_at(36_000),
            position(0.5, 0.5, 0.75)
        );
    }

    #[test]
    fn silent_objects_are_exactly_zero() {
        let places = [position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)];
        let scene = silent(SPEC, &places).expect("场景应可生成");
        assert_eq!(scene.objects().len(), 2);
        for (object, place) in scene.objects().iter().zip(places) {
            assert_eq!(object.pcm().len(), 48_000);
            assert!(object.pcm().iter().all(|sample| *sample == 0.0));
            assert_eq!(object.position().position_at(0), place);
        }
    }

    /// 样本恰好为零的极大连续段，每段为（起点，长度）。
    fn zero_runs(pcm: &[f32]) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut open: Option<usize> = None;
        for (index, sample) in pcm.iter().enumerate() {
            match (open, *sample == 0.0) {
                (None, true) => open = Some(index),
                (Some(start), false) => {
                    runs.push((start, index.saturating_sub(start)));
                    open = None;
                }
                _ => {}
            }
        }
        if let Some(start) = open {
            runs.push((start, pcm.len().saturating_sub(start)));
        }
        runs
    }

    #[test]
    fn intermittent_objects_alternate_fixed_length_segments() {
        const SOUNDING: usize = 100;
        const SILENT: usize = 50;
        let gating = Gating {
            min_sounding_frames: SOUNDING as u64,
            max_sounding_frames: SOUNDING as u64,
            min_silent_frames: SILENT as u64,
            max_silent_frames: SILENT as u64,
        };
        let spec = SynthSpec {
            frames: 1_000,
            ..SPEC
        };
        let from = position(-1.0, 0.0, 0.0);
        let to = position(1.0, 0.0, 0.0);
        let scene = intermittent(spec, &[(from, to); 8], gating).expect("场景应可生成");
        assert_eq!(scene.objects().len(), 8);

        let mut starts_sounding = 0;
        for (index, object) in scene.objects().iter().enumerate() {
            assert_eq!(object.id(), ObjectId(index as u64));
            assert_eq!(object.position().position_at(0), from);
            assert_eq!(object.position().position_at(500), position(0.0, 0.0, 0.0));
            // 段长固定时，样本是否静音只取决于它在周期内的位置和开头的状态。
            let pcm = object.pcm();
            let leading_silence = pcm.first().is_some_and(|sample| *sample == 0.0);
            if !leading_silence {
                starts_sounding += 1;
            }
            let offset = if leading_silence { SOUNDING } else { 0 };
            let mut sounding_energy = 0.0;
            for (sample, value) in pcm.iter().enumerate() {
                if (sample + offset) % (SOUNDING + SILENT) < SOUNDING {
                    sounding_energy += f64::from(*value) * f64::from(*value);
                } else {
                    assert_eq!(*value, 0.0, "object={index} sample={sample}");
                }
            }
            assert!(sounding_energy > 0.0);
            // 发声段没有被误清零：零值段的长度都等于静音段长，末尾可以被截断。
            for (start, length) in zero_runs(pcm) {
                assert!(
                    length == SILENT || start + length == pcm.len(),
                    "object={index} start={start} length={length}"
                );
            }
        }
        // 开头的状态是伪随机的，八个对象里两种都出现。
        assert!((1..8).contains(&starts_sounding), "{starts_sounding}");
    }

    #[test]
    fn intermittent_segment_lengths_stay_within_their_ranges() {
        let gating = Gating {
            min_sounding_frames: 200,
            max_sounding_frames: 600,
            min_silent_frames: 100,
            max_silent_frames: 300,
        };
        let origin = position(0.0, 0.0, 0.0);
        let scene = intermittent(SPEC, &[(origin, origin); 4], gating).expect("场景应可生成");
        let mut silent_samples = 0;
        for object in scene.objects() {
            let pcm = object.pcm();
            // 忽略噪声里偶然出现的单个零样本。
            let runs: Vec<(usize, usize)> = zero_runs(pcm)
                .into_iter()
                .filter(|(_, length)| *length > 1)
                .collect();
            assert!(runs.len() > 50, "runs={}", runs.len());
            let mut previous_end = 0;
            for (start, length) in runs {
                let truncated = start + length == pcm.len();
                // 紧邻的噪声样本偶然为零时，零值段会多出一两个样本。
                assert!(
                    (100..=302).contains(&length) || (truncated && length < 100),
                    "start={start} length={length}"
                );
                if previous_end > 0 {
                    let sounding = start - previous_end;
                    assert!((198..=600).contains(&sounding), "sounding={sounding}");
                }
                previous_end = start + length;
                silent_samples += length;
            }
        }
        // 发声段平均 400、静音段平均 200，静音约占三分之一。
        let share = silent_samples as f64 / (4.0 * 48_000.0);
        assert!((share - 1.0 / 3.0).abs() < 0.03, "share={share}");
    }

    #[test]
    fn intermittent_is_reproducible_and_seed_dependent() {
        let gating = Gating {
            min_sounding_frames: 200,
            max_sounding_frames: 600,
            min_silent_frames: 100,
            max_silent_frames: 300,
        };
        let paths = [(position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)); 2];
        let first = intermittent(SPEC, &paths, gating).expect("场景应可生成");
        let again = intermittent(SPEC, &paths, gating).expect("场景应可生成");
        let other = intermittent(
            SynthSpec {
                seed: SPEC.seed.wrapping_add(1),
                ..SPEC
            },
            &paths,
            gating,
        )
        .expect("场景应可生成");
        assert_eq!(first, again);
        assert_ne!(first, other);
        // 同一场景里两个对象的门限序列互不相同。
        let silent_at = |index: usize| -> Vec<(usize, usize)> {
            first
                .objects()
                .get(index)
                .map(|object| zero_runs(object.pcm()))
                .unwrap_or_default()
        };
        assert_ne!(silent_at(0), silent_at(1));
    }

    #[test]
    fn intermittent_rejects_invalid_parameters() {
        let valid = Gating {
            min_sounding_frames: 1,
            max_sounding_frames: 1,
            min_silent_frames: 1,
            max_silent_frames: u64::MAX,
        };
        let origin = position(0.0, 0.0, 0.0);
        let paths = [(origin, origin)];
        assert!(intermittent(SPEC, &paths, valid).is_ok());
        assert!(
            intermittent(SPEC, &[], valid)
                .expect("场景应可生成")
                .objects()
                .is_empty()
        );
        for gating in [
            Gating {
                min_sounding_frames: 0,
                ..valid
            },
            Gating {
                min_silent_frames: 0,
                ..valid
            },
            Gating {
                min_sounding_frames: 2,
                ..valid
            },
            Gating {
                min_silent_frames: 5,
                max_silent_frames: 4,
                ..valid
            },
        ] {
            // 没有对象时也拒绝不合法的参数。
            for paths in [paths.as_slice(), &[]] {
                assert_eq!(intermittent(SPEC, paths, gating), Err(Error::InvalidGating));
            }
        }
        let loud = SynthSpec {
            amplitude: 1.5,
            ..SPEC
        };
        assert_eq!(intermittent(loud, &[], valid), Err(Error::InvalidAmplitude));
    }

    #[test]
    fn zero_length_scenes_have_no_events() {
        let spec = SynthSpec { frames: 0, ..SPEC };
        let a = position(-1.0, 0.0, 0.0);
        let b = position(1.0, 0.0, 0.0);
        let scene = crossing(spec, a, b).expect("场景应可生成");
        for object in scene.objects() {
            assert!(object.pcm().is_empty());
            assert!(object.position().events().is_empty());
        }
        assert!(moving(spec, a, b).is_ok());
        assert!(silent(spec, &[a]).is_ok());
        let gating = Gating {
            min_sounding_frames: 1,
            max_sounding_frames: 2,
            min_silent_frames: 1,
            max_silent_frames: 2,
        };
        let gated = intermittent(spec, &[(a, b)], gating).expect("场景应可生成");
        assert!(gated.objects().iter().all(|object| object.pcm().is_empty()));
    }

    #[test]
    fn generators_propagate_scene_validation() {
        let spec = SynthSpec {
            sample_rate: 0,
            ..SPEC
        };
        let origin = position(0.0, 0.0, 0.0);
        assert_eq!(coincident(spec, 1, origin), Err(Error::ZeroSampleRate));
        assert_eq!(silent(spec, &[origin]), Err(Error::ZeroSampleRate));
    }
}
