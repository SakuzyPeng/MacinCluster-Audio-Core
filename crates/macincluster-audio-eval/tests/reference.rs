//! 参考渲染与比较的端到端测试：小母版经渲染器渲染，写回后的母版与原始母版比较。

use std::fs;
use std::path::{Path, PathBuf};

use macin_atmos::{
    MasterSpec, MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock, TrackId,
};
use macincluster_audio_atmos::{Bed, LossPolicy, Options, Profile, Source, Target};
use macincluster_audio_core::{ClusterConfig, Compensation, Planning, headroom, plan};
use macincluster_audio_eval::{CompareConfig, Condition, Error, compare_files, render};

const SAMPLE_RATE: u32 = 48_000;
const FRAMES: usize = 9_600;
const BLOCK: u64 = 480;
const OBJECTS: usize = 4;
const CHANNELS: usize = 10 + OBJECTS;

/// 测试用的临时目录，离开作用域时删除。
struct Workspace(PathBuf);

impl Workspace {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("reference-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("应能创建临时目录");
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// 各声道周期不同的锯齿波；取值都能由 24 位整数精确表示。
fn sample(channel: usize, frame: usize) -> f32 {
    let period = 48_usize.saturating_add(channel.saturating_mul(8));
    let phase = u16::try_from(frame.checked_rem(period).unwrap_or(0)).expect("相位可表示");
    let wave = f32::from(phase) / 64.0 - 0.5;
    match channel {
        // L、LFE 与四个对象有声。
        0 | 3 | 10..=13 => 0.125 * wave,
        _ => 0.0,
    }
}

/// 写出一份源母版：一个移动对象、三个静止对象，L 与 LFE 有声。
fn source_master(workspace: &Workspace) -> PathBuf {
    let positions = [
        [-0.75, 0.5, 0.0],
        [0.75, 0.5, 0.0],
        [0.0, -0.5, 0.5],
        [0.5, -1.0, 0.0],
    ];
    let objects = positions
        .iter()
        .enumerate()
        .map(|(index, position)| {
            let id = u64::try_from(index).expect("序号可表示").saturating_add(21);
            let mut spec = ObjectSpec::new(TrackId(id), format!("object {id}"));
            spec.initial.position = *position;
            spec
        })
        .collect();
    let spec = MasterSpec {
        sample_rate: SAMPLE_RATE,
        objects,
        ..MasterSpec::default()
    };
    let path = workspace.path("source.wav");
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建母版");
    writer
        .schedule_updates(&[ObjectUpdate {
            track: TrackId(21),
            sample: 2_400,
            ramp_samples: Some(4_800),
            patch: ObjectPatch {
                position: Some([0.75, -0.5, 0.25]),
                ..ObjectPatch::default()
            },
        }])
        .expect("应能提交更新");
    let pcm: Vec<f32> = (0..FRAMES)
        .flat_map(|frame| (0..CHANNELS).map(move |channel| sample(channel, frame)))
        .collect();
    writer
        .write_block(PcmBlock::F32Interleaved(&pcm), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能提交母版");
    path
}

/// 按预算聚类并写回，返回写出的母版路径。
fn written(source: &Source, budget: usize, path: PathBuf) -> PathBuf {
    let energies = source.energies(BLOCK).expect("应能计量");
    let config = ClusterConfig {
        budget,
        block_frames: BLOCK,
        crossfade_frames: 48,
        planning: Planning::PerBlock,
        diffuse: macincluster_audio_core::DiffuseRule::Zero,
    };
    let planned = plan(source.info(), &energies, config).expect("应能规划");
    let peaks = source.peaks(&planned).expect("应能求峰值");
    let fitted = headroom::prepare(planned.output(), &peaks, 1.0, Compensation::Unbounded)
        .expect("应能做净空");
    source
        .write(
            &planned,
            &fitted,
            &[Target {
                path: path.clone(),
                profile: Profile::Standard,
            }],
        )
        .expect("应能写回");
    path
}

#[test]
fn written_masters_are_compared_against_the_original_render() {
    let workspace = Workspace::new("pipeline");
    let master = source_master(&workspace);
    let source = Source::open(
        &master,
        Options {
            loss_policy: LossPolicy::Reject,
            bed: Bed::StaticObjects,
        },
    )
    .expect("应能读取母版");
    let sources = source.info().objects().len();
    let control = written(&source, sources, workspace.path("control.wav"));
    let clustered = written(&source, 1, workspace.path("clustered.wav"));

    for condition in Condition::ALL {
        let name = |variant: &str| workspace.path(&format!("{variant}-{}.wav", condition.label()));
        let reference = name("reference");
        render(&master, &reference, condition).expect("应能渲染原始母版");
        let repeat = name("repeat");
        render(&master, &repeat, condition).expect("应能再次渲染");
        let rendered_control = name("control");
        render(&control, &rendered_control, condition).expect("应能渲染对照母版");
        let rendered_clustered = name("clustered");
        render(&clustered, &rendered_clustered, condition).expect("应能渲染聚类母版");

        let config = CompareConfig::default();
        // 同一份母版渲染两次，结果逐样本相同。
        let same = compare_files(&reference, &repeat, config).expect("应能比较");
        assert_eq!(
            same.channels.len(),
            macincluster_audio_eval::render::CHANNELS
        );
        assert_eq!(same.frames, u64::try_from(FRAMES).expect("帧数可表示"));
        assert_eq!(same.residual_db, f64::NEG_INFINITY, "{condition:?}");
        assert_eq!(same.spatial_energy_error, 0.0, "{condition:?}");

        // 不聚类只写回：这份母版没有尺寸，三种条件下都与原始母版的渲染一致。
        let kept = compare_files(&reference, &rendered_control, config).expect("应能比较");
        assert!(kept.residual_db < -100.0, "{condition:?} {kept:?}");
        assert!(kept.spatial_energy_error < 1e-6, "{condition:?} {kept:?}");
        assert_eq!(kept.lfe_residual_db, Some(f64::NEG_INFINITY));

        // 四个对象和 L 并成一个簇：声像改变，LFE 仍原样通过。
        let merged = compare_files(&reference, &rendered_clustered, config).expect("应能比较");
        assert!(
            merged.spatial_energy_error > 0.05,
            "{condition:?} {merged:?}"
        );
        assert!(merged.residual_db > -40.0, "{condition:?} {merged:?}");
        assert_eq!(merged.lfe_residual_db, Some(f64::NEG_INFINITY));
    }
}

#[test]
fn unreadable_and_mismatched_renders_are_rejected() {
    let workspace = Workspace::new("errors");
    let master = source_master(&workspace);
    let missing = workspace.path("missing.wav");
    assert!(matches!(
        render(&missing, &workspace.path("out.wav"), Condition::Ear),
        Err(Error::Render(_))
    ));
    assert!(matches!(
        compare_files(&missing, &missing, CompareConfig::default()),
        Err(Error::Io(_))
    ));
    // 14 声道的母版与 12 声道的渲染不能比较。
    let rendered = workspace.path("rendered.wav");
    render(&master, &rendered, Condition::TripleBalancePoint).expect("应能渲染");
    assert!(matches!(
        compare_files(&master, &rendered, CompareConfig::default()),
        Err(Error::ShapeMismatch {
            what: "channel count",
            reference: 14,
            test: 12
        })
    ));
}
