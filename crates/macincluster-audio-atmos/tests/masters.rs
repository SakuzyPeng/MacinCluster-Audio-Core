//! 用格式库写出小母版，再经适配器读回，检验两种容器的整条读取路径。

use std::fs;
use std::path::{Path, PathBuf};

use macin_atmos::{
    Gain, MasterSpec, MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock, Profile,
    TrackId,
};
use macincluster_audio_atmos::{
    Bed, BedChannel, Error, LossPolicy, Master, Options, read_adm, read_damf,
};
use macincluster_audio_core::{
    ClusterConfig, Planning, Position, PositionEvent, PositionTimeline, cluster,
};

const SAMPLE_RATE: u32 = 48_000;
const FRAMES: usize = 1_920;
const MOVE_AT: u64 = 480;
const MOVE_RAMP: u64 = 240;
const MUTE_AT: u64 = 960;
const MOVING: TrackId = TrackId(11);
const MUTED: TrackId = TrackId(12);
const CHANNELS: usize = 12;

/// 测试用的临时目录，离开作用域时删除。
struct Workspace(PathBuf);

impl Workspace {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("masters-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("应能创建临时目录");
        Self(path)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// 各声道的样本；取值都能由 24 位整数精确表示。
fn sample(channel: usize, frame: usize) -> f32 {
    let even = frame.is_multiple_of(2);
    match channel {
        // L
        0 => 0.25,
        // LFE
        3 => {
            if even {
                0.125
            } else {
                -0.125
            }
        }
        // 移动的对象
        10 => {
            if even {
                0.5
            } else {
                -0.25
            }
        }
        // 中途静音的对象
        11 => 0.0625,
        _ => 0.0,
    }
}

fn channel(index: usize) -> Vec<f32> {
    (0..FRAMES).map(|frame| sample(index, frame)).collect()
}

/// 写出一份母版，返回读取时要打开的路径。
fn write(profile: Profile, workspace: &Workspace) -> PathBuf {
    let mut moving = ObjectSpec::new(MOVING, "moving");
    moving.initial.position = [-0.5, 0.5, 0.0];
    let mut muted = ObjectSpec::new(MUTED, "muted");
    muted.initial.position = [0.5, -0.5, 0.25];
    let spec = MasterSpec {
        sample_rate: SAMPLE_RATE,
        profile,
        objects: vec![moving, muted],
        ..MasterSpec::default()
    };
    let stem = spec.stem.clone();
    let output = if profile.is_adm() {
        workspace.0.join("master.wav")
    } else {
        workspace.0.join("damf")
    };
    let mut writer = MasterWriter::create(&output, spec).expect("应能创建母版");
    writer
        .schedule_updates(&[
            ObjectUpdate {
                track: MOVING,
                sample: MOVE_AT,
                ramp_samples: Some(MOVE_RAMP),
                patch: ObjectPatch {
                    position: Some([0.5, 0.5, 0.0]),
                    ..ObjectPatch::default()
                },
            },
            ObjectUpdate {
                track: MUTED,
                sample: MUTE_AT,
                ramp_samples: Some(0),
                patch: ObjectPatch {
                    gain: Some(Gain::Silence),
                    ..ObjectPatch::default()
                },
            },
        ])
        .expect("应能提交更新");
    let pcm: Vec<f32> = (0..FRAMES)
        .flat_map(|frame| (0..CHANNELS).map(move |channel| sample(channel, frame)))
        .collect();
    writer
        .write_block(PcmBlock::F32Interleaved(&pcm), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能提交母版");
    if profile.is_adm() {
        output
    } else {
        output.join(format!("{stem}.atmos"))
    }
}

fn position(x: f64, y: f64, z: f64) -> Position {
    Position::new(x, y, z).expect("测试位置应合法")
}

fn with_bed() -> Options {
    Options {
        loss_policy: LossPolicy::Reject,
        bed: Bed::StaticObjects,
    }
}

/// 两种容器读出来都应满足的内容。
fn assert_contents(master: &Master, bed: Bed) {
    let scene = &master.scene;
    assert_eq!(scene.sample_rate(), SAMPLE_RATE);
    assert_eq!(usize::try_from(scene.frames()), Ok(FRAMES));
    assert_eq!(master.lfe, channel(3));
    assert!(master.report.diagnostics.is_empty());
    assert!(master.report.sized.is_empty());

    let mut objects = scene.objects().iter();
    let moving = objects.next().expect("应有移动的对象");
    assert_eq!(moving.pcm(), channel(10));
    assert_eq!(moving.gain(), 1.0);
    assert_eq!(
        *moving.position(),
        PositionTimeline::new(
            position(-0.5, 0.5, 0.0),
            vec![PositionEvent {
                sample: MOVE_AT,
                ramp_samples: MOVE_RAMP,
                target: position(0.5, 0.5, 0.0),
            }],
        )
        .expect("期望的时间线应合法")
    );

    let muted = objects.next().expect("应有中途静音的对象");
    let expected: Vec<f32> = (0_u64..)
        .zip(channel(11))
        .map(|(frame, value)| if frame < MUTE_AT { value } else { 0.0 })
        .collect();
    assert_eq!(muted.pcm(), expected);
    assert_eq!(muted.gain(), 1.0);
    assert_eq!(
        *muted.position(),
        PositionTimeline::fixed(position(0.5, -0.5, 0.25))
    );
    assert_eq!(master.report.baked_gain, [muted.id()]);
    assert_ne!(moving.id(), muted.id());

    match bed {
        Bed::StaticObjects => {
            let left = objects.next().expect("应有 L 床声道");
            assert_eq!(left.id(), BedChannel::L.object_id());
            assert_eq!(left.pcm(), channel(0));
            assert_eq!(left.gain(), 1.0);
            assert_eq!(
                *left.position(),
                PositionTimeline::fixed(position(-1.0, 1.0, 0.0))
            );
            assert_eq!(master.report.bed, [BedChannel::L]);
            assert_eq!(
                master.report.silent_bed,
                [
                    BedChannel::R,
                    BedChannel::C,
                    BedChannel::Lss,
                    BedChannel::Rss,
                    BedChannel::Lrs,
                    BedChannel::Rrs,
                    BedChannel::Lts,
                    BedChannel::Rts,
                ]
            );
        }
        Bed::Omit => {
            assert!(master.report.bed.is_empty());
            assert!(master.report.silent_bed.is_empty());
        }
    }
    assert!(objects.next().is_none());
}

#[test]
fn adm_master_becomes_a_scene_with_bed_objects() {
    let workspace = Workspace::new("adm-bed");
    let path = write(Profile::Standard, &workspace);
    let master = read_adm(&path, with_bed()).expect("应能读取 ADM 母版");
    assert_contents(&master, Bed::StaticObjects);
    let ids: Vec<u64> = master.scene.objects().iter().map(|o| o.id().0).collect();
    assert_eq!(ids.get(..2), Some(&[11, 12][..]), "对象身份应为轨道号");
}

#[test]
fn logic_profile_reads_like_the_standard_one() {
    let workspace = Workspace::new("logic");
    let standard = read_adm(write(Profile::Standard, &workspace), with_bed()).expect("应能读取");
    let workspace = Workspace::new("logic-rf64");
    let logic = read_adm(write(Profile::Logic, &workspace), with_bed()).expect("应能读取");
    assert_eq!(standard, logic);
}

#[test]
fn omitted_bed_leaves_only_objects_and_the_lfe() {
    let workspace = Workspace::new("adm-omit");
    let path = write(Profile::Standard, &workspace);
    let options = Options {
        bed: Bed::Omit,
        ..with_bed()
    };
    let master = read_adm(&path, options).expect("应能读取 ADM 母版");
    assert_contents(&master, Bed::Omit);
    assert_eq!(master.scene.objects().len(), 2);
}

#[test]
fn damf_master_reads_to_the_same_scene_as_adm() {
    let workspace = Workspace::new("damf");
    let adm = read_adm(write(Profile::Standard, &workspace), with_bed()).expect("应能读取 ADM");
    let damf = read_damf(write(Profile::DamfHome, &workspace), with_bed()).expect("应能读取 DAMF");
    assert_contents(&damf, Bed::StaticObjects);
    assert_eq!(adm.lfe, damf.lfe);
    assert_eq!(adm.scene.objects().len(), damf.scene.objects().len());
    for (from_adm, from_damf) in adm.scene.objects().iter().zip(damf.scene.objects()) {
        assert_eq!(from_adm.pcm(), from_damf.pcm());
        assert_eq!(from_adm.gain(), from_damf.gain());
        assert_eq!(from_adm.position(), from_damf.position());
    }
    // 对象身份取格式库读出的 TrackId：ADM 是从 1 起的轨道号，DAMF 是 DAMF ID。
    let ids: Vec<u64> = damf.scene.objects().iter().map(|o| o.id().0).collect();
    assert_eq!(ids.get(..2), Some(&[10, 11][..]));
}

#[test]
fn default_options_reject_losses_and_keep_the_bed() {
    assert_eq!(Options::default(), with_bed());
}

#[test]
fn unreadable_master_is_a_format_error() {
    let workspace = Workspace::new("missing");
    for result in [
        read_adm(workspace.0.join("absent.wav"), with_bed()),
        read_damf(workspace.0.join("absent.atmos"), with_bed()),
    ] {
        assert!(matches!(result, Err(Error::Format(_))));
    }
}

#[test]
fn scene_from_a_master_can_be_clustered() {
    let workspace = Workspace::new("cluster");
    let master = read_adm(write(Profile::Standard, &workspace), with_bed()).expect("应能读取");
    let config = ClusterConfig {
        budget: 2,
        block_frames: 240,
        crossfade_frames: 24,
        planning: Planning::PerBlock,
        diffuse: macincluster_audio_core::DiffuseRule::Zero,
    };
    let result = cluster(&master.scene, config).expect("场景应可聚类");
    assert_eq!(result.scene.frames(), master.scene.frames());
    assert!(result.scene.objects().len() <= 2);
}
