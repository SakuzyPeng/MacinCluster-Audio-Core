//! 经公开读取入口验证部分属性更新和同采样点位置事件。

use std::fs;
use std::path::{Path, PathBuf};

use macin_atmos::{
    Gain, MasterSpec, MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock, Profile,
    TrackId,
};
use macincluster_audio_atmos::{Bed, Master, Options, read_adm, read_damf};

const TRACK: TrackId = TrackId(11);
const FRAMES: usize = 1_920;
const PROFILES: [Profile; 4] = [
    Profile::Standard,
    Profile::Logic,
    Profile::DamfHome,
    Profile::DamfThreeDof,
];

struct Workspace(PathBuf);

impl Workspace {
    fn new(case: &str, profile: Profile) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "timelines-{}-{case}-{profile:?}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("应能创建临时目录");
        Self(path)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn update(sample: u64, ramp: u64, patch: ObjectPatch) -> ObjectUpdate {
    ObjectUpdate {
        track: TRACK,
        sample,
        ramp_samples: Some(ramp),
        patch,
    }
}

fn write_read(case: &str, profile: Profile, updates: &[ObjectUpdate]) -> Master {
    let workspace = Workspace::new(case, profile);
    let spec = MasterSpec {
        profile,
        objects: vec![ObjectSpec::new(TRACK, "timeline")],
        ..MasterSpec::default()
    };
    let stem = spec.stem.clone();
    let path = workspace.0.join(if profile.is_adm() {
        "master.wav"
    } else {
        "damf"
    });
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建母版");
    writer.schedule_updates(updates).expect("应能写入更新");
    let pcm: Vec<f32> = (0..FRAMES)
        .flat_map(|_| (0..11).map(|channel| if channel == 10 { 0.5 } else { 0.0 }))
        .collect();
    writer
        .write_block(PcmBlock::F32Interleaved(&pcm), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能提交母版");
    let options = Options {
        bed: Bed::Omit,
        ..Options::default()
    };
    if profile.is_adm() {
        read_adm(path, options).expect("应能读取 ADM")
    } else {
        read_damf(path.join(format!("{stem}.atmos")), options).expect("应能读取 DAMF")
    }
}

#[test]
fn position_update_preserves_gain_fade_in_every_profile() {
    let updates = [
        update(
            480,
            960,
            ObjectPatch {
                gain: Some(Gain::Silence),
                ..ObjectPatch::default()
            },
        ),
        update(
            960,
            0,
            ObjectPatch {
                position: Some([0.8, 0.0, 0.0]),
                ..ObjectPatch::default()
            },
        ),
    ];
    for profile in PROFILES {
        let master = write_read("gain-fade", profile, &updates);
        let object = master.scene.objects().first().expect("应有对象");
        for (frame, sample) in (0_u64..).zip(object.pcm()) {
            let elapsed = frame.saturating_sub(480).min(960);
            let expected = 0.5 * (1.0 - elapsed as f64 / 960.0);
            let effective = f64::from(*sample) * object.gain();
            assert!(
                (effective - expected).abs() <= f64::from(f32::EPSILON),
                "{profile:?} frame={frame}"
            );
        }
        assert_eq!(master.report.baked_gain, [object.id()]);
    }
}

#[test]
fn gain_update_preserves_position_ramp_in_every_profile() {
    let updates = [
        update(
            480,
            960,
            ObjectPatch {
                position: Some([1.0, 0.0, 0.0]),
                ..ObjectPatch::default()
            },
        ),
        update(
            960,
            0,
            ObjectPatch {
                gain: Some(Gain::Silence),
                ..ObjectPatch::default()
            },
        ),
    ];
    for profile in PROFILES {
        let master = write_read("position-ramp", profile, &updates);
        let object = master.scene.objects().first().expect("应有对象");
        for frame in 0..master.scene.frames() {
            let expected_x = frame.saturating_sub(480).min(960) as f64 / 960.0;
            let actual = object.position().position_at(frame);
            assert!(
                (actual.x() - expected_x).abs() < 1e-9,
                "{profile:?} frame={frame}"
            );
        }
    }
}

#[test]
fn damf_same_sample_jump_sets_the_origin_of_the_next_ramp() {
    for profile in [Profile::DamfHome, Profile::DamfThreeDof] {
        for start in [0, 480, 1_919] {
            let updates = [
                update(
                    start,
                    0,
                    ObjectPatch {
                        position: Some([-0.5, 0.0, 0.0]),
                        ..ObjectPatch::default()
                    },
                ),
                update(
                    start,
                    480,
                    ObjectPatch {
                        position: Some([0.5, 0.0, 0.0]),
                        ..ObjectPatch::default()
                    },
                ),
            ];
            let master = write_read(&format!("jump-ramp-{start}"), profile, &updates);
            let object = master.scene.objects().first().expect("应有对象");
            for (frame, sample) in (0_u64..).zip(object.pcm()) {
                let expected_x = if frame < start {
                    0.0
                } else {
                    -0.5 + frame.saturating_sub(start).min(480) as f64 / 480.0
                };
                assert_eq!(
                    object.position().position_at(frame).x(),
                    expected_x,
                    "{profile:?} start={start} frame={frame}"
                );
                assert_eq!(*sample, 0.5);
            }
            // 两种规划都应能消费含同点事件的输入并保持预算内场景。
            for planning in [
                macincluster_audio_core::Planning::PerBlock,
                macincluster_audio_core::Planning::Global {
                    switch_penalty: 2.0,
                    iterations: 4,
                },
            ] {
                let result = macincluster_audio_core::cluster(
                    &master.scene,
                    macincluster_audio_core::ClusterConfig {
                        budget: 1,
                        block_frames: 240,
                        crossfade_frames: 24,
                        planning,
                        diffuse: macincluster_audio_core::DiffuseRule::Zero,
                    },
                )
                .expect("同点事件场景应可聚类");
                assert_eq!(result.scene, master.scene);
            }
        }
    }
}
