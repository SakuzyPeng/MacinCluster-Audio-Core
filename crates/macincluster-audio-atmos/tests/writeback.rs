//! 流式读取与写回：结果与整段读进内存后处理一致，写出的母版读回后再现聚类输出。

use std::fs;
use std::path::{Path, PathBuf};

use macin_atmos::{
    AdmBedBlock, AdmElement, AdmTiming, BedPatch, BedUpdate, Extent, Gain, MasterSpec,
    MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate, PcmBlock, Profile, TrackId,
};
use macincluster_audio_atmos::{
    Bed, BedChannel, Chunk, Error, LossPolicy, Master, Options, Source, Target, read_adm, read_damf,
};
use macincluster_audio_core::{
    ClusterConfig, ClusterPlan, Compensation, DiffuseRule, Energies, HeadroomPlan, Planning, Scene,
    Sharing, SoftTransition, Weighting, cluster_with_transition, headroom, plan,
    plan_with_transition,
};

const SAMPLE_RATE: u32 = 48_000;
const FRAMES: usize = 4_800;
const BLOCK: u64 = 240;
const OBJECTS: usize = 4;
const CHANNELS: usize = 10 + OBJECTS;

/// 测试用的临时目录，离开作用域时删除。
struct Workspace(PathBuf);

impl Workspace {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("writeback-{}-{name}", std::process::id()));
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

/// 各声道的样本；取值都能由 24 位整数精确表示。四个对象同相，预算 1 时求和超过满幅。
fn sample(channel: usize, frame: usize) -> f32 {
    let phase = u16::try_from(frame.checked_rem(48).unwrap_or(0)).expect("相位可表示");
    let wave = f32::from(phase) / 24.0 - 1.0;
    match channel {
        // L 与 LFE
        0 => 0.25 * wave,
        3 => 0.125 * wave,
        // 对象
        10..=13 => {
            let index = u16::try_from(channel.saturating_sub(9)).expect("对象序号可表示");
            0.125 * f32::from(index) * wave
        }
        _ => 0.0,
    }
}

/// 写出一份源母版：一个移动对象、三个静止对象、L 与 LFE 有声。
fn source_master(workspace: &Workspace) -> PathBuf {
    source_master_with(workspace, "source.wav", [None; 4], [0.0; 4], &[])
}

/// 同 [`source_master`]，对象带上给定的初始尺寸和 diffuse，并追加 `extra` 里的更新。
fn source_master_with(
    workspace: &Workspace,
    name: &str,
    extents: [Option<Extent>; 4],
    diffuses: [f64; 4],
    extra: &[ObjectUpdate],
) -> PathBuf {
    let positions = [
        [-0.75, 0.5, 0.0],
        [0.75, 0.5, 0.0],
        [0.0, -0.5, 0.5],
        [0.5, -1.0, 0.0],
    ];
    let objects = positions
        .iter()
        .zip(extents)
        .zip(diffuses)
        .enumerate()
        .map(|(index, ((position, extent), diffuse))| {
            let id = u64::try_from(index).expect("序号可表示").saturating_add(21);
            let mut spec = ObjectSpec::new(TrackId(id), format!("object {id}"));
            spec.initial.position = *position;
            spec.initial.extent = extent;
            spec.initial.diffuse = diffuse;
            spec
        })
        .collect();
    let spec = MasterSpec {
        sample_rate: SAMPLE_RATE,
        objects,
        ..MasterSpec::default()
    };
    let path = workspace.path(name);
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建母版");
    let mut updates = vec![ObjectUpdate {
        track: TrackId(21),
        sample: 1_200,
        ramp_samples: Some(2_400),
        patch: ObjectPatch {
            position: Some([0.75, -0.5, 0.25]),
            ..ObjectPatch::default()
        },
    }];
    updates.extend_from_slice(extra);
    updates.sort_by_key(|update| (update.track.0, update.sample));
    writer.schedule_updates(&updates).expect("应能提交更新");
    let pcm: Vec<f32> = (0..FRAMES)
        .flat_map(|frame| (0..CHANNELS).map(move |channel| sample(channel, frame)))
        .collect();
    writer
        .write_block(PcmBlock::F32Interleaved(&pcm), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能提交母版");
    path
}

fn options(bed: Bed) -> Options {
    Options {
        loss_policy: LossPolicy::Reject,
        bed,
    }
}

fn finish_constant(mut writer: MasterWriter, frame: &[f32], frames: usize) {
    writer
        .write_block(PcmBlock::F32Interleaved(&frame.repeat(frames)), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能提交母版");
}

fn adm_value(name: &str, text: &str) -> AdmElement {
    AdmElement {
        name: name.into(),
        text: text.into(),
        ..AdmElement::default()
    }
}

#[test]
fn adm_object_gain_and_mute_apply_to_initial_and_updated_block_gains() {
    let workspace = Workspace::new("object-layer-gain");
    let path = workspace.path("source.wav");
    let mut first = ObjectSpec::new(TrackId(1), "attenuated");
    first.adm.elements.push(adm_value("gain", "0.25"));
    first.initial.gain = Gain::Linear(0.5);
    let mut second = ObjectSpec::new(TrackId(2), "muted");
    second.adm.elements.push(adm_value("mute", "1"));
    let spec = MasterSpec {
        objects: vec![first, second],
        ..MasterSpec::default()
    };
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建母版");
    let changes = [1, 2].map(|id| ObjectUpdate {
        track: TrackId(id),
        sample: 1_200,
        ramp_samples: Some(480),
        patch: ObjectPatch {
            gain: Some(Gain::Linear(2.0)),
            ..ObjectPatch::default()
        },
    });
    writer.schedule_updates(&changes).expect("应能更新块增益");
    let mut frame = [0.0; 12];
    let [.., a, b] = &mut frame;
    (*a, *b) = (0.25, 0.25);
    finish_constant(writer, &frame, FRAMES);
    let source = Source::open(&path, options(Bed::Omit)).expect("应能打开母版");
    let master = read_adm(&path, options(Bed::Omit)).expect("应能读取");
    let [attenuated, muted] = master.scene.objects() else {
        panic!("应有两个对象")
    };
    for (i, pcm) in attenuated.pcm().iter().enumerate() {
        let t = i.saturating_sub(1_200).min(480) as f64 / 480.0;
        assert!((f64::from(*pcm) * attenuated.gain() - 0.25 * 0.25 * (0.5 + 1.5 * t)).abs() < 1e-7);
    }
    assert_eq!(muted.gain(), 0.0);
    assert_eq!(master.report.baked_gain, [attenuated.id()]);
    let target = Target {
        path: workspace.path("copy.wav"),
        profile: Profile::Standard,
    };
    let expected = cluster_and_write(
        &source,
        &master,
        config(2, Planning::PerBlock),
        std::slice::from_ref(&target),
    );
    let copy = read_adm(&target.path, options(Bed::Omit)).expect("应能读回");
    assert_reproduces(&copy.scene, &expected);
}

fn bed_change(
    channel: BedChannel,
    sample: u64,
    ramp_samples: Option<u64>,
    gain: Option<Gain>,
    active: Option<bool>,
) -> BedUpdate {
    BedUpdate {
        channel: channel as usize,
        sample,
        ramp_samples,
        patch: BedPatch {
            gain,
            active,
            ..BedPatch::default()
        },
    }
}

#[test]
fn adm_bed_levels_survive_silence_detection_clustering_and_bypass() {
    let workspace = Workspace::new("bed-gains");
    let path = workspace.path("source.wav");
    let mut spec = MasterSpec::default();
    spec.bed_adm.elements.push(adm_value("gain", "0.5"));
    let [left, right, _, lfe, surround, ..] = &mut spec.bed;
    left.gain = Gain::Silence;
    right.gain = Gain::Linear(4.0);
    lfe.gain = Gain::Linear(0.25);
    surround.gain = Gain::Silence;
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建母版");
    writer
        .schedule_bed_updates(&[bed_change(
            BedChannel::Lss,
            2_400,
            Some(0),
            Some(Gain::Linear(1.0)),
            None,
        )])
        .expect("应能写入床声道更新");
    finish_constant(
        writer,
        &[0.25, 0.75, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
        FRAMES,
    );
    let master = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    assert_eq!(master.report.bed, [BedChannel::R, BedChannel::Lss]);
    assert!(master.report.silent_bed.contains(&BedChannel::L));
    let [right, surround] = master.scene.objects() else {
        panic!("应有两个有声床声道")
    };
    assert_eq!(right.gain(), 2.0);
    assert!(right.pcm().iter().all(|x| *x == 0.75));
    assert_eq!(surround.gain(), 1.0);
    assert!(
        surround
            .pcm()
            .iter()
            .enumerate()
            .all(|(i, x)| *x == if i < 2_400 { 0.0 } else { 0.125 })
    );

    for bed in [Bed::StaticObjects, Bed::Omit] {
        let source = Source::open(&path, options(bed)).expect("应能打开");
        let input = read_adm(&path, options(bed)).expect("应能读取");
        let target = Target {
            path: workspace.path(&format!("{bed:?}.wav")),
            profile: Profile::Standard,
        };
        let expected = cluster_and_write(
            &source,
            &input,
            config(2, Planning::PerBlock),
            std::slice::from_ref(&target),
        );
        let copy = Source::open(&target.path, options(Bed::StaticObjects)).expect("应能读回");
        let [left_out, right_out, _, lfe_out, ..] = &copy.spec().bed;
        assert_eq!(lfe_out.gain.linear(), 0.125);
        if bed == Bed::Omit {
            assert_eq!(left_out.gain.linear(), 0.0);
            assert_eq!(right_out.gain.linear(), 2.0);
            let mut audio = copy.audio().expect("应能打开音频");
            let mut chunk = Chunk::default();
            audio.read(64, &mut chunk).expect("应能读音频");
            assert_eq!(chunk.bed(BedChannel::L), [0.25; 64]);
            assert_eq!(chunk.bed(BedChannel::R), [0.75; 64]);
        }
        let copy = copy.into_master().expect("应能读回音频");
        assert_eq!(copy.lfe, master.lfe);
        let wanted = if bed == Bed::Omit {
            &master.scene
        } else {
            &expected
        };
        assert_reproduces(&copy.scene, wanted);
    }
}

#[test]
fn adm_bed_gain_obeys_object_window_gaps_and_overlap_policy() {
    let workspace = Workspace::new("bed-window");
    for (name, next) in [("gap", 360), ("overlap", 180)] {
        let block = |start, duration, gain| AdmBedBlock {
            channel: BedChannel::L as usize,
            timing: AdmTiming {
                start: Some(start),
                duration,
            },
            labels: vec!["RC_L".into()],
            geometry: Default::default(),
            gain: Some(Gain::Linear(gain)),
            importance: None,
            head_tracking: Default::default(),
            headphone_virtualise: None,
        };
        let mut spec = MasterSpec {
            bed_timing: Some(AdmTiming {
                start: Some(120),
                duration: Some(960),
            }),
            ..MasterSpec::default()
        };
        let [first, ..] = &mut spec.bed_blocks;
        *first = Some(block(60, Some(240), 0.5));
        let path = workspace.path(&format!("{name}.wav"));
        let mut writer = MasterWriter::create(&path, spec).expect("应能创建 ADM");
        writer
            .schedule_adm_bed_blocks(&[block(next, None, 1.0)])
            .expect("应能提交原生床块");
        finish_constant(
            writer,
            &[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            FRAMES,
        );
        let strict = options(Bed::StaticObjects);
        let master = if name == "overlap" {
            assert!(matches!(
                read_adm(&path, strict),
                Err(Error::OverlappingBedBlocks {
                    channel: BedChannel::L,
                    sample: 300
                })
            ));
            let master = read_adm(
                &path,
                Options {
                    loss_policy: LossPolicy::Allow,
                    ..strict
                },
            )
            .expect("允许损失时应能读取");
            assert!(
                master
                    .report
                    .diagnostics
                    .iter()
                    .any(|d| d.field == "bed_timing" && d.sample == Some(300))
            );
            master
        } else {
            read_adm(&path, strict).expect("有间隙的块应能读取")
        };
        let [left] = master.scene.objects() else {
            panic!("应有 L 床声道")
        };
        for (frame, value) in (0_u64..).zip(left.pcm()) {
            let expected = if (120 + next..1080).contains(&frame) {
                0.25
            } else if (180..420).contains(&frame) {
                0.125
            } else {
                0.0
            };
            assert_eq!(*value, expected, "{name} frame={frame}");
        }
    }
}

#[test]
fn damf_bed_gain_ramp_continues_while_inactive_and_survives_bypass() {
    let workspace = Workspace::new("damf-bed-ramp");
    let dir = workspace.path("source");
    let mut spec = MasterSpec {
        profile: Profile::DamfHome,
        ..Default::default()
    };
    let [left, ..] = &mut spec.bed;
    left.gain = Gain::Silence;
    let manifest = format!("{}.atmos", spec.stem);
    let mut writer = MasterWriter::create(&dir, spec).expect("应能创建 DAMF");
    writer
        .schedule_bed_updates(&[
            bed_change(
                BedChannel::L,
                65_640,
                Some(480),
                Some(Gain::Linear(1.0)),
                None,
            ),
            bed_change(BedChannel::L, 65_760, None, None, Some(false)),
            bed_change(BedChannel::L, 66_000, None, None, Some(true)),
        ])
        .expect("应能提交增益与激活事件");
    // 第一个 65,536 帧的读取片段全程静音，第二个片段才有有效信号。
    finish_constant(
        writer,
        &[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        67_200,
    );
    let path = dir.join(&manifest);
    let master = read_damf(&path, options(Bed::StaticObjects)).expect("应能读取");
    let [left] = master.scene.objects() else {
        panic!("应有 L 床声道")
    };
    assert_eq!(master.report.baked_gain, [left.id()]);
    for (frame, value) in left.pcm().iter().enumerate() {
        let gain = if (65_760..66_000).contains(&frame) {
            0.0
        } else {
            frame.saturating_sub(65_640).min(480) as f64 / 480.0
        };
        assert_eq!(*value, (0.25 * gain) as f32, "frame={frame}");
    }
    let full = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    assert_eq!(
        stream(&full, 237).first().map(Vec::as_slice),
        Some(left.pcm())
    );
    let source = Source::open(&path, options(Bed::Omit)).expect("应能打开");
    let (plan, fitted) = pass_through_plans(&source);
    let target = Target {
        path: workspace.path("copy"),
        profile: Profile::DamfHome,
    };
    source
        .write(&plan, &fitted, std::slice::from_ref(&target))
        .expect("应能旁路写回 DAMF");
    let copy =
        read_damf(target.path.join(&manifest), options(Bed::StaticObjects)).expect("应能读回");
    assert_eq!(copy.scene, master.scene);
    let adm = Target {
        path: workspace.path("loss.wav"),
        profile: Profile::Standard,
    };
    assert!(matches!(
        source.write(&plan, &fitted, std::slice::from_ref(&adm)),
        Err(Error::Format(_))
    ));
    assert!(!adm.path.exists());
}

fn config(budget: usize, planning: Planning) -> ClusterConfig {
    ClusterConfig {
        budget,
        block_frames: BLOCK,
        crossfade_frames: 24,
        planning,
        diffuse: macincluster_audio_core::DiffuseRule::Zero,
    }
}

/// 有效信号 `pcm × gain`。
fn effective(scene: &Scene) -> Vec<Vec<f64>> {
    scene
        .objects()
        .iter()
        .map(|object| {
            object
                .pcm()
                .iter()
                .map(|sample| f64::from(*sample) * object.gain())
                .collect()
        })
        .collect()
}

/// 读出一个母版的全部场景声道，片段长度为 `frames`。
fn stream(source: &Source, frames: usize) -> Vec<Vec<f32>> {
    let mut channels = vec![Vec::new(); source.info().objects().len()];
    let mut audio = source.audio().expect("应能读取音频");
    let mut chunk = Chunk::default();
    while audio.read(frames, &mut chunk).expect("读取应成功") > 0 {
        for (channel, part) in channels.iter_mut().zip(chunk.scene()) {
            channel.extend_from_slice(part);
        }
    }
    channels
}

#[test]
fn streaming_source_matches_reading_into_memory() {
    let workspace = Workspace::new("stream");
    let path = source_master(&workspace);
    for bed in [Bed::StaticObjects, Bed::Omit] {
        let master = read_adm(&path, options(bed)).expect("应能读取");
        let source = Source::open(&path, options(bed)).expect("应能打开");
        assert_eq!(*source.info(), master.scene.info());
        assert_eq!(*source.report(), master.report);
        for frames in [1_000, 4_800, 70_000] {
            let streamed = stream(&source, frames);
            let expected: Vec<Vec<f32>> = master
                .scene
                .objects()
                .iter()
                .map(|object| object.pcm().to_vec())
                .collect();
            assert_eq!(streamed, expected, "frames={frames}");
        }
        assert_eq!(
            source.energies(BLOCK).expect("能量应可计算"),
            Energies::of(&master.scene, BLOCK).expect("能量应可计算")
        );
    }
}

/// 流式聚类并写回到 `targets`，同时返回整段内存处理得到的净空后场景作为参照。
fn cluster_and_write(
    source: &Source,
    master: &Master,
    config: ClusterConfig,
    targets: &[Target],
) -> Scene {
    cluster_and_write_timed(source, master, config, SoftTransition::Block, targets)
}

fn cluster_and_write_timed(
    source: &Source,
    master: &Master,
    config: ClusterConfig,
    timing: SoftTransition,
    targets: &[Target],
) -> Scene {
    let energies = source.energies(BLOCK).expect("能量应可计算");
    let planned =
        plan_with_transition(source.info(), &energies, config, timing).expect("规划应成功");
    let peaks = source.peaks(&planned).expect("峰值应可计算");
    let fitted = headroom::prepare(planned.output(), &peaks, 1.0, Compensation::Unbounded)
        .expect("净空处理应成功");
    let reports = source
        .write(&planned, &fitted, targets)
        .expect("写回应成功");
    assert_eq!(reports.len(), targets.len());

    let whole = cluster_with_transition(&master.scene, config, Weighting::Energy, timing)
        .expect("聚类应成功");
    assert_eq!(*planned.output(), whole.scene.info());
    assert_eq!(*planned.membership(), whole.membership);
    let reference = headroom::fit(&whole.scene, 1.0, Compensation::Unbounded).expect("净空应成功");
    assert_eq!(*fitted.scene(), reference.scene.info());
    assert_eq!(fitted.objects(), reference.objects.as_slice());
    reference.scene
}

#[test]
fn cross_room_handoff_roundtrips_in_adm_logic_and_damf() {
    let workspace = Workspace::new("handoff");
    let path = workspace.path("handoff-input.wav");
    let objects = [(1, -1.0, 0.25), (2, 1.0, 0.75), (3, 0.0, 0.5)].map(|(id, x, size)| {
        let mut object = ObjectSpec::new(TrackId(id), format!("source {id}"));
        object.initial.position = [x, 0.5, 0.0];
        object.initial.extent = Some(Extent::Uniform(size));
        object.initial.diffuse = size;
        object
    });
    let mut writer = MasterWriter::create(
        &path,
        MasterSpec {
            objects: objects.to_vec(),
            ..MasterSpec::default()
        },
    )
    .expect("创建母版");
    for (left, right) in [(0.5, 0.005), (0.005, 0.5)] {
        let mut frame = [0.0; 13];
        let [.., a, b, c] = &mut frame;
        (*a, *b, *c) = (left, right, 0.875);
        writer
            .write_block(PcmBlock::F32Interleaved(&frame.repeat(FRAMES / 2)), &[])
            .expect("写入采样");
    }
    writer.finish().expect("结束母版");
    let source = Source::open(&path, options(Bed::Omit)).expect("打开母版");
    let master = read_adm(&path, options(Bed::Omit)).expect("读取母版");
    let config = config(
        2,
        Planning::GlobalPanned {
            switch_penalty: 0.0,
            iterations: 16,
            sharing: Sharing::Distance {
                neighbours: 1,
                rolloff: 2.0,
                law: 1.0,
            },
        },
    );
    for diffuse in [
        DiffuseRule::Zero,
        DiffuseRule::Blend,
        DiffuseRule::NativeBases,
    ] {
        let mut targets: Vec<_> = [Profile::Standard, Profile::Logic]
            .into_iter()
            .map(|profile| Target {
                path: workspace.path(&format!("{profile:?}-{diffuse:?}.wav")),
                profile,
            })
            .collect();
        if diffuse == DiffuseRule::Zero {
            targets.push(Target {
                path: workspace.path("damf"),
                profile: Profile::DamfHome,
            });
        }
        let planning = match (diffuse, config.planning) {
            (
                DiffuseRule::NativeBases,
                Planning::GlobalPanned {
                    switch_penalty,
                    iterations,
                    sharing,
                },
            ) => Planning::HybridPanned {
                switch_penalty,
                iterations,
                sharing,
                bases: 1,
            },
            _ => config.planning,
        };
        let expected = cluster_and_write_timed(
            &source,
            &master,
            ClusterConfig {
                planning,
                diffuse,
                ..config
            },
            SoftTransition::Handoff {
                frames: 24,
                min_distance: 0.3,
            },
            &targets,
        );
        let moved = expected
            .objects()
            .iter()
            .find(|o| o.position().at(2399).distance(o.position().at(2400)) > 1.0)
            .expect("在 2400 发生实际跨房交接");
        for target in targets {
            let result = if target.profile == Profile::DamfHome {
                read_damf(
                    target
                        .path
                        .join(format!("{}.atmos", MasterSpec::default().stem)),
                    options(Bed::Omit),
                )
            } else {
                read_adm(&target.path, options(Bed::Omit))
            }
            .expect("读回交接");
            assert_reproduces(&result.scene, &expected);
            let index = expected
                .objects()
                .iter()
                .position(|o| o.id() == moved.id())
                .expect("槽位存在");
            let copy = result.scene.objects().get(index).expect("槽位已写回");
            for sample in [2399, 2400, 2401] {
                assert!(
                    copy.position()
                        .at(sample)
                        .distance(moved.position().at(sample))
                        < 1e-9
                );
                assert!(
                    (copy.extent().at(sample).x() - moved.extent().at(sample).x()).abs() < 1e-9
                );
                assert!(
                    (copy.diffuse().at(sample).value() - moved.diffuse().at(sample).value()).abs()
                        < 1e-9
                );
            }
        }
    }
}

/// 读回的场景再现参照场景：对象数、位置、尺寸、diffuse 与有效信号一致，有效信号只差 24 位量化。
fn assert_reproduces(read_back: &Scene, reference: &Scene) {
    assert_eq!(read_back.frames(), reference.frames());
    assert_eq!(read_back.objects().len(), reference.objects().len());
    for ((written, expected), (written_signal, expected_signal)) in read_back
        .objects()
        .iter()
        .zip(reference.objects())
        .zip(effective(read_back).iter().zip(&effective(reference)))
    {
        let tolerance = expected.gain().max(1.0) * 1e-6;
        for (index, (actual, wanted)) in written_signal.iter().zip(expected_signal).enumerate() {
            assert!(
                (actual - wanted).abs() <= tolerance,
                "sample={index} actual={actual} expected={wanted}"
            );
        }
        for sample in (0..FRAMES).step_by(60) {
            let sample = u64::try_from(sample).expect("位置可表示");
            let (actual, wanted) = (
                written.position().position_at(sample),
                expected.position().position_at(sample),
            );
            assert!(actual.distance(wanted) < 1e-9, "sample={sample}");
            let (actual, wanted) = (written.extent().at(sample), expected.extent().at(sample));
            let gap = [
                actual.x() - wanted.x(),
                actual.y() - wanted.y(),
                actual.z() - wanted.z(),
            ];
            assert!(
                gap.iter().all(|value| value.abs() < 1e-9),
                "sample={sample} actual={actual:?} expected={wanted:?}"
            );
            let (actual, wanted) = (written.diffuse().at(sample), expected.diffuse().at(sample));
            assert!(
                (actual.value() - wanted.value()).abs() < 1e-9,
                "sample={sample} diffuse actual={actual:?} expected={wanted:?}"
            );
        }
    }
}

#[test]
fn written_masters_reproduce_the_clustered_output() {
    let workspace = Workspace::new("write");
    let path = source_master(&workspace);
    let source = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    let master = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    assert_eq!(source.report().bed, [BedChannel::L]);

    for (case, config) in [
        ("per-block", config(1, Planning::PerBlock)),
        (
            "global",
            config(
                2,
                Planning::Global {
                    switch_penalty: 2.0,
                    iterations: 16,
                },
            ),
        ),
    ] {
        let adm = workspace.path(&format!("{case}.wav"));
        let damf = workspace.path(&format!("{case}-damf"));
        let targets = [
            Target {
                path: adm.clone(),
                profile: Profile::Standard,
            },
            Target {
                path: damf.clone(),
                profile: Profile::DamfHome,
            },
        ];
        let reference = cluster_and_write(&source, &master, config, &targets);
        if case == "per-block" {
            // 预算 1 时四个对象与 L 同相求和，超过满幅，必须由增益补回。
            let gain = reference
                .objects()
                .first()
                .map_or(0.0, |object| object.gain());
            assert!(gain > 1.0, "gain={gain}");
        }
        let manifest = damf.join(format!("{}.atmos", MasterSpec::default().stem));
        for read_back in [
            read_adm(&adm, options(Bed::StaticObjects)).expect("应能读回 ADM"),
            read_damf(&manifest, options(Bed::StaticObjects)).expect("应能读回 DAMF"),
        ] {
            // 全带床声道已经并入对象，床里只剩 LFE。
            assert!(read_back.report.bed.is_empty(), "case={case}");
            assert_eq!(read_back.lfe, master.lfe);
            assert_reproduces(&read_back.scene, &reference);
        }
    }
}

#[test]
fn omitted_bed_is_written_back_unchanged() {
    let workspace = Workspace::new("omit");
    let path = source_master(&workspace);
    let source = Source::open(&path, options(Bed::Omit)).expect("应能打开");
    let master = read_adm(&path, options(Bed::Omit)).expect("应能读取");
    let output = workspace.path("omit.wav");
    let targets = [Target {
        path: output.clone(),
        profile: Profile::Standard,
    }];
    let reference = cluster_and_write(&source, &master, config(2, Planning::PerBlock), &targets);

    let objects = read_adm(&output, options(Bed::Omit)).expect("应能读回");
    assert_reproduces(&objects.scene, &reference);
    assert_eq!(objects.lfe, master.lfe);
    // 带床声道读回：L 原样保留，位置固定在床声道坐标。
    let with_bed = read_adm(&output, options(Bed::StaticObjects)).expect("应能读回");
    assert_eq!(with_bed.report.bed, [BedChannel::L]);
    let left = with_bed
        .scene
        .objects()
        .iter()
        .find(|object| object.id() == BedChannel::L.object_id())
        .expect("应有 L 床声道");
    let original = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    let expected = original
        .scene
        .objects()
        .iter()
        .find(|object| object.id() == BedChannel::L.object_id())
        .expect("源母版应有 L 床声道");
    assert_eq!(left.pcm(), expected.pcm());
}

#[test]
fn pass_through_keeps_every_source_as_an_object() {
    let workspace = Workspace::new("pass");
    let path = source_master(&workspace);
    let source = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    let master = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    let output = workspace.path("pass.wav");
    let targets = [Target {
        path: output.clone(),
        profile: Profile::Standard,
    }];
    // 4 个对象加 L 共 5 路，预算 8 时原样通过。
    let reference = cluster_and_write(&source, &master, config(8, Planning::PerBlock), &targets);
    assert_eq!(reference.objects().len(), 5);
    let read_back = read_adm(&output, options(Bed::StaticObjects)).expect("应能读回");
    assert_reproduces(&read_back.scene, &reference);
}

#[test]
fn existing_output_is_not_overwritten() {
    let workspace = Workspace::new("exists");
    let path = source_master(&workspace);
    let source = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    let energies = source.energies(BLOCK).expect("能量应可计算");
    let planned =
        plan(source.info(), &energies, config(2, Planning::PerBlock)).expect("规划应成功");
    let fitted = headroom::prepare(
        planned.output(),
        &source.peaks(&planned).expect("峰值应可计算"),
        1.0,
        Compensation::Unbounded,
    )
    .expect("净空处理应成功");
    let targets = [Target {
        path: path.clone(),
        profile: Profile::Standard,
    }];
    assert!(matches!(
        source.write(&planned, &fitted, &targets),
        Err(macincluster_audio_atmos::Error::Format(_))
    ));
    // 源文件仍然可读，内容没有被改动。
    assert!(read_adm(&path, options(Bed::StaticObjects)).is_ok());
}

fn position_update(sample: u64, ramp_samples: u64, x: f64) -> ObjectUpdate {
    ObjectUpdate {
        track: TrackId(21),
        sample,
        ramp_samples: Some(ramp_samples),
        patch: ObjectPatch {
            position: Some([x, 0.0, 0.0]),
            ..ObjectPatch::default()
        },
    }
}

/// DAMF 能保存首采样过渡和同点跳变，作为写回能力检查的输入。
fn position_source(workspace: &Workspace, updates: &[ObjectUpdate]) -> PathBuf {
    let spec = MasterSpec {
        profile: Profile::DamfHome,
        objects: vec![ObjectSpec::new(TrackId(21), "position timeline")],
        ..MasterSpec::default()
    };
    let stem = spec.stem.clone();
    let path = workspace.path("source-damf");
    let mut writer = MasterWriter::create(&path, spec).expect("应能创建 DAMF");
    writer.schedule_updates(updates).expect("更新合法");
    let pcm: Vec<f32> = (0..FRAMES)
        .flat_map(|frame| (0..11).map(move |channel| sample(channel, frame)))
        .collect();
    writer
        .write_block(PcmBlock::F32Interleaved(&pcm), &[])
        .expect("应能写入音频");
    writer.finish().expect("应能完成输入母版");
    path.join(format!("{stem}.atmos"))
}

fn pass_through_plans(source: &Source) -> (ClusterPlan, HeadroomPlan) {
    let energies = source.energies(BLOCK).expect("能量应可计算");
    let planned = plan(source.info(), &energies, config(1, Planning::PerBlock)).expect("应可规划");
    let peaks = source.peaks(&planned).expect("应可求峰值");
    let fitted = headroom::prepare(planned.output(), &peaks, 1.0, Compensation::Unbounded)
        .expect("应可准备净空处理");
    (planned, fitted)
}

#[test]
fn adm_rejects_lost_ramp_origins_before_creating_any_target_and_damf_preserves_them() {
    let final_sample = u64::try_from(FRAMES).expect("帧数可表示").saturating_sub(1);
    let cases = [
        ("initial-ramp", vec![position_update(0, 480, 1.0)], 0),
        (
            "initial-jump-ramp",
            vec![position_update(0, 0, -0.5), position_update(0, 480, 0.5)],
            0,
        ),
        (
            "jump-ramp",
            vec![
                position_update(480, 0, -0.5),
                position_update(480, 480, 0.5),
            ],
            480,
        ),
        (
            "last-sample",
            vec![
                position_update(final_sample, 0, -0.5),
                position_update(final_sample, 480, 0.5),
            ],
            final_sample,
        ),
    ];
    for (name, updates, sample) in cases {
        let workspace = Workspace::new(name);
        let path = position_source(&workspace, &updates);
        let source = Source::open_damf(&path, options(Bed::Omit)).expect("应能打开输入");
        let original = read_damf(&path, options(Bed::Omit)).expect("应能读取输入");
        let (planned, fitted) = pass_through_plans(&source);
        let id = planned
            .output()
            .objects()
            .first()
            .expect("应有输出对象")
            .id();
        for profile in [Profile::Standard, Profile::Logic] {
            // 可写的 DAMF 放在前面，后面的 ADM 不支持时也不能留下任何输出。
            let targets = [
                Target {
                    path: workspace.path("not-created-damf"),
                    profile: Profile::DamfHome,
                },
                Target {
                    path: workspace.path("not-created.wav"),
                    profile,
                },
            ];
            let result = source.write(&planned, &fitted, &targets);
            assert!(
                matches!(
                    result,
                    Err(Error::UnsupportedAdmPositionRamp { object, sample: actual }) if object == id && actual == sample
                ),
                "case={name} profile={profile:?} result={result:?}"
            );
            assert!(targets.iter().all(|target| !target.path.exists()));
            assert_eq!(fs::read_dir(&workspace.0).expect("目录可读").count(), 1);
        }
        let targets = [
            Target {
                path: workspace.path("home"),
                profile: Profile::DamfHome,
            },
            Target {
                path: workspace.path("three-dof"),
                profile: Profile::DamfThreeDof,
            },
        ];
        source
            .write(&planned, &fitted, &targets)
            .expect("两种 DAMF 都应保留时间线");
        for target in targets {
            let path = target
                .path
                .join(format!("{}.atmos", MasterSpec::default().stem));
            let written = read_damf(path, options(Bed::Omit)).expect("应能读回 DAMF");
            assert_reproduces(&written.scene, &original.scene);
            let actual = written.scene.objects().first().expect("应有对象");
            let expected = original.scene.objects().first().expect("应有对象");
            for sample in 0..source.info().frames() {
                assert!(
                    actual
                        .position()
                        .position_at(sample)
                        .distance(expected.position().position_at(sample))
                        < 1e-9,
                    "case={name} profile={:?} sample={sample}",
                    target.profile
                );
            }
        }
    }
}

#[test]
fn adm_keeps_representable_same_sample_and_interrupted_updates() {
    let cases = [
        ("constant-initial-ramp", vec![position_update(0, 480, 0.0)]),
        (
            "initial-ramp-overridden-by-jump",
            vec![position_update(0, 480, 1.0), position_update(0, 0, -0.5)],
        ),
        (
            "no-op-jump-ramp",
            vec![position_update(480, 0, 0.0), position_update(480, 480, 1.0)],
        ),
        (
            "jump-constant-ramp",
            vec![
                position_update(480, 0, -0.5),
                position_update(480, 480, -0.5),
            ],
        ),
        (
            "ramp-overridden-by-jump",
            vec![
                position_update(480, 0, -0.5),
                position_update(480, 480, 0.5),
                position_update(480, 0, 0.25),
            ],
        ),
        (
            "continuous-interruption",
            vec![
                position_update(100, 800, 1.0),
                position_update(500, 0, 0.5),
                position_update(500, 480, -1.0),
            ],
        ),
    ];
    for (name, updates) in cases {
        let workspace = Workspace::new(name);
        let path = position_source(&workspace, &updates);
        let source = Source::open_damf(&path, options(Bed::Omit)).expect("应能打开输入");
        let original = read_damf(&path, options(Bed::Omit)).expect("应能读取输入");
        let (planned, fitted) = pass_through_plans(&source);
        for profile in [Profile::Standard, Profile::Logic] {
            let output = workspace.path(&format!("{profile:?}.wav"));
            source
                .write(
                    &planned,
                    &fitted,
                    &[Target {
                        path: output.clone(),
                        profile,
                    }],
                )
                .expect("可保留起点的时间线应可写入 ADM");
            let written = read_adm(output, options(Bed::Omit)).expect("应能读回 ADM");
            assert_reproduces(&written.scene, &original.scene);
        }
    }
}

fn extent_update(sample: u64, ramp_samples: u64, extent: Option<Extent>) -> ObjectUpdate {
    ObjectUpdate {
        track: TrackId(21),
        sample,
        ramp_samples: Some(ramp_samples),
        patch: ObjectPatch {
            extent: Some(extent),
            ..ObjectPatch::default()
        },
    }
}

#[test]
fn pass_through_writes_extent_back_in_every_profile() {
    let updates = [
        extent_update(0, 0, Some(Extent::Uniform(0.25))),
        extent_update(480, 960, Some(Extent::Cartesian([0.75, 0.5, 0.25]))),
        // 尺寸正在过渡时开始的位置过渡：两者在块起点都连续，ADM 也能写出。
        position_update(960, 960, 0.5),
        extent_update(2_400, 0, None),
        extent_update(3_600, 480, Some(Extent::Uniform(1.0))),
    ];
    let workspace = Workspace::new("extent");
    let path = position_source(&workspace, &updates);
    let source = Source::open_damf(&path, options(Bed::Omit)).expect("应能打开输入");
    let original = read_damf(&path, options(Bed::Omit)).expect("应能读取输入");
    let object = original.scene.objects().first().expect("应有对象");
    assert_eq!(original.report.sized, [object.id()]);
    let timeline = object.extent();
    assert_eq!(timeline.at(0).y(), 0.25);
    assert_eq!(timeline.at(1_200).x(), 0.625);
    assert!(timeline.at(3_000).is_point());

    let (planned, fitted) = pass_through_plans(&source);
    assert_eq!(*fitted.scene(), source.info().clone());
    let targets: Vec<Target> = [
        Profile::Standard,
        Profile::Logic,
        Profile::DamfHome,
        Profile::DamfThreeDof,
    ]
    .into_iter()
    .map(|profile| Target {
        path: workspace.path(&format!("{profile:?}")),
        profile,
    })
    .collect();
    source
        .write(&planned, &fitted, &targets)
        .expect("可表示的尺寸时间线应可写入全部格式");
    for target in targets {
        let written = if target.profile.is_adm() {
            read_adm(&target.path, options(Bed::Omit))
        } else {
            let stem = MasterSpec::default().stem;
            read_damf(
                target.path.join(format!("{stem}.atmos")),
                options(Bed::Omit),
            )
        }
        .expect("应能读回");
        assert_reproduces(&written.scene, &original.scene);
        assert_eq!(written.report.sized.len(), 1, "{:?}", target.profile);
    }
}

#[test]
fn extent_ramps_to_point_survive_block_boundaries_in_every_profile() {
    let cases = [
        (
            "position-event",
            vec![
                extent_update(480, 960, None),
                position_update(960, 960, 0.5),
            ],
        ),
        (
            "position-ramp-end",
            vec![
                position_update(100, 860, 0.5),
                extent_update(480, 960, None),
            ],
        ),
        (
            "scene-end",
            // 片尾早于过渡终点，末采样尺寸仍须大于零。
            vec![extent_update(480, 8_640, None)],
        ),
    ];
    for (name, later) in cases {
        let workspace = Workspace::new(&format!("point-ramp-{name}"));
        let mut updates = vec![extent_update(0, 0, Some(Extent::Uniform(1.0)))];
        updates.extend(later);
        let path = position_source(&workspace, &updates);
        let source = Source::open_damf(&path, options(Bed::Omit)).expect("应能打开输入");
        let original = read_damf(&path, options(Bed::Omit)).expect("应能读取输入");
        let (planned, fitted) = pass_through_plans(&source);
        let targets: Vec<Target> = [
            Profile::Standard,
            Profile::Logic,
            Profile::DamfHome,
            Profile::DamfThreeDof,
        ]
        .into_iter()
        .map(|profile| Target {
            path: workspace.path(&format!("{profile:?}")),
            profile,
        })
        .collect();
        source
            .write(&planned, &fitted, &targets)
            .expect("到点声源的连续过渡应可写回");
        for target in targets {
            let written = if target.profile.is_adm() {
                read_adm(&target.path, options(Bed::Omit))
            } else {
                read_damf(
                    target
                        .path
                        .join(format!("{}.atmos", MasterSpec::default().stem)),
                    options(Bed::Omit),
                )
            }
            .expect("应能读回");
            assert_reproduces(&written.scene, &original.scene);
            let actual = written.scene.objects().first().expect("应有对象").extent();
            let expected = original.scene.objects().first().expect("应有对象").extent();
            for sample in 0..source.info().frames() {
                let gap = actual.at(sample).x() - expected.at(sample).x();
                assert!(
                    gap.abs() < 1e-9,
                    "case={name} profile={:?} sample={sample} actual={:?} expected={:?}",
                    target.profile,
                    actual.at(sample),
                    expected.at(sample),
                );
            }
        }
    }
}

#[test]
fn adm_rejects_extent_changes_it_cannot_represent_and_damf_preserves_them() {
    let cases = [
        (
            "initial-extent-ramp",
            vec![extent_update(0, 480, Some(Extent::Uniform(0.5)))],
            0,
            false,
        ),
        (
            "extent-jump-during-position-ramp",
            vec![
                position_update(100, 800, 1.0),
                extent_update(500, 0, Some(Extent::Uniform(0.5))),
            ],
            500,
            false,
        ),
        (
            "extent-jump-then-ramp",
            vec![
                extent_update(480, 0, Some(Extent::Uniform(0.25))),
                extent_update(480, 480, Some(Extent::Uniform(0.75))),
            ],
            480,
            false,
        ),
        (
            "position-jump-during-extent-ramp",
            vec![
                extent_update(100, 800, Some(Extent::Uniform(1.0))),
                position_update(500, 0, 0.5),
            ],
            500,
            true,
        ),
    ];
    for (name, updates, sample, position_lost) in cases {
        let workspace = Workspace::new(name);
        let path = position_source(&workspace, &updates);
        let source = Source::open_damf(&path, options(Bed::Omit)).expect("应能打开输入");
        let original = read_damf(&path, options(Bed::Omit)).expect("应能读取输入");
        let (planned, fitted) = pass_through_plans(&source);
        let id = planned
            .output()
            .objects()
            .first()
            .expect("应有输出对象")
            .id();
        for profile in [Profile::Standard, Profile::Logic] {
            let targets = [
                Target {
                    path: workspace.path("not-created-damf"),
                    profile: Profile::DamfHome,
                },
                Target {
                    path: workspace.path("not-created.wav"),
                    profile,
                },
            ];
            let result = source.write(&planned, &fitted, &targets);
            let rejected = match result {
                Err(Error::UnsupportedAdmPositionRamp { object, sample: at }) => {
                    position_lost && object == id && at == sample
                }
                Err(Error::UnsupportedAdmExtentRamp { object, sample: at }) => {
                    !position_lost && object == id && at == sample
                }
                _ => false,
            };
            assert!(
                rejected,
                "case={name} profile={profile:?} result={result:?}"
            );
            assert!(targets.iter().all(|target| !target.path.exists()));
        }
        let target = Target {
            path: workspace.path("home"),
            profile: Profile::DamfHome,
        };
        source
            .write(&planned, &fitted, std::slice::from_ref(&target))
            .expect("DAMF 应保留时间线");
        let stem = MasterSpec::default().stem;
        let written = read_damf(
            target.path.join(format!("{stem}.atmos")),
            options(Bed::Omit),
        )
        .expect("应能读回 DAMF");
        assert_reproduces(&written.scene, &original.scene);
    }
}

#[test]
fn clustered_outputs_carry_blended_extents_in_every_profile() {
    let workspace = Workspace::new("clustered-extent");
    let ramp = ObjectUpdate {
        track: TrackId(23),
        sample: 2_000,
        ramp_samples: Some(1_000),
        patch: ObjectPatch {
            extent: Some(Some(Extent::Uniform(1.0))),
            ..ObjectPatch::default()
        },
    };
    let path = source_master_with(
        &workspace,
        "sized.wav",
        [
            Some(Extent::Uniform(0.25)),
            Some(Extent::Uniform(0.75)),
            None,
            Some(Extent::Cartesian([0.5, 0.25, 0.0])),
        ],
        [0.0; 4],
        &[ramp],
    );
    let source = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    let master = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    assert_eq!(master.report.sized.len(), 4);
    for (case, config) in [
        ("per-block", config(1, Planning::PerBlock)),
        (
            "global",
            config(
                2,
                Planning::Global {
                    switch_penalty: 2.0,
                    iterations: 16,
                },
            ),
        ),
    ] {
        let targets: Vec<Target> = [
            Profile::Standard,
            Profile::Logic,
            Profile::DamfHome,
            Profile::DamfThreeDof,
        ]
        .into_iter()
        .map(|profile| Target {
            path: workspace.path(&format!("{case}-{profile:?}")),
            profile,
        })
        .collect();
        // 聚类输出的尺寸事件与位置事件对齐在块中点或恢复发声的块起点，ADM 也能写出。
        let reference = cluster_and_write(&source, &master, config, &targets);
        assert!(
            reference
                .objects()
                .iter()
                .any(|object| !object.extent().at(0).is_point()),
            "case={case}"
        );
        for target in targets {
            let read_back = if target.profile.is_adm() {
                read_adm(&target.path, options(Bed::StaticObjects))
            } else {
                let stem = MasterSpec::default().stem;
                read_damf(
                    target.path.join(format!("{stem}.atmos")),
                    options(Bed::StaticObjects),
                )
            }
            .expect("应能读回");
            assert_reproduces(&read_back.scene, &reference);
        }
    }
}

#[test]
fn diffuse_is_written_back_to_adm_and_rejected_by_damf() {
    let blend = |config: ClusterConfig| ClusterConfig {
        diffuse: DiffuseRule::Blend,
        ..config
    };
    let global = config(
        2,
        Planning::Global {
            switch_penalty: 2.0,
            iterations: 16,
        },
    );
    let workspace = Workspace::new("diffuse");
    let ramp = ObjectUpdate {
        track: TrackId(22),
        sample: 2_000,
        ramp_samples: Some(1_000),
        patch: ObjectPatch {
            diffuse: Some(0.25),
            ..ObjectPatch::default()
        },
    };
    let path = source_master_with(
        &workspace,
        "diffuse.wav",
        [Some(Extent::Uniform(0.5)), None, None, None],
        [1.0, 0.5, 0.0, 0.0],
        &[ramp],
    );
    let source = Source::open(&path, options(Bed::StaticObjects)).expect("应能打开");
    let master = read_adm(&path, options(Bed::StaticObjects)).expect("应能读取");
    // ADM 的对象身份是文件里的轨道号，前两个对象带 diffuse。
    let expected: Vec<_> = master
        .scene
        .objects()
        .iter()
        .take(2)
        .map(|object| object.id())
        .collect();
    assert_eq!(master.report.diffuse, expected);
    let second = master.scene.objects().get(1).expect("应有对象");
    assert_eq!(second.diffuse().at(2_500).value(), 0.375);
    assert!(master.report.diagnostics.is_empty());

    // 原样通过总是保留 diffuse；聚类输出缺省为 0，按 Blend 取成员的加权平均。
    for (case, config, diffused) in [
        ("pass", config(8, Planning::PerBlock), true),
        ("per-block", config(1, Planning::PerBlock), false),
        ("global", global, false),
        (
            "per-block-blend",
            blend(config(1, Planning::PerBlock)),
            true,
        ),
        ("global-blend", blend(global), true),
    ] {
        let targets: Vec<Target> = [Profile::Standard, Profile::Logic]
            .into_iter()
            .map(|profile| Target {
                path: workspace.path(&format!("{case}-{profile:?}.wav")),
                profile,
            })
            .collect();
        let reference = cluster_and_write(&source, &master, config, &targets);
        assert_eq!(
            reference
                .objects()
                .iter()
                .any(|object| !object.diffuse().at(0).is_none()),
            diffused,
            "case={case}"
        );
        for target in &targets {
            let read_back = read_adm(&target.path, options(Bed::StaticObjects)).expect("应能读回");
            assert_reproduces(&read_back.scene, &reference);
        }

        // DAMF 没有原生 diffuse：输出带 diffuse 时在创建任何输出之前拒绝，ADM 目标也不会留下；
        // 输出 diffuse 全为 0 时照常写出。
        let energies = source.energies(BLOCK).expect("能量应可计算");
        let planned = plan(source.info(), &energies, config).expect("规划应成功");
        let fitted = headroom::prepare(
            planned.output(),
            &source.peaks(&planned).expect("峰值应可计算"),
            1.0,
            Compensation::Unbounded,
        )
        .expect("净空处理应成功");
        let mixed = [
            Target {
                path: workspace.path(&format!("{case}-mixed.wav")),
                profile: Profile::Standard,
            },
            Target {
                path: workspace.path(&format!("{case}-mixed-damf")),
                profile: Profile::DamfHome,
            },
        ];
        let written = source.write(&planned, &fitted, &mixed);
        if diffused {
            assert!(matches!(written, Err(Error::Format(_))), "case={case}");
            assert!(
                mixed.iter().all(|target| !target.path.exists()),
                "case={case}"
            );
        } else {
            assert!(written.is_ok(), "case={case} result={written:?}");
            let stem = MasterSpec::default().stem;
            let damf = mixed.get(1).expect("应有 DAMF 目标");
            let read_back = read_damf(
                damf.path.join(format!("{stem}.atmos")),
                options(Bed::StaticObjects),
            )
            .expect("应能读回 DAMF");
            assert_reproduces(&read_back.scene, &reference);
        }
    }
}
