//! 响应域实验的窄接口。points 从 stdin 读 f32le 三维 ADM 坐标，返回 12 个 f32le 单位幅度增益。
//! describe 给出物理通道、有效能量与元数据。write 将等间隔位置与尺寸节点、交错 S24LE 写为 Logic ADM。

use macin_atmos::{
    BED_CHANNELS, Extent, Gain, MasterSpec, MasterWriter, ObjectPatch, ObjectSpec, ObjectUpdate,
    PcmBlock, Profile, TrackId,
};
use macincluster_audio_atmos::{Bed, BedChannel, LossPolicy, Options, Source};
use macincluster_audio_core::{ClusterConfig, DiffuseRule, Planning, Sharing, plan};
use macincluster_audio_eval::{CompareConfig, Condition, compare_files, render};
use mradm_dsp::triple_balance::{Layout, Position, panner};
use serde::Deserialize;
use serde_json::json;
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn points() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().lock().read_to_end(&mut bytes)?;
    let (words, spare_bytes) = bytes.as_chunks::<4>();
    let (points, spare_words) = words.as_chunks::<3>();
    if !spare_bytes.is_empty() || !spare_words.is_empty() {
        return Err("expected complete f32le x,y,z triples".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for point in points {
        let [x, y, z] = point.map(f32::from_le_bytes);
        let gains = panner::point(Position { x, y, z }, 1.0, Layout::Seven)?;
        for gain in &gains[..12] {
            out.write_all(&gain.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

fn describe(path: &str, block: u64) -> Result<()> {
    let source = Source::open(
        path,
        Options {
            bed: Bed::StaticObjects,
            loss_policy: LossPolicy::Allow,
        },
    )?;
    check_lfe(path, source.info().frames())?;
    let energies = source.energies(block)?;
    let hop = usize::try_from(block)?;
    let mut tracks = Vec::new();
    for (object, energy) in source.info().objects().iter().zip(energies.rows()) {
        let bed = BedChannel::from_object_id(object.id());
        let channel = match bed {
            Some(b) => b as usize,
            // AdmReader 给对象的 TrackId 是从 1 开始的物理 WAVE 轨号。
            None => usize::try_from(object.id().0.checked_sub(1).ok_or("invalid WAVE track")?)?,
        };
        let p = object.position().initial();
        let e = object.extent().initial();
        let positions = (!object.position().is_constant()).then(|| {
            (0..source.info().frames())
                .step_by(hop)
                .map(|sample| {
                    let p = object.position().at(sample);
                    [p.x(), p.y(), p.z()]
                })
                .collect::<Vec<_>>()
        });
        tracks.push(json!({"channel":channel,"gain":object.gain(),"position":[p.x(),p.y(),p.z()],
            "extent":[e.x(),e.y(),e.z()],"diffuse":object.diffuse().initial().value(),
            "fixed_position":positions.is_none(), "positions":positions,
            "fixed_shape":object.extent().is_constant() && object.diffuse().is_constant(), "energy":energy}));
    }
    let mut out = BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &json!({"frames":source.info().frames(),"rate":source.info().sample_rate(),
        "baked_gains":source.report().baked_gain.len(),"reader_losses":source.report().diagnostics.len(),"tracks":tracks}),
    )?;
    out.flush()?;
    Ok(())
}

// 实验逐帧复制 LFE PCM，并以其原值核对独立渲染。验证源 ADM 的原生时间覆盖和有效增益。
fn check_lfe(path: &str, frames: u64) -> Result<()> {
    let reader = macin_atmos::adm::AdmReader::open(path, LossPolicy::Allow)?;
    let spec = reader.spec();
    let channel = BedChannel::Lfe as usize;
    let state = spec.bed.get(channel).ok_or("missing LFE")?;
    let timing = spec.bed_timing.unwrap_or_default();
    if !state.active
        || state.gain.linear() != 1.0
        || timing.start.unwrap_or(0) != 0
        || timing.duration.is_some_and(|duration| duration < frames)
    {
        return Err("the response trial requires a full-length unity LFE bypass".into());
    }
    let first = spec.bed_blocks.get(channel).and_then(Option::as_ref);
    let mut covered = 0;
    for b in first
        .into_iter()
        .cloned()
        .map(Ok)
        .chain(reader.bed_blocks())
    {
        let b = b?;
        if b.channel != channel {
            continue;
        }
        let start = b.timing.start.unwrap_or(0);
        let end = match b.timing.duration {
            Some(n) => start
                .checked_add(n)
                .ok_or("LFE timeline overflow")?
                .min(frames),
            None => frames,
        };
        if start != covered
            || end < start
            || spec
                .bed_adm
                .effective_gain(b.gain.unwrap_or_default())?
                .linear()
                != 1.0
        {
            return Err("the response trial requires contiguous unity LFE blocks".into());
        }
        covered = end;
    }
    if first.is_some() && covered != frames {
        return Err("the LFE timeline ends before the PCM".into());
    }
    Ok(())
}

#[derive(Deserialize)]
struct Description {
    rate: u32,
    frames: u64,
    step: u64,
    positions: Vec<Vec<[f64; 3]>>,
    extents: Vec<Vec<[f64; 3]>>,
    diffuse: Vec<f64>,
    #[serde(default)]
    gains: Option<Vec<f64>>,
}

impl Description {
    fn output_gains(&self) -> Result<Vec<f64>> {
        let k = self.diffuse.len();
        let gains = self.gains.clone().unwrap_or_else(|| vec![1.0; k]);
        if gains.len() != k || gains.iter().any(|g| !g.is_finite() || *g < 1.0) {
            return Err("invalid carrier compensation gains".into());
        }
        Ok(gains)
    }
}

fn extent(v: [f64; 3]) -> Option<Extent> {
    if v == [0.0; 3] {
        None
    } else if v[0] == v[1] && v[1] == v[2] {
        Some(Extent::Uniform(v[0]))
    } else {
        Some(Extent::Cartesian(v))
    }
}

fn write(description: &Path, output: &Path, template: Option<&String>) -> Result<()> {
    let d: Description = serde_json::from_reader(BufReader::new(File::open(description)?))?;
    let k = d.diffuse.len();
    let gains = d.output_gains()?;
    if output.try_exists()?
        || d.frames == 0
        || d.step == 0
        || k == 0
        || k > 118
        || u64::try_from(d.positions.len())? != d.frames.div_ceil(d.step)
        || d.extents.len() != d.positions.len()
        || d.diffuse.iter().any(|x| !(0.0..=1.0).contains(x))
        || d.positions
            .iter()
            .any(|r| r.len() != k || r.iter().flatten().any(|x| !(-1.0..=1.0).contains(x)))
        || d.extents
            .iter()
            .any(|r| r.len() != k || r.iter().flatten().any(|x| !(0.0..=1.0).contains(x)))
    {
        return Err("invalid carrier grid, room attributes or existing output".into());
    }
    let mut spec = MasterSpec {
        sample_rate: d.rate,
        profile: Profile::Logic,
        ..MasterSpec::default()
    };
    if let Some(path) = template {
        let reader = macin_atmos::adm::AdmReader::open(path, LossPolicy::Allow)?;
        if reader.spec().sample_rate != d.rate {
            return Err("sample rate differs from the source".into());
        }
        spec.name = reader.spec().name.clone();
        spec.frame_rate = reader.spec().frame_rate;
        let lfe = BedChannel::Lfe as usize;
        *spec.bed.get_mut(lfe).ok_or("missing output LFE slot")? = *reader
            .spec()
            .bed
            .get(lfe)
            .ok_or("missing source LFE slot")?;
    }
    let mut updates = Vec::new();
    let initial = d
        .positions
        .first()
        .zip(d.extents.first())
        .ok_or("empty grid")?;
    for (i, (((&diffuse, &pos), &size), gain)) in d
        .diffuse
        .iter()
        .zip(initial.0)
        .zip(initial.1)
        .zip(gains)
        .enumerate()
    {
        let track = TrackId(u64::try_from(i)?.checked_add(1).ok_or("track overflow")?);
        let mut object = ObjectSpec::new(track, format!("Object {}", track.0));
        let mut previous = (pos, size);
        object.initial.position = previous.0;
        object.initial.extent = extent(previous.1);
        object.initial.diffuse = diffuse;
        object.initial.gain = Gain::Linear(gain);
        spec.objects.push(object);
        for (t, (pos, size)) in d.positions.iter().zip(&d.extents).enumerate().skip(1) {
            let next = (
                *pos.get(i).ok_or("missing position")?,
                *size.get(i).ok_or("missing extent")?,
            );
            if next != previous {
                let sample = u64::try_from(t)?
                    .checked_mul(d.step)
                    .ok_or("sample overflow")?;
                updates.push(ObjectUpdate {
                    track,
                    sample,
                    ramp_samples: Some(d.step.min(d.frames.saturating_sub(sample))),
                    patch: ObjectPatch {
                        position: Some(next.0),
                        extent: Some(extent(next.1)),
                        ..Default::default()
                    },
                });
                previous = next;
            }
        }
    }
    let mut writer = MasterWriter::create(output, spec)?;
    writer.schedule_updates(&updates)?;
    let channels = BED_CHANNELS
        .checked_add(k)
        .ok_or("channel count overflow")?;
    let width = channels.checked_mul(3).ok_or("frame width overflow")?;
    let mut bytes = vec![0; width.checked_mul(8192).ok_or("buffer length overflow")?];
    let mut pcm = io::stdin().lock();
    let mut left = d.frames;
    while left > 0 {
        let n = left.min(8192);
        let take = usize::try_from(n)?
            .checked_mul(width)
            .ok_or("block length overflow")?;
        let buf = bytes.get_mut(..take).ok_or("block exceeds buffer")?;
        pcm.read_exact(buf)?;
        writer.write_block(PcmBlock::S24Le(buf), &[])?;
        left = left.saturating_sub(n);
    }
    if pcm.read(&mut [0])? != 0 {
        return Err("trailing PCM".into());
    }
    let report = writer.finish()?;
    if report.frames != d.frames
        || usize::from(report.channels) != channels
        || !report.diagnostics.is_empty()
    {
        return Err(format!("unexpected write report {report:?}").into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "points" => points(),
        [mode, path, block] if mode == "describe" => describe(path, block.parse()?),
        [mode, path, budget, hop] if mode == "bary-shares" => {
            bary_shares(path, budget.parse()?, hop.parse()?)
        }
        [mode, description, path] if mode == "check" => check_tracks(description, path),
        [mode, original, candidate, scratch] if mode == "compare" => {
            compare(Path::new(original), Path::new(candidate), Path::new(scratch))
        }
        [mode, desc, out, rest @ ..] if mode == "write" && rest.len() <= 1 => {
            write(Path::new(desc), Path::new(out), rest.first())
        }
        _ => {
            Err("expected points | describe ADM BLOCK | bary-shares ADM BUDGET HOP | write DESCRIPTION OUTPUT [TEMPLATE] | check DESCRIPTION ADM | compare ORIGINAL CANDIDATE SCRATCH".into())
        }
    }
}

// 与 cluster_master --penalty 2 --soft bary:6:0.5 使用相同的规划，从采样 0 起输出
// (采样、场景输入、输出槽) 顺序的 f64le 幅度份额，含实际渲染过渡。
fn bary_shares(path: &str, budget: usize, hop: usize) -> Result<()> {
    if hop == 0 {
        return Err("sampling hop must be positive".into());
    }
    let source = Source::open(
        path,
        Options {
            bed: Bed::StaticObjects,
            loss_policy: LossPolicy::Allow,
        },
    )?;
    let config = ClusterConfig {
        budget,
        block_frames: 1024,
        crossfade_frames: 96,
        planning: Planning::GlobalPanned {
            switch_penalty: 2.0,
            iterations: 64,
            sharing: Sharing::Barycentric {
                candidates: 6,
                locality: 0.5,
                spread: None,
            },
        },
        diffuse: DiffuseRule::Zero,
    };
    let planned = plan(
        source.info(),
        &source.energies(config.block_frames)?,
        config,
    )?;
    let mut row = vec![0.0_f64; planned.output().objects().len()];
    let mut shares = Vec::new();
    let mut out = BufWriter::new(io::stdout().lock());
    for sample in (0..source.info().frames()).step_by(hop) {
        for input in 0..planned.inputs() {
            row.fill(0.0);
            planned.shares_at(input, sample, &mut shares);
            for &(slot, share) in &shares {
                *row.get_mut(slot).ok_or("invalid carrier id")? = share;
            }
            for value in &row {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn check_tracks(description: &str, path: &str) -> Result<()> {
    let d: Description = serde_json::from_reader(BufReader::new(File::open(description)?))?;
    let gains = d.output_gains()?;
    let source = Source::open(
        path,
        Options {
            bed: Bed::Omit,
            loss_policy: LossPolicy::Reject,
        },
    )?;
    let info = source.info();
    if d.frames != info.frames()
        || d.rate != info.sample_rate()
        || d.step == 0
        || d.diffuse.len() != info.objects().len()
        || d.positions.len() != d.extents.len()
        || u64::try_from(d.positions.len())? != d.frames.div_ceil(d.step)
    {
        return Err("readback timeline or object count mismatch".into());
    }
    let mut max = 0.0_f64;
    for (t, (row, size)) in d.positions.iter().zip(&d.extents).enumerate() {
        if row.len() != d.diffuse.len() || size.len() != row.len() {
            return Err("incomplete attribute row".into());
        }
        let at = if t == 0 {
            0
        } else {
            u64::try_from(t)?
                .saturating_add(1)
                .saturating_mul(d.step)
                .min(d.frames)
        };
        for ((((object, pos), extent), &diffuse), &gain) in info
            .objects()
            .iter()
            .zip(row)
            .zip(size)
            .zip(&d.diffuse)
            .zip(&gains)
        {
            let p = object.position().at(at);
            let e = object.extent().at(at);
            let got = [
                p.x(),
                p.y(),
                p.z(),
                e.x(),
                e.y(),
                e.z(),
                object.diffuse().at(at).value(),
                object.gain(),
            ];
            let expected = pos.iter().chain(extent).copied().chain([diffuse, gain]);
            for (a, b) in got.into_iter().zip(expected) {
                max = max.max((a - b).abs());
            }
        }
    }
    if max > 1e-8 {
        return Err(format!("metadata readback error {max}").into());
    }
    println!(
        "{}",
        json!({"objects":info.objects().len(),"frames":info.frames(),"max_attribute_error":max,
        "moving_positions":info.objects().iter().filter(|o| !o.position().is_constant()).count()})
    );
    Ok(())
}

fn compare(original: &Path, candidate: &Path, scratch: &Path) -> Result<()> {
    let mut output = serde_json::Map::new();
    for condition in Condition::ALL {
        let temp = tempfile::tempdir_in(scratch)?;
        let a = temp.path().join("original.wav");
        let b = temp.path().join("candidate.wav");
        let rendered =
            render(original, &a, condition).and_then(|_| render(candidate, &b, condition));
        match rendered {
            Ok(_) => {}
            Err(macincluster_audio_eval::Error::Render(error))
                if error.code == mradm_engine::request::code::UNSUPPORTED =>
            {
                output.insert(
                    condition.label().into(),
                    json!({"unsupported": error.message}),
                );
                continue;
            }
            Err(error) => return Err(error.into()),
        }
        let score = compare_files(&a, &b, CompareConfig::default())?;
        output.insert(
            condition.label().into(),
            json!({"spatial_energy_error":score.spatial_energy_error,
            "downmix_energy_error":score.downmix_energy_error,"level_error_db":score.level_error_db,
            "residual_db":condition.coherent().then_some(score.residual_db)}),
        );
    }
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
