//! 用同一个 ADM 的 CHNA、块事件和实际 PCM 探查 Triple Balance 7.1.4 点声源响应。
//!
//! `point_transfer MASTER START_SAMPLE SAMPLE_COUNT HOP` 在半开区间内输出 TSV。
//! track 是从 1 开始的 WAVE 物理音轨，nonzero 表示该采样的原始 PCM 非零。
//! 后十二列是单位有效输入的扬声器幅度增益，使用参考后端的通道顺序。
//! 复用后端从文件起点准备的位置状态和 512 采样的增益曲线。
//! 单位探针略去独立的对象电平、静音和块增益，尺寸按 tb-point 条件处理。
//! `point_transfer --render MASTER OUTPUT` 通过完整的相同参考后端渲染探针。
//! `--gains MASTER START COUNT HOP` 返回 PTG1、u32le 行数、各行的 u32le WAVE 轨号，
//! 随后按采样、行、12 声道顺序写 f32le 响应。此模式只读取元数据。

use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
};

use mradm_dsp::pcm_mix::Mixer;
use mradm_render::{
    offline::TbPlan,
    triple_balance::{self, Mode, Routing, Spread},
};
use mradm_wav::Reader;

type Outcome<T> = Result<T, Box<dyn Error>>;

fn run(
    path: &Path,
    start: u64,
    count: u64,
    hop: u64,
    binary: bool,
    out: &mut impl Write,
) -> Outcome<()> {
    let name = path.to_str().ok_or("ADM path must be UTF-8")?.as_bytes();
    let scene = mradm_scene::import_adm(name).map_err(|e| e.message)?;
    let end = start.checked_add(count).ok_or("sample range overflow")?;
    if hop == 0 || count == 0 || end > scene.info.frames {
        return Err("expected nonzero count and hop, and a range inside the master".into());
    }
    let request = triple_balance::Request {
        scene: &scene,
        layout_id: b"4+7+0",
        mode: Mode::Standard,
        spread: Spread::None,
        split_power: false,
        standard_geometry: true,
        smoothing_frames: 0,
        routing: Routing::Automatic,
        has_matrix: false,
        input_path: name,
    };
    let prepared = triple_balance::prepare(&request, &mut |_, _| {})
        .result
        .map_err(|e| String::from_utf8_lossy(&e.message).into_owned())?;
    let TbPlan::Standard {
        mix, sized: false, ..
    } = prepared.plan.as_ref()
    else {
        return Err("expected a Triple Balance point plan".into());
    };
    let mut mixer = Mixer::new(mix.clone(), 1, 0, false)?;
    let ones = vec![1.0_f32; mixer.inputs()];
    let mut reader = if binary {
        None
    } else {
        Some(Reader::new(BufReader::new(File::open(path)?))?)
    };
    let mut pcm = vec![0.0_f32; mixer.inputs()];
    let mut gains = vec![0.0_f32; mixer.outputs()];
    if binary {
        out.write_all(b"PTG1")?;
        out.write_all(&u32::try_from(prepared.bindings.len())?.to_le_bytes())?;
        for binding in &prepared.bindings {
            out.write_all(&(u32::from(binding.input_channel) + 1).to_le_bytes())?;
        }
    } else {
        writeln!(
            out,
            "sample\ttrack\tkind\tnonzero\tL\tR\tC\tLFE\tLss\tRss\tLrs\tRrs\tLtf\tRtf\tLtr\tRtr"
        )?;
    }
    let mut sample = start;
    while sample < end {
        if let Some(reader) = &mut reader {
            reader.seek_frame(sample)?;
            if reader.read_frames(&mut pcm)? != 1 {
                return Err("unexpected end of PCM".into());
            }
        }
        for (row, binding) in prepared.bindings.iter().enumerate() {
            let channel = usize::from(binding.input_channel);
            gains.fill(0.0);
            mixer.speaker(&ones, &mut gains, &[], sample, 1, Some(row), Some(1.0))?;
            if binary {
                for gain in &gains {
                    out.write_all(&gain.to_le_bytes())?;
                }
                continue;
            }
            let signal = *pcm.get(channel).ok_or("binding outside PCM channels")?;
            if !signal.is_finite() {
                return Err("nonfinite PCM sample".into());
            }
            let kind = if binding.label_key.is_empty() {
                "object"
            } else {
                "bed"
            };
            write!(
                out,
                "{sample}\t{}\t{kind}\t{}",
                channel.saturating_add(1),
                u8::from(signal != 0.0)
            )?;
            for gain in &gains {
                write!(out, "\t{gain}")?;
            }
            writeln!(out)?;
        }
        let Some(next) = sample.checked_add(hop) else {
            break;
        };
        sample = next;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Outcome<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if let [flag, input, output] = args.as_slice()
        && flag == "--render"
    {
        let output = Path::new(output);
        if output.try_exists()? {
            return Err("render output already exists".into());
        }
        macincluster_audio_eval::render(
            Path::new(input),
            output,
            macincluster_audio_eval::Condition::TripleBalancePoint,
        )?;
        return Ok(());
    }
    let (binary, positional) = match args.split_first() {
        Some((flag, rest)) if flag == "--gains" => (true, rest),
        _ => (false, args.as_slice()),
    };
    let [path, start, count, hop] = positional else {
        return Err("usage: point_transfer [--gains] MASTER START_SAMPLE SAMPLE_COUNT HOP".into());
    };
    let number = |s: &std::ffi::OsStr| -> Outcome<u64> {
        Ok(s.to_str()
            .ok_or("expected an integer sample count")?
            .parse()?)
    };
    run(
        Path::new(path),
        number(start)?,
        number(count)?,
        number(hop)?,
        binary,
        &mut BufWriter::new(io::stdout().lock()),
    )
}
