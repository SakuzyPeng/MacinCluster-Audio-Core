//! 例程共用：输出位置漂移的汇总和逐对象统计。

use std::io::{self, Write};

use macincluster_audio_atmos::BedChannel;
use macincluster_audio_core::{DriftConfig, ObjectId, PositionDrift};

/// 列出的输入对象数。
const TOP: usize = 5;

/// 输入对象的可读名称：对象写作 `trackN`（母版里的音轨号），床声道写作 `bed-标签`。
pub(crate) fn label(id: ObjectId) -> String {
    BedChannel::from_object_id(id).map_or_else(
        || format!("track{}", id.0),
        |channel| format!("bed-{}", channel.label()),
    )
}

/// 输出汇总 `drift:` 和按平均步长排序的前五名 `drift_top:`。
/// 为输入下标 `selected` 中的每个对象追加一行 `drift_object:`。
pub(crate) fn report(
    output: &mut impl Write,
    config: DriftConfig,
    drift: &PositionDrift,
    selected: &[usize],
) -> io::Result<()> {
    writeln!(
        output,
        "drift: floor_dbfs={} audible_blocks={} mean_offset={:.6} mean_step={:.6} \
         energy_weighted_step={:.6} steps={}",
        config.floor_dbfs,
        drift.audible_blocks,
        drift.mean_offset,
        drift.mean_step,
        drift.energy_weighted_step,
        drift.steps,
    )?;
    let mut ranked: Vec<_> = drift
        .objects
        .iter()
        .filter(|object| object.steps > 0)
        .collect();
    ranked.sort_by(|a, b| b.mean_step.total_cmp(&a.mean_step));
    let top: Vec<String> = ranked
        .iter()
        .take(TOP)
        .map(|object| {
            format!(
                "{}:{:.5}/{:.4}/{}",
                label(object.input),
                object.mean_step,
                object.mean_offset,
                object.audible_blocks,
            )
        })
        .collect();
    writeln!(
        output,
        "drift_top: {}",
        if top.is_empty() {
            "-".to_owned()
        } else {
            top.join(" ")
        }
    )?;
    for &index in selected {
        let object = drift.objects.get(index).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing drift result for input index {index}"),
            )
        })?;
        writeln!(
            output,
            "drift_object: floor_dbfs={} object={} audible_blocks={} steps={} mean_offset={:.6} mean_step={:.6}",
            config.floor_dbfs,
            label(object.input),
            object.audible_blocks,
            object.steps,
            object.mean_offset,
            object.mean_step,
        )?;
    }
    Ok(())
}
