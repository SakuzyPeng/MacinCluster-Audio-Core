//! 用整块淡化基线选取同一批交接，逐采样量测原主槽带着旧成员移动的距离。

use macincluster_audio_core::{ClusterPlan, Energies, SceneInfo};

use super::{Outcome, drift};

#[derive(Default)]
struct Travel {
    events: usize,
    cleared: usize,
    total: f64,
    peak: f64,
}

impl Travel {
    fn add(&mut self, distance: f64) {
        self.events = self.events.saturating_add(1);
        self.cleared = self.cleared.saturating_add(usize::from(distance == 0.0));
        self.total += distance;
        self.peak = self.peak.max(distance);
    }
}

pub(super) fn report(
    info: &SceneInfo,
    energies: &Energies,
    baseline: &ClusterPlan,
    plan: &ClusterPlan,
    selected: &[usize],
) -> Outcome<()> {
    if baseline.membership() != plan.membership() {
        return Err("handoff comparison requires identical block assignments".into());
    }
    let block = energies.block_frames();
    let mut all = Travel::default();
    let mut shares = Vec::new();
    for (input, (object, energy)) in info.objects().iter().zip(energies.rows()).enumerate() {
        let mut own = Travel::default();
        let slots = baseline
            .membership()
            .outputs_of(object.id())
            .ok_or("missing input")?;
        if object.position().is_constant() {
            for (i, (ids, pair)) in slots.windows(2).zip(energy.windows(2)).enumerate() {
                let ([old, new], [before, after]) = (ids, pair) else {
                    continue;
                };
                let start = u64::try_from(i)?.saturating_mul(block);
                let boundary = start.saturating_add(block);
                let length = block.min(info.frames().saturating_sub(boundary));
                if old == new || *before < 1e-4 * block as f64 || *after < 1e-4 * length as f64 {
                    continue;
                }
                let first = start.saturating_add(block / 2);
                let last = boundary.saturating_add(length / 2);
                let (slot, original) = baseline
                    .output()
                    .objects()
                    .iter()
                    .enumerate()
                    .find(|(_, obj)| obj.id() == *old)
                    .ok_or("missing baseline slot")?;
                if original
                    .position()
                    .at(first)
                    .distance(original.position().at(last))
                    <= 0.3
                {
                    continue;
                }
                let active = plan
                    .output()
                    .objects()
                    .get(slot)
                    .filter(|o| o.id() == *old)
                    .ok_or("missing output slot")?;
                let mut gain_at = |sample| {
                    plan.shares_at(input, sample, &mut shares);
                    shares
                        .iter()
                        .find(|(k, _)| *k == slot)
                        .map_or(0.0, |(_, g)| *g)
                };
                let mut gain = gain_at(first);
                let mut place = active.position().at(first);
                let mut distance = 0.0;
                for sample in first.saturating_add(1)..=last {
                    let next_gain = gain_at(sample);
                    let next_place = active.position().at(sample);
                    distance += gain.min(next_gain) * place.distance(next_place);
                    (gain, place) = (next_gain, next_place);
                }
                own.add(distance);
                all.add(distance);
                if selected.contains(&input) {
                    println!(
                        "handoff_event: object={} boundary={} old_slot={} travel={:.6}",
                        drift::label(object.id()),
                        boundary,
                        old.0,
                        distance
                    );
                }
            }
        }
        if selected.contains(&input) {
            println!(
                "handoff_object: object={} events={} total_travel={:.6} max_travel={:.6}",
                drift::label(object.id()),
                own.events,
                own.total,
                own.peak
            );
        }
    }
    println!(
        "handoff: floor_dbfs=-40 min_displacement=0.3 events={} zero_travel={} total_travel={:.6} max_travel={:.6}",
        all.events, all.cleared, all.total, all.peak
    );
    Ok(())
}
