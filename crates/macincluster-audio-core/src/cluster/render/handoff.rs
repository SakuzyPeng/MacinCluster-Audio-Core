//! 块边界前后的软分配交接。只使用已定的槽位与发送，不读 PCM。

use std::borrow::Cow;

use super::{Block, Panned, Share, gain_norm};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Motion {
    Stable,
    Moving,
    Missing,
    Jump,
}

/// 每块边界的同步交接。可承接声音的槽位在两端都有位置，且位移不超过同一门限。
pub(super) fn jumps(blocks: &[Block], panned: &Panned, min_distance: f64) -> Vec<Vec<Motion>> {
    let mut boundaries = vec![Vec::new(); blocks.len()];
    for (((places, shares), pair), mask) in panned
        .places
        .windows(2)
        .zip(panned.shares.windows(2))
        .zip(blocks.windows(2))
        .zip(boundaries.iter_mut().skip(1))
    {
        let ([old_places, new_places], [old, new], [before, after]) = (places, shares, pair) else {
            continue;
        };
        let mut slots: Vec<_> = old_places
            .iter()
            .zip(new_places)
            .map(|(a, b)| match a.zip(*b) {
                None => Motion::Missing,
                Some((a, b)) if a.distance(b) > min_distance => Motion::Moving,
                Some(_) => Motion::Stable,
            })
            .collect();
        if !slots.contains(&Motion::Moving) {
            continue;
        }
        let inputs = || {
            old.iter()
                .zip(new)
                .zip(before.sources.iter().zip(&after.sources))
        };
        for ((from, to), (_, last)) in inputs().filter(|(_, (first, _))| first.sounding()) {
            for share in from.iter().filter(|s| s.gain > 0.0) {
                if let Some(state @ Motion::Moving) = slots.get_mut(share.slot)
                    && (!last.sounding()
                        || !to
                            .iter()
                            .any(|next| next.slot == share.slot && next.gain > 0.0))
                {
                    *state = Motion::Jump;
                }
            }
        }
        // 只有两端均发声的对象需要接替。Stable 集合恒定，否决顺序不影响结果。
        for ((from, to), _) in inputs().filter(|(_, (a, b))| a.sounding() && b.sounding()) {
            let active = || from.iter().chain(to).filter(|s| s.gain > 0.0);
            if !active().any(|s| slots.get(s.slot) == Some(&Motion::Stable)) {
                for share in active() {
                    if let Some(state @ Motion::Jump) = slots.get_mut(share.slot) {
                        *state = Motion::Moving;
                    }
                }
            }
        }
        if slots.contains(&Motion::Jump) {
            *mask = slots;
        }
    }
    boundaries
}

/// 边界两侧共用的份额。优先使用已有端点，否则在保留份额范数较大的一端按原比例重分配。
pub(super) fn bridge<'a>(
    from: &'a [Share],
    to: &'a [Share],
    slots: &[Motion],
    law: f64,
) -> Option<Cow<'a, [Share]>> {
    if !from
        .iter()
        .chain(to)
        .any(|s| s.gain > 0.0 && slots.get(s.slot) == Some(&Motion::Jump))
    {
        return None;
    }
    let stable = |s: &Share| slots.get(s.slot) == Some(&Motion::Stable);
    for endpoint in [from, to] {
        if endpoint.iter().filter(|s| s.gain > 0.0).all(stable) {
            return Some(Cow::Borrowed(endpoint));
        }
    }
    // 极轻的保留腿也可能是唯一出路，先缩放再求幂，避免平方下溢。
    let strength = |shares: &[Share]| {
        let gains = || shares.iter().filter(|s| stable(s)).map(|s| s.gain);
        let peak = gains().fold(0.0_f64, f64::max);
        let norm = if peak > 0.0 {
            gain_norm(gains().map(|g| g / peak), law)
        } else {
            0.0
        };
        (peak, norm)
    };
    let (old, new) = (strength(from), strength(to));
    let (best, (peak, norm)) = if new.0 * new.1 > old.0 * old.1 {
        (to, new)
    } else {
        (from, old)
    };
    Some(Cow::Owned(
        best.iter()
            .filter(|s| s.gain > 0.0 && stable(s))
            .map(|s| Share {
                slot: s.slot,
                gain: (s.gain / peak) / norm,
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bridge_keeps_the_louder_available_endpoint_and_survives_tiny_shares() {
        let mask = [Motion::Jump, Motion::Stable, Motion::Stable];
        for law in [1.0, 1.5, 2.0] {
            let from = [
                Share { slot: 0, gain: 1.0 },
                Share {
                    slot: 1,
                    gain: 1e-270,
                },
            ];
            let to = [
                Share { slot: 0, gain: 1.0 },
                Share {
                    slot: 2,
                    gain: 1e-250,
                },
            ];
            assert_eq!(
                bridge(&from, &to, &mask, law).as_deref(),
                Some([Share { slot: 2, gain: 1.0 }].as_slice())
            );
        }
    }
}
