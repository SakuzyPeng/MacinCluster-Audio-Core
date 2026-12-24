use macincluster_audio_core::{Planning, Sharing, SoftTransition, Spread};

use super::Outcome;

const DEFAULT_PENALTY: f64 = 2.0;
const ITERATIONS: usize = 64;

pub(super) fn transition(spec: &str) -> Outcome<SoftTransition> {
    let mut fields = spec.split(':');
    match (fields.next(), fields.next(), fields.next(), fields.next()) {
        (Some("block"), None, None, None) => Ok(SoftTransition::Block),
        (Some("fade"), Some(frames), None, None) => Ok(SoftTransition::Fade {
            frames: frames.parse()?,
        }),
        (Some("handoff"), Some(frames), Some(distance), None) => Ok(SoftTransition::Handoff {
            frames: frames.parse()?,
            min_distance: distance.parse()?,
        }),
        _ => Err("expected block, fade:FRAMES or handoff:FRAMES:DISTANCE".into()),
    }
}

/// 解析距离平移或重心坐标的份额参数。重心坐标可在第四段加尺寸展开。
/// 用 `SCALE/point` 让聚类生成的对象为点声源，用 `SCALE` 保留加权尺寸。
pub(super) fn sharing(spec: &str) -> Outcome<Sharing> {
    let mut parts = spec.split(':');
    let mode = parts.next().unwrap_or_default();
    let second = parts.next();
    let third = parts.next();
    let fourth = parts.next();
    if parts.next().is_some() || (mode != "bary" && fourth.is_some()) {
        return Err("expected N[:ROLLOFF[:LAW]] or bary[:K[:ALPHA[:SCALE[/point]]]]".into());
    }
    let sharing = if mode == "bary" {
        let spread = fourth
            .map(|text| -> Outcome<Spread> {
                let (scale, keep_extent) = match text.split_once('/') {
                    Some((scale, "point")) => (scale, false),
                    Some(_) => return Err("spread must be SCALE or SCALE/point".into()),
                    None => (text, true),
                };
                Ok(Spread {
                    scale: scale.parse()?,
                    keep_extent,
                })
            })
            .transpose()?;
        Sharing::Barycentric {
            candidates: second.unwrap_or("6").parse()?,
            locality: third.unwrap_or("0").parse()?,
            spread,
        }
    } else {
        Sharing::Distance {
            neighbours: mode.parse()?,
            rolloff: second.unwrap_or("1").parse()?,
            law: third.unwrap_or("1").parse()?,
        }
    };
    sharing.validate()?;
    Ok(sharing)
}

#[derive(Default)]
pub(super) struct PlanningOptions {
    pub(super) per_block: bool,
    pub(super) penalty: Option<f64>,
    pub(super) fixed: Option<Sharing>,
    pub(super) soft: Option<Sharing>,
    pub(super) bases: Option<usize>,
}

impl PlanningOptions {
    pub(super) fn resolve(self) -> Outcome<Planning> {
        if self.bases.is_some() && self.soft.is_none() {
            return Err("--bases requires --soft".into());
        }
        let planning = match (self.per_block, self.penalty, self.fixed, self.soft) {
            (true, None, None, None) => Planning::PerBlock,
            (false, None, Some(sharing), None) => Planning::Panned { sharing },
            (false, penalty, None, Some(sharing)) => {
                let switch_penalty = penalty.unwrap_or(DEFAULT_PENALTY);
                match self.bases {
                    Some(bases) => Planning::HybridPanned {
                        switch_penalty,
                        iterations: ITERATIONS,
                        sharing,
                        bases,
                    },
                    None => Planning::GlobalPanned {
                        switch_penalty,
                        iterations: ITERATIONS,
                        sharing,
                    },
                }
            }
            (false, penalty, None, None) => Planning::Global {
                switch_penalty: penalty.unwrap_or(DEFAULT_PENALTY),
                iterations: ITERATIONS,
            },
            _ => {
                return Err(
                    "conflicting planning options, use --per-block, --panned or global planning"
                        .into(),
                );
            }
        };
        Ok(planning)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bases_are_a_part_of_the_dynamic_soft_budget() {
        let soft = sharing("2:2:1").expect("合法份额");
        assert_eq!(
            PlanningOptions {
                soft: Some(soft),
                bases: Some(10),
                ..Default::default()
            }
            .resolve()
            .expect("合法基底"),
            Planning::HybridPanned {
                switch_penalty: DEFAULT_PENALTY,
                iterations: ITERATIONS,
                sharing: soft,
                bases: 10
            }
        );
        assert!(
            PlanningOptions {
                fixed: Some(soft),
                bases: Some(10),
                ..Default::default()
            }
            .resolve()
            .is_err()
        );
    }

    #[test]
    fn parses_distance_sharing_without_ignoring_fields() {
        for (text, rolloff, law) in [("2", 1.0, 1.0), ("2:3", 3.0, 1.0), ("2:3:1.5", 3.0, 1.5)] {
            assert_eq!(
                sharing(text).expect("合法份额"),
                Sharing::Distance {
                    neighbours: 2,
                    rolloff,
                    law
                }
            );
        }
        for invalid in ["2:2:1:typo", "2:2:1:", "2::1", "0", "2:NaN", "2:1:2.5"] {
            assert!(sharing(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn parses_barycentric_sharing_without_ignoring_fields() {
        for (text, candidates, locality) in [
            ("bary", 6, 0.0),
            ("bary:4", 4, 0.0),
            ("bary:12:0.5", 12, 0.5),
        ] {
            assert_eq!(
                sharing(text).expect("合法份额"),
                Sharing::Barycentric {
                    candidates,
                    locality,
                    spread: None,
                }
            );
        }
        for invalid in [
            "bary:6:0.5:typo",
            "bary:6:0.5:",
            "bary:6:0.5:0",
            "bary:6:0.5:1/wide",
            "bary:6:0.5:1:point",
            "2:2:1:0.5",
            "bary:",
            "bary::0.5",
            "bary:6:",
            "bary:0",
            "bary:13",
            "bary:4:-1",
            "bary:4:NaN",
            "bary:4:inf",
        ] {
            assert!(sharing(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn parses_spread_with_or_without_point_extents() {
        for (text, scale, keep_extent) in [
            ("bary:6:0.5:1", 1.0, true),
            ("bary:6:0.5:0.5/point", 0.5, false),
        ] {
            assert_eq!(
                sharing(text).expect("合法份额"),
                Sharing::Barycentric {
                    candidates: 6,
                    locality: 0.5,
                    spread: Some(Spread { scale, keep_extent }),
                }
            );
        }
    }

    #[test]
    fn rejects_conflicting_modes_and_allows_penalty_with_global_panning() {
        let sharing = Sharing::Barycentric {
            candidates: 6,
            locality: 0.5,
            spread: None,
        };
        let shares = Some(sharing);
        for options in [
            PlanningOptions {
                per_block: true,
                fixed: shares,
                ..PlanningOptions::default()
            },
            PlanningOptions {
                per_block: true,
                soft: shares,
                ..PlanningOptions::default()
            },
            PlanningOptions {
                per_block: true,
                penalty: Some(0.5),
                ..PlanningOptions::default()
            },
            PlanningOptions {
                fixed: shares,
                soft: shares,
                ..PlanningOptions::default()
            },
            PlanningOptions {
                fixed: shares,
                penalty: Some(0.5),
                ..PlanningOptions::default()
            },
        ] {
            assert!(options.resolve().is_err());
        }
        for (penalty, expected) in [(None, 2.0), (Some(0.5), 0.5)] {
            let options = PlanningOptions {
                penalty,
                soft: shares,
                ..PlanningOptions::default()
            };
            assert_eq!(
                options.resolve().expect("合法规划"),
                Planning::GlobalPanned {
                    switch_penalty: expected,
                    iterations: ITERATIONS,
                    sharing,
                }
            );
        }
    }
}
