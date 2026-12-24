//! 7.1.2 床声道：顺序、标签、身份与作为静止对象时的位置。

use macincluster_audio_core::ObjectId;

/// 床声道身份的起点。对象身份取母版的轨道号，必须小于这个值。
pub const BED_OBJECT_ID_BASE: u64 = 1 << 32;

/// 母版模型里的一条 7.1.2 床声道。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BedChannel {
    L,
    R,
    C,
    Lfe,
    Lss,
    Rss,
    Lrs,
    Rrs,
    Lts,
    Rts,
}

impl BedChannel {
    /// 全部床声道，顺序与格式库母版模型的声道顺序一致。
    pub const ALL: [Self; macin_atmos::BED_CHANNELS] = [
        Self::L,
        Self::R,
        Self::C,
        Self::Lfe,
        Self::Lss,
        Self::Rss,
        Self::Lrs,
        Self::Rrs,
        Self::Lts,
        Self::Rts,
    ];

    /// 声道标签，与格式库的 `BED_LABELS` 相同。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::L => "L",
            Self::R => "R",
            Self::C => "C",
            Self::Lfe => "LFE",
            Self::Lss => "Lss",
            Self::Rss => "Rss",
            Self::Lrs => "Lrs",
            Self::Rrs => "Rrs",
            Self::Lts => "Lts",
            Self::Rts => "Rts",
        }
    }

    /// 全带床声道作为静止对象时的房间归一化坐标 `[x, y, z]`；LFE 没有位置，返回 `None`。
    ///
    /// 取值与格式库写 ADM 时给床声道的 Cartesian 坐标相同。
    #[must_use]
    pub const fn coordinates(self) -> Option<[f64; 3]> {
        match self {
            Self::L => Some([-1.0, 1.0, 0.0]),
            Self::R => Some([1.0, 1.0, 0.0]),
            Self::C => Some([0.0, 1.0, 0.0]),
            Self::Lfe => None,
            Self::Lss => Some([-1.0, 0.0, 0.0]),
            Self::Rss => Some([1.0, 0.0, 0.0]),
            Self::Lrs => Some([-1.0, -1.0, 0.0]),
            Self::Rrs => Some([1.0, -1.0, 0.0]),
            Self::Lts => Some([-1.0, 0.0, 1.0]),
            Self::Rts => Some([1.0, 0.0, 1.0]),
        }
    }

    /// 这条床声道进入场景时使用的对象身份。
    #[must_use]
    pub const fn object_id(self) -> ObjectId {
        // 声道序号小于 16，与起点的低位不重叠。
        ObjectId(BED_OBJECT_ID_BASE | self as u64)
    }

    /// 由对象身份找回床声道；不是床声道身份时返回 `None`。
    #[must_use]
    pub fn from_object_id(id: ObjectId) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|channel| channel.object_id() == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_and_labels_match_the_format_library() {
        let labels: Vec<&str> = BedChannel::ALL.iter().map(|c| c.label()).collect();
        assert_eq!(labels, macin_atmos::BED_LABELS);
    }

    #[test]
    fn only_lfe_has_no_coordinates_and_the_rest_are_distinct_valid_positions() {
        let mut seen: Vec<[f64; 3]> = Vec::new();
        for channel in BedChannel::ALL {
            match channel.coordinates() {
                None => assert_eq!(channel, BedChannel::Lfe),
                Some([x, y, z]) => {
                    assert!(macincluster_audio_core::Position::new(x, y, z).is_ok());
                    assert!(!seen.contains(&[x, y, z]));
                    seen.push([x, y, z]);
                }
            }
        }
        assert_eq!(seen.len(), 9);
    }

    #[test]
    fn identities_round_trip_and_stay_out_of_the_track_range() {
        for channel in BedChannel::ALL {
            let id = channel.object_id();
            assert!(id.0 >= BED_OBJECT_ID_BASE);
            assert_eq!(BedChannel::from_object_id(id), Some(channel));
        }
        assert_eq!(BedChannel::from_object_id(ObjectId(3)), None);
        assert_eq!(
            BedChannel::from_object_id(ObjectId(BED_OBJECT_ID_BASE | 10)),
            None
        );
    }
}
