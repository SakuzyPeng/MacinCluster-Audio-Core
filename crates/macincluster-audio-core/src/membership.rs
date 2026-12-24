//! 对象成员关系：每个输入对象在每个时间块内归入哪个输出对象。
//!
//! 成员关系是硬分配：一个输入对象在一个块内只属于一个输出对象。时间按固定块长划分，
//! 第 `b` 块覆盖采样位置 `[b × block_frames, (b + 1) × block_frames)`；超出最后一块的位置沿用最后一块。
//! 全程不变的成员关系用 [`Membership::fixed`] 构造，它只有一个覆盖全程的块。
//!
//! 按比例分配到多个输出对象的软成员不在当前表示范围内。

use std::collections::BTreeSet;

use crate::error::{Error, Result};
use crate::scene::ObjectId;

/// 一个输入对象到一个输出对象的归属。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Assignment {
    /// 输入场景中的对象。
    pub input: ObjectId,
    /// 输出场景中承载它的对象。
    pub output: ObjectId,
}

/// 一个输入对象在各时间块内的归属。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipRow {
    /// 输入场景中的对象。
    pub input: ObjectId,
    /// 每个时间块内承载它的输出对象。
    pub outputs: Vec<ObjectId>,
}

/// 按时间块记录的成员关系，语义见[模块文档](self)。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Membership {
    block_frames: u64,
    rows: Vec<MembershipRow>,
}

impl Membership {
    /// 校验并构造按块的成员关系。
    ///
    /// # Errors
    ///
    /// - `block_frames` 为零：[`Error::ZeroBlockLength`]。
    /// - 同一输入对象出现多次：[`Error::DuplicateAssignment`]。
    /// - 各输入对象的块数不一致：[`Error::MembershipLengthMismatch`]。
    pub fn new(block_frames: u64, rows: Vec<MembershipRow>) -> Result<Self> {
        if block_frames == 0 {
            return Err(Error::ZeroBlockLength);
        }
        let mut seen = BTreeSet::new();
        let mut blocks: Option<usize> = None;
        for row in &rows {
            if !seen.insert(row.input) {
                return Err(Error::DuplicateAssignment { object: row.input });
            }
            if blocks.is_some_and(|blocks| blocks != row.outputs.len()) {
                return Err(Error::MembershipLengthMismatch { object: row.input });
            }
            blocks = Some(row.outputs.len());
        }
        Ok(Self { block_frames, rows })
    }

    /// 全程不变的成员关系。
    ///
    /// # Errors
    ///
    /// 同一输入对象出现多次时返回 [`Error::DuplicateAssignment`]。
    pub fn fixed(assignments: &[Assignment]) -> Result<Self> {
        let rows = assignments
            .iter()
            .map(|assignment| MembershipRow {
                input: assignment.input,
                outputs: vec![assignment.output],
            })
            .collect();
        Self::new(u64::MAX, rows)
    }

    /// 时间块长度，单位为采样。
    #[must_use]
    pub const fn block_frames(&self) -> u64 {
        self.block_frames
    }

    /// 时间块数量；没有任何输入对象时为 0。
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.rows.first().map_or(0, |row| row.outputs.len())
    }

    /// 全部输入对象的归属，顺序与构造时一致。
    #[must_use]
    pub fn rows(&self) -> &[MembershipRow] {
        &self.rows
    }

    /// 某个输入对象在各时间块内的归属。
    #[must_use]
    pub fn outputs_of(&self, input: ObjectId) -> Option<&[ObjectId]> {
        self.rows
            .iter()
            .find(|row| row.input == input)
            .map(|row| row.outputs.as_slice())
    }

    /// 某个输入对象在给定采样位置上的归属。对象未登记或没有任何时间块时为 `None`。
    #[must_use]
    pub fn output_at(&self, input: ObjectId, sample: u64) -> Option<ObjectId> {
        output_in(self.outputs_of(input)?, self.block_frames, sample)
    }

    /// 相邻时间块之间归属发生变化的次数，对全部输入对象求和。
    ///
    /// 这是成员稳定性的粗略计数，不区分变化是否可闻。
    #[must_use]
    pub fn switch_count(&self) -> usize {
        self.rows
            .iter()
            .map(|row| {
                row.outputs
                    .iter()
                    .zip(row.outputs.iter().skip(1))
                    .filter(|(before, after)| before != after)
                    .count()
            })
            .sum()
    }
}

/// 在一行归属中按采样位置取值，超出最后一块时沿用最后一块。
pub(crate) fn output_in(outputs: &[ObjectId], block_frames: u64, sample: u64) -> Option<ObjectId> {
    let block = sample.checked_div(block_frames)?;
    let index = usize::try_from(block).unwrap_or(usize::MAX);
    outputs.get(index).or_else(|| outputs.last()).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(input: u64, outputs: &[u64]) -> MembershipRow {
        MembershipRow {
            input: ObjectId(input),
            outputs: outputs.iter().copied().map(ObjectId).collect(),
        }
    }

    #[test]
    fn fixed_membership_covers_every_sample() {
        let membership = Membership::fixed(&[
            Assignment {
                input: ObjectId(4),
                output: ObjectId(0),
            },
            Assignment {
                input: ObjectId(9),
                output: ObjectId(1),
            },
        ])
        .expect("成员关系应合法");
        assert_eq!(membership.block_count(), 1);
        assert_eq!(membership.switch_count(), 0);
        for sample in [0, 1, 48_000, u64::MAX] {
            assert_eq!(membership.output_at(ObjectId(4), sample), Some(ObjectId(0)));
            assert_eq!(membership.output_at(ObjectId(9), sample), Some(ObjectId(1)));
        }
        assert_eq!(membership.output_at(ObjectId(5), 0), None);
    }

    #[test]
    fn blocked_membership_follows_block_boundaries_and_holds_the_last_block() {
        let membership =
            Membership::new(4, vec![row(0, &[7, 7, 8]), row(1, &[8, 7, 7])]).expect("应合法");
        assert_eq!(membership.block_frames(), 4);
        assert_eq!(membership.block_count(), 3);
        assert_eq!(membership.output_at(ObjectId(0), 0), Some(ObjectId(7)));
        assert_eq!(membership.output_at(ObjectId(0), 7), Some(ObjectId(7)));
        assert_eq!(membership.output_at(ObjectId(0), 8), Some(ObjectId(8)));
        assert_eq!(membership.output_at(ObjectId(1), 3), Some(ObjectId(8)));
        assert_eq!(membership.output_at(ObjectId(1), 4), Some(ObjectId(7)));
        // 超出最后一块时沿用最后一块。
        assert_eq!(membership.output_at(ObjectId(0), 1_000), Some(ObjectId(8)));
        assert_eq!(
            membership.outputs_of(ObjectId(1)),
            Some([ObjectId(8), ObjectId(7), ObjectId(7)].as_slice())
        );
        assert_eq!(membership.switch_count(), 2);
    }

    #[test]
    fn empty_membership_is_valid() {
        let membership = Membership::new(4, Vec::new()).expect("空成员关系应合法");
        assert_eq!(membership.block_count(), 0);
        assert_eq!(membership.switch_count(), 0);
        assert_eq!(membership.output_at(ObjectId(0), 0), None);

        let no_blocks = Membership::new(4, vec![row(0, &[])]).expect("零块应合法");
        assert_eq!(no_blocks.block_count(), 0);
        assert_eq!(no_blocks.output_at(ObjectId(0), 0), None);
    }

    #[test]
    fn rejects_invalid_membership() {
        assert_eq!(Membership::new(0, Vec::new()), Err(Error::ZeroBlockLength));
        assert_eq!(
            Membership::new(4, vec![row(1, &[0]), row(1, &[0])]),
            Err(Error::DuplicateAssignment {
                object: ObjectId(1)
            })
        );
        assert_eq!(
            Membership::new(4, vec![row(1, &[0, 0]), row(2, &[0])]),
            Err(Error::MembershipLengthMismatch {
                object: ObjectId(2)
            })
        );
        let duplicate = Assignment {
            input: ObjectId(3),
            output: ObjectId(0),
        };
        assert_eq!(
            Membership::fixed(&[duplicate, duplicate]),
            Err(Error::DuplicateAssignment {
                object: ObjectId(3)
            })
        );
    }
}
