//! 由分块能量与位置时间线得到规划所需的权重、原始能量和位置。

use crate::energy::Energies;
use crate::error::{Error, Result};
use crate::scene::{Position, SceneInfo};

/// 一个输入对象在一个分析块内的规划权重、原始有效能量和位置。渲染属性从成员时间线按需读取。
///
/// 规划（选代表、质心、全局规划的代价）用 `weight`；判断对象在该块是否有声（交叉淡化、位置保持、
/// 渲染属性跟随哪些成员）用 `energy`。[`Weighting::Energy`](crate::Weighting::Energy) 下两者相同。
#[derive(Debug, Clone, Copy)]
pub(super) struct Source {
    pub(super) weight: f64,
    pub(super) energy: f64,
    pub(super) position: Position,
}

impl Source {
    /// 原始有效能量为正，即该块有声。
    pub(super) fn sounding(&self) -> bool {
        self.energy > 0.0
    }
}

/// 一个分析块：起点、中点和各输入对象的状态，顺序与输入场景一致。
#[derive(Debug)]
pub(super) struct Block {
    pub(super) start: u64,
    pub(super) middle: u64,
    pub(super) sources: Vec<Source>,
}

/// 由已校验的分块能量构造分析块。权重取规划权重，能量取原始有效能量，位置取块中点。
pub(super) fn blocks(input: &SceneInfo, energies: &Energies) -> Result<Vec<Block>> {
    let block_frames = energies.block_frames();
    let mut blocks = Vec::with_capacity(energies.block_count());
    let mut start = 0_u64;
    for index in 0..energies.block_count() {
        let length = block_frames.min(input.frames().saturating_sub(start));
        let middle = start
            .checked_add(length / 2)
            .ok_or(Error::SamplePositionOverflow)?;
        let mut total = 0.0_f64;
        let mut raw = 0.0_f64;
        let sources = input
            .objects()
            .iter()
            .zip(energies.weights())
            .zip(energies.rows())
            .map(|((object, weights), energies)| {
                let weight = weights.get(index).copied().unwrap_or(0.0);
                let energy = energies.get(index).copied().unwrap_or(0.0);
                total += weight;
                raw += energy;
                if !total.is_finite() || !raw.is_finite() {
                    return Err(Error::EnergyOverflow {
                        object: object.id(),
                    });
                }
                Ok(Source {
                    weight,
                    energy,
                    position: object.position().position_at(middle),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        blocks.push(Block {
            start,
            middle,
            sources,
        });
        start = start
            .checked_add(length)
            .ok_or(Error::SamplePositionOverflow)?;
    }
    Ok(blocks)
}

/// 直接由场景构造分析块，供单元测试使用。
#[cfg(test)]
pub(super) fn analyse(input: &crate::scene::Scene, block_frames: u64) -> Result<Vec<Block>> {
    blocks(&input.info(), &Energies::of(input, block_frames)?)
}
