extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_field::{PrimeCharacteristicRing, PrimeField32};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::util::reverse_matrix_index_bits;
use p3_util::log2_strict_usize;

/// GPU-accelerated DFT backend for BabyBear using zkMetal.
///
/// Falls back to the CPU `Radix2DFTSmallBatch` for small sizes or if the GPU is unavailable.
#[derive(Clone, Debug)]
pub struct ZkMetalDft {
    cpu: Radix2DFTSmallBatch<BabyBear>,
    gpu_min_log_n: u32,
}

impl Default for ZkMetalDft {
    fn default() -> Self {
        Self {
            cpu: Radix2DFTSmallBatch::default(),
            gpu_min_log_n: 10,
        }
    }
}

impl ZkMetalDft {
    pub fn new(max_fft_size: usize) -> Self {
        Self {
            cpu: Radix2DFTSmallBatch::new(max_fft_size),
            gpu_min_log_n: 10,
        }
    }

    fn try_gpu_dft_batch(&self, mat: &RowMajorMatrix<BabyBear>) -> Option<RowMajorMatrix<BabyBear>> {
        let height = mat.height();
        let width = mat.width();
        let log_n = log2_strict_usize(height) as u32;

        if log_n < self.gpu_min_log_n {
            return None;
        }

        // Pack columns contiguously: [col0_row0, col0_row1, ..., col1_row0, col1_row1, ...]
        let mut packed = vec![0u32; width * height];
        let values = &mat.values;
        for col in 0..width {
            let base = col * height;
            for row in 0..height {
                packed[base + row] = values[row * width + col].as_canonical_u32();
            }
        }

        // One FFI call for all columns
        zkmetal_sys::babybear_ntt_batch_auto(&mut packed, log_n, width as u32).ok()?;

        // Unpack back to row-major
        let mut result: Vec<BabyBear> = vec![BabyBear::ZERO; width * height];
        for col in 0..width {
            let base = col * height;
            for row in 0..height {
                result[row * width + col] = BabyBear::new(packed[base + row]);
            }
        }

        let mut out = RowMajorMatrix::new(result, width);
        reverse_matrix_index_bits(&mut out);
        Some(out)
    }
}

impl TwoAdicSubgroupDft<BabyBear> for ZkMetalDft {
    type Evaluations = RowMajorMatrix<BabyBear>;

    fn dft_batch(&self, mat: RowMajorMatrix<BabyBear>) -> Self::Evaluations {
        if let Some(result) = self.try_gpu_dft_batch(&mat) {
            return result;
        }
        self.cpu.dft_batch(mat)
    }

    fn idft_batch(&self, mat: RowMajorMatrix<BabyBear>) -> RowMajorMatrix<BabyBear> {
        // TODO: use zkMetal INTT when available and validated
        self.cpu.idft_batch(mat)
    }

    fn coset_lde_batch(
        &self,
        mat: RowMajorMatrix<BabyBear>,
        added_bits: usize,
        shift: BabyBear,
    ) -> Self::Evaluations {
        // coset_lde = idft -> zero-pad -> coset_shift -> dft
        // For now, use the default implementation which calls our dft_batch/idft_batch
        let coeffs = self.idft_batch(mat);
        let h = coeffs.height();
        let w = coeffs.width();
        let new_h = h << added_bits;
        let mut padded_values = coeffs.values;
        padded_values.resize(new_h * w, <BabyBear as PrimeCharacteristicRing>::ZERO);
        let padded = RowMajorMatrix::new(padded_values, w);
        self.coset_dft_batch(padded, shift)
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::SmallRng};

    use super::*;

    #[test]
    fn gpu_dft_matches_cpu() {
        let mut rng = SmallRng::seed_from_u64(42);
        let cpu_dft = Radix2DFTSmallBatch::<BabyBear>::default();
        let gpu_dft = ZkMetalDft { gpu_min_log_n: 0, ..Default::default() };

        for log_n in 2..=14 {
            let n = 1usize << log_n;
            let width = 4;
            let values: Vec<BabyBear> = (0..n * width).map(|_| rng.random()).collect();

            let cpu_result = cpu_dft.dft_batch(RowMajorMatrix::new(values.clone(), width));
            let gpu_result = gpu_dft.dft_batch(RowMajorMatrix::new(values, width));

            let cpu_vals = cpu_result.values;
            let gpu_vals = gpu_result.values;

            assert_eq!(cpu_vals.len(), gpu_vals.len(), "length mismatch at log_n={log_n}");
            for (i, (c, g)) in cpu_vals.iter().zip(gpu_vals.iter()).enumerate() {
                assert_eq!(c, g, "mismatch at index {i} for log_n={log_n}: cpu={c:?} gpu={g:?}");
            }
        }
    }
}
