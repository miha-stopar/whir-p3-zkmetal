#![cfg_attr(not(feature = "gpu-metal"), no_std)]
extern crate alloc;

pub use p3_whir::{constraints, fiat_shamir, parameters, sumcheck};
pub mod whir;

#[cfg(feature = "gpu-metal")]
pub mod gpu_dft;
