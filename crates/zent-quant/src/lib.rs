// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

//! Примитивы квантования

mod error;
pub mod int4;
pub mod int8;
mod symmetric;

pub use error::QuantizationError;
pub use int8::{dequantize, quantize, symmetric_scale};
