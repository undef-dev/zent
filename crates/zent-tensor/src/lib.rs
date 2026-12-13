// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

//! Тензоры и числовые операции

mod scalar;
mod shape;
mod storage;
mod strides;
mod tensor;

pub use scalar::{
    ArithmeticError, Scalar, ScalarAbs, ScalarAdd, ScalarDiv, ScalarExp, ScalarLn, ScalarMul,
    ScalarNeg, ScalarPow, ScalarSqrt, ScalarSub, ScalarWrite,
};
pub use shape::{Shape, ShapeError};
pub use storage::Storage;
pub use strides::{Strides, StridesError};
pub use tensor::{Tensor, TensorError, TensorView};
