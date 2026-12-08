// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use std::fmt;

/// Ошибки квантования
#[derive(Debug, PartialEq, Eq)]
pub enum QuantizationError {
    /// Значение по указанному индексу не является конечным
    NonFiniteValue { index: usize },
    /// Масштаб ненулевых значений округлился до нуля
    ScaleUnderflow,
    /// Масштаб не является конечным положительным числом
    InvalidScale,
    /// Входное значение не является конечным
    NonFiniteInput,
    /// Результат восстановления не является конечным
    NonFiniteResult,
    /// Код выходит за пределы знакового четырёхбитного числа
    InvalidInt4Code { code: i8 },
    /// Число байтов не соответствует числу четырёхбитных кодов
    PackedLengthMismatch { expected: usize, actual: usize },
}

impl Error for QuantizationError {}

impl fmt::Display for QuantizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { index } => {
                write!(formatter, "non-finite value at index {index}")
            }
            Self::ScaleUnderflow => {
                write!(formatter, "quantization scale rounded to zero")
            }
            Self::InvalidScale => {
                write!(formatter, "scale must be finite and positive")
            }
            Self::NonFiniteInput => {
                write!(formatter, "non-finite input value")
            }
            Self::NonFiniteResult => {
                write!(formatter, "dequantized value is not finite")
            }
            Self::InvalidInt4Code { code } => {
                write!(formatter, "INT4 code {code} is outside -8..=7")
            }
            Self::PackedLengthMismatch { expected, actual } => {
                write!(formatter, "expected {expected} packed bytes, got {actual}")
            }
        }
    }
}
