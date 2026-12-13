// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use crate::{ArithmeticError, Shape, ShapeError, StridesError};
use std::error::Error;
use std::fmt;

/// Ошибки при создании тензоров и выполнении операций над ними
#[derive(Debug, PartialEq, Eq)]
pub enum TensorError {
    /// Формы тензоров не совпадают
    ShapeMismatch { left: Shape, right: Shape },
    /// Формы тензоров несовместимы для поэлементной операции
    BroadcastMismatch { left: Shape, right: Shape },
    /// Формы тензоров несовместимы для умножения матриц
    MatmulMismatch { left: Shape, right: Shape },
    /// Число элементов хранилища не соответствует форме
    ElementCountMismatch { expected: usize, actual: usize },
    /// Номер оси выходит за пределы формы
    AxisOutOfBounds { axis: usize, rank: usize },
    /// Арифметическая ошибка элемента результата с линейным индексом
    Arithmetic {
        index: usize,
        source: ArithmeticError,
    },
    /// Не удалось вычислить шаги
    Strides(StridesError),
    /// Не удалось создать форму тензора
    Shape(ShapeError),
    /// Для среднего, минимума или максимума нет элементов
    EmptyReduction,
    /// Не удалось зарезервировать буфер для элементов тензора
    BufferReservationFailed {
        elements: usize,
        element_size: usize,
    },
}

impl From<StridesError> for TensorError {
    fn from(value: StridesError) -> Self {
        Self::Strides(value)
    }
}

impl From<ShapeError> for TensorError {
    fn from(value: ShapeError) -> Self {
        Self::Shape(value)
    }
}

impl Error for TensorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Arithmetic { source, .. } => Some(source),
            Self::Strides(error) => Some(error),
            Self::Shape(error) => Some(error),
            _ => None,
        }
    }
}

impl fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AxisOutOfBounds { axis, rank } => {
                write!(formatter, "axis {axis} out of bounds for rank {rank}")
            }

            Self::EmptyReduction => {
                write!(formatter, "cannot reduce an empty group")
            }

            Self::BufferReservationFailed {
                elements,
                element_size,
            } => {
                write!(
                    formatter,
                    "cannot reserve a buffer for {elements} elements of {element_size} bytes each"
                )
            }

            Self::Arithmetic { index, .. } => {
                write!(formatter, "arithmetic error at element {index}")
            }

            Self::ElementCountMismatch { expected, actual } => {
                write!(formatter, "expected {expected} elements, got {actual}")
            }

            Self::Strides(_) => {
                write!(formatter, "failed to compute tensor strides")
            }

            Self::ShapeMismatch { left, right } => {
                write!(
                    formatter,
                    "shape mismatch: {:?} and {:?}",
                    left.dims(),
                    right.dims()
                )
            }

            Self::BroadcastMismatch { left, right } => {
                write!(
                    formatter,
                    "incompatible broadcast shapes: {:?} and {:?}",
                    left.dims(),
                    right.dims()
                )
            }

            Self::MatmulMismatch { left, right } => {
                write!(
                    formatter,
                    "incompatible matmul shapes: {:?} and {:?}",
                    left.dims(),
                    right.dims()
                )
            }

            Self::Shape(error) => {
                write!(formatter, "invalid tensor shape: {error}")
            }
        }
    }
}
