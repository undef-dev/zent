// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

mod cpu;

use super::{Tensor, TensorError};
use crate::{Scalar, ScalarAdd, ScalarMul, Shape, Storage, Strides};

impl<T: Copy> Tensor<T> {
    /// Возвращает произведение матриц `[rows, inner]` и `[inner, cols]` в новом тензоре `[rows, cols]`
    pub fn try_matmul(&self, rhs: &Self) -> Result<Self, TensorError>
    where
        T: Scalar + ScalarMul + ScalarAdd,
    {
        let (rows, inner, cols) = match (self.shape().dims(), rhs.shape().dims()) {
            ([rows, left_cols], [right_rows, cols]) if left_cols == right_rows => {
                (*rows, *left_cols, *cols)
            }
            _ => {
                return Err(TensorError::MatmulMismatch {
                    left: self.shape().clone(),
                    right: rhs.shape().clone(),
                });
            }
        };

        let shape = Shape::new(vec![rows, cols])?;
        let strides = Strides::from_shape(&shape)?;

        // Резервируем место для всего результата
        let mut values = Self::reserve_buffer(shape.numel())?;

        if inner == 0 {
            // Сумма без слагаемых равна нулю, поэтому для форм [2, 0] и [0, 3] получаем шесть нулей
            values.resize_with(shape.numel(), || T::ZERO);
        } else if shape.numel() != 0 {
            // Для непустого результата выбираем порядок обхода по числу столбцов
            cpu::multiply(self.as_slice(), rhs.as_slice(), inner, cols, &mut values)?;
        }

        Ok(Self {
            shape,
            strides,
            storage: Storage::from_vec(values),
        })
    }
}
