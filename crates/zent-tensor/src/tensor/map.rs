// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use super::{
    Tensor, TensorError,
    broadcast::{BroadcastIndices, broadcast_shape, broadcast_strides},
};
use crate::ArithmeticError;

impl<T: Copy> Tensor<T> {
    /// Возвращает новый тензор, применяя операцию к каждому элементу
    pub(super) fn try_map<F>(&self, mut operation: F) -> Result<Self, TensorError>
    where
        F: FnMut(T) -> Result<T, ArithmeticError>,
    {
        let mut values = Self::reserve_buffer(self.numel())?;

        self.as_slice()
            .iter()
            .enumerate()
            .try_for_each(|(index, &value)| {
                values.push(
                    operation(value).map_err(|source| TensorError::Arithmetic { index, source })?,
                );
                Ok::<(), TensorError>(())
            })?;

        Self::from_vec(self.shape.clone(), values)
    }

    /// Меняет элементы после проверки всех вычислений
    pub(super) fn try_map_assign<F>(&mut self, mut operation: F) -> Result<(), TensorError>
    where
        F: FnMut(T) -> Result<T, ArithmeticError>,
    {
        self.as_slice()
            .iter()
            .enumerate()
            .try_for_each(|(index, &value)| {
                operation(value)
                    .map(|_| ())
                    .map_err(|source| TensorError::Arithmetic { index, source })
            })?;

        self.as_mut_slice().iter_mut().for_each(|value| {
            *value = operation(*value).expect("scalar operation failed after validation");
        });

        Ok(())
    }

    /// Записывает результат в готовый тензор после проверки всех вычислений
    pub(super) fn try_map_into<F>(
        &self,
        output: &mut Self,
        mut operation: F,
    ) -> Result<(), TensorError>
    where
        F: FnMut(T) -> Result<T, ArithmeticError>,
    {
        self.ensure_same_shape(output)?;

        self.as_slice()
            .iter()
            .enumerate()
            .try_for_each(|(index, &value)| {
                operation(value)
                    .map(|_| ())
                    .map_err(|source| TensorError::Arithmetic { index, source })
            })?;

        output
            .as_mut_slice()
            .iter_mut()
            .zip(self.as_slice())
            .for_each(|(target, &value)| {
                *target = operation(value).expect("scalar operation failed after validation");
            });

        Ok(())
    }

    /// Возвращает новый тензор, применяя операцию к парам элементов
    pub(super) fn try_zip_map<U: Copy, F>(
        &self,
        rhs: &Tensor<U>,
        mut operation: F,
    ) -> Result<Self, TensorError>
    where
        F: FnMut(T, U) -> Result<T, ArithmeticError>,
    {
        let shape = broadcast_shape(self.shape(), rhs.shape())?;
        let left_strides = broadcast_strides(self.shape(), self.strides(), &shape);
        let right_strides = broadcast_strides(rhs.shape(), rhs.strides(), &shape);
        let mut values = Self::reserve_buffer(shape.numel())?;

        BroadcastIndices::new(&shape, &left_strides, &right_strides)
            .enumerate()
            .try_for_each(|(index, (left_index, right_index))| {
                values.push(
                    operation(self.as_slice()[left_index], rhs.as_slice()[right_index])
                        .map_err(|source| TensorError::Arithmetic { index, source })?,
                );
                Ok::<(), TensorError>(())
            })?;

        Self::from_vec(shape, values)
    }

    /// Меняет элементы по парам после проверки всех вычислений
    pub(super) fn try_zip_map_assign<U: Copy, F>(
        &mut self,
        rhs: &Tensor<U>,
        mut operation: F,
    ) -> Result<(), TensorError>
    where
        F: FnMut(T, U) -> Result<T, ArithmeticError>,
    {
        let shape = broadcast_shape(self.shape(), rhs.shape())?;

        if self.shape() != &shape {
            return Err(TensorError::ShapeMismatch {
                left: shape,
                right: self.shape().clone(),
            });
        }

        let left_strides = broadcast_strides(self.shape(), self.strides(), &shape);
        let right_strides = broadcast_strides(rhs.shape(), rhs.strides(), &shape);

        BroadcastIndices::new(&shape, &left_strides, &right_strides)
            .enumerate()
            .try_for_each(|(index, (left_index, right_index))| {
                operation(self.as_slice()[left_index], rhs.as_slice()[right_index])
                    .map(|_| ())
                    .map_err(|source| TensorError::Arithmetic { index, source })
            })?;

        BroadcastIndices::new(&shape, &left_strides, &right_strides).for_each(
            |(left_index, right_index)| {
                let left = &mut self.as_mut_slice()[left_index];
                *left = operation(*left, rhs.as_slice()[right_index])
                    .expect("scalar operation failed after validation");
            },
        );

        Ok(())
    }

    /// Записывает результат парных операций после проверки всех вычислений
    pub(super) fn try_zip_map_into<U: Copy, F>(
        &self,
        rhs: &Tensor<U>,
        output: &mut Self,
        mut operation: F,
    ) -> Result<(), TensorError>
    where
        F: FnMut(T, U) -> Result<T, ArithmeticError>,
    {
        let shape = broadcast_shape(self.shape(), rhs.shape())?;

        if output.shape() != &shape {
            return Err(TensorError::ShapeMismatch {
                left: shape,
                right: output.shape().clone(),
            });
        }

        let left_strides = broadcast_strides(self.shape(), self.strides(), &shape);
        let right_strides = broadcast_strides(rhs.shape(), rhs.strides(), &shape);

        BroadcastIndices::new(&shape, &left_strides, &right_strides)
            .enumerate()
            .try_for_each(|(index, (left_index, right_index))| {
                operation(self.as_slice()[left_index], rhs.as_slice()[right_index])
                    .map(|_| ())
                    .map_err(|source| TensorError::Arithmetic { index, source })
            })?;

        output
            .as_mut_slice()
            .iter_mut()
            .zip(BroadcastIndices::new(&shape, &left_strides, &right_strides))
            .for_each(|(target, (left_index, right_index))| {
                *target = operation(self.as_slice()[left_index], rhs.as_slice()[right_index])
                    .expect("scalar operation failed after validation");
            });

        Ok(())
    }
}
