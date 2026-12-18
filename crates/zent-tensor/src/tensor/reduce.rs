// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::cmp::Ordering;

use super::{Tensor, TensorError, TensorView};
use crate::{ArithmeticError, Scalar, ScalarAdd, Shape, Storage, Strides};

/// Заимствует вход без копирования его формы, шагов и элементов
enum Input<'a, T> {
    Dense(&'a Tensor<T>),
    View(&'a TensorView<'a, T>),
}

// У обоих входов одинаковые операции и плотный результат
macro_rules! impl_reductions {
    ($input:ty, $kind:ident) => {
        impl<T: Copy> $input {
            /// Возвращает сумму всех элементов как скалярный тензор
            pub fn try_sum(&self) -> Result<Tensor<T>, TensorError>
            where
                T: Scalar + ScalarAdd,
            {
                Input::$kind(self).reduce(None, false, Some(T::ZERO), T::try_add)
            }

            /// Возвращает суммы по оси, сохраняя её размером 1 при keep_dims
            pub fn try_sum_axis(
                &self,
                axis: usize,
                keep_dims: bool,
            ) -> Result<Tensor<T>, TensorError>
            where
                T: Scalar + ScalarAdd,
            {
                Input::$kind(self).reduce(Some(axis), keep_dims, Some(T::ZERO), T::try_add)
            }

            /// Возвращает минимум всех элементов как скалярный тензор
            pub fn try_min(&self) -> Result<Tensor<T>, TensorError>
            where
                T: PartialOrd,
            {
                Input::$kind(self).reduce(None, false, None, minimum)
            }

            /// Возвращает минимумы по оси, сохраняя её размером 1 при keep_dims
            pub fn try_min_axis(
                &self,
                axis: usize,
                keep_dims: bool,
            ) -> Result<Tensor<T>, TensorError>
            where
                T: PartialOrd,
            {
                Input::$kind(self).reduce(Some(axis), keep_dims, None, minimum)
            }

            /// Возвращает максимум всех элементов как скалярный тензор
            pub fn try_max(&self) -> Result<Tensor<T>, TensorError>
            where
                T: PartialOrd,
            {
                Input::$kind(self).reduce(None, false, None, maximum)
            }

            /// Возвращает максимумы по оси, сохраняя её размером 1 при keep_dims
            pub fn try_max_axis(
                &self,
                axis: usize,
                keep_dims: bool,
            ) -> Result<Tensor<T>, TensorError>
            where
                T: PartialOrd,
            {
                Input::$kind(self).reduce(Some(axis), keep_dims, None, maximum)
            }
        }
    };
}

impl_reductions!(Tensor<T>, Dense);
impl_reductions!(TensorView<'_, T>, View);

impl<T: Copy> Input<'_, T> {
    fn shape(&self) -> &Shape {
        match self {
            Self::Dense(tensor) => tensor.shape(),
            Self::View(view) => view.shape(),
        }
    }

    /// Проверяет номер оси и возвращает число элементов в одной группе
    fn group_size(&self, axis: Option<usize>) -> Result<usize, TensorError> {
        let shape = self.shape();
        match axis {
            Some(axis) => shape
                .dims()
                .get(axis)
                .copied()
                .ok_or(TensorError::AxisOutOfBounds {
                    axis,
                    rank: shape.rank(),
                }),
            None => Ok(shape.numel()),
        }
    }

    /// Собирает по одному результату для каждой группы элементов
    fn reduce(
        &self,
        axis: Option<usize>,
        keep_dims: bool,
        initial: Option<T>,
        mut operation: impl FnMut(T, T) -> Result<T, ArithmeticError>,
    ) -> Result<Tensor<T>, TensorError> {
        let count = self.group_size(axis)?;
        let shape = match axis {
            Some(axis) => {
                let mut dims = self.shape().dims().to_vec();
                if keep_dims {
                    dims[axis] = 1;
                } else {
                    dims.remove(axis);
                }
                Shape::new(dims)?
            }
            None => Shape::new(vec![])?,
        };

        // У пустого представления начало может лежать за концом буфера
        if count == 0 {
            let value = initial.ok_or(TensorError::EmptyReduction)?;
            return Tensor::from_fn(shape, || value);
        }

        let strides = Strides::from_shape(&shape)?;
        let mut values = Tensor::reserve_buffer(shape.numel())?;

        match (self, axis) {
            (Self::Dense(tensor), axis) => {
                let step = axis.map_or(1, |i| tensor.strides().as_slice()[i]);

                // В плотном блоке соседние группы начинаются со смещениями от 0 до step - 1
                for index in 0..shape.numel() {
                    let start = index / step * count * step + index % step;
                    let group = (0..count).map(|pos| tensor.as_slice()[start + pos * step]);
                    values.push(fold_group(group, initial, &mut operation, index)?);
                }
            }
            (Self::View(view), Some(axis)) => {
                for (index, group) in view.groups(axis).enumerate() {
                    values.push(fold_group(group.copied(), initial, &mut operation, index)?);
                }
            }
            (Self::View(view), None) => {
                // Порядок сложения влияет на округление и переполнение
                let value = match view.as_slice() {
                    Some(data) => fold_group(data.iter().copied(), initial, &mut operation, 0)?,
                    None => fold_group(view.elements().copied(), initial, &mut operation, 0)?,
                };
                values.push(value);
            }
        }

        debug_assert_eq!(values.len(), shape.numel());

        Ok(Tensor {
            shape,
            strides,
            storage: Storage::from_vec(values),
        })
    }
}

/// Начинает сумму с нуля, а минимум и максимум с первого элемента группы
fn fold_group<T>(
    mut group: impl Iterator<Item = T>,
    initial: Option<T>,
    operation: &mut impl FnMut(T, T) -> Result<T, ArithmeticError>,
    index: usize,
) -> Result<T, TensorError> {
    let first = initial
        .or_else(|| group.next())
        .ok_or(TensorError::EmptyReduction)?;

    group
        .try_fold(first, operation)
        .map_err(|source| TensorError::Arithmetic { index, source })
}

/// Выбирает крайнее значение и сохраняет встретившийся NaN
fn select_extreme<T: Copy + PartialOrd>(current: T, value: T, desired: Ordering) -> T {
    match value.partial_cmp(&current) {
        Some(ordering) if ordering == desired => value,
        None if current.partial_cmp(&current).is_some() => value,
        _ => current,
    }
}

fn minimum<T: Copy + PartialOrd>(current: T, value: T) -> Result<T, ArithmeticError> {
    Ok(select_extreme(current, value, Ordering::Less))
}

fn maximum<T: Copy + PartialOrd>(current: T, value: T) -> Result<T, ArithmeticError> {
    Ok(select_extreme(current, value, Ordering::Greater))
}

macro_rules! impl_mean {
    ($input:ty, $kind:ident, $ty:ty) => {
        impl $input {
            /// Возвращает среднее всех элементов как скалярный тензор
            pub fn try_mean(&self) -> Result<Tensor<$ty>, TensorError> {
                self.mean_over(None, false)
            }

            /// Возвращает средние по оси, сохраняя её размером 1 при keep_dims
            pub fn try_mean_axis(
                &self,
                axis: usize,
                keep_dims: bool,
            ) -> Result<Tensor<$ty>, TensorError> {
                self.mean_over(Some(axis), keep_dims)
            }

            /// Делит суммы групп на число элементов каждой группы
            fn mean_over(
                &self,
                axis: Option<usize>,
                keep_dims: bool,
            ) -> Result<Tensor<$ty>, TensorError> {
                let input = Input::$kind(self);
                let count = input.group_size(axis)?;

                if count == 0 {
                    return Err(TensorError::EmptyReduction);
                }

                let mut result = input.reduce(axis, keep_dims, Some(0.0), ScalarAdd::try_add)?;
                let divisor = count as $ty;

                result
                    .as_mut_slice()
                    .iter_mut()
                    .for_each(|sum| *sum /= divisor);

                Ok(result)
            }
        }
    };
}

impl_mean!(Tensor<f32>, Dense, f32);
impl_mean!(Tensor<f64>, Dense, f64);
impl_mean!(TensorView<'_, f32>, View, f32);
impl_mean!(TensorView<'_, f64>, View, f64);
