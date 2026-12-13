// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

mod arithmetic;
mod broadcast;
mod error;
mod index;
mod map;
mod matmul;
mod power;
mod reduce;
mod reshape;
mod scalar;
mod unary;
mod view;

use crate::{Scalar, Shape, Storage, Strides};

pub use error::TensorError;
pub use view::TensorView;

/// Тензор с собственным хранилищем
#[derive(Debug)]
pub struct Tensor<T> {
    shape: Shape,
    strides: Strides,
    storage: Storage<T>,
}

impl<T> Tensor<T> {
    /// Создаёт тензор из формы и хранилища
    pub fn new(shape: Shape, storage: Storage<T>) -> Result<Self, TensorError> {
        let expected = shape.numel();
        let actual = storage.len();

        if actual != expected {
            return Err(TensorError::ElementCountMismatch { expected, actual });
        }

        let strides = Strides::from_shape(&shape)?;

        Ok(Self {
            shape,
            strides,
            storage,
        })
    }

    /// Создаёт тензор из формы и вектора
    pub fn from_vec(shape: Shape, values: Vec<T>) -> Result<Self, TensorError> {
        Self::new(shape, Storage::from_vec(values))
    }

    /// Создаёт тензор из значений, возвращаемых функцией
    pub fn from_fn<F>(shape: Shape, make_value: F) -> Result<Self, TensorError>
    where
        F: FnMut() -> T,
    {
        let strides = Strides::from_shape(&shape)?;
        let mut values = Self::reserve_buffer(shape.numel())?;

        values.resize_with(shape.numel(), make_value);

        Ok(Self {
            shape,
            strides,
            storage: Storage::from_vec(values),
        })
    }

    /// Форма тензора
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Шаги по осям тензора
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Возвращает число осей тензора
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Возвращает число элементов тензора
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Проверяет, что хранилище тензора не содержит элементов
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Чтение значений тензора
    pub fn as_slice(&self) -> &[T] {
        self.storage.as_slice()
    }

    /// Изменение значений тензора
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.storage.as_mut_slice()
    }

    /// Резервирует память для элементов до начала вычислений
    fn reserve_buffer(elements: usize) -> Result<Vec<T>, TensorError> {
        let mut values = Vec::new();

        values
            .try_reserve_exact(elements)
            .map_err(|_| TensorError::BufferReservationFailed {
                elements,
                element_size: size_of::<T>(),
            })?;

        Ok(values)
    }

    /// Возвращает ошибку, если формы тензоров различаются
    fn ensure_same_shape<U>(&self, rhs: &Tensor<U>) -> Result<(), TensorError> {
        if self.shape() != rhs.shape() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape().clone(),
                right: rhs.shape().clone(),
            });
        }
        Ok(())
    }
}

impl<T: Scalar> Tensor<T> {
    /// Создаёт тензор заданной формы, заполненный нулями
    pub fn zeros(shape: Shape) -> Result<Self, TensorError> {
        Self::from_fn(shape, || T::ZERO)
    }

    /// Создаёт тензор заданной формы, заполненный единицами
    pub fn ones(shape: Shape) -> Result<Self, TensorError> {
        Self::from_fn(shape, || T::ONE)
    }
}
