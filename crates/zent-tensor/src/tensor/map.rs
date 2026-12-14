// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use super::{
    Tensor, TensorError,
    broadcast::{Broadcast, broadcast_shape},
};
use crate::{ArithmeticError, ScalarWrite};

impl<F> ScalarWrite<F> {
    /// Возвращает функцию записи или `None`, если результат нужно подготовить отдельно
    #[inline]
    fn writer(
        self,
        validate: impl FnOnce() -> Result<(), TensorError>,
    ) -> Result<Option<F>, TensorError> {
        match self {
            Self::Direct(write) => Ok(Some(write)),
            Self::Validate(write) => {
                validate()?;
                Ok(Some(write))
            }
            Self::Stage => Ok(None),
        }
    }
}

impl<T, U: Copy> ScalarWrite<fn(T, U) -> T> {
    /// Фиксирует правый аргумент для операций со скаляром
    pub(super) fn with_rhs(self, rhs: U) -> ScalarWrite<impl Fn(T) -> T> {
        let bind = |write: fn(T, U) -> T| move |x| write(x, rhs);

        match self {
            Self::Direct(write) => ScalarWrite::Direct(bind(write)),
            Self::Validate(write) => ScalarWrite::Validate(bind(write)),
            Self::Stage => ScalarWrite::Stage,
        }
    }
}

/// Порядок проверки пар при выборе `ScalarWrite::Validate`
pub(super) enum Check {
    /// Для сложения, вычитания и умножения проверяем сразу всю плотную строку
    Row,
    /// Для деления и степени останавливаемся при первой ошибке
    Element,
}

/// Для одного результата достаточно локальной переменной
enum Staged<T> {
    Single(T),
    Many(Vec<T>),
}

impl<T: Copy> Staged<T> {
    /// Копирует готовые значения в прежний буфер
    fn copy_to(self, output: &mut [T]) {
        match self {
            Self::Single(value) => output[0] = value,
            Self::Many(values) => output.copy_from_slice(&values),
        }
    }
}

impl<T: Copy> Tensor<T> {
    /// Возвращает новый тензор, применяя операцию к каждому элементу
    pub(super) fn try_map(
        &self,
        operation: impl FnMut(T) -> Result<T, ArithmeticError>,
    ) -> Result<Self, TensorError> {
        let values = self.map_values(operation)?;
        Self::from_vec(self.shape.clone(), values)
    }

    /// Собирает значения для нового тензора или временного буфера
    fn map_values(
        &self,
        mut operation: impl FnMut(T) -> Result<T, ArithmeticError>,
    ) -> Result<Vec<T>, TensorError> {
        let mut values = Self::reserve_buffer(self.numel())?;

        for (index, &value) in self.as_slice().iter().enumerate() {
            values.push(
                operation(value).map_err(|source| TensorError::Arithmetic { index, source })?,
            );
        }

        Ok(values)
    }

    /// Проверяет унарную операцию до первого изменения буфера
    #[inline(never)]
    fn validate_map(
        &self,
        mut operation: impl FnMut(T) -> Result<T, ArithmeticError>,
    ) -> Result<(), TensorError> {
        for (index, &value) in self.as_slice().iter().enumerate() {
            operation(value).map_err(|source| TensorError::Arithmetic { index, source })?;
        }
        Ok(())
    }

    /// Вычисляет значения один раз, пока исходные данные доступны для чтения
    fn stage_map(
        &self,
        mut operation: impl FnMut(T) -> Result<T, ArithmeticError>,
    ) -> Result<Staged<T>, TensorError> {
        if let &[value] = self.as_slice() {
            let result =
                operation(value).map_err(|source| TensorError::Arithmetic { index: 0, source })?;
            return Ok(Staged::Single(result));
        }
        self.map_values(operation).map(Staged::Many)
    }

    /// Меняет элементы на месте, сохраняя исходные значения при ошибке
    #[inline]
    pub(super) fn try_map_assign(
        &mut self,
        mut operation: impl FnMut(T) -> Result<T, ArithmeticError>,
        mode: ScalarWrite<impl Fn(T) -> T>,
    ) -> Result<(), TensorError> {
        let Some(write) = mode.writer(|| self.validate_map(&mut operation))? else {
            let staged = self.stage_map(operation)?;
            staged.copy_to(self.as_mut_slice());
            return Ok(());
        };

        let values = self.as_mut_slice();
        for value in values {
            *value = write(*value);
        }
        Ok(())
    }

    /// Записывает результат в готовый тензор той же формы
    #[inline]
    pub(super) fn try_map_into(
        &self,
        output: &mut Self,
        mut operation: impl FnMut(T) -> Result<T, ArithmeticError>,
        mode: ScalarWrite<impl Fn(T) -> T>,
    ) -> Result<(), TensorError> {
        self.ensure_same_shape(output)?;

        let Some(write) = mode.writer(|| self.validate_map(&mut operation))? else {
            let staged = self.stage_map(operation)?;
            staged.copy_to(output.as_mut_slice());
            return Ok(());
        };

        let values = output.as_mut_slice();
        for (target, &value) in values.iter_mut().zip(self.as_slice()) {
            *target = write(value);
        }
        Ok(())
    }

    /// Возвращает новый тензор, применяя операцию к парам элементов
    pub(super) fn try_zip_map<U: Copy>(
        &self,
        rhs: &Tensor<U>,
        operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
    ) -> Result<Self, TensorError> {
        // Для форм [2, 1] и [3] получаем [2, 3], всего шесть элементов
        let shape = broadcast_shape(self.shape(), rhs.shape())?;
        let broadcast = Broadcast::new(self, rhs, &shape);
        let values = self.zip_values(rhs, &broadcast, shape.numel(), operation)?;

        Self::from_vec(shape, values)
    }

    /// Собирает парные результаты за один проход по общей форме
    fn zip_values<U: Copy>(
        &self,
        rhs: &Tensor<U>,
        broadcast: &Broadcast<'_>,
        count: usize,
        mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
    ) -> Result<Vec<T>, TensorError> {
        let mut values = Self::reserve_buffer(count)?;

        // По двум диапазонам берём срезы входов для очередной строки результата
        for (left, right) in broadcast.rows() {
            // Начало новой строки = число уже записанных элементов
            let start = values.len();
            let left = &self.as_slice()[left];
            let right = &rhs.as_slice()[right];

            // Сразу размещаем левую строку в буфере результата
            if let [value] = left {
                // Для столбца [[1], [2]] и строки [10, 20, 30] сначала добавляем [1, 1, 1]
                values.resize_with(start + right.len(), || *value);
            } else {
                values.extend_from_slice(left);
            }

            // Обновляем только добавленную строку, при сложении получаем [11, 21, 31]
            apply_row_assign(&mut values[start..], right, start, &mut operation)?;
        }

        Ok(values)
    }

    /// Вычисляет все пары до первого изменения буфера
    fn stage_pairs<U: Copy>(
        &self,
        rhs: &Tensor<U>,
        broadcast: &Broadcast<'_>,
        count: usize,
        mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
    ) -> Result<Staged<T>, TensorError> {
        if count == 1 {
            let result = operation(self.as_slice()[0], rhs.as_slice()[0])
                .map_err(|source| TensorError::Arithmetic { index: 0, source })?;
            return Ok(Staged::Single(result));
        }
        self.zip_values(rhs, broadcast, count, operation)
            .map(Staged::Many)
    }

    /// Меняет элементы по парам без изменения формы левого тензора
    #[inline]
    pub(super) fn try_zip_map_assign<U: Copy>(
        &mut self,
        rhs: &Tensor<U>,
        mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
        mode: ScalarWrite<fn(T, U) -> T>,
        check: Check,
    ) -> Result<(), TensorError> {
        // Результат должен поместиться в левый тензор без изменения его формы
        let shape = broadcast_shape(self.shape(), rhs.shape())?;

        // Например, для [2, 1] и [3] нужна форма [2, 3], поэтому запись на месте невозможна
        if self.shape() != &shape {
            return Err(TensorError::ShapeMismatch {
                left: shape,
                right: self.shape().clone(),
            });
        }

        let broadcast = Broadcast::new(self, rhs, &shape);

        let Some(write) =
            mode.writer(|| self.validate_pairs(rhs, &broadcast, &mut operation, check))?
        else {
            let staged = self.stage_pairs(rhs, &broadcast, shape.numel(), operation)?;
            staged.copy_to(self.as_mut_slice());
            return Ok(());
        };

        let values = self.as_mut_slice();
        for (left, right) in broadcast.rows() {
            // Формы совпадают, поэтому начало левой строки = начало строки результата
            let start = left.start;
            apply_row_assign(&mut values[left], &rhs.as_slice()[right], start, |x, y| {
                Ok(write(x, y))
            })?;
        }
        Ok(())
    }

    /// Записывает результат парных операций в готовый тензор
    #[inline]
    pub(super) fn try_zip_map_into<U: Copy>(
        &self,
        rhs: &Tensor<U>,
        output: &mut Self,
        mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
        mode: ScalarWrite<fn(T, U) -> T>,
        check: Check,
    ) -> Result<(), TensorError> {
        // Сверяем форму готового тензора с общей формой двух входов
        let shape = broadcast_shape(self.shape(), rhs.shape())?;

        if output.shape() != &shape {
            return Err(TensorError::ShapeMismatch {
                left: shape,
                right: output.shape().clone(),
            });
        }

        let broadcast = Broadcast::new(self, rhs, &shape);

        let Some(write) =
            mode.writer(|| self.validate_pairs(rhs, &broadcast, &mut operation, check))?
        else {
            let staged = self.stage_pairs(rhs, &broadcast, shape.numel(), operation)?;
            staged.copy_to(output.as_mut_slice());
            return Ok(());
        };

        let values = output.as_mut_slice();
        // Для матрицы и столбца каждой строке слева соответствует одно значение справа
        if let ([rows, width], [count, 1]) = (self.shape().dims(), rhs.shape().dims())
            && rows == count
            && *rows > 1
            && *width > 1
        {
            let input = self.as_slice().chunks_exact(*width);
            let result = values.chunks_exact_mut(*width);

            for ((x, dst), y) in input.zip(result).zip(rhs.as_slice()) {
                apply_row_into(x, std::slice::from_ref(y), dst, write)?;
            }
            return Ok(());
        }

        // В общем случае входные строки могут повторяться
        let mut start = 0;
        for (left, right) in broadcast.rows() {
            let end = start + left.len().max(right.len());
            apply_row_into(
                &self.as_slice()[left],
                &rhs.as_slice()[right],
                &mut values[start..end],
                write,
            )?;
            start = end;
        }
        Ok(())
    }

    /// Проверяет все пары до первого изменения существующего буфера
    fn validate_pairs<U: Copy>(
        &self,
        rhs: &Tensor<U>,
        broadcast: &Broadcast<'_>,
        mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
        check: Check,
    ) -> Result<(), TensorError> {
        // Для входов [2, 1] и [3] проверяем сначала индексы 0..3, затем 3..6
        let mut start = 0;
        for (left, right) in broadcast.rows() {
            let left = &self.as_slice()[left];
            let right = &rhs.as_slice()[right];
            let end = start + left.len().max(right.len());

            // Оператор & проверяет все пары без раннего выхода и позволяет векторизовать цикл
            // Если проверка не прошла, обычный обход ниже найдёт индекс первой ошибки
            if matches!(check, Check::Row)
                && left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .fold(true, |valid, (&x, &y)| valid & operation(x, y).is_ok())
            {
                start = end;
                continue;
            }

            visit_row(left, right, start..end, |index, x, y| {
                operation(x, y)
                    .map(|_| ())
                    .map_err(|source| TensorError::Arithmetic { index, source })
            })?;

            start = end;
        }

        Ok(())
    }
}

/// Применяет операцию к двум строкам и записывает результат в левую
fn apply_row_assign<T: Copy, U: Copy>(
    left_row: &mut [T],
    right_row: &[U],
    start: usize,
    mut operation: impl FnMut(T, U) -> Result<T, ArithmeticError>,
) -> Result<(), TensorError> {
    // В обоих вариантах обхода заменяем левое значение только после успешного вычисления
    let mut apply = |col: usize, value: &mut T, rhs| -> Result<(), TensorError> {
        // Индекс ошибки = начало строки + номер столбца
        // Для формы [2, 3] у второго элемента второй строки индекс = 3 + 1 = 4
        *value = operation(*value, rhs).map_err(|source| TensorError::Arithmetic {
            index: start + col,
            source,
        })?;
        Ok(())
    };

    // Левая строка уже имеет ширину результата, поэтому проверяем только правую
    if let [rhs] = right_row {
        // Одно правое значение используем для всех столбцов без создания отдельной строки
        for (col, value) in left_row.iter_mut().enumerate() {
            apply(col, value, *rhs)?;
        }
    } else {
        // Здесь строки равны по длине, поэтому zip соединяет значения из одного столбца
        for (col, (value, &rhs)) in left_row.iter_mut().zip(right_row).enumerate() {
            apply(col, value, rhs)?;
        }
    }

    Ok(())
}

/// Записывает результат операции в отдельную строку, сохраняя оба входа
#[inline]
fn apply_row_into<T: Copy, U: Copy>(
    left_row: &[T],
    right_row: &[U],
    output_row: &mut [T],
    write: impl Fn(T, U) -> T,
) -> Result<(), TensorError> {
    visit_row(
        left_row,
        right_row,
        output_row.iter_mut(),
        |target, x, y| {
            *target = write(x, y);
            Ok(())
        },
    )
}

/// Сопоставляет каждой паре значений индекс результата при проверке или место при записи
fn visit_row<T: Copy, U: Copy, S>(
    left_row: &[T],
    right_row: &[U],
    slots: impl Iterator<Item = S>,
    mut visit: impl FnMut(S, T, U) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    // Один раз для всей строки выбираем, какой из входов нужно повторять
    if let [y] = right_row {
        // Одно правое значение повторяем для всех элементов левой строки
        // Для [10, 20, 30] и [1] получаем пары (10, 1), (20, 1), (30, 1)
        for (slot, &x) in slots.zip(left_row) {
            visit(slot, x, *y)?;
        }
    } else if let [x] = left_row {
        // Одно левое значение повторяем для всех элементов правой строки
        // Для [1] и [10, 20, 30] получаем пары (1, 10), (1, 20), (1, 30)
        for (slot, &y) in slots.zip(right_row) {
            visit(slot, *x, y)?;
        }
    } else {
        // Строки равны по длине, поэтому zip соединяет значения из одного столбца
        // Для [10, 20, 30] и [1, 2, 3] получаем пары (10, 1), (20, 2), (30, 3)
        let pairs = left_row.iter().zip(right_row);
        for (slot, (&x, &y)) in slots.zip(pairs) {
            visit(slot, x, y)?;
        }
    }

    Ok(())
}
