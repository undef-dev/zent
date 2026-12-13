// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::ops::Range;

use crate::{
    Shape, Strides, Tensor,
    TensorError::{self, BroadcastMismatch},
};

/// Определяет, какие участки двух буферов читать для каждой строки результата
pub(super) struct Broadcast<'a> {
    outer_dims: &'a [usize],
    left_strides: Vec<usize>,
    right_strides: Vec<usize>,
    left_width: usize,
    right_width: usize,
    rows: usize,
}

impl<'a> Broadcast<'a> {
    /// Готовит обход по общей форме без копирования повторяющихся элементов
    pub(super) fn new<T, U>(left: &Tensor<T>, right: &Tensor<U>, shape: &'a Shape) -> Self {
        let count = shape.numel();

        // 1. Если каждый вход читается целиком или повторяет одно значение, хватит одной строки
        let fits_one_row = |len| len == count || len == 1;
        if count == 0 || (fits_one_row(left.numel()) && fits_one_row(right.numel())) {
            // Для пустого результата строк нет, а для одной строки переходы между осями не нужны
            return Self {
                outer_dims: &[],
                left_strides: Vec::new(),
                right_strides: Vec::new(),
                left_width: left.numel(),
                right_width: right.numel(),
                rows: usize::from(count != 0),
            };
        }

        // Ширину строки задаёт крайняя справа ось с размером больше единицы:
        // для формы [2, 3, 1] ширина строки = 3, так как последняя ось содержит одну позицию
        let axis = shape
            .dims()
            .iter()
            .rposition(|&size| size > 1)
            .expect("a multi-element result has an axis longer than one");
        let width = shape.dims()[axis];

        // Для входов [2, 1] и [3] общая форма = [2, 3], а шаги чтения = [1, 0] и [0, 1]
        let left_strides = broadcast_strides(left.shape(), left.strides(), shape);
        let right_strides = broadcast_strides(right.shape(), right.strides(), shape);

        // При нулевом шаге вдоль строки берём одно значение для всех её столбцов
        Self {
            // По оставшимся слева осям переходим от строки к строке
            outer_dims: &shape.dims()[..axis],
            left_width: if left_strides[axis] == 0 { 1 } else { width },
            right_width: if right_strides[axis] == 0 { 1 } else { width },
            left_strides,
            right_strides,
            rows: count / width,
        }
    }

    /// Для каждой строки результата возвращает диапазоны чтения левого и правого входов
    pub(super) fn rows(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        // Каждый обход начинается с нуля, поэтому после проверки пар можно пройти их ещё раз
        BroadcastRows {
            plan: self,
            coords: vec![0; self.outer_dims.len()],
            left_index: 0,
            right_index: 0,
            remaining: self.rows,
        }
    }
}

/// Координаты нужны только для выбора следующей пары строк
struct BroadcastRows<'a> {
    plan: &'a Broadcast<'a>,
    coords: Vec<usize>,
    left_index: usize,
    right_index: usize,
    remaining: usize,
}

impl Iterator for BroadcastRows<'_> {
    type Item = (Range<usize>, Range<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        // Сохраняем диапазоны текущей строки до перехода к следующей:
        // для входов [2, 1] и [3] сначала читаем 0..1 и 0..3, затем 1..2 и снова 0..3
        let indices = (
            self.left_index..self.left_index + self.plan.left_width,
            self.right_index..self.right_index + self.plan.right_width,
        );
        self.remaining -= 1;

        if self.remaining > 0 {
            // Перебираем внешние оси справа налево, как разряды счётчика
            for axis in (0..self.plan.outer_dims.len()).rev() {
                if self.coords[axis] + 1 < self.plan.outer_dims[axis] {
                    // При нулевом шаге начало строки этого входа остаётся на месте
                    self.coords[axis] += 1;
                    self.left_index += self.plan.left_strides[axis];
                    self.right_index += self.plan.right_strides[axis];
                    break;
                }

                // В конце оси убираем накопленное по ней смещение и переходим к оси слева
                self.left_index -= self.coords[axis] * self.plan.left_strides[axis];
                self.right_index -= self.coords[axis] * self.plan.right_strides[axis];
                self.coords[axis] = 0;
            }
        }

        Some(indices)
    }
}

/// Возвращает общую форму для поэлементной операции
pub(super) fn broadcast_shape(left: &Shape, right: &Shape) -> Result<Shape, TensorError> {
    // Удобный порядок такой: развернуть обход размеров,
    // дополнить короткую форму единицами и затем соединить оба обхода через zip

    let rank = left.rank().max(right.rank());
    let missing_left = rank - left.rank();
    let missing_right = rank - right.rank();

    // Сравниваем оси справа налево, считая пропущенные оси слева единичными
    let right_axes = right
        .dims()
        .iter()
        .rev()
        .copied()
        .chain(std::iter::repeat_n(1, missing_right));

    let left_axes = left
        .dims()
        .iter()
        .rev()
        .copied()
        .chain(std::iter::repeat_n(1, missing_left));

    let mut new_dims = Vec::with_capacity(rank);

    // Размеры совместимы, если они равны или один из них равен 1
    left_axes
        .zip(right_axes)
        .try_for_each(|(left_size, right_size)| {
            let size = match (left_size, right_size) {
                (1, size) | (size, 1) => size,
                (left, right) if left == right => left,
                _ => {
                    return Err(BroadcastMismatch {
                        left: left.clone(),
                        right: right.clone(),
                    });
                }
            };

            new_dims.push(size);

            Ok(())
        })?;

    // Размеры собраны в обратном порядке: из [3, 2] восстанавливаем [2, 3]
    new_dims.reverse();

    Ok(Shape::new(new_dims)?)
}

/// Возвращает шаги чтения тензора по осям общей формы
fn broadcast_strides(
    input_shape: &Shape,
    input_strides: &Strides,
    common_shape: &Shape,
) -> Vec<usize> {
    // После согласования форм:
    // ---
    // Если соответствующей оси у входного тензора нет, шаг чтения равен 0
    // Если размер оси входного тензора = 1, шаг чтения тоже = 0: вдоль этой оси доступна только одна позиция
    // В остальных случаях берём существующий шаг этой оси из tensor.strides()

    let input_axes = input_shape.dims().iter().zip(input_strides.as_slice());

    let mut strides = Vec::with_capacity(common_shape.rank());

    let missing = common_shape.rank() - input_shape.rank();
    strides.resize(missing, 0);

    input_axes.for_each(|(&axis_size, &axis_stride)| {
        let stride = if axis_size == 1 { 0 } else { axis_stride };
        strides.push(stride);
    });

    strides
}
