// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use crate::{ArithmeticError, Scalar, ScalarAdd, ScalarMul, TensorError};

// Начиная с этой ширины обновляем несколько сумм за один проход по строке правой матрицы
const ROW_THRESHOLD: usize = 8;

/// Умножает две непустые плотные матрицы с согласованными размерами
pub(super) fn multiply<T>(
    left: &[T],
    right: &[T],
    inner: usize,
    cols: usize,
    values: &mut Vec<T>,
) -> Result<(), TensorError>
where
    T: Scalar + ScalarMul + ScalarAdd,
{
    // 1. Разбиваем буфер левой матрицы на строки без копирования элементов
    let rows = left.chunks_exact(inner);

    // 2. По числу столбцов результата выбираем, сколько сумм накапливать одновременно
    if cols < ROW_THRESHOLD {
        // Для узкого результата можно обойтись одной суммой без промежуточных записей в буфер
        for left_row in rows {
            // 3. Для одной строки слева перебираем все столбцы справа
            for col in 0..cols {
                // Пока очередная сумма не добавлена в values, её индекс = values.len()
                let value =
                    dot(left_row, right, cols, col).map_err(|source| TensorError::Arithmetic {
                        index: values.len(),
                        source,
                    })?;

                // 4. Добавляем готовый элемент в конец формируемой строки
                values.push(value);
            }
        }
    } else {
        // Для широкого результата читаем правую матрицу по строкам и обновляем все суммы сразу
        for left_row in rows {
            // 3. Запоминаем начало новой строки и добавляем по нулю для каждого столбца
            let start = values.len();
            values.resize_with(start + cols, || T::ZERO);

            // 4. Передаём для записи только новую строку, а start сохраняем для индекса ошибки
            accumulate_row(left_row, right, &mut values[start..], start)?;
        }
    }

    Ok(())
}

/// Умножает строку левой матрицы на один столбец правой
fn dot<T>(left_row: &[T], right: &[T], cols: usize, col: usize) -> Result<T, ArithmeticError>
where
    T: Scalar + ScalarMul + ScalarAdd,
{
    // 1. Каждому элементу левой строки сопоставляем строку правой матрицы с тем же номером
    left_row
        .iter()
        .zip(right.chunks_exact(cols))
        // 2. Начинаем с нуля и прерываем накопление при первой арифметической ошибке
        .try_fold(T::ZERO, |sum, (&x, right_row)| {
            // 3. Читаем один столбец по индексу col без копирования его в отдельный буфер
            // Для строки [2, 3] и столбца [10, 30] получаем 0 + 2 * 10 + 3 * 30 = 110
            sum.try_add(x.try_mul(right_row[col])?)
        })
}

/// Накапливает строку результата в порядке элементов левой строки
fn accumulate_row<T>(
    left_row: &[T],
    right: &[T],
    output: &mut [T],
    start: usize,
) -> Result<(), TensorError>
where
    T: Copy + ScalarMul + ScalarAdd,
{
    let cols = output.len(); // постоянная длина строки справа
    let mut width = cols; // ограничивает число обновляемых сумм
    let mut result = Ok(());

    // 1. Для левой строки [2, 3] сначала берём 2 и первую строку справа, затем 3 и вторую
    for (&x, right_row) in left_row.iter().zip(right.chunks_exact(cols)) {
        // 2. Каждой сумме сопоставляем элемент правой матрицы из того же столбца
        //
        // Суммы соседних столбцов независимы, что позволяет автоматически
        // векторизовать вычисления при компиляции
        for (col, (sum, &y)) in output[..width].iter_mut().zip(right_row).enumerate() {
            // 3. Перемножаем элементы обеих матриц и при успехе прибавляем произведение к сумме
            match x.try_mul(y).and_then(|product| sum.try_add(product)) {
                // Для столбца [10, 30] в output сначала запишем 20, затем 110
                Ok(value) => *sum = value,
                Err(source) => {
                    // 4. При ошибке переводим номер столбца в линейный индекс результата
                    result = Err(TensorError::Arithmetic {
                        index: start + col,
                        source,
                    });

                    // В следующих строках правой матрицы ещё можно встретить ошибку левее
                    width = col;

                    // Прерываем только обход столбцов, чтобы досчитать суммы слева
                    break;
                }
            }
        }

        // После ошибки в первом столбце меньшего индекса в этой строке уже не будет
        if width == 0 {
            break;
        }
    }

    // Возвращаем ошибку с тем же индексом, что и при расчёте по одному столбцу
    result
}
