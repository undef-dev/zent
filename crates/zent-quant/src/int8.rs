// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

//! Симметричное восьмибитное квантование

use crate::error::QuantizationError;
use crate::symmetric;

/// Вычисляет общий масштаб симметричного квантования в i8
pub fn symmetric_scale(values: &[f32]) -> Result<f32, QuantizationError> {
    // При ненулевом максимуме масштаб (размер шага) = максимальный модуль веса / 127
    // Для пустого среза и для одних нулей масштаб равен 1.0
    symmetric::scale(values, i8::MAX)
}

/// Переводит значение в код от -127 до 127 с заданным масштабом
pub fn quantize(value: f32, scale: f32) -> Result<i8, QuantizationError> {
    symmetric::quantize(value, scale, i8::MAX)
}

/// Восстанавливает приближённое значение по коду и масштабу
pub fn dequantize(code: i8, scale: f32) -> Result<f32, QuantizationError> {
    symmetric::validate_scale(scale)?;
    symmetric::restore(code, scale)
}

/// Квантует значения с общим масштабом и возвращает коды вместе с ним
///
/// Для пустого среза возвращает пустой вектор и масштаб 1.0
pub fn quantize_slice(values: &[f32]) -> Result<(Vec<i8>, f32), QuantizationError> {
    let scale = symmetric_scale(values)?;

    let codes = values
        .iter()
        .map(|&value| quantize(value, scale))
        .collect::<Result<Vec<i8>, QuantizationError>>()?;

    Ok((codes, scale))
}

/// Восстанавливает значения по кодам и общему масштабу
pub fn dequantize_slice(codes: &[i8], scale: f32) -> Result<Vec<f32>, QuantizationError> {
    // Масштаб проверяется даже для пустого среза
    symmetric::validate_scale(scale)?;

    codes
        .iter()
        .map(|&code| symmetric::restore(code, scale))
        .collect()
}
