// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use crate::error::QuantizationError;

pub(super) fn scale(values: &[f32], max_code: i8) -> Result<f32, QuantizationError> {
    // 1. Все обычные конечные веса участвуют в поиске максимального модуля
    // 2. NaN и бесконечности дают ошибку
    // 3. Для пустого набора и набора из одних нулей возвращается масштаб 1.0
    // 4. Успешный результат должен быть конечным и положительным
    let max_abs_value = values
        .iter()
        .enumerate()
        .try_fold(0.0_f32, |max, (index, &value)| {
            if value.is_finite() {
                Ok(max.max(value.abs()))
            } else {
                Err(QuantizationError::NonFiniteValue { index })
            }
        })?;

    // Масштаб (размер шага) = максимальный модуль веса / максимальный код
    let scale = max_abs_value / f32::from(max_code);

    match (max_abs_value, scale) {
        (0.0, _) => Ok(1.0),
        (_, 0.0) => Err(QuantizationError::ScaleUnderflow),
        (_, scale) => Ok(scale),
    }
}

pub(super) fn validate_scale(scale: f32) -> Result<(), QuantizationError> {
    if scale.is_finite() && scale > 0.0 {
        Ok(())
    } else {
        Err(QuantizationError::InvalidScale)
    }
}

pub(super) fn quantize(value: f32, scale: f32, max_code: i8) -> Result<i8, QuantizationError> {
    validate_scale(scale)?;
    if !value.is_finite() {
        return Err(QuantizationError::NonFiniteInput);
    }

    // 1. Количество шагов = вес / масштаб
    // 2. Округляем количество шагов
    // 3. Ограничиваем код симметричным диапазоном формата
    // 4. Переводим округлённый код из f32 в i8
    let limit = f32::from(max_code);
    Ok((value / scale).round().clamp(-limit, limit) as i8)
}

pub(super) fn restore(code: i8, scale: f32) -> Result<f32, QuantizationError> {
    // Восстановленный вес = код * масштаб
    let restored = f32::from(code) * scale;

    // При большом масштабе результат может стать бесконечным
    if !restored.is_finite() {
        return Err(QuantizationError::NonFiniteResult);
    }

    Ok(restored)
}
