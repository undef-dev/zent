// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

//! Симметричное четырёхбитное квантование

use crate::{QuantizationError, symmetric};

const MAX_CODE: i8 = 7;

/// Знаковые четырёхбитные коды, по два на байт
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedInt4 {
    bytes: Vec<u8>,
    len: usize,
}

impl PackedInt4 {
    /// Принимает упакованные байты и число кодов
    ///
    /// При нечётной длине чтение заканчивается после младших четырёх битов последнего байта
    pub fn from_bytes(bytes: Vec<u8>, len: usize) -> Result<Self, QuantizationError> {
        let expected = len.div_ceil(2);
        if bytes.len() != expected {
            return Err(QuantizationError::PackedLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }

        Ok(Self { bytes, len })
    }

    /// Число закодированных значений
    pub fn len(&self) -> usize {
        self.len
    }

    /// Возвращает true для пустого набора кодов
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Возвращает байты, в каждом из которых первый код занимает младшие четыре бита
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Читает знаковые коды в исходном порядке
    pub fn iter(&self) -> impl Iterator<Item = i8> + '_ {
        self.bytes
            .iter()
            .flat_map(|&byte| {
                // Сдвиг знакового числа вправо сохраняет знак каждого кода
                let first = (byte << 4) as i8 >> 4;
                let second = (byte as i8) >> 4;
                [first, second]
            })
            .take(self.len)
    }
}

/// Вычисляет общий масштаб как максимальный модуль веса, делённый на 7
pub fn symmetric_scale(values: &[f32]) -> Result<f32, QuantizationError> {
    symmetric::scale(values, MAX_CODE)
}

/// Переводит вес в симметричный код от -7 до 7
pub fn quantize(value: f32, scale: f32) -> Result<i8, QuantizationError> {
    symmetric::quantize(value, scale, MAX_CODE)
}

/// Восстанавливает значение по знаковому коду от -8 до 7 и масштабу
pub fn dequantize(code: i8, scale: f32) -> Result<f32, QuantizationError> {
    symmetric::validate_scale(scale)?;
    if !(-8..=MAX_CODE).contains(&code) {
        return Err(QuantizationError::InvalidInt4Code { code });
    }

    symmetric::restore(code, scale)
}

/// Квантует веса с общим масштабом и упаковывает коды по два на байт
///
/// При нечётном числе весов старшая половина последнего байта заполняется нулями
pub fn quantize_slice(values: &[f32]) -> Result<(PackedInt4, f32), QuantizationError> {
    let scale = symmetric_scale(values)?;
    let mut bytes = Vec::with_capacity(values.len().div_ceil(2));

    for pair in values.chunks(2) {
        let low = quantize(pair[0], scale)? as u8 & 0x0f;
        let high = match pair.get(1) {
            Some(&value) => quantize(value, scale)? as u8,
            None => 0,
        };
        bytes.push(low | (high << 4));
    }

    let codes = PackedInt4::from_bytes(bytes, values.len())?;
    Ok((codes, scale))
}

/// Восстанавливает веса из упакованных кодов и общего масштаба
pub fn dequantize_slice(codes: &PackedInt4, scale: f32) -> Result<Vec<f32>, QuantizationError> {
    symmetric::validate_scale(scale)?;
    codes
        .iter()
        .map(|code| symmetric::restore(code, scale))
        .collect()
}
