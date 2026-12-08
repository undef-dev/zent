// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use zent_quant::QuantizationError;
use zent_quant::int4::{
    PackedInt4, dequantize, dequantize_slice, quantize, quantize_slice, symmetric_scale,
};

#[test]
fn conversion() {
    let scale = symmetric_scale(&[-14.0, 5.0]).unwrap();
    assert_eq!(scale, 2.0);
    for (weight, code) in [(-20.0, -7), (-5.0, -3), (5.0, 3), (20.0, 7)] {
        assert_eq!(quantize(weight, scale), Ok(code));
    }
    assert_eq!(dequantize(-8, scale), Ok(-16.0));
}

#[test]
fn packed() {
    let (codes, scale) = quantize_slice(&[-14.0, -5.0, 0.0, 5.0, 14.0]).unwrap();
    assert_eq!(codes.len(), 5);
    assert_eq!(codes.as_bytes(), &[0xD9, 0x30, 0x07]);
    assert_eq!(
        dequantize_slice(&codes, scale),
        Ok(vec![-14.0, -6.0, 0.0, 6.0, 14.0])
    );

    let (zeros, scale) = quantize_slice(&[0.0, -0.0]).unwrap();
    assert_eq!(zeros.as_bytes(), &[0]);
    assert_eq!(dequantize_slice(&zeros, scale), Ok(vec![0.0, 0.0]));

    let (empty, scale) = quantize_slice(&[]).unwrap();
    assert_eq!(scale, 1.0);
    assert!(empty.is_empty());
    assert_eq!(dequantize_slice(&empty, scale), Ok(Vec::new()));
    assert_eq!(
        dequantize_slice(&empty, 0.0),
        Err(QuantizationError::InvalidScale)
    );
}

#[test]
fn read_bytes() {
    let codes = PackedInt4::from_bytes(vec![0x78, 0xF1], 3).unwrap();
    assert_eq!(dequantize_slice(&codes, 1.0), Ok(vec![-8.0, 7.0, 1.0]));

    for (len, expected) in [(0, 0), (3, 2)] {
        assert_eq!(
            PackedInt4::from_bytes(vec![0], len),
            Err(QuantizationError::PackedLengthMismatch {
                expected,
                actual: 1,
            })
        );
    }
}

#[test]
fn errors() {
    assert_eq!(
        symmetric_scale(&[0.0_f32.next_up()]),
        Err(QuantizationError::ScaleUnderflow)
    );
    assert_eq!(
        quantize_slice(&[1.0, f32::NAN]).err(),
        Some(QuantizationError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        quantize(f32::INFINITY, 2.0),
        Err(QuantizationError::NonFiniteInput)
    );
    for code in [-9, 8] {
        assert_eq!(
            dequantize(code, 2.0),
            Err(QuantizationError::InvalidInt4Code { code })
        );
    }
    assert_eq!(dequantize(8, 0.0), Err(QuantizationError::InvalidScale));
    assert_eq!(
        dequantize(7, f32::MAX),
        Err(QuantizationError::NonFiniteResult)
    );
}
