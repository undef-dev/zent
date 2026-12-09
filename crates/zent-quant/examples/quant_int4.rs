// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use zent_quant::int4::{dequantize_slice, quantize_slice};

fn main() -> Result<(), Box<dyn Error>> {
    // Максимальный модуль 14 даёт масштаб 14 / 7 = 2
    let weights = [-14.0_f32, -5.0, 0.0, 5.0, 14.0];
    let (codes, scale) = quantize_slice(&weights)?;
    let values = dequantize_slice(&codes, scale)?;

    println!("Scale: {scale:.1}");
    println!("Packed bytes: {:02X?}", codes.as_bytes());
    println!();
    println!(
        "{:>8} | {:>4} | {:>8} | {:>5}",
        "Weight", "Code", "Restored", "Error"
    );
    println!("---------+------+----------+------");

    for ((weight, code), restored) in weights.into_iter().zip(codes.iter()).zip(values) {
        let error = (restored - weight).abs();
        println!("{weight:8.1} | {code:4} | {restored:8.1} | {error:5.1}");
    }

    Ok(())
}
