// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use zent_quant::{int4, int8};
use zent_tensor::{Shape, Tensor, TensorError};

fn output(input: &Tensor<f32>, weights: &Tensor<f32>, bias: f32) -> Result<f32, TensorError> {
    Ok(input.try_matmul(weights)?.as_slice()[0] + bias)
}

fn output_from_codes(input: &[f32], codes: impl Iterator<Item = i8>, scale: f32, bias: f32) -> f32 {
    // Масштаб общий для всех весов, поэтому умножаем на него всю сумму
    let mut sum = 0.0_f32;
    for (&feature, code) in input.iter().zip(codes) {
        sum += feature * f32::from(code);
    }

    sum * scale + bias
}

fn main() -> Result<(), Box<dyn Error>> {
    // Одни и те же три веса и смещение для обоих входов
    let weights = Tensor::from_vec(Shape::new(vec![3, 1])?, vec![0.5_f32, 1.0, -0.5])?;
    let bias = 0.5;
    let (codes8, scale8) = int8::quantize_slice(weights.as_slice())?;
    let (codes4, scale4) = int4::quantize_slice(weights.as_slice())?;
    let weights8 = Tensor::from_vec(
        weights.shape().clone(),
        int8::dequantize_slice(&codes8, scale8)?,
    )?;
    let weights4 = Tensor::from_vec(
        weights.shape().clone(),
        int4::dequantize_slice(&codes4, scale4)?,
    )?;

    println!("INT8 scale: {scale8:.6}, INT4 scale: {scale4:.6}");

    for features in [[1.0, 2.0, 3.0], [1.0, 2.0, 1.0]] {
        let input = Tensor::from_vec(Shape::new(vec![1, 3])?, features.to_vec())?;
        let original = output(&input, &weights, bias)?;

        println!();
        println!("Input: {features:?}, original f32 output: {original:.6}");
        println!(
            "{:>6} | {:>11} | {:>11} | {:>11} | {:>17}",
            "Format", "Restored", "From codes", "Quant error", "Codes vs restored"
        );
        println!("-------+-------------+-------------+-------------+------------------");

        let direct8 = output_from_codes(&features, codes8.iter().copied(), scale8, bias);
        let direct4 = output_from_codes(&features, codes4.iter(), scale4, bias);
        for (format, restored, direct) in [
            ("INT8", output(&input, &weights8, bias)?, direct8),
            ("INT4", output(&input, &weights4, bias)?, direct4),
        ] {
            let quant_error = (restored - original).abs();
            let method_diff = (direct - restored).abs();
            println!(
                "{format:>6} | {restored:11.9} | {direct:11.9} | {quant_error:11.9} | {method_diff:17.9}"
            );
        }
    }

    Ok(())
}
