// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use std::hint::black_box;
use std::mem::size_of_val;
use std::time::{Duration, Instant};
use zent_tensor::{Shape, Tensor, TensorView};

/// Измеряет всю серию, включая создание и освобождение одной копии при её использовании
fn measure(
    view: &TensorView<'_, f32>,
    repeats: usize,
    copy: bool,
) -> Result<Duration, Box<dyn Error>> {
    let start = Instant::now();

    if copy {
        let dense = black_box(view).to_tensor().ok_or("cannot copy view")?;
        for _ in 0..repeats {
            let sums = black_box(&dense).try_sum_axis(1, false)?;
            black_box(sums);
        }
    } else {
        for _ in 0..repeats {
            let sums = black_box(view).try_sum_axis(1, false)?;
            black_box(sums);
        }
    }

    Ok(start.elapsed())
}

fn main() -> Result<(), Box<dyn Error>> {
    let shape = Shape::new(vec![512, 1024])?;
    let values = (0..shape.numel()).map(|i| (i % 31) as f32).collect();
    let matrix = Tensor::from_vec(shape, values)?;
    let view = matrix.view().permute_axes(&[1, 0]).ok_or("invalid axes")?;

    // Прогреваем оба пути и сверяем результат до замеров
    {
        let direct = view.try_sum_axis(1, false)?;
        let dense = view.to_tensor().ok_or("cannot copy view")?;
        let copied = dense.try_sum_axis(1, false)?;
        if direct.shape() != copied.shape() || direct.as_slice() != copied.as_slice() {
            return Err("row sums differ".into());
        }

        println!(
            "View shape {:?}, strides {:?}",
            view.shape().dims(),
            view.strides().as_slice()
        );
        println!("Output data  {} bytes", size_of_val(direct.as_slice()));
        println!("Extra copy   {} bytes", size_of_val(dense.as_slice()));
    }

    println!("Median total, ms");
    println!("Sums       View   Copy + sums");
    for repeats in [1, 2, 3, 4, 8] {
        let mut direct = [Duration::ZERO; 11];
        let mut copied = [Duration::ZERO; 11];

        // Чередуем порядок, чтобы один вариант не оказывался первым каждый раз
        for i in 0..direct.len() {
            if i % 2 == 0 {
                direct[i] = measure(&view, repeats, false)?;
                copied[i] = measure(&view, repeats, true)?;
            } else {
                copied[i] = measure(&view, repeats, true)?;
                direct[i] = measure(&view, repeats, false)?;
            }
        }

        direct.sort_unstable();
        copied.sort_unstable();
        let ms = |times: &[Duration]| times[times.len() / 2].as_secs_f64() * 1000.0;
        println!(
            "{repeats:>4}   {:>8.3}   {:>11.3}",
            ms(&direct),
            ms(&copied)
        );
    }

    Ok(())
}
