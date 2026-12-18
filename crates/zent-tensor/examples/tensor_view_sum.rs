// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use zent_tensor::{Shape, Tensor};

fn main() -> Result<(), Box<dyn Error>> {
    let matrix = Tensor::from_vec(Shape::new(vec![2, 3])?, vec![1, 2, 3, 4, 5, 6])?;
    let view = matrix.view().permute_axes(&[1, 0]).ok_or("invalid axes")?;

    println!("Input  {:?}", matrix.as_slice());
    println!(
        "View   shape {:?}, strides {:?}",
        view.shape().dims(),
        view.strides().as_slice()
    );

    // В каждой строке второе число лежит на три позиции дальше первого
    let sums = view.try_sum_axis(1, false)?;
    for (row, sum) in sums.as_slice().iter().enumerate() {
        let left = view.get(&[row, 0]).ok_or("missing first column")?;
        let right = view.get(&[row, 1]).ok_or("missing second column")?;
        println!("{left} + {right} = {sum}");
    }

    // В копии числа каждой пары лежат рядом
    let dense = view.to_tensor().ok_or("cannot copy view")?;
    let reference = dense.try_sum_axis(1, false)?;

    println!("Copy   {:?}", dense.as_slice());
    println!(
        "       shape {:?}, strides {:?}",
        dense.shape().dims(),
        dense.strides().as_slice()
    );
    println!("View sums  {:?}", sums.as_slice());
    println!("Copy sums  {:?}", reference.as_slice());

    Ok(())
}
