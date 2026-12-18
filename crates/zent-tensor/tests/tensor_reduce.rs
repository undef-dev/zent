// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use zent_tensor::{ArithmeticError, Shape, Tensor, TensorError};

#[test]
fn axes() {
    // Два блока, в каждом две строки по два числа
    let input = Tensor::from_vec(
        Shape::new(vec![2, 2, 2]).unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    )
    .unwrap();

    for (result, dims, expected) in [
        (input.try_sum(), vec![], vec![36]),
        (input.try_min(), vec![], vec![1]),
        (input.try_max(), vec![], vec![8]),
        (
            input.try_sum_axis(1, true),
            vec![2, 1, 2],
            vec![4, 6, 12, 14],
        ),
        (input.try_min_axis(0, false), vec![2, 2], vec![1, 2, 3, 4]),
        (input.try_max_axis(2, false), vec![2, 2], vec![2, 4, 6, 8]),
    ] {
        let result = result.unwrap();
        assert_eq!(result.shape().dims(), dims);
        assert_eq!(result.as_slice(), expected);
    }

    let input = Tensor::from_vec(Shape::new(vec![2]).unwrap(), vec![1.0_f32, 2.0]).unwrap();
    let mean = input.try_mean().unwrap();
    assert_eq!(mean.shape().dims(), &[]);
    assert_eq!(mean.as_slice(), [1.5]);

    let input = Tensor::from_vec(
        Shape::new(vec![2, 2]).unwrap(),
        vec![1.0_f64, 3.0, 5.0, 7.0],
    )
    .unwrap();
    let mean = input.try_mean_axis(1, true).unwrap();
    assert_eq!(mean.shape().dims(), &[2, 1]);
    assert_eq!(mean.as_slice(), &[2.0, 6.0]);
}

#[test]
fn view_axes() {
    let input = Tensor::from_vec(
        Shape::new(vec![2, 3]).unwrap(),
        vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let view = input.view();
    let transposed = view.permute_axes(&[1, 0]).unwrap();
    let sums = transposed.try_sum_axis(1, false).unwrap();
    assert_eq!(sums.shape().dims(), &[3]);
    assert_eq!(sums.as_slice(), &[5.0, 7.0, 9.0]);

    for selection in [
        view.select_axis(0, 1).unwrap(),
        view.select_axis(1, 1).unwrap(),
        transposed,
    ] {
        let dense = selection.to_tensor().unwrap();
        let actual = selection.try_mean_axis(0, true).unwrap();
        let expected = dense.try_mean_axis(0, true).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.as_slice(), expected.as_slice());
    }
}

#[test]
fn stepped_view() {
    let input = Tensor::from_vec(
        Shape::new(vec![2, 3, 6]).unwrap(),
        (0..36).map(f64::from).collect(),
    )
    .unwrap();

    // У формы [3, 2, 2] начало на позиции 7, шаги [2, 18, 6]
    let view = input
        .view()
        .slice_axis(1, 1..3, 1)
        .unwrap()
        .slice_axis(2, 1..6, 2)
        .unwrap()
        .permute_axes(&[2, 0, 1])
        .unwrap();
    let dense = view.to_tensor().unwrap();

    let means = view.try_mean_axis(1, true).unwrap();
    assert_eq!(means.shape().dims(), &[3, 1, 2]);
    assert_eq!(means.as_slice(), &[16.0, 22.0, 18.0, 24.0, 20.0, 26.0]);

    for (actual, expected) in [
        (view.try_sum_axis(1, false), dense.try_sum_axis(1, false)),
        (view.try_min_axis(2, true), dense.try_min_axis(2, true)),
        (view.try_max_axis(0, false), dense.try_max_axis(0, false)),
        (view.try_mean(), dense.try_mean()),
    ] {
        let (actual, expected) = (actual.unwrap(), expected.unwrap());
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.as_slice(), expected.as_slice());
    }
}

#[test]
fn view_order() {
    // После перестановки -1 прибавляется раньше 1 и переполнения нет
    let input = Tensor::from_vec(Shape::new(vec![2, 2]).unwrap(), vec![127_i8, 1, -1, 0]).unwrap();
    let view = input.view().permute_axes(&[1, 0]).unwrap();
    assert_eq!(view.try_sum().unwrap().as_slice(), &[127]);

    // Переполнение во втором столбце относится к элементу 1 результата
    let input = Tensor::from_vec(Shape::new(vec![2, 2]).unwrap(), vec![1_i8, 127, 2, 1]).unwrap();
    let view = input.view().permute_axes(&[1, 0]).unwrap();
    assert_eq!(
        view.try_sum_axis(1, false).unwrap_err(),
        TensorError::Arithmetic {
            index: 1,
            source: ArithmeticError::Overflow,
        }
    );
}

#[test]
fn view_bounds() {
    // У выбранного столбца смещение 2 при пустом буфере
    let empty = Tensor::<f32>::zeros(Shape::new(vec![0, 3]).unwrap()).unwrap();
    let column = empty.view().select_axis(1, 2).unwrap();
    assert_eq!(column.try_sum_axis(0, false).unwrap().as_slice(), &[0.0]);
    assert!(matches!(
        column.try_mean(),
        Err(TensorError::EmptyReduction)
    ));
    assert!(matches!(
        column.try_min_axis(0, true),
        Err(TensorError::EmptyReduction)
    ));
    assert_eq!(
        column.try_max_axis(1, false).unwrap_err(),
        TensorError::AxisOutOfBounds { axis: 1, rank: 1 }
    );
    assert!(empty.view().try_max_axis(1, false).unwrap().is_empty());

    let input = Tensor::from_vec(
        Shape::new(vec![2, 2]).unwrap(),
        vec![1.0, 2.0, 3.0, f64::NAN],
    )
    .unwrap();
    let column = input.view().select_axis(1, 1).unwrap();
    assert!(column.try_min().unwrap().as_slice()[0].is_nan());
    assert!(column.try_max().unwrap().as_slice()[0].is_nan());
}

#[test]
fn bounds() {
    let empty = Tensor::<f32>::zeros(Shape::new(vec![2, 0, 3]).unwrap()).unwrap();
    let sum = empty.try_sum_axis(1, false).unwrap();
    assert_eq!(sum.shape().dims(), &[2, 3]);
    assert_eq!(sum.as_slice(), &[0.0; 6]);
    assert_eq!(empty.try_sum().unwrap().as_slice(), &[0.0]);
    assert!(empty.try_min_axis(0, false).unwrap().is_empty());

    for result in [
        empty.try_mean(),
        empty.try_mean_axis(1, false),
        empty.try_min_axis(1, false),
        empty.try_max(),
    ] {
        assert!(matches!(result, Err(TensorError::EmptyReduction)));
    }
    assert_eq!(
        empty.try_sum_axis(3, false).unwrap_err(),
        TensorError::AxisOutOfBounds { axis: 3, rank: 3 }
    );

    let wide = Tensor::<i32>::zeros(Shape::new(vec![usize::MAX, 0]).unwrap()).unwrap();
    assert!(matches!(
        wide.try_sum_axis(1, false),
        Err(TensorError::BufferReservationFailed { .. })
    ));

    let input =
        Tensor::from_vec(Shape::new(vec![2, 2]).unwrap(), vec![1_i8, 2, i8::MAX, 1]).unwrap();
    assert_eq!(
        input.try_sum_axis(1, false).unwrap_err(),
        TensorError::Arithmetic {
            index: 1,
            source: ArithmeticError::Overflow,
        }
    );

    let input =
        Tensor::from_vec(Shape::new(vec![3]).unwrap(), vec![1.0_f64, f64::NAN, 2.0]).unwrap();
    assert!(input.try_min().unwrap().as_slice()[0].is_nan());
    assert!(input.try_max().unwrap().as_slice()[0].is_nan());
}
