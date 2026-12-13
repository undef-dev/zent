// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::cell::Cell;
use zent_tensor::{ArithmeticError, ScalarPow, Shape, Strides, Tensor, TensorError};

fn tensor<T>(values: Vec<T>) -> Tensor<T> {
    Tensor::from_vec(Shape::new(vec![values.len()]).unwrap(), values).unwrap()
}

fn state<T: Copy>(value: &Tensor<T>) -> (Shape, Strides, Vec<T>, *const T) {
    (
        value.shape().clone(),
        value.strides().clone(),
        value.as_slice().to_vec(),
        value.as_slice().as_ptr(),
    )
}

#[test]
fn errors() {
    let mut left = tensor(vec![1_i8, 2, 127]);
    let right = tensor(vec![1]);
    let mut output = tensor(vec![50; 3]);
    let original = state(&left);
    let destination = state(&output);
    let error = TensorError::Arithmetic {
        index: 2,
        source: ArithmeticError::Overflow,
    };

    for result in [
        left.try_add(&right).map(|_| ()),
        left.try_add_assign(&right),
        left.try_add_into(&right, &mut output),
        left.add_scalar_assign(1),
        left.add_scalar_into(1, &mut output),
    ] {
        assert_eq!(result.unwrap_err(), error);
    }

    assert!(matches!(
        left.div_scalar(0),
        Err(TensorError::Arithmetic {
            index: 0,
            source: ArithmeticError::DivisionByZero,
        })
    ));

    let mut empty = tensor::<i8>(vec![]);
    empty.div_scalar_assign(0).unwrap();

    let row = Tensor::from_vec(Shape::new(vec![1, 3]).unwrap(), vec![1_i8; 3]).unwrap();
    for result in [
        left.try_add_assign(&row),
        left.try_add_into(&row, &mut output),
    ] {
        assert_eq!(
            result,
            Err(TensorError::ShapeMismatch {
                left: row.shape().clone(),
                right: left.shape().clone(),
            })
        );
    }

    let incompatible = tensor(vec![1_i8; 2]);

    assert_eq!(
        left.try_add(&incompatible).unwrap_err(),
        TensorError::BroadcastMismatch {
            left: left.shape().clone(),
            right: incompatible.shape().clone(),
        }
    );
    assert_eq!(state(&left), original);
    assert_eq!(state(&output), destination);
}

#[test]
fn staged_power() {
    // Успех зависит от числа вызовов даже при одном и том же основании
    #[derive(Clone, Copy)]
    struct Square<'a>(&'a Cell<usize>);

    impl ScalarPow<Square<'_>> for f32 {
        fn try_pow(self, exponent: Square<'_>) -> Result<Self, ArithmeticError> {
            let remaining = exponent
                .0
                .get()
                .checked_sub(1)
                .ok_or(ArithmeticError::Overflow)?;
            exponent.0.set(remaining);
            Ok(self * self)
        }
    }

    let remaining = Cell::new(2);
    let square = Square(&remaining);
    let powers = tensor(vec![square]);
    let mut input = tensor(vec![2_f32, 3.0, 4.0]);
    let mut output = tensor(vec![9.0; 3]);
    let original = state(&input);
    let destination = state(&output);
    let error = TensorError::Arithmetic {
        index: 2,
        source: ArithmeticError::Overflow,
    };

    assert_eq!(input.try_pow_into(&powers, &mut output).unwrap_err(), error);
    assert_eq!(state(&output), destination);

    remaining.set(2);
    assert_eq!(input.pow_scalar_assign(square).unwrap_err(), error);
    assert_eq!(state(&input), original);

    // Трёх вызовов достаточно для всех элементов, повторное вычисление вернуло бы ошибку
    remaining.set(3);
    input.try_pow_assign(&powers).unwrap();
    assert_eq!(input.as_slice(), [4.0, 9.0, 16.0]);
    assert_eq!(input.as_slice().as_ptr(), original.3);

    remaining.set(3);
    input.pow_scalar_into(square, &mut output).unwrap();
    assert_eq!(output.as_slice(), [16.0, 81.0, 256.0]);
    assert_eq!(output.as_slice().as_ptr(), destination.3);
}

#[test]
fn broadcast_rows() {
    let shape = Shape::new(vec![2, 3]).unwrap();
    let mut matrix = Tensor::from_vec(shape.clone(), vec![10_i8, 20, 30, 40, 50, 60]).unwrap();
    let row = tensor(vec![1, 2, 3]);
    let mut output = Tensor::zeros(shape).unwrap();

    row.try_sub_into(&matrix, &mut output).unwrap();
    assert_eq!(output.as_slice(), &[-9, -18, -27, -39, -48, -57]);

    let columns = Tensor::from_vec(Shape::new(vec![2, 1, 1]).unwrap(), vec![10_i8, 20]).unwrap();
    let offsets = Tensor::from_vec(Shape::new(vec![3, 1]).unwrap(), vec![1, 2, 3]).unwrap();
    let result = columns.try_sub(&offsets).unwrap();
    assert_eq!(result.shape().dims(), &[2, 3, 1]);
    assert_eq!(result.as_slice(), &[9, 8, 7, 19, 18, 17]);

    let bias = Tensor::from_vec(Shape::new(vec![1, 3]).unwrap(), vec![1, 80, 90]).unwrap();
    let original = state(&matrix);
    let destination = state(&output);
    let error = TensorError::Arithmetic {
        index: 4,
        source: ArithmeticError::Overflow,
    };

    assert_eq!(matrix.try_add(&bias).unwrap_err(), error);
    assert_eq!(matrix.try_add_assign(&bias).unwrap_err(), error);
    assert_eq!(matrix.try_add_into(&bias, &mut output).unwrap_err(), error);

    let column = columns.into_shape(Shape::new(vec![2, 1]).unwrap()).unwrap();
    let powers = tensor(vec![1_u8, 2, 2]);
    assert_eq!(
        column.try_pow_into(&powers, &mut output).unwrap_err(),
        error
    );

    let overflow = Tensor::from_vec(Shape::new(vec![2, 1]).unwrap(), vec![1_i8, 70]).unwrap();
    assert_eq!(
        matrix.try_add_into(&overflow, &mut output),
        Err(TensorError::Arithmetic {
            index: 5,
            source: ArithmeticError::Overflow,
        })
    );
    assert_eq!(state(&matrix), original);
    assert_eq!(state(&output), destination);

    let output_buffer = output.as_slice().as_ptr();
    matrix.try_sub_into(&column, &mut output).unwrap();
    matrix.try_sub_assign(&column).unwrap();
    assert_eq!(matrix.as_slice(), &[0, 10, 20, 20, 30, 40]);
    assert_eq!(output.as_slice(), matrix.as_slice());
    assert_eq!(output.as_slice().as_ptr(), output_buffer);
}

#[test]
fn broadcast() {
    let left = Tensor::from_vec(Shape::new(vec![2, 2, 1]).unwrap(), vec![10, 20, 30, 40]).unwrap();
    let right = tensor(vec![1, 2]);
    let shape = Shape::new(vec![2, 2, 2]).unwrap();
    let expected = [9, 8, 19, 18, 29, 28, 39, 38];

    let mut output = Tensor::zeros(shape.clone()).unwrap();
    let output_buffer = output.as_slice().as_ptr();
    let mut assigned =
        Tensor::from_vec(shape.clone(), vec![10, 10, 20, 20, 30, 30, 40, 40]).unwrap();
    let assigned_buffer = assigned.as_slice().as_ptr();

    let result = left.try_sub(&right).unwrap();
    left.try_sub_into(&right, &mut output).unwrap();
    assigned.try_sub_assign(&right).unwrap();

    for value in [&result, &output, &assigned] {
        assert_eq!(value.shape(), &shape);
        assert_eq!(value.as_slice(), expected);
    }
    assert_eq!(output.as_slice().as_ptr(), output_buffer);
    assert_eq!(assigned.as_slice().as_ptr(), assigned_buffer);

    let exponent = Tensor::from_vec(Shape::new(vec![]).unwrap(), vec![2_u8]).unwrap();
    assert_eq!(
        left.try_pow(&exponent).unwrap().as_slice(),
        [100, 400, 900, 1600]
    );

    let base = Tensor::from_vec(Shape::new(vec![]).unwrap(), vec![3_i32]).unwrap();
    let scalar = base.try_pow(&exponent).unwrap();
    assert_eq!(scalar.shape(), base.shape());
    assert_eq!(scalar.as_slice(), [9]);

    let empty = Tensor::<i32>::zeros(Shape::new(vec![2, 0, 3]).unwrap()).unwrap();
    let divisor = Tensor::zeros(Shape::new(vec![1, 3]).unwrap()).unwrap();
    let mut result = empty.try_div(&divisor).unwrap();
    empty.try_div_into(&divisor, &mut result).unwrap();
    assert_eq!(result.shape(), empty.shape());
    assert!(result.is_empty());

    let incompatible = Tensor::zeros(Shape::new(vec![2, 2, 3]).unwrap()).unwrap();
    assert!(matches!(
        empty.try_add(&incompatible),
        Err(TensorError::BroadcastMismatch { .. })
    ));
}
