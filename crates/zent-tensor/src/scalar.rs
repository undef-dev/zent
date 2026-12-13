// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::error::Error;
use std::fmt;

/// Тип элемента с нулём и единицей
pub trait Scalar: Copy {
    /// Нулевое значение типа
    const ZERO: Self;
    /// Единичное значение типа
    const ONE: Self;
}

macro_rules! impl_scalar {
    ($zero:expr, $one:expr; $($ty:ty),+ $(,)?) => {
        $(
            impl Scalar for $ty {
                const ZERO: Self = $zero;
                const ONE: Self = $one;
            }
        )+
    };
}

impl_scalar!(0, 1; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
impl_scalar!(0.0, 1.0; f32, f64);

/// Способ записи результата в существующий буфер
#[derive(Debug, Clone, Copy)]
pub enum ScalarWrite<F> {
    /// Запись за один проход для операций без ошибок
    Direct(F),
    /// Запись после успешной проверки всех элементов без побочных эффектов
    Validate(F),
    /// Копирование из временного буфера после успешного вычисления всех элементов
    Stage,
}

/// Сложение двух значений
pub trait ScalarAdd: Sized {
    /// Способ записи суммы
    const ADD_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает сумму
    fn try_add(self, rhs: Self) -> Result<Self, ArithmeticError>;
}

/// Вычитание двух значений
pub trait ScalarSub: Sized {
    /// Способ записи разности
    const SUB_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает разность
    fn try_sub(self, rhs: Self) -> Result<Self, ArithmeticError>;
}

/// Умножение двух значений
pub trait ScalarMul: Sized {
    /// Способ записи произведения
    const MUL_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает произведение
    fn try_mul(self, rhs: Self) -> Result<Self, ArithmeticError>;
}

/// Деление двух значений
pub trait ScalarDiv: Sized {
    /// Способ записи частного
    const DIV_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает частное; для целых округляет к нулю
    fn try_div(self, rhs: Self) -> Result<Self, ArithmeticError>;
}

/// Смена знака значения
pub trait ScalarNeg: Sized {
    /// Возвращает значение с противоположным знаком
    fn try_neg(self) -> Result<Self, ArithmeticError>;
}

/// Возведение в степень с показателем типа `Exponent`
pub trait ScalarPow<Exponent>: Sized {
    /// Способ записи степени
    const POW_WRITE: ScalarWrite<fn(Self, Exponent) -> Self> = ScalarWrite::Stage;

    /// Возвращает степень; ноль в нулевой степени даёт единицу
    fn try_pow(self, exponent: Exponent) -> Result<Self, ArithmeticError>;
}

/// Модуль значения
pub trait ScalarAbs: Sized {
    /// Способ записи модуля
    const ABS_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает модуль; минимум знакового целого даёт переполнение
    fn try_abs(self) -> Result<Self, ArithmeticError>;
}

/// Квадратный корень для чисел с плавающей точкой
pub trait ScalarSqrt: Sized {
    /// Способ записи корня
    const SQRT_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает квадратный корень; отрицательный аргумент даёт `NaN`
    fn try_sqrt(self) -> Result<Self, ArithmeticError>;
}

/// Экспонента для чисел с плавающей точкой
pub trait ScalarExp: Sized {
    /// Способ записи экспоненты
    const EXP_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает `e` в степени исходного значения
    fn try_exp(self) -> Result<Self, ArithmeticError>;
}

/// Натуральный логарифм для чисел с плавающей точкой
pub trait ScalarLn: Sized {
    /// Способ записи логарифма
    const LN_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Stage;

    /// Возвращает натуральный логарифм значения
    fn try_ln(self) -> Result<Self, ArithmeticError>;
}

/// Переполнение или деление на ноль при целочисленных вычислениях
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithmeticError {
    /// Переполнение
    Overflow,
    /// Деление на ноль
    DivisionByZero,
}

impl Error for ArithmeticError {}

impl fmt::Display for ArithmeticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow => write!(formatter, "arithmetic overflow"),
            Self::DivisionByZero => write!(formatter, "integer division by zero"),
        }
    }
}

// Для всех целых показателей используем один порядок умножений
macro_rules! unsigned_power {
    (mul checked, $x:expr, $y:expr) => {
        ScalarMul::try_mul($x, $y)?
    };
    (mul plain, $x:expr, $y:expr) => {
        std::ops::Mul::mul($x, $y)
    };
    ($mode:ident, $base:expr, $exponent:expr) => {{
        let mut base = $base;
        let mut exponent = $exponent;

        if exponent == 0 {
            Self::ONE
        } else {
            let mut result = Self::ONE;
            while exponent > 1 {
                // Для нечётного показателя учитываем текущий множитель
                if exponent & 1 != 0 {
                    result = unsigned_power!(mul $mode, result, base);
                }
                // Делим показатель на два без изменения его типа
                exponent >>= 1;
                base = unsigned_power!(mul $mode, base, base);
            }

            // При показателе 1 лишний квадрат мог бы вызвать переполнение
            unsigned_power!(mul $mode, result, base)
        }
    }};
}

macro_rules! impl_scalar_pow {
    (unsigned, $write:ident, $ty:ty; $($exponent:ty),+ $(,)?) => {
        $(
            impl ScalarPow<$exponent> for $ty {
                const POW_WRITE: ScalarWrite<fn(Self, $exponent) -> Self> =
                    ScalarWrite::$write(|base, exponent| unsigned_power!(plain, base, exponent));

                fn try_pow(self, exponent: $exponent) -> Result<Self, ArithmeticError> {
                    Ok(unsigned_power!(checked, self, exponent))
                }
            }
        )+
    };
    (signed, $ty:ty; $($exponent:ty),+ $(,)?) => {
        $(
            impl ScalarPow<$exponent> for $ty {
                const POW_WRITE: ScalarWrite<fn(Self, $exponent) -> Self> =
                    ScalarWrite::Direct(|base, exponent| {
                        // Для отрицательной степени берём обратное основание
                        let base = if exponent < 0 { Self::ONE / base } else { base };
                        // Модуль сохраняет разрядность и корректно обрабатывает MIN
                        unsigned_power!(plain, base, exponent.unsigned_abs())
                    });

                fn try_pow(self, exponent: $exponent) -> Result<Self, ArithmeticError> {
                    let base = if exponent < 0 { Self::ONE / self } else { self };
                    ScalarPow::try_pow(base, exponent.unsigned_abs())
                }
            }
        )+
    };
}

macro_rules! impl_scalar_abs {
    (signed, $ty:ty) => {
        impl ScalarAbs for $ty {
            const ABS_WRITE: ScalarWrite<fn(Self) -> Self> =
                ScalarWrite::Validate(<$ty>::wrapping_abs);

            fn try_abs(self) -> Result<Self, ArithmeticError> {
                self.checked_abs().ok_or(ArithmeticError::Overflow)
            }
        }
    };
    (unsigned, $ty:ty) => {
        impl ScalarAbs for $ty {
            const ABS_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Direct(|x| x);

            fn try_abs(self) -> Result<Self, ArithmeticError> {
                Ok(self)
            }
        }
    };
}

// После проверки переполнение исключено, поэтому для записи подходят wrapping_*
macro_rules! impl_scalar_int {
    ($kind:ident; $($ty:ty),+ $(,)?) => {
        $(
            impl ScalarAdd for $ty {
                const ADD_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Validate(<$ty>::wrapping_add);

                fn try_add(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    self.checked_add(rhs).ok_or(ArithmeticError::Overflow)
                }
            }

            impl ScalarSub for $ty {
                const SUB_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Validate(<$ty>::wrapping_sub);

                fn try_sub(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    self.checked_sub(rhs).ok_or(ArithmeticError::Overflow)
                }
            }

            impl ScalarMul for $ty {
                const MUL_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Validate(<$ty>::wrapping_mul);

                fn try_mul(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    self.checked_mul(rhs).ok_or(ArithmeticError::Overflow)
                }
            }

            impl ScalarDiv for $ty {
                const DIV_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Validate(|x, y| x / y);

                fn try_div(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    self.checked_div(rhs).ok_or_else(|| {
                        if rhs == 0 {
                            ArithmeticError::DivisionByZero
                        } else {
                            ArithmeticError::Overflow
                        }
                    })
                }
            }

            impl ScalarNeg for $ty {
                fn try_neg(self) -> Result<Self, ArithmeticError> {
                    self.checked_neg().ok_or(ArithmeticError::Overflow)
                }
            }

            impl_scalar_pow!(unsigned, Validate, $ty; u8, u16, u32, u64, u128, usize);
            impl_scalar_abs!($kind, $ty);
        )+
    };
}

impl_scalar_int!(signed; i8, i16, i32, i64, i128, isize);
impl_scalar_int!(unsigned; u8, u16, u32, u64, u128, usize);

macro_rules! impl_scalar_float {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ScalarAdd for $ty {
                const ADD_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Direct(|x, y| x + y);

                fn try_add(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    Ok(self + rhs)
                }
            }

            impl ScalarSub for $ty {
                const SUB_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Direct(|x, y| x - y);

                fn try_sub(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    Ok(self - rhs)
                }
            }

            impl ScalarMul for $ty {
                const MUL_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Direct(|x, y| x * y);

                fn try_mul(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    Ok(self * rhs)
                }
            }

            impl ScalarDiv for $ty {
                const DIV_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Direct(|x, y| x / y);

                fn try_div(self, rhs: Self) -> Result<Self, ArithmeticError> {
                    Ok(self / rhs)
                }
            }

            impl ScalarNeg for $ty {
                fn try_neg(self) -> Result<Self, ArithmeticError> {
                    Ok(-self)
                }
            }

            impl ScalarAbs for $ty {
                const ABS_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Direct(<$ty>::abs);

                fn try_abs(self) -> Result<Self, ArithmeticError> {
                    Ok(self.abs())
                }
            }

            impl ScalarSqrt for $ty {
                const SQRT_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Direct(<$ty>::sqrt);

                fn try_sqrt(self) -> Result<Self, ArithmeticError> {
                    Ok(self.sqrt())
                }
            }

            impl ScalarExp for $ty {
                const EXP_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Direct(<$ty>::exp);

                fn try_exp(self) -> Result<Self, ArithmeticError> {
                    Ok(self.exp())
                }
            }

            impl ScalarLn for $ty {
                const LN_WRITE: ScalarWrite<fn(Self) -> Self> = ScalarWrite::Direct(<$ty>::ln);

                fn try_ln(self) -> Result<Self, ArithmeticError> {
                    Ok(self.ln())
                }
            }

            impl_scalar_pow!(unsigned, Direct, $ty; u8, u16, u32, u64, u128, usize);
            impl_scalar_pow!(signed, $ty; i8, i16, i32, i64, i128, isize);

            impl ScalarPow<$ty> for $ty {
                const POW_WRITE: ScalarWrite<fn(Self, Self) -> Self> = ScalarWrite::Direct(<$ty>::powf);

                fn try_pow(self, exponent: Self) -> Result<Self, ArithmeticError> {
                    Ok(self.powf(exponent))
                }
            }
        )+
    };
}

impl_scalar_float!(f32, f64);
