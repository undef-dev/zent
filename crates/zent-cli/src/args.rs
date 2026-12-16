// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::any::type_name;
use std::error::Error;
use std::fmt;
use std::iter::Peekable;
use std::str::FromStr;

/// Читает ключи и их значения в порядке передачи
pub struct Args<I: Iterator> {
    args: Peekable<I>,
}

impl<I: Iterator<Item = String>> Args<I> {
    /// Принимает аргументы без имени программы
    pub fn new(args: I) -> Self {
        Self {
            args: args.peekable(),
        }
    }

    /// Возвращает очередной аргумент для проверки в приложении
    pub fn next_key(&mut self) -> Option<String> {
        self.args.next()
    }

    /// Читает значение, оставляя следующий ключ с префиксом `--` в итераторе
    pub fn optional_value(&mut self) -> Option<String> {
        self.args.next_if(|value| !value.starts_with("--"))
    }

    /// Читает обязательное значение ключа
    pub fn value(&mut self, arg: &'static str) -> Result<String, ArgsError> {
        self.optional_value().ok_or(ArgsError::MissingValue(arg))
    }

    /// Читает обязательное значение и преобразует его в тип `T`
    pub fn parse_value<T: FromStr>(&mut self, arg: &'static str) -> Result<T, ArgsError> {
        let value = self.value(arg)?;

        value.parse().map_err(|_| ArgsError::InvalidValue {
            arg,
            value,
            expected: type_name::<T>(),
        })
    }
}

/// Ошибка разбора аргументов командной строки
#[derive(Debug, PartialEq, Eq)]
pub enum ArgsError {
    /// Недопустимое значение
    InvalidValue {
        arg: &'static str,
        value: String,
        expected: &'static str,
    },

    /// Нет значения аргумента
    MissingValue(&'static str),

    /// Неизвестный аргумент
    UnknownArg(String),
}

impl Error for ArgsError {}

impl fmt::Display for ArgsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValue {
                arg,
                value,
                expected,
            } => write!(
                formatter,
                "invalid `{arg}` value `{value}`: expected {expected}"
            ),
            Self::MissingValue(arg) => write!(formatter, "missing value for argument `{arg}`"),
            Self::UnknownArg(arg) => write!(formatter, "unknown argument `{arg}`"),
        }
    }
}
