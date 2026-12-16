// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use super::CliArgs;
use zent_cli::ArgsError;

fn parse(input: &str) -> Result<Option<CliArgs>, ArgsError> {
    CliArgs::parse(input.split_whitespace().map(str::to_owned))
}

#[test]
fn options() {
    let args = parse("--text aba --seed 42 --length 6").unwrap().unwrap();

    assert_eq!(args.text, "aba");
    assert_eq!((args.seed, args.length), (42, 6));
    assert_eq!(parse("--help"), Ok(None));
}

#[test]
fn errors() {
    assert_eq!(
        parse("--train --text abba"),
        Err(ArgsError::MissingValue("train"))
    );
    assert!(matches!(
        parse("--length -1"),
        Err(ArgsError::InvalidValue { arg: "length", .. })
    ));
    assert_eq!(
        parse("--unknown"),
        Err(ArgsError::UnknownArg("--unknown".into()))
    );
}
