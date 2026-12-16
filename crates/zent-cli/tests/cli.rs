// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use zent_cli::{Args, ArgsError};

#[test]
fn values() {
    let mut args = Args::new(["--code", "--limit", "3"].into_iter().map(String::from));

    assert_eq!(args.next_key().as_deref(), Some("--code"));
    assert_eq!(args.value("code"), Err(ArgsError::MissingValue("code")));
    assert_eq!(args.next_key().as_deref(), Some("--limit"));
    assert_eq!(args.parse_value::<u8>("limit"), Ok(3));
}
