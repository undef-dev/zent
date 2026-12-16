// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use zent_bigram::{BigramModel, BigramStats, BigramStatsError, CharTokenizer, Rng, TokenId};
use zent_cli::{Args, ArgsError};

fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

/// Обучает модель и генерирует текст по аргументам запуска
fn run() -> Result<(), Box<dyn Error>> {
    let Some(cli_args) = CliArgs::parse(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };

    let text = match cli_args.train {
        Some(path) => fs::read_to_string(path)?,
        None => cli_args.text,
    };

    let tokenizer = CharTokenizer::from_corpus(&text)?;
    let tokens = tokenizer.encode(&text)?;

    print_corpus_info(&text, &tokenizer, &tokens);

    println!();
    println!("Tokens: {:?}", &tokens[..tokens.len().min(100)]);
    println!("Decoded tokens: {}", tokenizer.decode(&tokens)?);

    let mut stats = BigramStats::new(tokenizer.vocab_size())?;
    stats.observe(&tokens)?;

    println!();
    print_bigram_stats(&tokenizer, &stats)?;

    if cli_args.length > 0 {
        println!();

        let model = BigramModel::new(stats);
        let mut rng = Rng::new(cli_args.seed);
        let start = *tokens
            .last()
            .ok_or("cannot generate from an empty token sequence")?;

        let generated_tokens = model.generate(start, cli_args.length, &mut rng)?;
        let generated = tokenizer.decode(&generated_tokens)?;

        println!("Generated: `{generated}`");
    }

    Ok(())
}

fn print_corpus_info(text: &str, tokenizer: &CharTokenizer, tokens: &[TokenId]) {
    println!("Corpus:");
    println!("  bytes: {:>6}", text.len());
    println!("  chars: {:>6}", text.chars().count());
    println!("  tokens: {:>5}", tokens.len());
    println!("  vocabulary: {:>1}", tokenizer.vocab_size());
}

fn print_bigram_stats(
    tokenizer: &CharTokenizer,
    stats: &BigramStats,
) -> Result<(), Box<dyn Error>> {
    println!("Bigram transitions:");

    for current_idx in 0..tokenizer.vocab_size() {
        let current = TokenId::from_index(current_idx)
            .ok_or("failed to convert vocabulary index to TokenId")?;

        println!("'{}' [{current}]", tokenizer.decode(&[current])?);

        match stats.probabilities(current) {
            Ok(probabilities) => {
                for (next_idx, &probability) in probabilities.iter().enumerate() {
                    let next = TokenId::from_index(next_idx)
                        .ok_or("failed to convert vocabulary index to TokenId")?;

                    let count = stats.count(current, next)?;
                    if count == 0 {
                        continue;
                    }

                    println!(
                        "  -> '{}' [{next}]: count={count}, p={probability:.6}",
                        tokenizer.decode(&[next])?
                    );
                }
            }

            Err(BigramStatsError::NoOutgoingTransitions(_)) => {
                println!("  no outgoing transitions");
            }

            Err(error) => return Err(error.into()),
        }
    }

    Ok(())
}

/// Параметры обучения и генерации текста
#[derive(Debug, Default, PartialEq, Eq)]
struct CliArgs {
    text: String,
    train: Option<PathBuf>,
    seed: u64,
    length: usize,
}

impl CliArgs {
    /// Разбирает параметры и возвращает `None` при запросе справки
    fn parse(raw_args: impl Iterator<Item = String>) -> Result<Option<Self>, ArgsError> {
        let mut args = Args::new(raw_args);
        let mut cli = Self::default();

        while let Some(key) = args.next_key() {
            match key.as_str() {
                "--text" => cli.text = args.optional_value().unwrap_or_default(),
                "--train" => {
                    let path = args.value("train")?;
                    if !path.is_empty() {
                        cli.train = Some(PathBuf::from(path));
                    }
                }
                "--seed" => cli.seed = args.parse_value("seed")?,
                "--length" => cli.length = args.parse_value("length")?,
                "--help" | "-h" => return Ok(None),
                _ => return Err(ArgsError::UnknownArg(key)),
            }
        }

        Ok(Some(cli))
    }
}

/// Возвращает справку CLI
fn usage() -> &'static str {
    "\
Zent - bigram generation

Usage:
    cargo run -p zent-bigram --example bigram_generate -- --text <text> [options]
    cargo run -p zent-bigram --example bigram_generate -- --train <path> [options]

Modes:
    --text <text>
        Run the model with the provided input text

    --train <path>
        Train the model using data from the specified file
        Takes precedence over --text when both are provided

Options:
    --seed <u64>
        Seed for the pseudorandom number generator
        Default: 0

    --length <usize>
        Number of tokens to generate.
        Default: 0

    -h, --help
        Show this help message
"
}

#[cfg(test)]
#[path = "../tests/unit/bigram_args.rs"]
mod tests;
