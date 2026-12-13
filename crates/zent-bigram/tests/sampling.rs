// Zent - https://github.com/undef-dev/zent
// Copyright (c) 2026 Denis Plyasunov and other Zent contributors.
// SPDX-License-Identifier: BSD-2-Clause-Patent

use zent_bigram::{SamplingError, sample_index};

#[test]
fn intervals() {
    for (random, expected) in [(0.0, 0), (0.2, 2), (0.5, 3)] {
        assert_eq!(
            sample_index(&[0.2, 0.0, 0.3, 0.5], random),
            Ok(expected),
            "{random}"
        );
    }
    assert_eq!(sample_index(&[0.0, 1.0], 0.0), Ok(1));

    // Сумма шести долей округляется до ближайшего числа ниже единицы
    let mut probabilities = [1.0 / 6.0; 8];
    probabilities[6..].fill(0.0);
    assert_eq!(sample_index(&probabilities, 1.0_f64.next_down()), Ok(5));
}

#[test]
fn errors() {
    for random in [1.0, f64::NAN] {
        assert!(matches!(
            sample_index(&[1.0], random),
            Err(SamplingError::InvalidRandomValue(_))
        ));
    }

    for probability in [-0.1, f64::NAN] {
        assert!(matches!(
            sample_index(&[0.2, probability, 0.5], 0.5),
            Err(SamplingError::InvalidProbability { index: 1, .. })
        ));
    }

    for probabilities in [[0.2, 0.3, 0.4], [0.5, 0.5, 0.5]] {
        assert!(matches!(
            sample_index(&probabilities, 0.5),
            Err(SamplingError::InvalidProbabilitySum(_))
        ));
    }
}
