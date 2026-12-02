//! The prefixes of all strings up to a maximum length, which C-RASP values are computed at.

use std::ops::Range;

/// All non-empty strings over an alphabet, up to a maximum length, as a tree of prefixes.
///
/// C-RASP operations only look at the current and earlier positions of a string, so the value of an operation at
/// position `i` of a string is its value at the last position of the prefix of length `i + 1`.  When the universe has
/// every string up to some length, every prefix of a string is also a string of the universe, so values only need to be
/// stored once per string (see `src/examples/crasp/representations/prefix.py` in ULTK).
///
/// Strings are ordered by length, and then lexicographically in the order of the alphabet, as in ULTK's
/// `build_string_universe`.  So the strings of length `n` start at [`level`](Self::level)`(n).start`, and the
/// children of the `k`-th string of length `n` (the strings that extend it by one symbol) are the strings at positions
/// `k * alphabet_size .. (k + 1) * alphabet_size` among those of length `n + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixTree {
    alphabet: Vec<char>,
    max_length: usize,
    /// The position of the first string of each length `1..=max_length`, and then the number of strings.
    level_starts: Vec<usize>,
}

impl PrefixTree {
    /// Creates the tree of all non-empty strings over `alphabet` with at most `max_length` symbols.
    ///
    /// # Panics
    ///
    /// Panics if the alphabet is empty or has repeated symbols, or if `max_length` is 0.
    #[must_use]
    pub fn new(alphabet: &[char], max_length: usize) -> Self {
        assert!(!alphabet.is_empty(), "the alphabet must not be empty");
        assert!(
            max_length > 0,
            "strings must be allowed at least one symbol"
        );
        for (position, symbol) in alphabet.iter().enumerate() {
            assert!(
                !alphabet[..position].contains(symbol),
                "the alphabet repeats {symbol:?}"
            );
        }
        let mut level_starts = vec![0];
        let mut level_size = 1;
        for _ in 0..max_length {
            level_size *= alphabet.len();
            let start = *level_starts.last().expect("starts with 0");
            level_starts.push(start + level_size);
        }
        PrefixTree {
            alphabet: alphabet.to_vec(),
            max_length,
            level_starts,
        }
    }

    /// The alphabet.
    #[must_use]
    pub fn alphabet(&self) -> &[char] {
        &self.alphabet
    }

    /// The maximum length of a string.
    #[must_use]
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// The number of strings (and so of prefixes).
    #[must_use]
    pub fn len(&self) -> usize {
        *self.level_starts.last().expect("has at least one level")
    }

    /// Whether there are no strings (never true, since `max_length` is at least 1).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The positions of the strings of length `length`, which must be between 1 and `max_length`.
    #[must_use]
    pub fn level(&self, length: usize) -> Range<usize> {
        self.level_starts[length - 1]..self.level_starts[length]
    }

    /// The length of the string at a position.
    #[must_use]
    pub fn length_of(&self, position: usize) -> usize {
        self.level_starts
            .partition_point(|&start| start <= position)
    }

    /// The position in the alphabet of the last symbol of the string at a position.
    #[must_use]
    pub fn last_symbol_of(&self, position: usize) -> usize {
        let start = self.level_starts[self.length_of(position) - 1];
        (position - start) % self.alphabet.len()
    }

    /// The string at a position.
    #[must_use]
    pub fn string(&self, position: usize) -> String {
        let length = self.length_of(position);
        let mut offset = position - self.level_starts[length - 1];
        let mut symbols = vec![' '; length];
        for symbol in symbols.iter_mut().rev() {
            *symbol = self.alphabet[offset % self.alphabet.len()];
            offset /= self.alphabet.len();
        }
        symbols.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_are_ordered_by_length_and_then_lexicographically() {
        let tree = PrefixTree::new(&['a', 'b'], 3);
        assert_eq!(tree.len(), 14);
        let strings: Vec<String> = (0..tree.len())
            .map(|position| tree.string(position))
            .collect();
        assert_eq!(&strings[..7], ["a", "b", "aa", "ab", "ba", "bb", "aaa"]);
        assert_eq!(tree.level(2), 2..6);
        assert_eq!(tree.length_of(6), 3);
        assert_eq!(tree.last_symbol_of(5), 1);
    }
}
