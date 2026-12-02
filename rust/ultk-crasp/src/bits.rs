//! Bit vectors, for the values of Boolean-valued C-RASP operations.

/// A fixed-length sequence of bits, packed into 64-bit words.  Bits past the length are always 0, so that two
/// sequences with the same bits are equal (and have the same hash).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bits {
    words: Vec<u64>,
}

impl Bits {
    /// The bits `function(0), ..., function(len - 1)`.
    pub fn from_fn(len: usize, mut function: impl FnMut(usize) -> bool) -> Self {
        let mut bits = Bits::default();
        bits.fill_from_fn(len, &mut function);
        bits
    }

    /// Replaces the bits with `function(0), ..., function(len - 1)`, reusing memory.
    pub fn fill_from_fn(&mut self, len: usize, mut function: impl FnMut(usize) -> bool) {
        self.words.clear();
        self.words.resize(len.div_ceil(64), 0);
        for (word_position, word) in self.words.iter_mut().enumerate() {
            let start = word_position * 64;
            let end = len.min(start + 64);
            let mut packed = 0;
            for position in start..end {
                packed |= u64::from(function(position)) << (position - start);
            }
            *word = packed;
        }
    }

    /// The bits, packed into words: bit `i` is bit `i % 64` of word `i / 64`.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Replaces the bits with `len` zeros, reusing memory, and returns the words to fill in.  Bits past `len` must stay
    /// 0.
    pub fn reset_words(&mut self, len: usize) -> &mut [u64] {
        self.words.clear();
        self.words.resize(len.div_ceil(64), 0);
        &mut self.words
    }

    /// The bit at a position.
    #[must_use]
    pub fn get(&self, position: usize) -> bool {
        self.words[position / 64] >> (position % 64) & 1 == 1
    }

    /// Replaces these bits with the bitwise and of two sequences of the same length, reusing memory.
    pub fn assign_and(&mut self, left: &Bits, right: &Bits) {
        self.words.clear();
        let words = left.words.iter().zip(&right.words);
        self.words.extend(words.map(|(left, right)| left & right));
    }

    /// Replaces these bits with the negation of a sequence of `len` bits, reusing memory.
    pub fn assign_not(&mut self, bits: &Bits, len: usize) {
        self.words.clear();
        self.words.extend(bits.words.iter().map(|word| !word));
        clear_padding(&mut self.words, len);
    }

    /// The number of 64-bit words used.
    #[must_use]
    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    /// The number of bytes of memory used by the bits (not counting this struct).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * 8
    }
}

/// Packs 64 bytes, each 0 or 1, into a word: byte `i` becomes bit `i`.
pub(crate) fn pack_bytes(bytes: &[u8; 64]) -> u64 {
    let mut word = 0;
    for (group, eight) in bytes.chunks_exact(8).enumerate() {
        let eight: [u8; 8] = eight.try_into().expect("chunks of 8 bytes");
        // Multiplying moves byte `i` (0 or 1, at bit `8 * i`) to bit `56 + i`, and no two bytes collide, so the top
        // byte of the product holds the 8 bits in order.
        let packed = (u64::from_le_bytes(eight).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
        word |= u64::from(packed) << (8 * group);
    }
    word
}

/// For each byte value, its 8 bits spread into 8 bytes (bit `i` becomes byte `i`, as 0 or 1), as a little-endian word.
const SPREAD_BYTE: [u64; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut spread = 0;
        let mut bit = 0;
        while bit < 8 {
            spread |= ((byte as u64 >> bit) & 1) << (8 * bit);
            bit += 1;
        }
        table[byte] = spread;
        byte += 1;
    }
    table
};

/// Unpacks a word into 64 bytes, each 0 or 1: bit `i` becomes byte `i` (the inverse of [`pack_bytes`]).
pub(crate) fn unpack_word(word: u64) -> [u8; 64] {
    let mut bytes = [0_u8; 64];
    for (group, eight) in bytes.chunks_exact_mut(8).enumerate() {
        let byte = (word >> (8 * group)) as u8;
        eight.copy_from_slice(&SPREAD_BYTE[usize::from(byte)].to_le_bytes());
    }
    bytes
}

/// Sets the bits past `len` to 0.
fn clear_padding(words: &mut [u64], len: usize) {
    let used = len % 64;
    if used != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1 << used) - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_bytes_keeps_their_order() {
        let bytes: [u8; 64] =
            std::array::from_fn(|position| u8::from(position % 3 == 0 || position == 63));
        let expected = Bits::from_fn(64, |position| bytes[position] == 1);
        assert_eq!(pack_bytes(&bytes), expected.words()[0]);
        assert_eq!(unpack_word(pack_bytes(&bytes)), bytes);
    }

    #[test]
    fn negation_keeps_the_padding_zero() {
        let bits = Bits::from_fn(70, |position| position % 3 == 0);
        let mut negated = Bits::default();
        negated.assign_not(&bits, 70);
        let mut twice = Bits::default();
        twice.assign_not(&negated, 70);
        assert_eq!(twice, bits);
        assert_eq!(negated, Bits::from_fn(70, |position| position % 3 != 0));
    }
}
