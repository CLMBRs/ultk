//! Integer sequences, for the values of count-valued C-RASP operations.

use ultk_enumeration::EvalError;

use crate::bits::Bits;

/// A sequence of integers, stored in the smallest integer type that holds all of them (as in ULTK's
/// `PackedCRASPRepresentation`), so that two sequences with the same integers are equal (and have the same hash).
///
/// Arithmetic is done in `i64`, so a result outside the range of `i32` is reported as [`EvalError::Overflow`]
/// instead of overflowing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Counts {
    /// Integers from -128 to 127.
    I8(Vec<i8>),
    /// Integers from -32,768 to 32,767 (and some outside the range of `i8`).
    I16(Vec<i16>),
    /// Integers in the range of `i32` (and some outside the range of `i16`).
    I32(Vec<i32>),
}

impl Default for Counts {
    fn default() -> Self {
        Counts::I8(Vec::new())
    }
}

/// Calls `$body` with `$slice` bound to the integers of `$counts`, whatever their type.
macro_rules! with_slice {
    ($counts:expr, $slice:ident => $body:expr) => {
        match $counts {
            Counts::I8($slice) => $body,
            Counts::I16($slice) => $body,
            Counts::I32($slice) => $body,
        }
    };
}

impl Counts {
    /// The same integer `value`, `len` times.
    #[must_use]
    pub fn constant(len: usize, value: i32) -> Self {
        let mut counts = Counts::default();
        let assigned = counts.assign_values(std::iter::repeat_n(i64::from(value), len));
        assigned.expect("an i32 is in range");
        counts
    }

    /// The number of integers.
    #[must_use]
    pub fn len(&self) -> usize {
        with_slice!(self, slice => slice.len())
    }

    /// Whether there are no integers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The integer at a position.
    #[must_use]
    pub fn get(&self, position: usize) -> i64 {
        with_slice!(self, slice => i64::from(slice[position]))
    }

    /// The number of bytes of memory used by the integers (not counting this enum).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Counts::I8(integers) => integers.capacity(),
            Counts::I16(integers) => integers.capacity() * 2,
            Counts::I32(integers) => integers.capacity() * 4,
        }
    }

    /// Replaces the integers with those of `values`, stored in the smallest type that holds them, reusing memory
    /// where possible.  `values` is iterated twice: once to find the range of the integers, and once to store them.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Overflow`] if an integer is outside the range of `i32`.
    pub fn assign_values(
        &mut self,
        values: impl Iterator<Item = i64> + Clone,
    ) -> Result<(), EvalError> {
        let mut low = 0;
        let mut high = 0;
        for value in values.clone() {
            low = low.min(value);
            high = high.max(value);
        }
        if i8::try_from(low).is_ok() && i8::try_from(high).is_ok() {
            store(self.reuse_i8(), values);
        } else if i16::try_from(low).is_ok() && i16::try_from(high).is_ok() {
            store(self.reuse_i16(), values);
        } else if i32::try_from(low).is_ok() && i32::try_from(high).is_ok() {
            store(self.reuse_i32(), values);
        } else {
            return Err(EvalError::Overflow);
        }
        Ok(())
    }

    /// Replaces the integers with `operation(left[i], right[i])` for each position `i`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Overflow`] if a result is outside the range of `i32`.
    pub fn assign_binary(
        &mut self,
        left: &Counts,
        right: &Counts,
        operation: impl Fn(i64, i64) -> i64 + Copy,
    ) -> Result<(), EvalError> {
        with_slice!(left, left => with_slice!(right, right => {
            let values = left
                .iter()
                .zip(right.iter())
                .map(move |(&left, &right)| operation(i64::from(left), i64::from(right)));
            self.assign_values(values)
        }))
    }

    /// Replaces the integers with `min(left[i], right[i])` (or, if `maximum`, the maximum) for each position `i`.
    pub fn assign_extremum(&mut self, left: &Counts, right: &Counts, extremum: Extremum) {
        if let (Counts::I8(left), Counts::I8(right)) = (left, right) {
            // the usual case, where the result is also `i8`, so it needs no range check
            let len = left.len().min(right.len());
            let output = self.reuse_i8();
            output.resize(len, 0);
            let pairs = left.iter().zip(right.iter());
            for (value, (&left, &right)) in output.iter_mut().zip(pairs) {
                *value = match extremum {
                    Extremum::Minimum => left.min(right),
                    Extremum::Maximum => left.max(right),
                };
            }
            return;
        }
        let assigned = match extremum {
            Extremum::Minimum => self.assign_binary(left, right, i64::min),
            Extremum::Maximum => self.assign_binary(left, right, i64::max),
        };
        assigned.expect("the minimum or maximum of integers in range is in range");
    }

    /// Replaces the integers with `if_true[i]` where `condition` is true and `if_false[i]` elsewhere.
    pub fn assign_where(&mut self, condition: &Bits, if_true: &Counts, if_false: &Counts) {
        if let (Counts::I8(if_true), Counts::I8(if_false)) = (if_true, if_false) {
            // the usual case, where the result is also `i8`, so it needs no range check
            let len = if_true.len().min(if_false.len());
            let output = self.reuse_i8();
            output.resize(len, 0);
            let chunks = if_true.chunks(64).zip(if_false.chunks(64));
            let chunks = output
                .chunks_mut(64)
                .zip(condition.words().iter().zip(chunks));
            for (output, (&word, (if_true, if_false))) in chunks {
                // selecting with a byte per position, rather than a bit, lets the selection be vectorized
                let selected = crate::bits::unpack_word(word);
                let choices = selected.iter().zip(if_true.iter().zip(if_false.iter()));
                for (value, (&selected, (&if_true, &if_false))) in output.iter_mut().zip(choices) {
                    *value = if selected == 1 { if_true } else { if_false };
                }
            }
            return;
        }
        let assigned = with_slice!(if_true, if_true => with_slice!(if_false, if_false => {
            self.assign_chunks(|sink: &mut dyn FnMut(&[i64])| {
                let mut values = [0_i64; 64];
                let chunks = if_true.chunks(64).zip(if_false.chunks(64));
                for (&word, (if_true, if_false)) in condition.words().iter().zip(chunks) {
                    // Selecting with a byte per position, rather than a bit, lets the selection be vectorized.
                    let selected = crate::bits::unpack_word(word);
                    let choices = selected.iter().zip(if_true.iter().zip(if_false.iter()));
                    for (value, (&selected, (&if_true, &if_false))) in values.iter_mut().zip(choices) {
                        *value = if selected == 1 {
                            i64::from(if_true)
                        } else {
                            i64::from(if_false)
                        };
                    }
                    sink(&values[..if_true.len()]);
                }
            })
        }));
        assigned.expect("choosing between integers in range keeps them in range");
    }

    /// Like [`assign_values`](Self::assign_values), but for integers produced in chunks: `for_each_chunk` calls its
    /// argument with each chunk in turn, and is called twice.
    fn assign_chunks(
        &mut self,
        for_each_chunk: impl Fn(&mut dyn FnMut(&[i64])),
    ) -> Result<(), EvalError> {
        let mut low = 0;
        let mut high = 0;
        for_each_chunk(&mut |chunk: &[i64]| {
            for &value in chunk {
                low = low.min(value);
                high = high.max(value);
            }
        });
        if i8::try_from(low).is_ok() && i8::try_from(high).is_ok() {
            let integers = self.reuse_i8();
            for_each_chunk(&mut |chunk: &[i64]| store(integers, chunk.iter().copied()));
        } else if i16::try_from(low).is_ok() && i16::try_from(high).is_ok() {
            let integers = self.reuse_i16();
            for_each_chunk(&mut |chunk: &[i64]| store(integers, chunk.iter().copied()));
        } else if i32::try_from(low).is_ok() && i32::try_from(high).is_ok() {
            let integers = self.reuse_i32();
            for_each_chunk(&mut |chunk: &[i64]| store(integers, chunk.iter().copied()));
        } else {
            return Err(EvalError::Overflow);
        }
        Ok(())
    }

    /// Replaces `output` with whether `left[i] <= right[i]` at each position `i`.
    pub fn less_equal(left: &Counts, right: &Counts, output: &mut Bits) {
        if let (Counts::I8(left), Counts::I8(right)) = (left, right) {
            // the usual case: comparing `i8`s directly fits more of them in each vector instruction
            compare_into(left, right, output);
            return;
        }
        with_slice!(left, left => with_slice!(right, right => {
            let len = left.len().min(right.len());
            let words = output.reset_words(len);
            let chunks = left.chunks(64).zip(right.chunks(64));
            for (word, (left, right)) in words.iter_mut().zip(chunks) {
                // Comparing into bytes, and then packing them, is much faster than packing each bit as it is computed:
                // the comparisons can then be vectorized.
                let mut bytes = [0_u8; 64];
                for (byte, (&left, &right)) in bytes.iter_mut().zip(left.iter().zip(right.iter())) {
                    *byte = u8::from(i64::from(left) <= i64::from(right));
                }
                *word = crate::bits::pack_bytes(&bytes);
            }
        }));
    }

    /// Empties the integers and stores them as `i8`, reusing memory if they already were.
    fn reuse_i8(&mut self) -> &mut Vec<i8> {
        if !matches!(self, Counts::I8(_)) {
            *self = Counts::I8(Vec::new());
        }
        let Counts::I8(integers) = self else {
            unreachable!("just set to I8");
        };
        integers.clear();
        integers
    }

    /// Empties the integers and stores them as `i16`, reusing memory if they already were.
    fn reuse_i16(&mut self) -> &mut Vec<i16> {
        if !matches!(self, Counts::I16(_)) {
            *self = Counts::I16(Vec::new());
        }
        let Counts::I16(integers) = self else {
            unreachable!("just set to I16");
        };
        integers.clear();
        integers
    }

    /// Empties the integers and stores them as `i32`, reusing memory if they already were.
    fn reuse_i32(&mut self) -> &mut Vec<i32> {
        if !matches!(self, Counts::I32(_)) {
            *self = Counts::I32(Vec::new());
        }
        let Counts::I32(integers) = self else {
            unreachable!("just set to I32");
        };
        integers.clear();
        integers
    }
}

/// Which of two integers [`Counts::assign_extremum`] chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extremum {
    /// The smaller.
    Minimum,
    /// The larger.
    Maximum,
}

/// Replaces `output` with whether `left[i] <= right[i]` at each position `i`, for integers of the same type.
fn compare_into<T: Copy + PartialOrd>(left: &[T], right: &[T], output: &mut Bits) {
    let len = left.len().min(right.len());
    let words = output.reset_words(len);
    let chunks = left.chunks(64).zip(right.chunks(64));
    for (word, (left, right)) in words.iter_mut().zip(chunks) {
        let mut bytes = [0_u8; 64];
        for (byte, (left, right)) in bytes.iter_mut().zip(left.iter().zip(right.iter())) {
            *byte = u8::from(left <= right);
        }
        *word = crate::bits::pack_bytes(&bytes);
    }
}

/// An integer type that counts can be stored in.
trait Narrow: Copy {
    /// Converts an integer known to be in range.
    fn narrow(value: i64) -> Self;
}

impl Narrow for i8 {
    fn narrow(value: i64) -> Self {
        value as i8
    }
}

impl Narrow for i16 {
    fn narrow(value: i64) -> Self {
        value as i16
    }
}

impl Narrow for i32 {
    fn narrow(value: i64) -> Self {
        value as i32
    }
}

/// Stores integers known to be in the range of `T`.
fn store<T: Narrow>(integers: &mut Vec<T>, values: impl Iterator<Item = i64>) {
    integers.extend(values.map(T::narrow));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_use_the_smallest_type_that_holds_them() {
        assert!(matches!(Counts::constant(3, 100), Counts::I8(_)));
        assert!(matches!(Counts::constant(3, -200), Counts::I16(_)));
        assert!(matches!(Counts::constant(3, 40_000), Counts::I32(_)));
        let small = Counts::constant(3, 100);
        let mut sum = Counts::default();
        sum.assign_binary(&small, &small, |left, right| left + right)
            .expect("in range");
        assert_eq!(sum, Counts::I16(vec![200; 3]));
        // equal integers are equal values, whatever the types they were computed from
        let mut difference = Counts::default();
        difference
            .assign_binary(&sum, &small, |left, right| left - right)
            .expect("in range");
        assert_eq!(difference, small);
    }

    #[test]
    fn results_out_of_range_are_errors() {
        let large = Counts::constant(2, i32::MAX);
        let mut sum = Counts::default();
        let result = sum.assign_binary(&large, &large, |left, right| left + right);
        assert_eq!(result, Err(EvalError::Overflow));
    }
}
