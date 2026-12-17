//! Implementation of bit vector with fixed size. Used internally for
//! [`EliasFano`](crate::elias_fano::EliasFano).

/// Get the bit position of the `rank`th (0-indexed) 1 bit in `word`. `rank` must be less than
/// `word.count_ones()`.
///
/// This implementation uses a combination of binary search and popcount similarly described in
/// [González et al. (2005)][gonzalez2005]. The described algorithm used bytewise search for the
/// final block since popcount then (in 2005) relied on tables, as popcount was not yet supported by
/// consumer-grade hardware until 2008.
///
/// A different algorithm described by Vigna (2008) and implemented in Meta's [folly][folly] and
/// [bsuccint-rs][bsuccint-rs] would do the equivalent in constant time, but requires a precomputed
/// lookup table.
///
/// This could also be improved by using `arch::_pdep_u64(1u64 << rank, n).trailing_zeros()` when
/// `target_arch = "x86_64"`, `target_feature = "bmi2"`.
///
/// [gonzalez2005]: https://users.dcc.uchile.cl/~gnavarro/ps/wea05.pdf
/// [vigna2008]: https://vigna.di.unimi.it/ftp/papers/Broadword.pdf
/// [folly]: https://github.com/meta/folly/blob/9f460f456a7854bf36542845a63448ddd470b64c/folly/compression/Select64.h#L69
/// [bsuccint-rs]: https://github.com/beling/bsuccinct-rs/blob/10a057eec2663d83a32972781a6f4da740d2646e/bitm/src/rank_select/select.rs#L130
#[inline]
pub fn select_in_word(mut word: u64, mut rank: u32) -> u32 {
    debug_assert!(rank < word.count_ones());

    let mut pos = 0;
    // Narrow down to the half of the word which contains the target bit; log_2(64) = 6 comparisons
    for width in [32, 16, 8, 4, 2, 1] {
        // As noted in González et al. (2005), this is equivalent to the precomputed table:
        // R_p[S,i] = popcount(S & (2^i - 1)).
        let lower_half = word & ((1u64 << width) - 1);
        let ones_in_lower_half = lower_half.count_ones();
        if rank >= ones_in_lower_half {
            rank -= ones_in_lower_half;
            word >>= width;
            pos += width;
        } else {
            word = lower_half;
        }
    }
    pos
}

pub const WORD_BITS: usize = u64::BITS as usize;

#[derive(Default, Debug, Clone)]
pub struct BitVec {
    words: Box<[u64]>,
    len: usize,
}

impl BitVec {
    /// Create a [`BitVec`] of `len` zero bits.
    pub fn new(len: usize) -> Self {
        Self { words: vec![0; len.div_ceil(WORD_BITS)].into_boxed_slice(), len }
    }

    /// Number of bits.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// The words which make up the bit vector.
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Get the word at `index` of [`words`](Self::words).
    #[inline]
    pub fn word(&self, index: usize) -> u64 {
        self.words[index]
    }

    /// Get bit at `pos`.
    #[inline]
    pub fn get(&self, pos: usize) -> bool {
        debug_assert!(pos < self.len);
        (self.words[pos / WORD_BITS] >> (pos % WORD_BITS)) & 1 != 0
    }

    /// Set bit at `pos` to 1.
    #[inline]
    pub fn set(&mut self, pos: usize) {
        debug_assert!(pos < self.len);
        self.words[pos / WORD_BITS] |= 1 << (pos % WORD_BITS);
    }

    /// Set bit at `pos` to 0.
    #[inline]
    pub fn unset(&mut self, pos: usize) {
        debug_assert!(pos < self.len);
        self.words[pos / WORD_BITS] &= !(1 << (pos % WORD_BITS));
    }

    /// Reads `width` bits starting at `pos` as u64. `width` must be at most 64.
    #[inline]
    pub fn get_bits(&self, pos: usize, width: usize) -> u64 {
        debug_assert!(width <= WORD_BITS);
        debug_assert!(pos + width <= self.len);
        if width == 0 {
            return 0;
        }
        let (word_index, bit_index) = (pos / WORD_BITS, pos % WORD_BITS);
        let mask = if width == WORD_BITS { u64::MAX } else { (1 << width) - 1 };

        let low = self.words[word_index] >> bit_index;
        if bit_index + width <= WORD_BITS {
            low & mask
        } else {
            let high = self.words[word_index + 1] << (WORD_BITS - bit_index);
            (low | high) & mask
        }
    }

    /// Write the lower `width` bits of `value` into bits `pos..pos + width`. Since this uses
    /// bitwise OR, those bits should be zero beforehand. `width` must be at most 64.
    #[inline]
    pub fn set_bits(&mut self, pos: usize, value: u64, width: usize) {
        debug_assert!(width <= WORD_BITS);
        debug_assert!(pos + width <= self.len);
        if width == 0 {
            return;
        }
        let value = if width == WORD_BITS { value } else { value & ((1 << width) - 1) };
        let (word_index, bit_index) = (pos / WORD_BITS, pos % WORD_BITS);
        self.words[word_index] |= value << bit_index;
        if bit_index + width > WORD_BITS {
            self.words[word_index + 1] |= value >> (WORD_BITS - bit_index);
        }
    }

    /// Whether there are no bits.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the position of the `k`th 0 or 1 bit starting at or after `start_pos`. `ONES` determines
    /// whether 0 bit or 1 bit is searched.
    fn select_from<const ONES: bool>(&self, mut k: usize, start_pos: usize) -> usize {
        let mut word_index = start_pos / WORD_BITS;

        // Invert word when looking for 1s. Mask bits before `start_pos`.
        let mut word = if ONES { !self.words[word_index] } else { self.words[word_index] }
            & (u64::MAX << (start_pos % WORD_BITS));

        loop {
            let ones = word.count_ones() as usize;
            if k < ones {
                // `k < count <= 64`, so cannot truncate
                #[expect(clippy::cast_possible_truncation)]
                return (word_index * 64) + select_in_word(word, k as u32) as usize;
            }
            k -= ones;
            word_index += 1;
            word = if ONES { !self.words[word_index] } else { self.words[word_index] };
        }
    }

    /// Finds the position of the `k`-th 0 bit starting at or after `start_pos`.
    pub fn select_zero_from(&self, k: usize, start_pos: usize) -> usize {
        self.select_from::<true>(k, start_pos)
    }

    /// Finds the position of the `k`-th 1 bit starting at or after `start_pos`.
    pub fn select_one_from(&self, k: usize, start_pos: usize) -> usize {
        self.select_from::<false>(k, start_pos)
    }

    pub fn heap_size_bytes(&self) -> usize {
        size_of_val(&*self.words)
    }

    /// Count the consecutive set bits starting at bit `start_pos`. There must be a index greater
    /// than `start_pos` that is 0, or this will panic.
    #[inline]
    pub fn get_negated_unary_bits(&self, start_pos: usize) -> usize {
        let (mut word_index, bit_index) = (start_pos / WORD_BITS, start_pos % WORD_BITS);

        let mut count = (self.word(word_index) >> bit_index).trailing_ones() as usize;
        if count < WORD_BITS - bit_index {
            return count;
        }
        loop {
            word_index += 1;
            let ones = self.word(word_index).trailing_ones() as usize;
            count += ones;
            if ones < WORD_BITS {
                return count;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BitVec, WORD_BITS};

    #[test]
    fn empty() {
        let vec = BitVec::default();
        assert!(vec.is_empty());
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.words(), []);
    }

    #[test]
    fn new_creates_zeroed_words() {
        let len = 192;
        let vec = BitVec::new(len);
        let word_count = len.div_ceil(WORD_BITS);

        assert_eq!(vec.len(), len);
        assert_eq!(vec.words().len(), word_count);
        assert!(vec.words().iter().all(|&word| word == 0));
        assert_eq!(vec.heap_size_bytes(), word_count * size_of::<u64>());
    }

    #[test]
    fn set_and_unset_across_word_boundaries() {
        let mut vec = BitVec::new(130);
        let mut expected = [false; 130];
        let positions = [0, 1, 31, 32, 63, 64, 65, 95, 127, 128, 129];

        for &pos in &positions {
            assert!(!vec.get(pos));
            vec.set(pos);
            expected[pos] = true;
            assert!(vec.get(pos));
            vec.set(pos);
            assert!(vec.get(pos));
        }
        for &pos in positions.iter().step_by(2) {
            vec.unset(pos);
            expected[pos] = false;
            assert!(!vec.get(pos));
            vec.unset(pos);
            assert!(!vec.get(pos));
        }

        for (pos, &expected) in expected.iter().enumerate() {
            assert_eq!(vec.get(pos), expected, "bit position {pos}");
        }
    }

    #[test]
    fn set_bits_preserves_bits_outside_written_range() {
        let mut vec = BitVec::new(130);

        vec.set(30);
        vec.set(95);
        vec.set(129);
        assert!(vec.get(30));
        assert!(vec.get(95));
        assert!(vec.get(129));

        vec.set_bits(31, u64::MAX, 64);
        for pos in 31..95 {
            assert!(vec.get(pos), "bit position {pos}");
        }
        assert_eq!(vec.get_bits(31, 64), u64::MAX);
    }

    #[test]
    fn test_set_bits() {
        let mut vec = BitVec::new(64);

        vec.set_bits(0, 0b10_1010, 6);
        for i in 0..6 {
            assert_eq!(vec.get(i), i % 2 == 1);
        }

        let values: [(u64, usize); 64] = std::array::from_fn(|i| (u64::MAX >> (63 - i), i + 1));
        for (value, width) in values {
            vec.set_bits(0, value, width);
            assert_eq!(vec.get_bits(0, width), value);
        }
    }
}
