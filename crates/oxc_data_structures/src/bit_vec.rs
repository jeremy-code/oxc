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

    /// Write the lower `width` bits of `value` into bits `pos..pos + width`.
    /// Since this uses bitwise OR, those bits should be zero beforehand.
    /// `width` must be at most 64.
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

    /// Get the position of the `k`th 0 or 1 bit starting at or after
    /// `start_pos`. `ONES` determines whether 0 bit or 1 bit is searched.
    fn select_from<const ONES: bool>(&self, mut k: usize, start_pos: usize) -> usize {
        let mut word_index = start_pos / WORD_BITS;

        // Invert word when looking for 1s. Mask bits before `start_pos`.
        let mut word = if ONES { !self.words[word_index] } else { self.words[word_index] }
            & (u64::MAX << (start_pos % WORD_BITS));

        loop {
            let ones = word.count_ones() as usize;
            if k < ones {
                for _ in 0..k {
                    word &= word - 1;
                }
                return (word_index * 64) + word.trailing_zeros() as usize;
            }

            k -= ones;
            word_index += 1;
            word = if ONES { !self.words[word_index] } else { self.words[word_index] };
        }
    }

    /// Finds the position of the `k`-th 0 bit starting at or after `start_pos`.
    pub fn select0_from(&self, k: usize, start_pos: usize) -> usize {
        self.select_from::<true>(k, start_pos)
    }

    /// Finds the position of the `k`-th 1 bit starting at or after `start_pos`.
    pub fn select1_from(&self, k: usize, start_pos: usize) -> usize {
        self.select_from::<false>(k, start_pos)
    }

    pub fn heap_size_bytes(&self) -> usize {
        size_of_val(&*self.words)
    }
}

#[cfg(test)]
mod tests {
    use super::BitVec;

    #[test]
    fn empty() {
        let vec = BitVec::default();
        assert!(vec.is_empty());
        assert_eq!(vec.len(), 0);
        assert_eq!(vec.words(), []);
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
