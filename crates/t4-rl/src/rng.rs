//! A tiny deterministic RNG (SplitMix64) — the only stochastic source in
//! `t4-rl`, so every sampled run reproduces bit-exactly per seed.
//!
//! SplitMix64 (Steele & Lea): the mixer of the same name used by
//! `java.util.SplittableRandom` — one add + two xorshift-multiply rounds,
//! period 2^64, no warmup. Not cryptographic; deliberately so — this is
//! sampling noise for policy rollouts, and its full determinism is the
//! feature (identical seeds → identical completions → identical training
//! curves, the reproducibility bar every other T4 phase set).

/// SplitMix64 state (a plain `u64`; advance with [`SplitMix64::next_u64`]).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// New stream from `seed`.
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    /// Draw the next `u64` (the golden-ratio mixer).
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)` (53-bit mantissa; 2^-53 granularity).
    pub fn next_f64(&mut self) -> f64 {
        // Top 53 bits of the u64 → [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_distinct() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = SplitMix64::new(43);
        let xs: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        // all distinct (birthday-collision odds over 8 draws of 2^64 are nil)
        let mut seen = std::collections::HashSet::new();
        assert!(xs.iter().all(|x| seen.insert(*x)));
        // seed 0 is legal
        let mut z = SplitMix64::new(0);
        assert!(z.next_u64() != z.next_u64());
    }

    #[test]
    fn uniform_range() {
        let mut r = SplitMix64::new(7);
        for _ in 0..10_000 {
            let v = r.next_f64();
            assert!((0.0..1.0).contains(&v), "out of [0,1): {v}");
        }
        // mean ~ 0.5 over 100k draws (±0.01 is generous)
        let mut r = SplitMix64::new(7);
        let n = 100_000;
        let sum: f64 = (0..n).map(|_| r.next_f64()).sum();
        assert!((sum / n as f64 - 0.5).abs() < 0.01);
    }
}
