//! Frame-time statistics.

/// Summary of a frame-time series, in milliseconds.
#[derive(Debug, PartialEq)]
pub struct FrameStats {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    /// Frames slower than twice the median.
    pub hitches: usize,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (q * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

/// Computes percentiles and hitch count; empty input yields zeros.
pub fn summarize(frames_ms: &[f64]) -> FrameStats {
    let mut sorted = frames_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p50 = percentile(&sorted, 0.50);
    FrameStats {
        p50,
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        max: sorted.last().copied().unwrap_or(0.0),
        hitches: frames_ms.iter().filter(|&&f| f > 2.0 * p50).count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_hitches() {
        let mut v = vec![1.0; 99];
        v.push(10.0);
        let s = summarize(&v);
        assert_eq!(s.p50, 1.0);
        assert_eq!(s.max, 10.0);
        assert_eq!(s.hitches, 1);
    }

    #[test]
    fn empty_is_zero() {
        assert_eq!(summarize(&[]).p99, 0.0);
    }
}
