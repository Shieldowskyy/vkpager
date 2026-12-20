//! Deterministic memory-pressure simulation. It never touches a GPU, so it is
//! safe to run on a machine whose desktop shares the VRAM.

const MIB: u64 = 1024 * 1024;
const CHUNK_MIB: u64 = 256;
const RESOURCE_MIB: u64 = 64;

/// Placement behaviour being simulated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// No layer: allocation fails once VRAM is full.
    Off,
    /// Layer tiering: overflow goes to pinned host RAM, hot resources get promoted.
    Tier,
}

/// Simulation parameters.
#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    pub vram_mib: u64,
    pub host_mib: u64,
    pub working_set_mib: u64,
    pub frames: usize,
    pub seed: u64,
    /// Fraction of the working set referenced per frame.
    pub touch_fraction: f64,
    /// Promotion budget per frame, in MiB.
    pub migrate_mib_per_frame: u64,
}

/// Result of one simulated run.
#[derive(Debug)]
pub struct Outcome {
    /// MiB allocated by the stepwise probe before it stopped.
    pub probe_allocated_mib: u64,
    /// Whether the probe stopped on a simulated `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
    pub probe_hit_oom: bool,
    /// False if the render loop could not start (working set did not fit).
    pub render_ok: bool,
    pub frames_ms: Vec<f64>,
    pub migrated_mib: u64,
    pub resident_vram_mib: u64,
    pub resident_host_mib: u64,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*: tiny and deterministic; statistical quality is irrelevant here.
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

struct Resource {
    in_vram: bool,
    last_use: u64,
}

// Cost model, GiB/s. Round numbers chosen to be plausible, not measured.
const VRAM_GIBS: f64 = 300.0;
const PCIE_GIBS: f64 = 12.0;
const BASE_FRAME_MS: f64 = 4.0;

fn ms_for(mib: u64, gibs: f64) -> f64 {
    (mib as f64 / 1024.0) / gibs * 1000.0
}

/// Stepwise allocation probe: returns (allocated MiB, hit OOM).
fn probe(cfg: &Config) -> (u64, bool) {
    let limit = match cfg.mode {
        Mode::Off => cfg.vram_mib,
        Mode::Tier => cfg.vram_mib + cfg.host_mib,
    };
    let mut total = 0;
    while total + CHUNK_MIB <= limit {
        total += CHUNK_MIB;
    }
    (total, true)
}

/// Runs the probe and then the render loop.
pub fn run(cfg: &Config) -> Outcome {
    let (probe_allocated_mib, probe_hit_oom) = probe(cfg);
    let count = (cfg.working_set_mib / RESOURCE_MIB).max(1) as usize;
    let vram_slots = (cfg.vram_mib / RESOURCE_MIB) as usize;
    let host_slots = (cfg.host_mib / RESOURCE_MIB) as usize;
    let fits = match cfg.mode {
        Mode::Off => count <= vram_slots,
        Mode::Tier => count <= vram_slots + host_slots,
    };
    let mut out = Outcome {
        probe_allocated_mib,
        probe_hit_oom,
        render_ok: fits,
        frames_ms: Vec::new(),
        migrated_mib: 0,
        resident_vram_mib: 0,
        resident_host_mib: 0,
    };
    if !fits {
        return out;
    }
    let mut res: Vec<Resource> = (0..count)
        .map(|i| Resource {
            in_vram: i < vram_slots,
            last_use: 0,
        })
        .collect();
    let mut rng = Rng(cfg.seed.max(1));
    let touched_n = ((count as f64 * cfg.touch_fraction).ceil() as usize).clamp(1, count);
    let hot = (count / 5).max(1);

    for frame in 1..=cfg.frames as u64 {
        let touched: Vec<usize> = (0..touched_n)
            .map(|_| {
                // 70% of accesses go to the hot 20% of resources.
                if rng.below(10) < 7 {
                    rng.below(hot)
                } else {
                    rng.below(count)
                }
            })
            .collect();
        let mut ms = BASE_FRAME_MS;
        let mut budget = cfg.migrate_mib_per_frame;
        for &i in &touched {
            res[i].last_use = frame;
            if res[i].in_vram {
                ms += ms_for(RESOURCE_MIB, VRAM_GIBS);
                continue;
            }
            // GPU reads cold data over PCIe; promotion happens asynchronously.
            ms += ms_for(RESOURCE_MIB, PCIE_GIBS);
            if budget >= RESOURCE_MIB && promote(&mut res, i, frame) {
                budget -= RESOURCE_MIB;
                out.migrated_mib += RESOURCE_MIB;
                ms += ms_for(RESOURCE_MIB, PCIE_GIBS) * 0.1;
            }
        }
        out.frames_ms.push(ms);
    }
    let in_vram = res.iter().filter(|r| r.in_vram).count() as u64;
    out.resident_vram_mib = in_vram * RESOURCE_MIB;
    out.resident_host_mib = (count as u64 - in_vram) * RESOURCE_MIB;
    out
}

/// Swaps `idx` into VRAM, evicting the least recently used resident that was
/// not used this frame. Returns false when no victim exists.
fn promote(res: &mut [Resource], idx: usize, frame: u64) -> bool {
    let victim = res
        .iter()
        .enumerate()
        .filter(|(_, r)| r.in_vram && r.last_use < frame)
        .min_by_key(|(_, r)| r.last_use)
        .map(|(i, _)| i);
    match victim {
        Some(v) => {
            res[v].in_vram = false;
            res[idx].in_vram = true;
            true
        }
        None => false,
    }
}

/// Converts MiB to bytes (used for reporting).
pub fn mib_to_bytes(mib: u64) -> u64 {
    mib * MIB
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(mode: Mode, ws: u64) -> Config {
        Config {
            mode,
            vram_mib: 1024,
            host_mib: 1024,
            working_set_mib: ws,
            frames: 200,
            seed: 7,
            touch_fraction: 0.25,
            migrate_mib_per_frame: 256,
        }
    }

    #[test]
    fn off_mode_fails_beyond_vram() {
        let o = run(&cfg(Mode::Off, 1536));
        assert!(o.probe_hit_oom && !o.render_ok);
    }

    #[test]
    fn tier_mode_survives_and_never_exceeds_pools() {
        let o = run(&cfg(Mode::Tier, 1536));
        assert!(o.render_ok);
        assert!(o.resident_vram_mib <= 1024);
        assert_eq!(o.resident_vram_mib + o.resident_host_mib, 1536);
        assert_eq!(o.frames_ms.len(), 200);
    }

    #[test]
    fn deterministic() {
        let a = run(&cfg(Mode::Tier, 1536)).frames_ms;
        let b = run(&cfg(Mode::Tier, 1536)).frames_ms;
        assert_eq!(a, b);
    }
}
