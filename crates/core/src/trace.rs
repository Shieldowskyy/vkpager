//! Access traces: the per-submit usage stream the layer feeds to the policy,
//! in a line-based text format, plus a deterministic replay into [`Tiering`].
//!
//! Format (one event per line, `#` starts a comment):
//! ```text
//! A <handle> <size_bytes> <class>   first sighting of an allocation
//! F <handle>                        allocation freed
//! S <serial> <handle>...            handles referenced by one submit
//! ```
//! Class letters: `P` pinned, `R` render target, `T` texture,
//! `G` geometry buffer, `S` staging.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::{AllocId, Error, ResourceClass, Tiering};

/// One trace event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceEvent {
    /// An allocation was seen for the first time.
    Alloc {
        /// Opaque allocation handle.
        handle: u64,
        /// Size in bytes.
        size: u64,
        /// Resource class at first sighting.
        class: ResourceClass,
    },
    /// An allocation was freed.
    Free {
        /// Opaque allocation handle.
        handle: u64,
    },
    /// A queue submit referenced these allocations.
    Submit {
        /// Submit serial (strictly increasing).
        serial: u64,
        /// Referenced allocations.
        handles: Vec<u64>,
    },
}

fn class_letter(c: ResourceClass) -> char {
    match c {
        ResourceClass::Pinned => 'P',
        ResourceClass::RenderTarget => 'R',
        ResourceClass::Texture => 'T',
        ResourceClass::GeometryBuffer => 'G',
        ResourceClass::Staging => 'S',
    }
}

fn class_from_letter(s: &str) -> Option<ResourceClass> {
    Some(match s {
        "P" => ResourceClass::Pinned,
        "R" => ResourceClass::RenderTarget,
        "T" => ResourceClass::Texture,
        "G" => ResourceClass::GeometryBuffer,
        "S" => ResourceClass::Staging,
        _ => return None,
    })
}

impl TraceEvent {
    /// Serializes the event as one line (no trailing newline).
    #[must_use]
    pub fn to_line(&self) -> String {
        match self {
            Self::Alloc {
                handle,
                size,
                class,
            } => format!("A {handle} {size} {}", class_letter(*class)),
            Self::Free { handle } => format!("F {handle}"),
            Self::Submit { serial, handles } => {
                let mut s = format!("S {serial}");
                for h in handles {
                    let _ = write!(s, " {h}");
                }
                s
            }
        }
    }

    /// Parses one line; `line_no` is only used for the error.
    pub fn parse_line(line: &str, line_no: usize) -> Result<Self, Error> {
        let bad = Error::InvalidTrace { line: line_no };
        let mut it = line.split_whitespace();
        let num = |s: Option<&str>| s.and_then(|v| v.parse::<u64>().ok());
        match it.next() {
            Some("A") => {
                let handle = num(it.next()).ok_or(bad.clone())?;
                let size = num(it.next()).ok_or(bad.clone())?;
                let class = it.next().and_then(class_from_letter).ok_or(bad)?;
                Ok(Self::Alloc {
                    handle,
                    size,
                    class,
                })
            }
            Some("F") => Ok(Self::Free {
                handle: num(it.next()).ok_or(bad)?,
            }),
            Some("S") => {
                let serial = num(it.next()).ok_or(bad.clone())?;
                let handles = it
                    .map(|h| h.parse::<u64>().map_err(|_| bad.clone()))
                    .collect::<Result<_, _>>()?;
                Ok(Self::Submit { serial, handles })
            }
            _ => Err(bad),
        }
    }
}

/// Parses a whole trace, skipping blank lines and comments.
pub fn parse_trace(text: &str) -> Result<Vec<TraceEvent>, Error> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|(i, l)| TraceEvent::parse_line(l, i + 1))
        .collect()
}

/// What a replay did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReplayReport {
    /// Submits replayed.
    pub submits: u64,
    /// Page moves requested by the policy (evictions and promotions).
    pub moves: u64,
    /// Allocations that did not fit the simulated pools and were skipped.
    pub dropped_allocs: u64,
    /// Touches of handles that were never allocated (should be zero).
    pub unknown_touches: u64,
}

/// Replays a trace into `tiering`, checking invariants after every event.
///
/// `rebalance_budget` is the per-submit page-move budget.
pub fn replay(
    events: &[TraceEvent],
    tiering: &mut Tiering,
    rebalance_budget: usize,
) -> Result<ReplayReport, Error> {
    let mut ids: HashMap<u64, AllocId> = HashMap::new();
    let mut report = ReplayReport::default();
    for event in events {
        match event {
            TraceEvent::Alloc {
                handle,
                size,
                class,
            } => match tiering.allocate(*size, *class) {
                Ok((id, moves)) => {
                    report.moves += moves.len() as u64;
                    ids.insert(*handle, id);
                }
                Err(Error::OutOfMemory { .. }) => report.dropped_allocs += 1,
                Err(e) => return Err(e),
            },
            TraceEvent::Free { handle } => {
                if let Some(id) = ids.remove(handle) {
                    tiering.free(id)?;
                }
            }
            TraceEvent::Submit { serial, handles } => {
                tiering.begin_submit(*serial)?;
                for h in handles {
                    match ids.get(h) {
                        Some(id) => tiering.touch(*id)?,
                        None => report.unknown_touches += 1,
                    }
                }
                report.moves += tiering.rebalance(rebalance_budget).len() as u64;
                report.submits += 1;
            }
        }
        tiering.check_invariants()?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_round_trip() {
        let events = vec![
            TraceEvent::Alloc {
                handle: 7,
                size: 4096,
                class: ResourceClass::Texture,
            },
            TraceEvent::Submit {
                serial: 1,
                handles: vec![7, 9],
            },
            TraceEvent::Free { handle: 7 },
        ];
        let text: String = events.iter().map(|e| e.to_line() + "\n").collect();
        assert_eq!(parse_trace(&text).unwrap(), events);
    }

    #[test]
    fn rejects_garbage_with_line_number() {
        assert_eq!(
            parse_trace("# ok\n\nA 1 2 X\n"),
            Err(Error::InvalidTrace { line: 3 })
        );
        assert!(parse_trace("S x").is_err());
        assert!(parse_trace("Q 1").is_err());
    }
}
