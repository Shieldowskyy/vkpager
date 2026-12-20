//! Fixed-size page pools with accounting.

use crate::Error;

/// Which physical pool a page lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PoolId {
    /// Device-local memory.
    Vram,
    /// Pinned host memory.
    Host,
}

/// Physical location of one page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageLoc {
    /// Pool holding the page.
    pub pool: PoolId,
    /// Page index inside the pool; byte offset is `page * page_size`.
    pub page: u32,
}

/// A pool of equally sized pages.
///
/// The limit can be changed at runtime. Lowering it below current usage only
/// blocks new allocations; pages already handed out stay valid.
#[derive(Debug)]
pub struct PagePool {
    page_size: u64,
    limit: u64,
    used: u64,
    recycled: Vec<u32>,
    allocated: Vec<bool>,
}

impl PagePool {
    /// Creates a pool of `limit` pages of `page_size` bytes.
    #[must_use]
    pub fn new(page_size: u64, limit: u64) -> Self {
        Self {
            page_size,
            limit,
            used: 0,
            recycled: Vec::new(),
            allocated: Vec::new(),
        }
    }

    /// Page size in bytes.
    #[must_use]
    pub fn page_size(&self) -> u64 {
        self.page_size
    }

    /// Maximum number of pages that may be in use.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Changes the limit (see type docs for shrink semantics).
    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    /// Pages currently handed out.
    #[must_use]
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Pages that can still be allocated.
    #[must_use]
    pub fn free(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    /// Hands out one page, or `None` when the pool is at its limit.
    pub fn alloc(&mut self) -> Option<u32> {
        if self.used >= self.limit {
            return None;
        }
        let page = if let Some(p) = self.recycled.pop() {
            p
        } else {
            let p = u32::try_from(self.allocated.len()).ok()?;
            self.allocated.push(false);
            p
        };
        self.allocated[page as usize] = true;
        self.used += 1;
        Some(page)
    }

    /// Returns a page to the pool.
    pub fn release(&mut self, page: u32) -> Result<(), Error> {
        match self.allocated.get_mut(page as usize) {
            Some(slot) if *slot => {
                *slot = false;
                self.used -= 1;
                self.recycled.push(page);
                Ok(())
            }
            _ => Err(Error::PageNotAllocated),
        }
    }

    /// Whether `page` is currently handed out.
    #[must_use]
    pub fn is_allocated(&self, page: u32) -> bool {
        self.allocated.get(page as usize).copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_limit_and_recycles() {
        let mut p = PagePool::new(4096, 2);
        let a = p.alloc().unwrap();
        let b = p.alloc().unwrap();
        assert_ne!(a, b);
        assert!(p.alloc().is_none());
        p.release(a).unwrap();
        assert_eq!(p.alloc(), Some(a));
        assert_eq!(p.used(), 2);
    }

    #[test]
    fn double_free_is_an_error() {
        let mut p = PagePool::new(4096, 1);
        let a = p.alloc().unwrap();
        p.release(a).unwrap();
        assert_eq!(p.release(a), Err(Error::PageNotAllocated));
        assert_eq!(p.release(99), Err(Error::PageNotAllocated));
    }

    #[test]
    fn lowering_limit_blocks_new_allocs_only() {
        let mut p = PagePool::new(4096, 3);
        let a = p.alloc().unwrap();
        p.alloc().unwrap();
        p.set_limit(1);
        assert_eq!(p.free(), 0);
        assert!(p.alloc().is_none());
        assert!(p.is_allocated(a));
    }
}
