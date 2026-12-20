//! Page table: virtual allocations mapped to physical pages.

use std::collections::BTreeMap;

use crate::{Error, PageLoc};

/// Handle of a virtual allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AllocId(pub u64);

/// Kind of resource an allocation backs; drives placement and eviction order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    /// Must stay in VRAM (buffer device address, swapchain, external memory).
    Pinned,
    /// Render/depth targets: slow to read over `PCIe`, so never evicted.
    RenderTarget,
    /// Sampled images.
    Texture,
    /// Vertex, index and uniform buffers.
    GeometryBuffer,
    /// Upload staging memory; cheapest to evict.
    Staging,
}

impl ResourceClass {
    /// Pinned classes live in VRAM only and are never evicted.
    #[must_use]
    pub fn is_pinned(self) -> bool {
        matches!(self, Self::Pinned | Self::RenderTarget)
    }

    /// Lower rank is evicted first.
    pub(crate) fn eviction_rank(self) -> u8 {
        match self {
            Self::Staging => 0,
            Self::Texture => 1,
            Self::GeometryBuffer => 2,
            Self::Pinned | Self::RenderTarget => 3,
        }
    }
}

/// One virtual allocation and its usage history.
#[derive(Debug, Clone)]
pub struct Allocation {
    /// Resource class.
    pub class: ResourceClass,
    /// Requested size in bytes.
    pub size: u64,
    /// Physical location of every page, in virtual order.
    pub pages: Vec<PageLoc>,
    /// Submit serial of the latest use.
    pub last_serial: u64,
    /// Clock reading of the latest use.
    pub last_access_ns: u64,
    pub(crate) window_start: u64,
    pub(crate) window_uses: u64,
}

impl Allocation {
    /// Uses counted in the current window; stale windows count as zero.
    #[must_use]
    pub fn recent_uses(&self, serial: u64, window: u64) -> u64 {
        if serial.saturating_sub(self.window_start) >= window {
            0
        } else {
            self.window_uses
        }
    }
}

/// Storage for all allocations. Ordered so iteration is deterministic.
#[derive(Debug, Default)]
pub(crate) struct PageTable {
    map: BTreeMap<AllocId, Allocation>,
    next_id: u64,
}

impl PageTable {
    pub(crate) fn insert(&mut self, a: Allocation) -> AllocId {
        let id = AllocId(self.next_id);
        self.next_id += 1;
        self.map.insert(id, a);
        id
    }

    pub(crate) fn remove(&mut self, id: AllocId) -> Result<Allocation, Error> {
        self.map.remove(&id).ok_or(Error::UnknownAllocation(id.0))
    }

    pub(crate) fn get(&self, id: AllocId) -> Result<&Allocation, Error> {
        self.map.get(&id).ok_or(Error::UnknownAllocation(id.0))
    }

    pub(crate) fn get_mut(&mut self, id: AllocId) -> Result<&mut Allocation, Error> {
        self.map.get_mut(&id).ok_or(Error::UnknownAllocation(id.0))
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (AllocId, &Allocation)> {
        self.map.iter().map(|(id, a)| (*id, a))
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Splits `id` at page `at`; returns the id of the tail.
    pub(crate) fn split(
        &mut self,
        id: AllocId,
        at: usize,
        page_size: u64,
    ) -> Result<AllocId, Error> {
        let a = self.get_mut(id)?;
        if at == 0 || at >= a.pages.len() {
            return Err(Error::InvalidSplit);
        }
        let head_bytes = at as u64 * page_size;
        let tail = Allocation {
            class: a.class,
            size: a.size - head_bytes,
            pages: a.pages.split_off(at),
            last_serial: a.last_serial,
            last_access_ns: a.last_access_ns,
            window_start: a.window_start,
            window_uses: a.window_uses,
        };
        a.size = head_bytes;
        Ok(self.insert(tail))
    }

    /// Appends `second` to `first`; `second` disappears.
    pub(crate) fn merge(&mut self, first: AllocId, second: AllocId) -> Result<(), Error> {
        if first == second {
            return Err(Error::InvalidSplit);
        }
        if self.get(first)?.class != self.get(second)?.class {
            return Err(Error::ClassMismatch);
        }
        let b = self.remove(second)?;
        let a = self.get_mut(first)?;
        a.size += b.size;
        a.pages.extend(b.pages);
        a.last_serial = a.last_serial.max(b.last_serial);
        a.last_access_ns = a.last_access_ns.max(b.last_access_ns);
        a.window_start = a.window_start.min(b.window_start);
        a.window_uses += b.window_uses;
        Ok(())
    }
}
