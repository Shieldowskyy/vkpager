//! Sparse resource eligibility rules, format block geometry, sparse 2D block
//! enumeration and virtual `VkDeviceMemory` handles.

use std::ffi::c_void;

use ash::vk;
use vkpager_core::AllocId;

use crate::sparse::arena::PAGE_SIZE;

/// Tag placed in the top 32 bits of synthetic `VkDeviceMemory` handles minted
/// by the layer so they can be recognized in O(1) without a map lookup.
const VMEM_TAG: u64 = 0xFE56_4B50_0000_0000;
const VMEM_MASK: u64 = 0xFFFF_FFFF_0000_0000;

/// Creates a virtual `VkDeviceMemory` handle from a 1-based sequence number.
#[must_use]
pub fn make_vmem_handle(seq: u64) -> vk::DeviceMemory {
    vk::Handle::from_raw(VMEM_TAG | (seq & 0x0000_0000_FFFF_FFFF))
}

/// Whether `raw` is a layer-owned virtual `VkDeviceMemory` handle.
#[must_use]
pub fn is_vmem(raw: u64) -> bool {
    raw & VMEM_MASK == VMEM_TAG
}

/// Dedicated exact-sized driver backing allocated for one non-sparse resource
/// bound to a virtual `VkDeviceMemory` (avoids materializing a 128-256 MiB
/// sub-allocator chunk when sparse and non-sparse resources share a `vmem`).
#[derive(Debug, Clone, Copy)]
pub struct SubBacking {
    /// Driver `VkDeviceMemory` handle bound at offset 0 for this resource.
    pub memory: vk::DeviceMemory,
    /// Allocation size in bytes.
    pub size: u64,
    /// True when allocated in VRAM (counted against `pinned_vram_bytes`).
    pub in_vram: bool,
    /// Virtual `vmem` raw handle this sub-backing belongs to.
    pub vmem_handle: u64,
}

/// Virtual `VkDeviceMemory` record.
pub struct VirtualMem {
    /// Requested allocation size in bytes.
    pub size: u64,
    /// Original requested `memory_type_index`.
    pub memory_type_index: u32,
    /// Permitted `VkMemoryAllocateFlags` (e.g. `DEVICE_ADDRESS`) to replay on materialization.
    pub alloc_flags: vk::MemoryAllocateFlags,
    /// Full-size real driver backing allocated lazily for aliasing non-sparse
    /// resources: `(handle, actual_memory_type_index)`.
    pub real_backing: Option<(vk::DeviceMemory, u32)>,
    /// Sparse `AllocId`s whose lifetime is associated with this `vmem`.
    pub bound_allocs: Vec<AllocId>,
    /// Non-sparse `(is_buffer, raw_handle)` keys owning per-resource `SubBacking`s.
    pub sub_backings: Vec<(bool, u64)>,
}

/// One sparse page/block of an `IMAGE_TILING_OPTIMAL` 2D image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageBlock {
    /// Mip level index.
    pub mip_level: u32,
    /// Array layer index.
    pub array_layer: u32,
    /// Texel offset within the mip level.
    pub offset: vk::Offset3D,
    /// Clamped texel extent (edge blocks may be smaller than granularity).
    pub extent: vk::Extent3D,
}

/// Metadata for a resource created with `SPARSE_BINDING | SPARSE_RESIDENCY`.
#[derive(Clone)]
pub enum SparseKind {
    /// Sparse buffer backed by `page_count` contiguous 64 KiB virtual pages.
    Buffer {
        /// Raw `VkBuffer` handle.
        handle: u64,
        /// Byte size of the buffer (logical size).
        #[allow(dead_code)]
        size: u64,
        /// Number of 64 KiB virtual pages covering the buffer.
        page_count: usize,
    },
    /// Sparse 2D optimal color image.
    Image2D {
        /// Raw `VkImage` handle.
        handle: u64,
        /// Format (needed for logging / debugging).
        #[allow(dead_code)]
        format: vk::Format,
        /// Sparse blocks in binding order (`page_index -> blocks[page_index]`).
        blocks: Vec<ImageBlock>,
        /// First mip level belonging to the opaque mip tail.
        mip_tail_first_lod: u32,
        /// Total mip levels of the image.
        mip_levels: u32,
        /// Total array layers of the image.
        array_layers: u32,
        /// Byte size of the opaque mip tail per layer (or total if `single_mip_tail`).
        mip_tail_size: u64,
        /// Offset of the mip tail (for `VK_SPARSE_MEMORY_BIND_METADATA_BIT` binds).
        mip_tail_offset: u64,
        /// Stride between per-layer mip tails when `!single_mip_tail`.
        mip_tail_stride: u64,
        /// Whether all array layers share a single mip tail.
        single_mip_tail: bool,
        /// Memory type bits required by the image (for pinned mip-tail allocation).
        memory_type_bits: u32,
        /// Pinned VRAM memory holding the opaque mip tail, if non-empty.
        mip_tail_memory: Option<vk::DeviceMemory>,
        /// True when created with `VK_IMAGE_USAGE_STORAGE_BIT` (e.g. UE5 Lumen
        /// caches and Virtual Shadow Map pools), keeping higher VRAM residency priority.
        is_storage: bool,
    },
}

impl SparseKind {
    /// Number of 64 KiB virtual pages / blocks tracked by `Tiering`.
    #[must_use]
    pub fn page_count(&self) -> usize {
        match self {
            Self::Buffer { page_count, .. } => *page_count,
            Self::Image2D { blocks, .. } => blocks.len(),
        }
    }
}

/// Live sparse resource record.
pub struct SparseResource {
    /// Kind and geometry.
    pub kind: SparseKind,
    /// `Tiering` allocation id, assigned once bound.
    pub alloc_id: Option<AllocId>,
    /// Virtual memory handle this resource was bound to, if any.
    pub vmem_handle: Option<u64>,
    /// Latest `mig_timeline` serial that touched/bound this resource.
    pub ready_mig_serial: u64,
}

/// Returns `(block_width, block_height, bytes_per_block)` for supported
/// color and BC-compressed formats used for sparse 2D images.
#[must_use]
pub fn format_block_info(format: vk::Format) -> Option<(u32, u32, u64)> {
    Some(match format {
        vk::Format::R8_UNORM | vk::Format::R8_SRGB | vk::Format::R8_UINT | vk::Format::R8_SINT => {
            (1, 1, 1)
        }
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SRGB
        | vk::Format::R16_UNORM
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT => (1, 1, 2),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2R10G10B10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT => (1, 1, 4),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => (1, 1, 8),
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => (1, 1, 16),
        vk::Format::BC1_RGB_UNORM_BLOCK
        | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => (4, 4, 8),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => (4, 4, 16),
        _ => return None,
    })
}

/// Checks whether a buffer creation request is eligible to be made sparse.
#[must_use]
pub fn is_buffer_eligible(info: &vk::BufferCreateInfo<'_>, min_bytes: u64) -> bool {
    if !info.p_next.is_null() || info.size < min_bytes {
        return false;
    }
    let disallowed_flags = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::SPARSE_ALIASED
        | vk::BufferCreateFlags::PROTECTED
        | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
    if info.flags.intersects(disallowed_flags) {
        return false;
    }
    // Pin BDA buffers (unobservable pointers) and UBOs (often host-mapped rings).
    let disallowed_usage =
        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::UNIFORM_BUFFER;
    if info.usage.intersects(disallowed_usage) {
        return false;
    }
    let eligible_usage = vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    info.usage.contains(vk::BufferUsageFlags::TRANSFER_DST) && info.usage.intersects(eligible_usage)
}

/// Checks whether every node in an image creation `pNext` chain is safe for
/// sparse image creation. DXVK and VKD3D-Proton attach `VkImageFormatListCreateInfo`
/// to nearly all D3D11/D3D12 typeless textures.
///
/// # Safety
/// `next` must be null or point to a valid Vulkan `pNext` chain.
unsafe fn image_chain_is_eligible(mut next: *const c_void) -> bool {
    while !next.is_null() {
        let base = next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: every structure in a valid pNext chain starts with sType/pNext.
        let (s_type, following) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type != vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO {
            return false;
        }
        next = following.cast();
    }
    true
}

/// Checks whether a 2D or 3D image creation request is eligible to be made sparse.
#[must_use]
pub fn is_image_eligible(
    info: &vk::ImageCreateInfo<'_>,
    min_bytes: u64,
    allow_2d: bool,
    allow_3d: bool,
) -> bool {
    let type_ok = match info.image_type {
        vk::ImageType::TYPE_2D => allow_2d && info.extent.depth == 1,
        vk::ImageType::TYPE_3D => allow_3d && info.array_layers == 1,
        _ => false,
    };
    // SAFETY: `info` is a valid `VkImageCreateInfo` reference.
    if !type_ok
        || !unsafe { image_chain_is_eligible(info.p_next) }
        || info.tiling != vk::ImageTiling::OPTIMAL
        || info.samples != vk::SampleCountFlags::TYPE_1
    {
        return false;
    }
    let disallowed_flags = vk::ImageCreateFlags::SPARSE_BINDING
        | vk::ImageCreateFlags::SPARSE_RESIDENCY
        | vk::ImageCreateFlags::SPARSE_ALIASED
        | vk::ImageCreateFlags::PROTECTED
        | vk::ImageCreateFlags::DISJOINT
        | vk::ImageCreateFlags::SPLIT_INSTANCE_BIND_REGIONS;
    if info.flags.intersects(disallowed_flags) {
        return false;
    }
    // Render targets and attachments are pinned in VRAM.
    let pinned_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
        | vk::ImageUsageFlags::INPUT_ATTACHMENT;
    if info.usage.intersects(pinned_usage) {
        return false;
    }
    // VKD3D-Proton sets `VK_IMAGE_CREATE_ALIAS_BIT` on D3D12 `CreatePlacedResource`
    // textures (used heavily by UE5's texture streaming heaps). Pure read-only
    // sampled/transfer textures cannot share GPU-written data via aliasing, so
    // they can be paged sparsely after stripping `ALIAS`; keep `ALIAS | STORAGE`
    // images non-sparse so RenderGraph transient UAVs continue sharing memory.
    if info.flags.contains(vk::ImageCreateFlags::ALIAS)
        && info.usage.contains(vk::ImageUsageFlags::STORAGE)
    {
        return false;
    }
    let Some((bw, bh, block_bytes)) = format_block_info(info.format) else {
        return false;
    };
    let blocks_x = u64::from(info.extent.width.div_ceil(bw));
    let blocks_y = u64::from(info.extent.height.div_ceil(bh));
    let est_bytes = blocks_x
        .saturating_mul(blocks_y)
        .saturating_mul(block_bytes)
        .saturating_mul(u64::from(info.extent.depth))
        .saturating_mul(u64::from(info.array_layers));
    est_bytes >= min_bytes
}

/// Builds the list of sparse blocks for a 2D or 3D image across all array layers
/// and all mip levels prior to `mip_tail_first_lod`, clamping edge extents.
#[must_use]
pub fn build_image_blocks(
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    mip_tail_first_lod: u32,
    granularity: vk::Extent3D,
) -> Vec<ImageBlock> {
    let mut blocks = Vec::new();
    let gw = granularity.width.max(1);
    let gh = granularity.height.max(1);
    let gd = granularity.depth.max(1);
    let max_mip = mip_tail_first_lod.min(mip_levels);
    for layer in 0..array_layers {
        for mip in 0..max_mip {
            let mw = (extent.width >> mip).max(1);
            let mh = (extent.height >> mip).max(1);
            let md = (extent.depth >> mip).max(1);
            let nx = mw.div_ceil(gw);
            let ny = mh.div_ceil(gh);
            let nz = md.div_ceil(gd);
            for bz in 0..nz {
                for by in 0..ny {
                    for bx in 0..nx {
                        let ox = bx * gw;
                        let oy = by * gh;
                        let oz = bz * gd;
                        blocks.push(ImageBlock {
                            mip_level: mip,
                            array_layer: layer,
                            offset: vk::Offset3D {
                                x: ox as i32,
                                y: oy as i32,
                                z: oz as i32,
                            },
                            extent: vk::Extent3D {
                                width: (mw - ox).min(gw),
                                height: (mh - oy).min(gh),
                                depth: (md - oz).min(gd),
                            },
                        });
                    }
                }
            }
        }
    }
    blocks
}

/// Number of 64 KiB pages covering `size` bytes.
#[must_use]
pub fn buffer_page_count(size: u64) -> usize {
    usize::try_from(size.div_ceil(PAGE_SIZE)).unwrap_or(0)
}

/// Clears `prefersDedicatedAllocation` / `requiresDedicatedAllocation` if a
/// `VkMemoryDedicatedRequirements` struct is present in `out.p_next`.
///
/// # Safety
/// `out` must be a valid `VkMemoryRequirements2` chain.
pub unsafe fn clear_dedicated_requirements(out: *mut vk::MemoryRequirements2<'_>) {
    if out.is_null() {
        return;
    }
    // SAFETY: `out` is valid.
    let mut p = unsafe { (*out).p_next };
    while !p.is_null() {
        let base = p.cast::<vk::BaseOutStructure<'_>>();
        // SAFETY: every chain node starts with sType/pNext.
        let (s_type, next) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS {
            let req = p.cast::<vk::MemoryDedicatedRequirements<'_>>();
            // SAFETY: matched sType.
            unsafe {
                (*req).prefers_dedicated_allocation = vk::FALSE;
                (*req).requires_dedicated_allocation = vk::FALSE;
            }
            return;
        }
        p = next.cast::<c_void>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmem_tagging_round_trips() {
        let h = make_vmem_handle(42);
        assert!(is_vmem(vk::Handle::as_raw(h)));
        assert!(!is_vmem(0));
        assert!(!is_vmem(0x5555_1234_5678));
    }

    #[test]
    fn buffer_eligibility_rules() {
        let good = vk::BufferCreateInfo::default()
            .size(2 * 1024 * 1024)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
        assert!(is_buffer_eligible(&good, 1024 * 1024));
        assert!(!is_buffer_eligible(&good, 4 * 1024 * 1024));

        let bda = vk::BufferCreateInfo::default().size(2 * 1024 * 1024).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        );
        assert!(!is_buffer_eligible(&bda, 64 * 1024));

        let ubo = vk::BufferCreateInfo::default()
            .size(2 * 1024 * 1024)
            .usage(vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
        assert!(!is_buffer_eligible(&ubo, 64 * 1024));

        let staging = vk::BufferCreateInfo::default()
            .size(2 * 1024 * 1024)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        assert!(!is_buffer_eligible(&staging, 64 * 1024));
    }

    #[test]
    fn image_eligibility_rules() {
        let good = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 512,
                height: 512,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        assert!(is_image_eligible(&good, 1024 * 1024, true, false));
        assert!(!is_image_eligible(&good, 1024 * 1024, false, true));

        let rt = good.usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED);
        assert!(!is_image_eligible(&rt, 64 * 1024, true, true));

        let bc7 = good.format(vk::Format::BC7_UNORM_BLOCK);
        assert!(!is_image_eligible(&bc7, 1024 * 1024, true, true)); // 256 KiB compressed
        assert!(is_image_eligible(&bc7, 64 * 1024, true, true));

        // 3D volumetric texture (64x64x64 RGBA8 = 1 MiB) requires allow_3d.
        let vol = good
            .image_type(vk::ImageType::TYPE_3D)
            .extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 64,
            });
        assert!(!is_image_eligible(&vol, 1024 * 1024, true, false));
        assert!(is_image_eligible(&vol, 1024 * 1024, false, true));

        // DXVK/VKD3D-Proton pattern: MUTABLE_FORMAT + VkImageFormatListCreateInfo.
        let view_formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB];
        let mut fmt_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mutable = good
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut fmt_list);
        assert!(is_image_eligible(&mutable, 1024 * 1024, true, true));

        // External memory images must stay ineligible even with valid format/size.
        let mut ext = vk::ExternalMemoryImageCreateInfo::default();
        let external = good.push_next(&mut ext);
        assert!(!is_image_eligible(&external, 64 * 1024, true, true));

        // UE5 / VKD3D-Proton D3D12 CreatePlacedResource pattern (`VK_IMAGE_CREATE_ALIAS_BIT`):
        // pure sampled textures are eligible, whereas aliased STORAGE / attachment targets stay non-sparse.
        let placed_sampled = good.flags(vk::ImageCreateFlags::ALIAS);
        assert!(is_image_eligible(&placed_sampled, 1024 * 1024, true, true));
        let placed_uav = good
            .flags(vk::ImageCreateFlags::ALIAS)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
        assert!(!is_image_eligible(&placed_uav, 64 * 1024, true, true));
        let committed_uav = good.usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
        assert!(is_image_eligible(&committed_uav, 64 * 1024, true, true));
    }

    #[test]
    fn builds_blocks_with_edge_clamping_and_mip_tail_cutoff() {
        // 300x200 with 128x128 blocks -> 3x2 = 6 blocks on mip 0;
        // mip 1 = 150x100 -> 2x1 = 2 blocks; mip 2 excluded by mip_tail_first_lod=2.
        let blocks = build_image_blocks(
            vk::Extent3D {
                width: 300,
                height: 200,
                depth: 1,
            },
            5,
            1,
            2,
            vk::Extent3D {
                width: 128,
                height: 128,
                depth: 1,
            },
        );
        assert_eq!(blocks.len(), 8);
        assert_eq!(blocks[0].extent.width, 128);
        assert_eq!(blocks[2].offset.x, 256);
        assert_eq!(blocks[2].extent.width, 44);
        assert_eq!(blocks[3].offset.y, 128);
        assert_eq!(blocks[3].extent.height, 72);
        assert_eq!(blocks[6].mip_level, 1);
        assert_eq!(blocks[7].extent.width, 22);
        assert_eq!(blocks[7].extent.height, 100);
    }

    #[test]
    fn builds_3d_blocks_with_depth_clamping() {
        // 48x32x24 with 32x32x16 granularity -> 2x1x2 = 4 blocks on mip 0;
        // mip 1 = 24x16x12 -> 1x1x1 = 1 block.
        let blocks = build_image_blocks(
            vk::Extent3D {
                width: 48,
                height: 32,
                depth: 24,
            },
            4,
            1,
            2,
            vk::Extent3D {
                width: 32,
                height: 32,
                depth: 16,
            },
        );
        assert_eq!(blocks.len(), 5);
        assert!(blocks[0].offset == vk::Offset3D { x: 0, y: 0, z: 0 });
        assert!(
            blocks[0].extent
                == vk::Extent3D {
                    width: 32,
                    height: 32,
                    depth: 16,
                }
        );
        assert!(blocks[3].offset == vk::Offset3D { x: 32, y: 0, z: 16 });
        assert!(
            blocks[3].extent
                == vk::Extent3D {
                    width: 16,
                    height: 32,
                    depth: 8,
                }
        );
        assert_eq!(blocks[4].mip_level, 1);
        assert!(
            blocks[4].extent
                == vk::Extent3D {
                    width: 24,
                    height: 16,
                    depth: 12,
                }
        );
    }
}
