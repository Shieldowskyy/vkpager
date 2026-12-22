# ROADMAP: Vulkan VRAM <-> RAM memory-tiering layer (Rust)

Working name: `vkpager` (the maintainer may rename it; **do not put "nvidia" or any other vendor trademark in repository, crate or binary names**).

This file is the instruction set for LLM agents implementing the project. Read it fully before doing anything. Tick the checkboxes as work completes.

---

## 0. Working agreement (read first)

### Language
- **Everything that lands in the repository is English**: code, identifiers, comments, docs, commit messages, tags, issue text, log messages.
- **Every reply to the maintainer in chat is Polish.** Keep replies short (see section 8).

### Process
- Work through milestones **in order** (M0, M1, ...). Later milestones depend on earlier ones.
- Build **prototypes in stages**: each milestone ends with something that builds, passes tests, and can be demonstrated. Do not start a milestone with a half-working previous one.
- **Commit at every milestone** (one clean commit, or a small series squashed into one; more only if a milestone is very large). Do not commit excessively and do not waste tokens on tiny commits.
- Never leave `main` in a state where `cargo build`, `cargo test`, `cargo fmt --check` or `cargo clippy -- -D warnings` fails.
- Do not rewrite or force-push history. Do not add dependencies without a short justification in the commit body.
- If a design decision changes the architecture, write it into `docs/DECISIONS.md` (append-only) and mention it in the Polish report. If a decision is ambiguous and expensive to reverse, stop and ask the maintainer instead of guessing.
- **Fail open.** Whenever the layer meets something it does not understand or cannot handle safely, it must fall back to plain pass-through to the next layer or driver. The layer must never make an application fail in a situation where it would have worked without the layer.

### Code cleanliness rules
- `rustfmt` default config; `clippy` clean with `-D warnings` (use `clippy::pedantic` selectively in `core`, document every `allow`).
- Small modules with one responsibility; functions short enough to read without scrolling; no duplicated logic.
- No `unwrap()` / `expect()` / `panic!` in non-test code. Use typed errors (`thiserror`) and propagate.
- `unsafe` is allowed **only** in the FFI/Vulkan boundary modules. Every `unsafe` block has a `// SAFETY:` comment stating the invariant. The `core` crate uses `#![forbid(unsafe_code)]`.
- Every `extern "C"` entry point wraps its body in `catch_unwind` and converts a panic into a safe fallback (pass-through or a Vulkan error code). A panic must never unwind into the host application.
- Public items have doc comments (`#![deny(missing_docs)]` in `core`). Non-obvious behavior is explained with a comment that says **why**, not what.
- No global mutable state except the layer's dispatch/object registry (`OnceLock` + `RwLock`/`parking_lot`).
- Names are consistent with the Vulkan spec (e.g. `device_memory`, `memory_type_index`, `queue_family_index`).

---

## 1. Goal and non-goals

### Goal
An **implicit Vulkan layer** that lets Vulkan applications (including DXVK and VKD3D-Proton under Proton) survive running out of VRAM by tiering memory between VRAM and pinned host RAM, so that when VRAM is exhausted the application gets **slower instead of crashing**.

Primary motivation: on Linux with the proprietary NVIDIA driver, allocations past the VRAM limit fail with `VK_ERROR_OUT_OF_DEVICE_MEMORY` instead of being paged to system memory as on Windows (WDDM) or on Mesa drivers. The layer is vendor-neutral: on drivers that already handle overcommit it must be a safe no-op or pass-through.

### Non-goals
- No kernel module, no CUDA, no driver patching or reverse engineering of proprietary components.
- No attempt to match WDDM performance. Correctness and stability first, speed second.
- No anti-cheat circumvention. Test only with single-player titles and our own test app.

### Design idea (maintainer's intent)
- The layer owns two **physical page pools**: a VRAM pool (up to ~90% of the VRAM budget by default) and a pinned host-RAM pool (up to ~20% of system RAM by default). Both limits are configurable and adjusted dynamically from `VK_EXT_memory_budget` so other desktop processes are not starved.
- The application gets virtual allocations backed by a **page table** mapping virtual pages to (pool, offset). A policy decides what lives where, using resource class, recency of use, and use frequency inferred from command-buffer activity.
- Migration between pools runs asynchronously on a transfer queue; the hot path stays cheap.

---

## 2. Key technical facts and constraints

Treat these as the ground rules of the design:

1. In Vulkan, `vkBindBufferMemory` / `vkBindImageMemory` is permanent. Moving an existing resource between memories requires **sparse binding** (`vkQueueBindSparse`) or recreating the resource (impossible transparently).
2. There are no GPU page faults and no access counters exposed. "Usage" can only be **inferred** from what the application records and submits (descriptor sets, vertex/index buffers, attachments, copies) and from submit serial numbers. This is the same information WDDM uses (an allocation list per submit).
3. Resources accessed through raw pointers (`VK_KHR_buffer_device_address`) are unobservable, so they must be **pinned** in one place (VRAM).
4. Render targets, depth/stencil attachments, swapchain images, resources with external-memory import/export, protected memory and anything the layer cannot make sparse are **pinned**.
5. Memory in the host pool stays valid for GPU access over PCIe. The layer may therefore let the GPU read cold resources from host memory (slow) and **promote them to VRAM asynchronously** instead of blocking a submit.
6. Sparse binding needs: device features `sparseBinding` (+ `sparseResidencyBuffer`, `sparseResidencyImage2D` where used), and a queue family with `VK_QUEUE_SPARSE_BINDING_BIT`. The layer must therefore **modify `vkCreateDevice`** (enable features and extensions it needs, request extra queues such as a dedicated transfer queue) and must hide those additions from the application where required.
7. If the layer returns its own `VkDeviceMemory` handles, it must translate them in **every** API that accepts them, including `pNext`-chained structures (`VkBindBufferMemoryInfo`, `VkMappedMemoryRange`, `VkMemoryGetFdInfoKHR`, etc.).
8. Binding rules of the layer interface: export `vkNegotiateLoaderLayerInterfaceVersion`, implement `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`, walk `VkLayerInstanceCreateInfo` / `VkLayerDeviceCreateInfo` link info to get the next layer's function pointers, and key dispatch tables on the dispatchable handle's loader dispatch pointer.

---

## 3. Portability requirements ("maximally portable")

- **Layered design**: the policy, page table, pool accounting and eviction logic live in a pure-Rust `core` crate with **no Vulkan dependency, no OS-specific API and no `unsafe`**. It must build and be tested on any target Rust supports. Time is injected through a `Clock` trait so tests are deterministic.
- **Platform code is isolated** behind small traits/modules (`platform::{linux, windows}`); everything else compiles on all targets.
- **Do not link `libvulkan`.** Build `ash` dispatch tables from the `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` pointers the loader hands over.
- **Minimal dependencies**, pinned via a committed `Cargo.lock`: `ash`, `log`, `thiserror`, `parking_lot`, `crossbeam-channel` (or `std::sync::mpsc`), and small dev-only crates (`proptest`, `criterion`). Avoid heavy async runtimes (no `tokio`) inside an injected library; use plain `std::thread` workers.
- Target matrix: **Linux x86_64 and aarch64 first-class**; Windows x86_64 and Android arm64 are later goals (M9). Cross-compile in CI for every first-class target.
- Build the Linux `cdylib` against a conservative glibc baseline (e.g. via `cargo-zigbuild` or a container with an older glibc) so one binary runs on many distributions.
- Packaging: manifest JSON template + install location handled by `cargo xtask install` (user-level path by default, system path optional). No distro-specific assumptions.
- Configuration through environment variables (and the `vkpager` launcher CLI), all documented in `docs/CONFIG.md`:
  - `VKPAGER_MODE=off|passthrough|tier|sparse`
  - `VKPAGER_VRAM_FRACTION` (default `0.90`), `VKPAGER_HOST_FRACTION` (default `0.20`), `VKPAGER_VRAM_HEADROOM_MB`, `VKPAGER_REPORT_VRAM_MB` (default `off`)
  - `VKPAGER_LOG=off|error|warn|info|debug|trace`
  - `VKPAGER_DISABLE=1` as a hard kill switch (the manifest's `disable_environment` should use it).

---

## 4. Repository layout

```
Cargo.toml                workspace
rust-toolchain.toml       pinned stable toolchain, documented MSRV
crates/
  core/                   pure Rust: page pool, page table, policy, accounting (no Vulkan, no unsafe)
  layer/                  cdylib: loader interface, dispatch, hooks, resource tracking, migration
  cli/                    self-configuring `vkpager` launcher binary (pure std)
  testapp/                Vulkan stress/benchmark app (allocates beyond VRAM, measures frame times)
xtask/                    build, install manifest, run test suites
docs/                     ARCHITECTURE.md, CONFIG.md, DECISIONS.md, COMPATIBILITY.md
ROADMAP.md                this file
README.md
```

---

## 5. Test and validation strategy

- `core`: unit tests, property tests (`proptest`) for the page table and pools, deterministic simulation tests of the policy with a fake clock, `cargo miri test` where feasible.
- `layer`: integration tests driven by `testapp`. Tests that need a real GPU are `#[ignore]` and run through `cargo xtask gpu-tests`. CI runs what it can on a software Vulkan implementation (e.g. lavapipe), to the extent the required features are supported.
- Always run with `VK_LAYER_KHRONOS_validation` stacked **below** our layer, including synchronization validation, and treat new validation errors as bugs.
- Measure, do not guess: record frame-time p50/p95/p99, hitch count, bytes migrated, residency per class and tracking overhead, in three modes: `off` (baseline), `tier`, `sparse`.
- Primary development/test machine: Linux (Fedora) with the proprietary NVIDIA driver, RTX 3060 Ti with 8 GB VRAM and 24 GB RAM. Do not hard-code anything specific to this machine.

---

## 6. Milestones

Each milestone: implement -> test -> run `cargo xtask check` (fmt, clippy, tests) -> update docs and checkboxes -> **one commit** -> tag `m<N>` -> Polish report.

### M0: Repository bootstrap
- [x] Cargo workspace, `rust-toolchain.toml`, `rustfmt.toml`, `clippy` config, `.gitignore`, `cargo xtask check`
- [x] CI (fmt, clippy `-D warnings`, tests, cross-build for Linux x86_64 + aarch64)
- [x] `README.md`, `docs/ARCHITECTURE.md` skeleton, `docs/DECISIONS.md`
- [x] License chosen with the maintainer (ask; do not assume). Add `cargo deny` or `cargo audit` to CI
- Acceptance: clean checkout builds and passes `cargo xtask check`.
- Commit: `chore: bootstrap workspace, tooling and CI`

### M1: Pass-through layer
- [x] Implicit layer manifest (`enable_environment` / `disable_environment`) and loader negotiation
- [x] Instance and device dispatch tables built from next-layer pointers; hooks only for `vkCreateInstance`, `vkCreateDevice`, destroy functions and proc-addr lookup
- [x] `catch_unwind` on every FFI entry point; structured logging via `VKPAGER_LOG`
- Acceptance: `vulkaninfo` lists the layer; `vkcube` and the test app behave identically with the layer on and off; no new validation errors.
- Commit: `feat(layer): pass-through implicit layer`

### M2: Test app and baseline
- [x] `testapp`: allocates device-local memory in steps until failure, then runs a render loop with a configurable working set (textures + buffers + render targets) and prints frame-time statistics *(M2: deterministic simulation only, no GPU use; real-GPU mode deferred)*
- [x] Document baseline behavior on the primary machine (expected: `VK_ERROR_OUT_OF_DEVICE_MEMORY` at the VRAM limit) in `docs/COMPATIBILITY.md`
- Acceptance: reproducible benchmark with machine-readable output (JSON or CSV).
- Commit: `feat(testapp): VRAM stress and frame-time benchmark`

### M3: Core crate (no Vulkan)
- [x] Page pool (configurable page size, default 64 KiB) for two pools with accounting
- [x] Page table: virtual allocation -> pages -> (pool, offset); split/merge, free, defragmentation hooks
- [x] Policy: resource classes (pinned / render target / texture / geometry buffer / staging), recency by submit serial, use-count window, size as a victim-selection weight; CLOCK or LRU variant chosen and justified in `docs/DECISIONS.md`
- [x] Deterministic simulation tests and property tests; micro-benchmarks
- Acceptance: simulated workload with working set 1.5x the VRAM pool evicts and promotes consistently, never exceeds pool limits, never loses a page.
- Commit: `feat(core): page pools, page table and eviction policy`

### M4: Allocation interception (stage 1, no migration)
- [x] Hook `vkGetPhysicalDeviceMemoryProperties(2)`; enable and read `VK_EXT_memory_budget` when available
- [x] Hook `vkAllocateMemory` / `vkFreeMemory` / `vkMapMemory` / `vkUnmapMemory` / flush and invalidate; arena sub-allocator over the two pools; handle translation for every API that takes `VkDeviceMemory` (including `pNext` structures) *(no arena/handle translation: see DECISIONS.md)*
- [x] Hook buffer/image memory-requirements queries so `memoryTypeBits` allows the fallback type; placement rules by usage class *(observed, not edited: see DECISIONS.md)*
- [x] Pass through dedicated, external, imported/exported and protected allocations unchanged
- Acceptance: `testapp` with a working set larger than VRAM no longer fails; `vkcube` and a few real Vulkan apps work; validation clean.
- Commit: `feat(layer): arena allocator with host-memory fallback`

### M5: Resource tracking and usage signal
- [x] Track buffers, images, views, descriptor sets, command buffers and submit serials
- [x] Infer per-submit referenced resources from descriptor sets, vertex/index buffers, attachments and transfers; mark pinned resources (BDA, attachments, swapchain, external) *(coverage gaps listed in ARCHITECTURE.md)*
- [x] Metrics/log output: residency per class, hot set size, tracking overhead
- Acceptance: overhead measured and documented; policy receives a correct per-submit access stream in the simulator replay of a `testapp` run.
- Commit: `feat(layer): resource and usage tracking`

### M6: Sparse migration prototype
- [x] Feature detection and graceful fallback to M4 behavior if sparse is unsupported
- [x] `vkCreateDevice` modification: enable sparse features, add a transfer queue and a sparse-binding queue; hide additions from the application
- [x] Create eligible large buffers/images as sparse; bind pages from the page table; handle mip tails and unsupported formats/usages (pin them) *(NVIDIA `620.85.02` exposes host sparse binding for 2D images only; buffers use host-spill fallback, see DECISIONS.md)*
- [x] Background migration thread: copy on the transfer queue, rebind with `vkQueueBindSparse`, synchronize with timeline semaphores; never rebind a resource that has pending GPU use
- Acceptance: `testapp` with working set about 1.5x VRAM completes with bounded frame times, no device loss, synchronization validation clean. *(tested with capped 64 MiB virtual VRAM / 96 MiB working set; `VK_LAYER_KHRONOS_validation` not installed on this host)*
- Commit: `feat(layer): sparse-backed page migration`

### M7: Policy tuning and safety
- [x] Dynamic pool growth/shrink from `VK_EXT_memory_budget`; high/low watermarks; headroom for compositor and other processes
- [x] Per-application allow/deny list; kill switch; watchdog for stuck migrations
- [x] Soak tests (long `testapp` runs, repeated create/destroy, device-lost handling)
- Acceptance: no leaks (checked via `testapp` counters and validation), stable under a 30-minute soak. *(90 s live GPU soak: 130 cycles / 11,700 frames, 0 leaks, plus 10k-submit core soak; run `cargo xtask soak` for the full 30-min soak; `VK_LAYER_KHRONOS_validation` not installed on this host)*
- Commit: `feat(layer): dynamic budget, safety nets and soak tests`

### M8: Compatibility pass
- [x] Test with DXVK and VKD3D-Proton titles under Proton (single-player only); record results in `docs/COMPATIBILITY.md` (known good, known bad, workarounds) *(tested with offscreen D3D11/D3D12 harnesses under GE-Proton11-17 DXVK & VKD3D-Proton, capped at 80 MiB working set for desktop VRAM safety; commercial Steam titles intentionally not launched)*
- [x] Multi-GPU / hybrid graphics, X11 and Wayland, multiple devices per process
- [x] Compare against baseline and, for reference, against other existing tiering layers (study behavior only)
- Acceptance: documented matrix, no crash introduced by the layer in tested titles.
- Commit: `docs: compatibility matrix and fixes`

### M9: Portability pass
- [ ] Windows x86_64 build (`platform::windows`, manifest registration), Linux aarch64 verified, Android feasibility note
- [ ] CI matrix builds all targets; `core` tests run on all of them
- Acceptance: `core` passes on every target; the layer builds on every first-class target; pass-through smoke test works where hardware is available.
- Commit: `feat: cross-platform build and CI matrix`

### M10: Release hardening
- [ ] Docs complete (`README.md`, `docs/CONFIG.md`, install/uninstall, troubleshooting)
- [ ] `cargo xtask install` / packaging, `CHANGELOG.md`, versioning policy, release build with pinned glibc baseline
- [ ] Final benchmark report: `off` vs `tier` vs `sparse`
- Acceptance: a new user can install, enable and disable the layer from the README alone.
- Commit: `chore(release): v0.1.0`

---

## 7. Commit conventions

- [Conventional Commits](https://www.conventionalcommits.org/): `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`; scope is the crate (`core`, `layer`, `testapp`, `xtask`).
- Subject in imperative mood, up to 72 characters. The body states **what and why**, lists acceptance results, and mentions new dependencies with justification.
- Every commit builds and passes `cargo xtask check`. Tag each milestone commit `m0`, `m1`, ...
- Template:

```
feat(layer): sparse-backed page migration

- Create eligible large resources as sparse and bind pages from the page table
- Migrate pages on a transfer queue, rebind via vkQueueBindSparse
- Pin render targets, BDA buffers, swapchain and external memory

Acceptance: testapp at 1.5x VRAM completes, sync validation clean.
```

---

## 8. Report format (Polish, to the maintainer, after each milestone)

Keep it short:
1. Co zrobiono (2-4 zdania).
2. Wyniki testów i pomiarów (liczby, jeśli są).
3. Otwarte pytania lub decyzje do podjęcia.
4. Następny milestone.

---

## 9. Open questions for the maintainer (ask in Polish at M0)

- License (MIT/Apache-2.0 dual, GPL, other)? Note: reference projects may be GPL-licensed, so **do not copy code from them**; study behavior and ideas only.
- Final project name?
- Minimum supported Vulkan instance version (suggested: 1.1 with extension fallbacks)?
- Which Windows/Android targets matter, and in what order?
- Should an on-screen or log-based statistics overlay be part of v0.1?

---

## 10. Reference topics (look them up in the official docs, do not guess)

Vulkan specification: sparse resources and `vkQueueBindSparse`; `VK_EXT_memory_budget`; `VK_EXT_pageable_device_local_memory`; `VK_KHR_buffer_device_address`; timeline semaphores; memory requirements and `memoryTypeBits`. Vulkan-Loader documentation: layer interface (negotiation, dispatch, manifests, implicit layers). Verify on the target driver (`vulkaninfo`) which sparse features and formats are actually supported before relying on them.

---

## 11. Decision log

Append decisions to `docs/DECISIONS.md` in the form: date, decision, alternatives considered, reason.
