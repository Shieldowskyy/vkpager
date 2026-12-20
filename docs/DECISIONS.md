# Decisions (append-only)

Format: date, decision, alternatives considered, reason.

## 2026-12-20: License
- Decision: MIT OR Apache-2.0 dual license.
- Alternatives: GPL-3.0.
- Reason: maintainer's choice; permissive and common in the Rust ecosystem.

## 2026-12-20: Name, minimum Vulkan version, scope
- Name stays `vkpager`. Minimum Vulkan instance version 1.1 with extension fallbacks.
- v0.1 statistics are log-based only (no on-screen overlay).
- Post-Linux targets: Windows x86_64 first, then Android arm64.
