//! Internal error type; converted to a `VkResult` at the FFI boundary.

use ash::vk;

/// Failures of the layer's own bookkeeping.
#[derive(Debug, thiserror::Error)]
pub enum LayerError {
    /// The loader did not provide the link info we need to find the next layer.
    #[error("loader link info missing from pNext chain")]
    MissingLinkInfo,
    /// The next layer/driver did not export a function we must call.
    #[error("next layer lacks {0}")]
    MissingFunction(&'static str),
    /// Handle is not known to the registry.
    #[error("unknown dispatchable handle")]
    UnknownHandle,
}

impl LayerError {
    /// Result code returned to the application when we cannot continue.
    pub fn to_vk(&self) -> vk::Result {
        vk::Result::ERROR_INITIALIZATION_FAILED
    }
}
