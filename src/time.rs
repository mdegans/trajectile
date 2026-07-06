//! Re-exports a monotonic clock that works on all targets.
//!
//! `std::time::Instant::now()` panics on `wasm32-unknown-unknown`, so on wasm
//! we use the `web-time` crate, which has an identical API.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::{Duration, Instant};

#[cfg(target_arch = "wasm32")]
pub(crate) use web_time::{Duration, Instant};
