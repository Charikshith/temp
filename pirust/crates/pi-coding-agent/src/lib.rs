//! Library target for pi-coding-agent.
//!
//! Exposes internal building blocks so integration tests in `tests/` can
//! construct harnesses without repeating bootstrap logic.

pub mod tools;

pub use tools::build_tools;
