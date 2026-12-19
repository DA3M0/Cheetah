//! The `image` capability feature (Part E / CAPABILITIES.md §4): the vision
//! tower + projector for declared image-text models. Everything here is
//! feature-gated — default builds never compile this module, keep its
//! dependency graph, or run its tests.

pub(crate) mod preprocess;
pub(crate) mod runtime;
pub(crate) mod tower;
