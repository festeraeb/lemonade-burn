//! UNFINISHED start of a faster processor path: only the products of quantised rows and the element-wise functions exist ([`kern`]).
//! Nothing uses them yet. Their tests ran on t440 only (plain and AVX2); the AVX-512 code has been compiled and never run.

pub mod kern;
