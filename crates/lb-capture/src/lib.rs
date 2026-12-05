//! What the engine can write out about a model while it runs.
//!
//! * [`scrape`]: the NautiBurn routing scrape (which experts each token went to).
//! * [`hub`]: value captures. A request names layers, taps and token positions; the model's
//!   forward pass hands the hub the values at those points; the hub thins them and writes one
//!   safetensors file. Dense and MoE models, CPU and device paths use the same hub.
//! * [`tap`]: the names of the points a forward pass can be tapped at.
//! * [`st`]: the small safetensors writer and reader the captures use.
//!
//! Cost when nothing is armed: one atomic load per forward call ([`hub::Hub::on`]).

pub mod hub;
pub mod scrape;
pub mod st;
pub mod tap;

pub use hub::{Hub, Positions, Scope, Shape, Spec, Written};
pub use scrape::{Activation, Route, Scrape, Scraper};
pub use tap::{Tap, TapSink, Taps};
