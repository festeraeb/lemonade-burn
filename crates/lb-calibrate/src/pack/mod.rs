//! Expert packing from recorded routing (`lb-pack`): which experts a card should hold for one model.
//!
//! * [`fold`] turns NautiBurn routing scrapes (folders or archive streams) into one compact file per model;
//! * [`replay`] builds a layout on the earlier part of the recordings and scores it on the later part. It counts
//!   lookups in recorded routing. It is not a speed measurement;
//! * [`load`] turns a model file's real tensor sizes, a card's free memory and a histogram into a load plan with
//!   bytes per line, and reads and writes the packing profile saved per model and card kind.
//!
//! The placement itself is `lb_lfm2::moe::Placement`, the one the engine loads residents from.
pub mod fold;
pub mod load;
pub mod replay;
