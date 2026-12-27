//! Expert packing from recorded routing (`lb-pack`): which experts a card should hold for one model.
//!
//! * [`fold`] turns NautiBurn routing scrapes (folders or archive streams) into one compact file per model;
//! * [`replay`] builds a layout on the earlier part of the recordings and scores it on the later part. It counts
//!   lookups in recorded routing. It is not a speed measurement;
//! * [`load`] turns a model file's real tensor sizes, a card's free memory and a histogram into a load plan with
//!   bytes per line, and reads and writes the packing profile saved per model and card kind.
//!
//! The placement itself is `lb_lfm2::moe::Placement`, the one the engine loads residents from.
//!
//! * [`turns`], [`duty`], [`ahead`] read the recordings as requests: which duty each had, what a layout per duty is worth, and
//!   how early the experts RAM lacks can be named. [`copied`]: how much of the answers could be drafted by copying the context.
pub mod ahead;
pub mod copied;
pub mod duty;
pub mod fold;
pub mod load;
pub mod pick;
pub mod replay;
pub mod turns;
