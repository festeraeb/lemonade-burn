//! Pictures for the language models of this workspace.
//!
//! [`pic`] turns the bytes of a PNG or JPEG file into the pixels a tower takes, with the sizes and the resampling llama.cpp uses for
//! `qwen3vl` and `pixtral` (`tools/mtmd/mtmd-image.cpp`), bit for bit. [`tower`] is the picture part of a GGUF `mmproj` file (projector
//! `qwen3vl_merger`: Qwen3-VL, Qwen 4 and their fine-tunes; `pixtral`: NemoChonk-Nano) in Burn, on the processors or a card: `[tokens, width of the language model]`.
//! Neither knows anything of a language model.

#[cfg(feature = "card")]
mod card;
pub mod pic;
pub mod tower;

/// The card `spec` names as `LB_WGPU_DEVICE` does (`bus:0000:da:00.0`, `discrete:N`, `name:..`) or by its bare address, as a Vulkan device of its
/// own: whatever else this program has on the card is on another device, so neither sees the other's memory.
#[cfg(feature = "vulkan")]
pub fn vulkan_card(spec: &str) -> Result<burn::tensor::Device, String> {
    let bare = spec.split(':').count() == 3 && spec.contains('.') && spec.chars().all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.');
    let dev = lb_ternary_gpu::pick_device_spec(&if bare { format!("bus:{spec}") } else { spec.to_string() })?;
    match dev.kind {
        cubecl::device::WgpuDeviceKind::DiscreteGpu(n) => Ok(burn::tensor::Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(n))),
        k => Err(format!("{spec}: a discrete card is expected, this is {k:?}")),
    }
}

pub use pic::{Limits, Picture, Pixels, Prepared, SizeRule};
pub use tower::{Form, Tower, TowerOpts};
