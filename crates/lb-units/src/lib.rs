//! The compute units of this machine, as the engine may use them.
//!
//! A *unit* is anything that can be handed a piece of work: a graphics card (any maker, reached through Burn as
//! `vulkan:N`, and as `cuda:N` or `rocm:N` where that runtime is built in) or a stick that runs a short list of
//! fixed stages in half precision. `probe()` looks at the machine and says what is there and what each unit can
//! take. Nothing is assumed from a configuration file, and nothing is started: a stick is listed, not booted.
//!
//! This is the first piece of the "adapts to the machine it runs on" design: a planner reads this list and decides
//! what goes where. Speed and working memory are NOT here yet: they have to be measured by a warm-up pass.
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Unit {
    /// How the engine names it: `vulkan:1`, `myriad:0`
    pub id: String,
    /// `card` or `stick`
    pub class: &'static str,
    pub name: String,
    pub maker: String,
    /// What it can be given. A card: `tensor` (anything Burn can express). A stick: the stage kinds its firmware runs.
    pub takes: Vec<&'static str>,
    /// Number formats it computes in
    pub precision: Vec<&'static str>,
    /// Other device names that reach the same hardware (`cuda:?` means: present, index not known from here)
    pub also: Vec<String>,
    pub note: String,
}

fn maker(vendor: u32) -> &'static str {
    match vendor {
        0x10de => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        _ => "other",
    }
}

/// Cards, in the order Burn's `vulkan:N` (discrete GPU N) uses, then sticks.
pub fn probe() -> Vec<Unit> {
    let mut out = Vec::new();
    let inst = wgpu::Instance::default();
    let adapters = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN));
    let mut n = 0;
    for a in adapters {
        let i = a.get_info();
        if i.device_type != wgpu::DeviceType::DiscreteGpu {
            continue;
        }
        let mk = maker(i.vendor);
        let also = match mk {
            "NVIDIA" => vec!["cuda:?".to_string()],
            "AMD" => vec!["rocm:?".to_string()],
            _ => vec![],
        };
        out.push(Unit {
            id: format!("vulkan:{n}"),
            class: "card",
            name: i.name.clone(),
            maker: mk.to_string(),
            takes: vec!["tensor"],
            precision: vec!["f32", "f16"],
            also,
            note: format!("driver {} {}; PCI device {:04x}", i.driver, i.driver_info, i.device),
        });
        n += 1;
    }
    #[cfg(feature = "myriad")]
    match movidius_rust::device::scan_devices() {
        Ok(sticks) => {
            for (k, s) in sticks.iter().enumerate() {
                out.push(Unit {
                    id: format!("myriad:{k}"),
                    class: "stick",
                    name: format!("Intel Movidius ({:04x}:{:04x})", s.vid, s.pid),
                    maker: "Intel".to_string(),
                    takes: vec!["conv2d", "depthwise_conv2d", "fully_connected", "matmul", "max_pool", "avg_pool", "relu", "softmax"],
                    precision: vec!["f16"],
                    also: vec![],
                    note: format!("state {:?}; one graph at a time, reset between graphs; over USB", s.state),
                });
            }
        }
        Err(e) => eprintln!("lb-units: no stick scan ({e})"),
    }
    out
}
