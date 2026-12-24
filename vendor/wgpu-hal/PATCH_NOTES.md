# Vendored wgpu-hal 30.0.1 (one small patch, off by default)

Only `src/vulkan/device.rs` differs from the crates.io source: with `LB_VK_SUBGROUP=N` a compute pipeline asks for N-wide subgroups
(`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), where the driver is Vulkan 1.3, lists compute in `requiredSubgroupSizeStages`
and N lies in its range. Without the variable nothing changes.

Why: RDNA cards run 32 or 64 wide. RADV runs our kernels 64 wide, also with `RADV_PERFTEST=cswave32` (measured on an RX 6700 XT with
`lb_q4_gpu::plane_probe`, Mesa 26.3.2), and wgpu has no way to ask.
