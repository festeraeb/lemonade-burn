# Vendored cubecl-wgpu 0.11.2 (additions that are off until a switch or the program asks for them, and one fix that is always on)

`src/asked.rs` is new; `src/lib.rs`, `src/runtime.rs`, `src/compute/{stream,server,storage}.rs` and `src/backend/vulkan.rs` differ from the
crates.io 0.11.2 source. What to upstream:

1. **Upload ring** (`CUBECL_WGPU_RING_MB=N`, slot size `CUBECL_WGPU_RING_SLOT_KB`, default 2048, minimum write
   `CUBECL_WGPU_RING_MIN_KB`, default 64). `queue.write_buffer` makes a fresh staging buffer per call inside
   wgpu-core and cubecl submits the queue before each write. The ring keeps N `MAP_WRITE|COPY_SRC` buffers
   mapped, memcpys into a slot, unmaps, records `copy_buffer_to_buffer` into the stream's own encoder (ordered
   with the compute passes, no submit before it) and re-maps the slot with `map_async(Write)` after the submit.
   `CUBECL_WGPU_RING_THREADS=T` shares one slot's memcpy over T threads (one thread into write-combined upload
   memory is 1-3 GB/s on an E5 v2 Xeon; 4 threads reach ~4 GB/s), `CUBECL_WGPU_RING_COPY=nt` uses 16-byte
   non-temporal stores (no gain measured), `CUBECL_WGPU_RING_STATS=1` prints counters.
2. **Read-back / sync wait on the calling thread** (`CUBECL_WGPU_POLL_CALLER=1`): `read_resources` and `sync`
   call `device.poll(Wait)` in the returned future instead of waking the `WgpuPoll` thread and then a channel.
3. **A host write copies its data's length, not its handle's size** (always on; `write_to_buffer`). A handle made
   with `offset_start` spans the rest of its buffer. 0.11.2 took the `write_buffer_with` branch whenever the
   handle's size differed from the data's length, asked for a staging view of the handle's size, filled the
   first `data.len()` bytes and let wgpu copy all of it: everything behind the data was overwritten with zeros
   or with stale staging bytes. cubecl-cuda copies `data.len()` (`memcpy_htod_async`), so the same call wrote
   one row there and the rest of the buffer here. Now: `write_buffer` of the data when its length is a multiple
   of 4, else a staging view rounded up to 4 bytes with the padding zeroed; longer data than the handle panics.
   Test: `crates/lb-q4-gpu/tests/partial_write.rs` (3 of 3 failed on an MI25 under RADV before the fix).
   Found as NaN logits of qwen4 `LB_Q4_LANE=1` on Vulkan (docs/QWEN4.md, round 16).
4. **Card memory the CPU can reach** (`CUBECL_WGPU_BAR=1`, or `prefer_mapped_card_memory(true)`; `backend/vulkan.rs`). 0.11.2 maps card memory
   only on integrated GPUs. Now a discrete GPU whose CPU-visible heap is at least half of its largest heap is mapped too, `write_mapped` copies
   straight in when the queue is idle, and `WgpuResource::host_address` says where the process finds a buffer. For writes through the queue the
   gain was mixed (RX 6700 XT, 2026-12-24: 8 MB 8.5 / 4.8-5.1 ms, 2 MB and below no clear difference). What pays is a program that knows by
   itself when a buffer is free and writes there without the queue (`crates/lb-q4-gpu/src/bar.rs`, docs/QWEN4.md round 23).
5. **Looking for the end of a read before sleeping on it** (`CUBECL_WGPU_POLL_SPIN_US=N`, or `prefer_poll_spin(us)`; `compute/stream.rs`, `wait_here`).
   The caller polls for up to N microseconds, then sleeps on the device's interrupt as before. More than 0 implies item 2.
6. **How many launches go to the card at a time, chosen by the program** (`prefer_tasks_max(n)`; `CUBECL_WGPU_MAX_TASKS` wins; default 32 as in 0.11.2).
7. **Submit now, without waiting** (`SUBMIT_NOW`, a `ProfilingToken` id that `abandon_profile` reads as "execute what this stream has queued and submit").
   The client's `flush` waits for the device thread. Upstream this should be a call of its own (`ComputeClient::submit`).
8. **Keep launches back** (`HOLD`, `READY`, `GO`, ids as in item 7; `compute/stream.rs`: `hold`, `ready`, `go`, `holding`, `held`). From `HOLD` on the stream records
   and does not submit; `READY` ends the command buffer, so that its commands are written before they are due; `GO` submits it. For a CPU that computes a part of what
   the launches read. A write meanwhile is recorded as a copy in the same order (`write_in_order`), nothing is relocated, a read panics, a sync lets go with a
   warning. Test: `crates/lb-q4-gpu/tests/kept_back.rs`.
9. **A buffer the CPU looks at while the card works on** (`next_is_watched(bytes)`, `is_watched(address)`; `backend/vulkan.rs`, `backend/vulkan/features.rs`). The next
   allocation of exactly that size gets a memory type that is host visible and cached for the CPU and not cached by the card
   (`VK_AMD_device_coherent_memory`, enabled where the driver has it). Where there is none, the buffer is an ordinary one and `is_watched` says no.
