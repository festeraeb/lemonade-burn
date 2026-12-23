# Vendored cubecl-wgpu 0.11.2 (small patch: two additions behind env switches, off by default, and one fix that is always on)

Only `src/compute/stream.rs` differs from the crates.io 0.11.2 source. What to upstream:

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
