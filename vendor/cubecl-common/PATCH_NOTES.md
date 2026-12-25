# Vendored cubecl-common 0.11.2 (one patch, always on)

`src/device/handle/channel.rs` differs from the crates.io 0.11.2 source. What to upstream:

**The device thread is woken by work.** Launches go to a thread of the device through a buffer of 32 tasks; the thread runs a buffer when
it is full or was flushed. While it has nothing to do 0.11.2 counts 8192 `spin_loop`s, yields 64 times and then sleeps 150 us at a time
(about 200 us with the timer's slack), looking at the buffer only in between. 8192 `pause`s are 0.4 ms on a Skylake (140 cycles each) and
about 30 us on a Haswell (10 cycles). A program that waits for the card many times in a row (a read-back in every layer, because the
host has to decide something) finds the thread asleep after most of these waits, and what it hands over then lies there until the sleep ends.
Seen on c4 (Xeon Gold 6148, Qwen 4 on an MI25): 1,227 sleeps a second at 20 tokens a second, in 34 layers a token that wait for the host.

Now the thread looks for work for `CUBECL_DEVICE_SPIN_US` after its last task (1000 us), then parks; the client that fills or flushes
the buffer unparks it. An idle program wakes 100 times a second for the shut-down check instead of 5,000 times.
