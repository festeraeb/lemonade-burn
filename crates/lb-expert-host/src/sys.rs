//! What the bank and the threads ask of the operating system. Linux has all of it; elsewhere the memory is plain memory, the threads run
//! where the system puts them, and nothing says on which socket something lies.

#[cfg(target_os = "linux")]
mod os {
    use crate::shared;

    /// By processor number: may this process use it?
    pub fn allowed() -> Vec<bool> {
        // SAFETY: plain system call on a set that lives here
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                vec![true; libc::CPU_SETSIZE as usize]
            } else {
                (0..libc::CPU_SETSIZE as usize).map(|c| libc::CPU_ISSET(c, &set)).collect()
            }
        }
    }

    /// `len` bytes (whole large pages), zero until written; of `node`, if one is named; or a stretch of the shared memory.
    pub fn take(len: usize, node: Option<usize>, shared: Option<&shared::Part>) -> Result<*mut u8, String> {
        // SAFETY: a fresh mapping, given back by `give_back`; of shared memory only the process that made it writes, before others know of it
        unsafe {
            let p = match shared {
                None => libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0),
                Some(s) => libc::mmap(std::ptr::null_mut(), len, if s.mine { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ }, libc::MAP_SHARED | libc::MAP_NORESERVE, std::os::fd::AsRawFd::as_raw_fd(&*s.file), s.at as libc::off_t),
            };
            if p == libc::MAP_FAILED {
                return Err(format!("{} MB of memory: {}", len >> 20, std::io::Error::last_os_error()));
            }
            if let Some(n) = node.filter(|_| shared.map_or(true, |s| s.mine)) {
                // MPOL_BIND = 2: these pages come from this node, also when file pages have to leave it first
                let mask = [1u64 << n, 0u64];
                if libc::syscall(libc::SYS_mbind, p, len, 2, mask.as_ptr(), 128usize, 0) != 0 {
                    eprintln!("lb-expert-host bank: memory of node {n} could not be asked for ({}): pages go where the system puts them", std::io::Error::last_os_error());
                }
            }
            // rows are read from one end to the other: large pages spare the look-ups, and the prefetchers stop at every small one
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
            Ok(p as *mut u8)
        }
    }

    /// # Safety
    /// `ptr` and `len` as [`take`] gave them, once.
    pub unsafe fn give_back(ptr: *mut u8, len: usize) {
        libc::munmap(ptr as *mut libc::c_void, len);
    }

    /// The processor this thread is on.
    pub fn processor() -> usize {
        // SAFETY: no arguments
        unsafe { libc::sched_getcpu() }.max(0) as usize
    }

    /// The node of each of these addresses (`move_pages` only asked, nothing is moved); `None`: the system does not say.
    pub fn nodes_of(pages: &[*mut u8]) -> Option<Vec<i32>> {
        let mut status = vec![-1i32; pages.len()];
        // SAFETY: the call only reads where the pages are
        let r = unsafe { libc::syscall(libc::SYS_move_pages, 0, pages.len(), pages.as_ptr(), std::ptr::null::<i32>(), status.as_mut_ptr(), 0) };
        (r == 0).then_some(status)
    }

    /// Keep the calling thread on these processors.
    pub fn keep_on(cpus: &[usize]) {
        // SAFETY: a set that lives here, for the calling thread
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize).for_each(|&c| libc::CPU_SET(c, &mut set));
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                eprintln!("lb-expert-host: a worker could not be kept on its processors: {}", std::io::Error::last_os_error());
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod os {
    use crate::shared;
    use std::alloc::{alloc_zeroed, dealloc, Layout};

    pub fn allowed() -> Vec<bool> {
        Vec::new()
    }

    fn layout(len: usize) -> Layout {
        Layout::from_size_align(len, 4096).expect("a size in whole pages")
    }

    pub fn take(len: usize, _node: Option<usize>, _shared: Option<&shared::Part>) -> Result<*mut u8, String> {
        // SAFETY: `len` is never 0 (`whole`)
        let p = unsafe { alloc_zeroed(layout(len)) };
        if p.is_null() { Err(format!("{} MB of memory: there is not enough", len >> 20)) } else { Ok(p) }
    }

    /// # Safety
    /// `ptr` and `len` as [`take`] gave them, once.
    pub unsafe fn give_back(ptr: *mut u8, len: usize) {
        dealloc(ptr, layout(len));
    }

    pub fn processor() -> usize {
        0
    }

    pub fn nodes_of(_: &[*mut u8]) -> Option<Vec<i32>> {
        None
    }

    pub fn keep_on(_: &[usize]) {}
}

pub(crate) use os::*;
