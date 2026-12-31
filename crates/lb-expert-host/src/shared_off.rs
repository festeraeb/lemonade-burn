//! Memory of several processes needs Linux (`memfd`, `/proc`): elsewhere every engine has its own copy.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub const HEAD: usize = 2 << 20;

pub struct Part {
    pub file: Arc<File>,
    pub at: usize,
    pub mine: bool,
}

pub struct Door {
    pub memory: Arc<File>,
    pub mine: bool,
    pub others: usize,
}

impl Door {
    pub fn open(_: &Path, _said: &[u8], _len: usize) -> Result<Self, String> {
        Err("one copy of the experts for several engines: only on Linux".into())
    }

    pub fn ready(&mut self) -> Result<(), String> {
        Ok(())
    }
}
