//! `nuw` and `nsw` of an integer operation are in the LLVM-IR it lowers to.

#![cfg(feature = "llvm-sys")]

use pliron::{context::Context, init_env_logger_for_tests};
use pliron_llvm::llvm_sys::core::LLVMContext;
mod common;

#[test]
fn integer_overflow_flags_reach_llvm() {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();
    let module = common::parse_op_verify(
        ctx,
        r#"
        builtin.module @flags {
          ^entry():
            llvm.func @f: llvm.func <builtin.integer i32(builtin.integer i32, builtin.integer i32) variadic = false> [] {
              ^entry(a: builtin.integer i32, b: builtin.integer i32):
                p = llvm.add a, b <{nsw=false,nuw=true}> : builtin.integer i32;
                q = llvm.mul p, b <{nsw=true,nuw=true}> : builtin.integer i32;
                r = llvm.sub q, b <{nsw=true,nuw=false}> : builtin.integer i32;
                s = llvm.add r, b <{nsw=false,nuw=false}> : builtin.integer i32;
                llvm.return s
            }
        }"#,
    )
    .unwrap();
    let llvm_ctx = LLVMContext::default();
    let ir = common::to_llvm_ir_verify(ctx, &llvm_ctx, module).unwrap().to_string();
    for expected in ["= add nuw i32", "= mul nuw nsw i32", "= sub nsw i32", "= add i32"] {
        assert!(ir.contains(expected), "no `{expected}` in\n{ir}");
    }
}
