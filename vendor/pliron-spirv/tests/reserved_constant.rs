//! A value can be used before the walk over the ops reaches it: the phi of a loop header takes values from the end of the
//! loop, and a selection names the operands of its merge ahead. Such a use reserves an ID. When the value turns out to be a
//! constant, which has an ID of its own, the reserved ID must be defined as well.

use std::{
    collections::HashSet,
    io::Write,
    process::{Command, Stdio},
};

use pliron::{context::Context, op::verify_op, operation::Operation, parsable::parse_from_str, printable::Printable};
use pliron_spirv::{PlironBuilder, ToSpirvOp, ops::SpirvModuleOp};
use tracel_rspirv::{binary::Assemble, dr::Module, spirv::Op};

/// ```text
/// let mut index = count; let mut first = true;
/// while index < count { index = 7; first = false; }
/// ```
const LOOP: &str = r#"
        yes = builtin.constant <builtin.integer <1: i1>> : builtin.integer i1;
        spirv_pliron.loop {
          ^loop_entry():
            spirv.Branch ^header(count, yes)

          ^header(index: builtin.integer ui32, first: builtin.integer i1):
            less = spirv.ULessThan index, count : <builtin.integer i1>;
            go_on = spirv.LogicalAnd less, first : <builtin.integer i1>;
            spirv.BranchConditional (go_on) [^continue, ^loop_merge] [builtin_operand_segment_sizes: builtin.operand_segment_sizes [1, 0, 0]]: <(builtin.integer i1) -> ()>

          ^continue():
            seven = builtin.constant <builtin.integer <7: ui32>> : builtin.integer ui32;
            no = builtin.constant <builtin.integer <0: i1>> : builtin.integer i1;
            spirv.Branch ^header(seven, no)

          ^loop_merge():
            spirv_pliron.merge
        };
"#;

/// The loop above twice: the second one finds its constants already in the module.
fn emit(body: &str) -> Module {
    let ctx = &mut Context::new();
    let text = format!(
        r#"
spirv.module @module Logical GLSL450 requires : <v1.6, [Shader], []> {{
  ^module_block():
    builtin.func @main: builtin.function <() -> (builtin.unit)> {{
      ^entry():
        count_ptr = spirv.Variable Function : <spirv.ptr <builtin.integer ui32, Function>>;
        count = spirv.Load count_ptr : <builtin.integer ui32>;
        {body}
        spirv.Return
    }};
    spirv.EntryPoint GLCompute, @main, "main";
    spirv.ExecutionMode @main, LocalSize, arguments = [1, 1, 1]
}}
"#
    );
    let op = parse_from_str(Operation::top_level_parser(), ctx, &text).unwrap_or_else(|err| panic!("{err}"));
    let module = Operation::get_op::<SpirvModuleOp>(op, ctx).expect("Should be a SPIR-V module");
    verify_op(&module, ctx).unwrap_or_else(|err| panic!("{}", err.disp(ctx)));
    let mut builder = PlironBuilder::new();
    module.to_spirv(ctx, &mut builder).unwrap();
    builder.module()
}

/// Every ID a phi takes is the result of some instruction, and `spirv-val` (if it is installed) has nothing to say.
fn check(module: &Module) {
    let defined = module.all_inst_iter().filter_map(|inst| inst.result_id).collect::<HashSet<_>>();
    for phi in module.all_inst_iter().filter(|inst| inst.class.opcode == Op::Phi) {
        for id in phi.operands.iter().filter_map(|opd| opd.id_ref_any()) {
            assert!(defined.contains(&id), "%{id} is used by {phi:?} and defined nowhere");
        }
    }
    let binary = module.assemble().iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        eprintln!("spirv-val is not installed; skipped");
        return;
    };
    child.stdin.take().unwrap().write_all(&binary).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn a_constant_from_the_end_of_a_loop_reaches_the_phi() {
    check(&emit(LOOP));
}

#[test]
fn also_when_the_constants_exist_already() {
    let again = LOOP.replace("yes", "yes_2").replace("loop_", "loop_2_").replace("^header", "^header_2").replace("^continue", "^continue_2");
    let again = ["index", "first", "less", "go_on", "seven", "no ", "no)"].iter().fold(again, |s, n| {
        let bare = n.trim_end_matches([' ', ')']);
        s.replace(n, &n.replace(bare, &format!("{bare}_2")))
    });
    check(&emit(&format!("{LOOP}{again}")));
}
