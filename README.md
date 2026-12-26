# cuda-instruction-set
Agent-native instruction set with confidence propagation, A2A encoding, assembler/disassembler (Rust)

It encodes and decodes programs and messages. It does not execute them. The byte layout is in the crate documentation.

```rust
use cuda_instruction_set::*;

let mut asm = Assembler::new();
asm.emit_jmp("end");
asm.emit(Instruction::reg2(Opcode::CAdd, 0, 1));
asm.label("end");
asm.emit(Instruction::simple(Opcode::Halt));
let code = asm.assemble().unwrap();
assert_eq!(Disassembler::disassemble(&code)[0], "0000: JMP 0 7 0");
```

## Install

```sh
cargo add cuda-instruction-set
```

## Version history

- **0.2.0** — see `CHANGELOG.md`; release dates: see crates.io.

## License

MIT
