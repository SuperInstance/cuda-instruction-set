# Changelog

## 0.2.0

Breaking:
- `Instruction::encode` and `A2AMessage::encode` return `Result`; they used to write bytes that decoded differently.
- Perception, Instinct, Energy and System operands (except HALT, YIELD, NOP_SYS) are now written with a length prefix. The decoder used to drop them.
- Jump offsets are in bytes, not instructions.
- `Confidence::fuse` returns 0 when either input is 0; `Confidence::new(NaN)` is 0.
- Decoding refuses truncated instructions, trailing bytes, invalid UTF-8 and out-of-range numbers.

## 0.1.0

First release.
