use cuda_instruction_set::*;

#[test]
fn every_opcode_keeps_its_operands() {
    let insns = [
        Instruction::new(Opcode::AtpConsume, vec![0, 100]),
        Instruction::new(Opcode::Sense, vec![7]),
        Instruction::simple(Opcode::Halt),
    ];
    let mut bytes = Vec::new();
    for i in &insns {
        bytes.extend(i.encode().unwrap());
    }
    let mut at = 0;
    for want in &insns {
        let (got, n) = Instruction::decode(&bytes[at..]).unwrap();
        assert_eq!((got.opcode, &got.operands), (want.opcode, &want.operands));
        at += n;
    }
    assert_eq!(at, bytes.len());
}

#[test]
fn jump_offset_is_in_bytes() {
    let mut a = Assembler::new();
    a.emit_jmp("end");
    a.emit(Instruction::reg2(Opcode::CAdd, 0, 1));
    a.label("end");
    a.emit(Instruction::simple(Opcode::Halt));
    let code = a.assemble().unwrap();
    let off = i16::from_le_bytes([code[2], code[3]]);
    assert_eq!(code[off as usize], Opcode::Halt as u8);
}

#[test]
fn zero_confidence_in_series_stays_zero() {
    let f = Confidence::fuse(Confidence::ZERO, Confidence::CERTAIN);
    assert_eq!(f, Confidence::ZERO);
    assert_eq!(Confidence::new(f32::NAN), Confidence::ZERO);
}

#[test]
fn over_long_intent_is_not_truncated() {
    let msg = A2AMessage {
        sender_id: 1,
        intent: "x".repeat(300),
        confidence: Confidence::HIGH,
        payload_hash: 0,
        trust_level: 0.5,
        priority: 0,
    };
    #[allow(clippy::useless_conversion)]
    let bytes: Result<Vec<u8>, String> = msg.encode();
    assert!(bytes.is_err());
}

#[test]
fn random_programs_round_trip() {
    let mut s = 0x853c_49e6_748f_ea9bu64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..3000 {
        let mut program = Vec::new();
        let mut code = Vec::new();
        while program.len() < 12 {
            let op = Opcode::from_byte((next() % 128) as u8).unwrap();
            let ops: Vec<u8> = (0..next() % 4).map(|_| next() as u8).collect();
            let insn = Instruction::new(op, ops);
            if let Ok(bytes) = insn.encode() {
                code.extend(bytes);
                program.push(insn);
            }
        }
        let mut at = 0;
        for want in &program {
            let (got, n) = Instruction::decode(&code[at..]).unwrap();
            assert_eq!((got.opcode, &got.operands), (want.opcode, &want.operands));
            at += n;
        }
        assert_eq!(at, code.len());
    }
}
