//! **MORPSA20's level part against a real level**
//! (`docs/verifier-artifact-format.md` §10, `docs/zk-pads.md` §9.1): the
//! round trip, the sizes by section, and the decoder's rules refusing a
//! level's bytes with one field moved.

use std::fmt::Write as _;

use morps_artifact::artifact::{Artifact, Rule};
use morps_artifact::mode::{PadMode, Pads};
use morps_core::artifact::{decode_tape_as, encode_tape_as};

/// **The artifact's sizes by section** (`docs/verifier-artifact-format.md`
/// §14): the tape part, the row half's params, the groups, the application
/// and the geometry record.
pub fn census(bytes: &[u8]) -> String {
    let art = Artifact::<Pads>::decode(bytes).expect("the artifact decodes");
    let (_, _, tape_end) = decode_tape_as(bytes, Pads::MAGIC).expect("the tape part decodes");
    let mut s = String::new();
    let t = &art.tape;
    // What the relations' coefficients cost: the tape's gates over the gates
    // of the same tape with every term stripped (`docs/zk-pads.md` §5.5).
    let (mut stripped, _, _) = decode_tape_as(bytes, Pads::MAGIC).expect("the tape part decodes");
    stripped.relations.iter_mut().for_each(|r| r.terms.clear());
    writeln!(
        s,
        "  the reverse pass's gate multiplications: {}",
        morps_core::audit::audit_with_calls(t).muls - morps_core::audit::audit_with_calls(&stripped).muls
    )
    .unwrap();
    let params = |id: &str| t.calls.iter().filter(|c| c.id == id).map(|c| 16 * c.param.len()).sum::<usize>();
    writeln!(
        s,
        "  tape {} B ({} reads, {} elements, {} checks, {} calls, {} matrices; pcs.row_mle params {} B); groups {} B; application 12 B; walk {} B; geometry {} B; total {} B",
        tape_end,
        t.reads().count(),
        t.msgs,
        t.checks.len(),
        t.calls.len(),
        t.matrices.len(),
        params(morps_artifact::leaf::ROW_MLE),
        4 + 16 * art.groups.len(),
        8 + 4 * art.walk.block_slots.len(),
        bytes.len() - tape_end - 4 - 16 * art.groups.len() - 12 - 8 - 4 * art.walk.block_slots.len(),
        bytes.len()
    )
    .unwrap();
    s
}

/// **The decoder's rules refuse the artifact with one field moved**, and
/// the artifact round-trips: the tape part under another magic
/// (`Rule::Tape`), a `pcs.row_mle` piece past the row (`L11`), an application
/// with no hashes and a row (`L13`), the walk's evaluation on the cap
/// (`L14`), a group of no child (`L16`), a level part cut short
/// (`Truncated`), a trailing byte (`L9`).
pub fn every_rule_refuses(bytes: &[u8]) {
    let art = Artifact::<Pads>::decode(bytes).expect("the artifact decodes");
    assert!(art.encode() == bytes, "encode(decode(a)) is not a");
    let (_, _, tape_end) = decode_tape_as(bytes, Pads::MAGIC).expect("the tape part decodes");
    assert_eq!(encode_tape_as(&art.tape, Pads::MAGIC).len(), tape_end, "the tape part is its encoding");
    let refused = |what: &str, b: &[u8], rule: Rule| match Artifact::<Pads>::decode(b) {
        Err(e) => assert_eq!(e.rule, rule, "{what}: refused by {:?}, not {rule:?}: {}", e.rule, e.msg),
        Ok(_) => panic!("{what}: accepted"),
    };
    let magic = |m: &[u8; 8]| [&m[..], &bytes[8..]].concat();
    refused("an earlier series' magic", &magic(b"MORPSA12"), Rule::Tape);
    refused("the clear twin's magic", &magic(b"MORPSC20"), Rule::Tape);
    refused("the retired 19 series' magic", &magic(b"MORPSA19"), Rule::Tape);
    let mut cell = Artifact::<Pads>::decode(bytes).unwrap();
    let p = &mut cell.tape.calls.iter_mut().find(|c| c.id == morps_artifact::leaf::ROW_MLE).expect("pcs.row_mle").param;
    // The last piece, the query padding's (`docs/beep-opening.md` §3.4),
    // ends inside the row: its length is moved past the row's end.
    *p.last_mut().expect("a piece") = morps_core::F128::from_u128(1 << 20);
    refused("a pcs.row_mle piece past the row", &cell.encode(), Rule::L11);
    let mut app = Artifact::<Pads>::decode(bytes).unwrap();
    app.application = morps_artifact::artifact::Application { lg_rows: 1, ..morps_artifact::artifact::Application::NONE };
    refused("no application spelled with a row", &app.encode(), Rule::L13);
    app.application = morps_artifact::artifact::Application { lg_rows: 1, lg_t: 0, hashes: 2 };
    refused("an application of two hashes", &app.encode(), Rule::L13);
    let mut walk = Artifact::<Pads>::decode(bytes).unwrap();
    walk.walk.eval_slot = 0;
    refused("the walk's evaluation on the cap", &walk.encode(), Rule::L14);
    if !art.groups.is_empty() {
        let mut none = bytes.to_vec();
        none[tape_end + 8..tape_end + 12].copy_from_slice(&0u32.to_le_bytes());
        refused("a group of no child", &none, Rule::L16);
    }
    refused("a level part cut short", &bytes[..bytes.len() - 1], Rule::Truncated);
    refused("a trailing byte", &[bytes, &[0]].concat(), Rule::L9);
}
