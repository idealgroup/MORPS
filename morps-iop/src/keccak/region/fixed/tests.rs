use super::leaf::fixed_leaves;
use super::prove::{carried_claims, span};
use super::spec::{capacity_pieces, side_lane};
use super::vectors::cut_row;
use super::*;
use crate::keccak::classes::LEAVES;
use crate::keccak::classes::TRANSCRIPT;
use crate::keccak::layout::STATE_VARS;
use crate::keccak::region::bits_mle_in;
use crate::keccak::region::fixtures::{duplex_layout, hiding_workload_with, measured, measured_layout, small, small_hiding_layout};
use crate::keccak::region::layout::{HashLayout, Side};
use crate::keccak::region::select::{Carried, InstanceFactor};
use crate::keccak::region::select::{prove_select, run_select};
use crate::keccak::region::tables::{ClaimSet, HashTables};
use crate::keccak::sponge::Salt;
use crate::keccak::{LANES, Lane};
use morps_cart::affine::Field;
use morps_core::F128;
use morps_core::bits::Bits;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::sym::{Arith, Counted, Counting, Leaf, Native, Plain};
use morps_core::testing::SplitMix;
use morps_field::ELEM_BYTES;
use morps_field::{ZipEq, eq_table};
use morps_hash::{MESSAGE_RATE, RATE};
use std::collections::BTreeSet;

/// The capacity's cut map is lanes 17..25 and nothing else: every
/// cell it names is a real lane, none is a rate lane, all eight are
/// covered, and the cut axis walks them in lane order.
#[test]
fn capacity_is_the_eight_capacity_lanes() {
    let pieces = capacity_pieces().unwrap();
    let mut lanes = BTreeSet::new();
    let mut at = 0;
    for p in &pieces {
        assert_eq!(p.bits, STATE_VARS);
        let f = &p.fields[0];
        assert_eq!(f.lo, at, "the pieces tile the cut axis in order");
        at = f.extent;
        for c in p.cells().map(|(_, flat)| flat) {
            let (lane, _) = Lane::of_cell(c).expect("not a ghost or a padding word");
            let lane = lane.index();
            assert!(lane >= CAPACITY_LANE, "lane {lane} is a rate lane");
            lanes.insert(lane);
        }
    }
    assert_eq!(at, 1 << CAPACITY_LG);
    assert_eq!(lanes, (CAPACITY_LANE..LANES).collect::<BTreeSet<_>>());
    // Lanes 17–19 are words 26–28 and lanes 20–24 are words 32–36:
    // one gap, hence two pieces.
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0].offset, 64 * 26);
    assert_eq!(pieces[1].offset, 64 * 32 - 192);
}

/// The constants are `morps_hash::framed`'s own bytes: lane 16 of every
/// block of every fresh-sponge class and the closing block's payload tail,
/// salted leaves included, at the four lengths that place a salted
/// message's end differently (inside block 0, filling it, inside block 2,
/// past the floor).
#[test]
fn the_constants_are_the_hash_stacks_own_bytes() {
    let mut layouts = vec![("small".to_string(), duplex_layout()), ("measured".to_string(), measured_layout())];
    for len in [16usize, 128, 272, 400] {
        layouts.push((format!("hiding {len}"), small_hiding_layout(len)));
    }
    for (name, layout) in layouts {
        for (class, c) in layout.lay.classes.iter().enumerate() {
            if class == TRANSCRIPT {
                continue;
            }
            // The hash stack's absorbed string, plus the FIPS-202
            // close the sponge applies to it. A salted class's salt
            // lanes are zero on both sides.
            let zero_salt = [0u8; 16];
            let salt = (c.salt == Salt::Salted).then_some(&zero_salt);
            let mut want = morps_hash::framed(c.tag, &vec![0u8; c.payload_len], salt);
            let off = want.len() % RATE;
            want.resize(c.blocks * RATE, 0);
            want[(c.blocks - 1) * RATE + off] ^= 0x06;
            want[c.blocks * RATE - 1] ^= 0x80;

            let got = c.shape_blocks();
            assert_eq!(got.len(), c.blocks, "{name}: class {class} block count");
            for (j, b) in got.iter().enumerate() {
                assert_eq!(&b[..], &want[j * RATE..(j + 1) * RATE], "{name}: {class}.{j}");
            }
            // …and the side lanes really are what the table in the
            // module header says.
            assert_eq!(u64::from(c.tag), side_lane(&got[0]) & 0xff);
            for (j, b) in got.iter().enumerate().take(c.blocks - 1).skip(1) {
                assert_eq!(side_lane(b), 0, "{name}: {class}.{j} interior");
            }
            assert_eq!(side_lane(&got[c.blocks - 1]) >> 56, 0x80, "{name}: the 0x80");
        }
    }
}

/// A pseudorandom point of [`span`] coordinates, as the run squeezes.
fn point(all: &[FixedClaimSpec], seed: u64) -> Vec<F128> {
    SplitMix(seed).point(span(all))
}

/// [`prove_fixed`]'s arithmetic off the transcript, with the deferred
/// leaves from the shape's own file.
fn claims_at(layout: &HashLayout, seed: u64) -> Vec<Carried> {
    claims_from(layout, seed, &vectors(layout))
}

/// [`claims_at`] against a file that need not be the shape's — what
/// a dishonest prover's run produces.
fn claims_from(layout: &HashLayout, seed: u64, file: &[FixedVector]) -> Vec<Carried> {
    let all = specs(layout);
    let rho = point(&all, seed);
    let fl = fixed_leaves(&all, file).expect("the vectors' leaves");
    let leaves: Vec<F128> = fl.iter().map(|(leaf, s)| leaf.eval(&s.leaf_point(&rho))[0]).collect();
    carried_claims(&all, &rho, &leaves, &crate::keccak::live::Live::ones_of(&layout.lay)).expect("the claims")
}

/// **Test 1.** The shape's list is what the table above says, and it
/// is deterministic. Printed for the record; run with
/// `cargo test -p morps-iop fixed -- --nocapture`.
#[test]
fn the_spec_list_is_the_shapes() {
    for (name, layout) in [("small", duplex_layout()), ("measured", measured_layout())] {
        let s = specs(&layout);
        assert_eq!(s, specs(&layout), "{name}: the list is deterministic");
        // The capacity kind covers every class; the lane-16 and
        // tail kinds are the fresh-sponge classes' alone.
        assert!(s.iter().any(|x| x.class == TRANSCRIPT && x.kind == Kind::Capacity), "{name}: the transcript's capacity is unclaimed");
        assert!(s.iter().all(|x| x.class != TRANSCRIPT || !matches!(x.kind, Kind::Lane16 | Kind::Tail)), "{name}: the transcript has a lane-16 or tail claim");
        // A single-block class's block 0 is its closing block, so
        // its one real lane-16 claim carries the padding too.
        for (class, c) in layout.lay.classes.iter().enumerate() {
            if class == TRANSCRIPT || c.blocks > 1 {
                continue;
            }
            let lanes: Vec<Span> = s.iter().filter(|x| x.class == class && x.kind == Kind::Lane16).map(|x| x.span).collect();
            assert_eq!(lanes, [Span::First], "{name}: class {class} lane-16 spans");
        }
        println!("\nfixed specs, {name} (nu = {}):", layout.lay.nu);
        for spec in &s {
            let c = &layout.lay.classes[spec.class];
            let (h, j) = (&spec.high.fields[0], &spec.high.fields[1]);
            println!(
                "  {:<24} h in [{}, {}) of {}, j in [{}, {}) of {}, {} pieces, \
                 cut lg {}, popcount {}",
                spec.name(),
                h.lo,
                h.extent,
                c.hashes,
                j.lo,
                j.extent,
                c.blocks,
                spec.pieces.len(),
                spec.cut_lg(),
                spec.popcount(),
            );
        }
        // Every piece is a 12-bit in-block accessor on the kind's
        // own cut axis, which is what `select::terms_of` demands.
        for spec in &s {
            for p in &spec.pieces {
                assert_eq!(p.bits, STATE_VARS);
                assert_eq!(p.fields.len(), 1);
                assert_eq!(p.fields[0].lg, spec.cut_lg());
                assert_eq!(p.fields[0].stride, 1);
            }
            assert_eq!(spec.high.bits, layout.lay.nu);
            assert_eq!(spec.constant.len(), 1 << spec.cut_lg());
        }
    }
}

/// Test 1b. The deferred vectors are the transcript's framing and label,
/// over `X`'s index, with deterministic and distinct digests; every other
/// constant is evaluated inline; and no claim's box reaches a pad hash
/// slot (`h ≥ real`), whose input is zero by the commitment's form and
/// which no tile reads (`docs/hash-layout.md` §6).
#[test]
fn the_deferred_vectors_are_the_schedules_and_no_claim_covers_a_pad_slot() {
    for (name, layout) in [("small", duplex_layout()), ("measured", measured_layout())] {
        let all = specs(&layout);
        let file = vectors(&layout);
        assert_eq!(file, vectors(&layout), "{name}: the list is deterministic");
        assert_eq!(file.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["region.fixed.framing", "region.fixed.label"], "{name}: the deferred list");
        // Over `X`'s index, not over their cut axes: `ν + 12`
        // coordinates, the master rows.
        let lg = layout.lay.nu + STATE_VARS;
        assert!(file.iter().all(|v| v.lg == lg), "{name}: the master row width");
        let digests: BTreeSet<[u8; 32]> = file.iter().map(|v| v.digest).collect();
        assert_eq!(digests.len(), file.len(), "{name}: one digest for two vectors");
        for s in &all {
            assert_eq!(s.vector.is_some(), s.kind.per_block(), "{name}: {} defers iff per block", s.name());
            if !s.kind.per_block() {
                assert!(s.popcount() <= 16, "{name}: {} evaluates {} set bits inline", s.name(), s.popcount());
            }
            let h = &s.high.fields[0];
            let c = &layout.lay.classes[s.class];
            assert!(h.lo == 0 && h.extent <= c.real, "{name}: {} reaches a pad slot", s.name());
        }
        // The measured layout has pad slots on a multi-block class, which
        // is where the retired pad claims sat.
        if name == "measured" {
            assert!(layout.lay.classes.iter().any(|c| c.real < c.hashes && c.blocks > 1), "{name}: no ragged multi-block class");
        }
    }
}

/// A hiding leaf's salt lanes (blocks `B−3` and `B−2`,
/// `docs/hash-function.md` §4.1 rule 4) are not claimed: the lane-16 interior
/// claim stops at `B−3`. Salts the measured layout's leaf class and reads the
/// boxes back.
#[test]
fn a_hiding_leafs_salt_lanes_are_not_claimed() {
    let plain = measured_layout();
    let mut hiding = plain.clone();
    hiding.lay.classes[LEAVES].salt = Salt::Salted;
    // The layout made its specs with its tiles; the edited classes' are made
    // again here.
    let specs = |l: &HashLayout| super::build_specs(l).expect("the specs");
    let blocks = plain.lay.classes[LEAVES].blocks;
    assert!(blocks >= 4, "the measured leaf is above the salt floor");

    let interior = |layout: &HashLayout| -> (usize, usize) {
        let s = specs(layout);
        let x = s.iter().find(|x| x.class == LEAVES && x.kind == Kind::Lane16 && x.span == Span::Interior).expect("the leaf's interior lane-16 claim");
        (x.high.fields[1].lo, x.high.fields[1].extent)
    };
    assert_eq!(interior(&plain), (1, blocks - 1), "plain: every interior block");
    assert_eq!(interior(&hiding), (1, blocks - 3), "hiding: short of the salt");

    // …and nothing else picks the two lanes up: over every lane-16
    // claim about a REAL leaf row, blocks `B−3` and `B−2` are named
    // by none.
    for j in [blocks - 3, blocks - 2] {
        assert!(
            !specs(&hiding).iter().any(|x| { x.class == LEAVES && x.kind == Kind::Lane16 && (x.high.fields[1].lo..x.high.fields[1].extent).contains(&j) }),
            "block {j}'s side lane is claimed under hiding"
        );
    }
    // The claims that remain are the same claims: only the box moved.
    assert_eq!(specs(&plain).len(), specs(&hiding).len());
}

/// A short salted leaf's layout is the one the hash extends it to: below
/// 385 bytes a salted message runs four blocks. At the four lengths, every
/// claim is true of tables built from real salted leaves; the extension's
/// spans exist exactly when the extension does; a broken fill cell is
/// caught.
#[test]
fn a_short_salted_leaf_is_claimed_as_the_hash_extends_it() {
    // (length, has an end span, has an extension span, has a closing tail)
    let cases = [(16usize, true, true, true), (128, false, true, true), (272, true, false, true), (400, false, false, true)];
    for (len, end, ext, last) in cases {
        let w = hiding_workload_with(len, |_, _| {});
        let t = &w.tables;
        let c = &t.layout.lay.classes[LEAVES];
        assert_eq!(c.blocks, len.div_ceil(MESSAGE_RATE).max(4), "leaf {len}: the salted block count");
        let n = check_all(t, 0x5A17);
        assert_eq!(n, specs(&t.layout).len(), "leaf {len}: every spec checked");
        let has = |span: Span| specs(&t.layout).iter().any(|x| x.class == LEAVES && x.kind == Kind::Tail && x.span == span);
        assert_eq!((has(Span::End), has(Span::Extension), has(Span::Last)), (end, ext, last), "leaf {len}: tail spans");
    }

    // A 16-byte salted leaf: payload in block 0's first two lanes,
    // blocks 1 and 2 zero payload with the salt in their side lanes,
    // and block 3 closing with `0x06` at byte 0.
    let broken = |j: usize, lane: usize| -> Vec<String> {
        let w = hiding_workload_with(16, |states, layout| {
            let c = &layout.lay.classes[LEAVES];
            states[c.instance(j, 0)][Lane::new(lane)] ^= 1 << 5;
        });
        let all = specs(&w.tables.layout);
        let claims = claims_at(&w.tables.layout, 0x5A18);
        all.iter().zip(&claims).filter(|(_, c)| c.check(&w.tables).is_err()).map(|(s, _)| s.name()).collect()
    };
    // Lane 3 of block 0 is past the payload's two lanes.
    assert!(broken(0, 3).contains(&"class 1 tail end".to_string()), "{:?}", broken(0, 3));
    // Any payload lane of block 1 is extension fill.
    assert!(broken(1, 0).contains(&"class 1 tail extension".to_string()), "{:?}", broken(1, 0));
    // Block 3's payload holds the `0x06`.
    assert!(broken(3, 7).contains(&"class 1 tail closing".to_string()), "{:?}", broken(3, 7));
    // The salt lanes are witness. The fixture's salts are random and
    // nonzero, so the claims above holding on them is what says no
    // claim reads those lanes.
}

/// **Test 2b.** The decider's check, at both shapes: every claim the
/// two sides carry on a deferred vector is the vector's own
/// contraction at its point, which is all a decider does with the
/// file — and a value moved off it is refused.
#[test]
fn the_decider_checks_the_contractions() {
    for (name, layout) in [("small", duplex_layout()), ("measured", measured_layout())] {
        let claims = claims_at(&layout, 0xF7);
        check_contractions(&layout, &claims).unwrap_or_else(|e| panic!("{name}: the honest claims: {e}"));
        let naming: Vec<usize> = specs(&layout).iter().enumerate().filter(|(_, s)| s.vector.is_some()).map(|(k, _)| k).collect();
        assert!(!naming.is_empty(), "{name}: no claim names a vector");
        for k in naming {
            let mut bad = claims.clone();
            bad[k].value += F128::ONE;
            let err = check_contractions(&layout, &bad).unwrap_err();
            assert!(err.contains("not the vector's"), "{name}: {err}");
        }
        assert!(check_contractions(&layout, &claims[..1]).unwrap_err().contains("1 claims for"), "{name}: a short list");
    }
}

/// The claims of one spec list, against the tables.
fn check_all(t: &HashTables, seed: u64) -> usize {
    let all = specs(&t.layout);
    let claims = claims_at(&t.layout, seed);
    let mut n = 0;
    for (spec, c) in all.iter().zip(&claims) {
        c.check(t).unwrap_or_else(|e| panic!("{}: {e}", spec.name()));
        n += 1;
    }
    n
}

/// The small fixture with `lanes[j][h][l] ^= mask` applied to block `j`,
/// hash `h` of `class` before either table is built: the tables stay
/// consistent, so a fixed claim that goes false pins a cell nothing else
/// sees.
fn smashed(class: usize, j: usize, h: usize, lane: usize, mask: u64) -> HashTables {
    let layout = duplex_layout();
    let mut states = small().states;
    let c = &layout.lay.classes[class];
    states[c.instance(j, h)][Lane::new(lane)] ^= mask;
    HashTables::new(layout.into(), crate::keccak::witness::Permuted::new(&states))
}

/// Which claims of a shape are false of `t`, by name.
fn failing(t: &HashTables, seed: u64) -> Vec<String> {
    let all = specs(&t.layout);
    let claims = claims_at(&t.layout, seed);
    all.iter().zip(&claims).filter(|(_, c)| c.check(t).is_err()).map(|(s, _)| s.name()).collect()
}

/// **Test 2.** The constants are the tables'. Every claim's value —
/// the verifier's own number, from the shape and the points alone —
/// is the honest contraction of the real `Preimages` table, at both
/// fixture shapes and over every kind.
#[test]
fn the_constants_are_the_tables() {
    let s = small();
    for (name, t) in [("small", &s.tables), ("measured", &measured())] {
        let n = check_all(t, 0xF3);
        assert_eq!(n, specs(&t.layout).len(), "{name}: every spec checked");
        assert!(n >= 10, "{name}: the fixture claims little");
    }
    // The small fixture's `LEAVES` is ragged (3 of 4) and multi-block
    // (3), so it has pad slots no claim covers — and all three spans of the side channel, plus a tail:
    // the leaf is three blocks and its closing block holds one
    // symbol, so the `0x06` is at byte 16 of it.
    let all = specs(&s.tables.layout);
    let l = &s.tables.layout.lay.classes[LEAVES];
    assert!(l.real < l.hashes && l.blocks > 1, "the small shape's leaves have pad slots");
    let leaf = |kind: Kind, span: Span| all.iter().any(|x| x.class == LEAVES && x.kind == kind && x.span == span);
    assert!(leaf(Kind::Lane16, Span::First));
    assert!(leaf(Kind::Lane16, Span::Interior));
    assert!(leaf(Kind::Lane16, Span::Last));
    assert!(leaf(Kind::Tail, Span::Last));
}

/// Test 3. A wrong constant is refused: each kind against a fixture that
/// breaks it.
#[test]
fn a_broken_cell_breaks_its_claim() {
    let layout = duplex_layout();
    let t = small().tables;
    let all = specs(&layout);
    let claims = claims_at(&layout, 0xF4);
    // A claim's value moved off the constant is refused, whatever
    // the tables hold — the mirror of the witness corruptions
    // `tests/select_chain.rs` runs.
    for (spec, c) in all.iter().zip(&claims) {
        let mut bad = c.clone();
        bad.value += F128::ONE;
        assert_eq!(bad.check(&t), Err(morps_core::VerifyError::Reject { at: "carried", index: 0 }), "{}", spec.name());
    }
    // **And each real span of the side channel notices its own
    // cell.** Every corruption below leaves the two tables
    // consistent, so nothing but the named claim can see it; the
    // leaf class is three blocks, so block 0 holds the tag, block 1
    // is interior and block 2 closes.
    //
    // The corruption is on an *input*, so `Keccak-f` carries it into
    // the next block's `Preimages` too — which is why the expected
    // set is "the named claim, among others" rather than exactly it.
    for (what, j, lane, mask, want) in [
        // The tag byte is byte 128 of block 0, the low byte of lane 16.
        ("the tag", 0usize, 16usize, 1u64, "class 1 lane16 block 0"),
        // A message byte smuggled into an interior side lane.
        ("an interior side byte", 1, 16, 1, "class 1 lane16 interior"),
        // `pad10*1`'s `0x80` is byte 135 — lane 16's top bit.
        ("the 0x80", 2, 16, 1 << 63, "class 1 lane16 closing"),
        // The `0x06` is at byte 16 of the closing block, inside the
        // payload lanes, so it is the tail claim that has it.
        ("the 0x06", 2, 2, 1 << 1, "class 1 tail closing"),
    ] {
        let bad = smashed(LEAVES, j, 0, lane, mask);
        let failed = failing(&bad, 0xF4);
        assert!(failed.iter().any(|n| n == want), "{what}: {want} did not notice it; {failed:?}");
    }
}

/// One point is every claim's (`docs/hash-function.md` §5.1): the run
/// squeezes [`span`] coordinates, each claim's point is a prefix of them,
/// and the claims of one kind share `ρ_low` — at the duplex and the
/// measured shapes.
#[test]
fn one_point_is_every_claims() {
    for (name, layout) in [("duplex", duplex_layout()), ("measured", measured_layout())] {
        let all = specs(&layout);
        let rho = point(&all, 0x51);
        for s in &all {
            let at: Vec<F128> = s.rho_low(&rho).iter().chain(s.rho_high(&rho)).copied().collect();
            assert_eq!(at, rho[..s.cut_lg() + s.high.local_bits()], "{name}: {}", s.name());
            let first = all.iter().find(|t| t.kind == s.kind).expect("the kind's first claim");
            assert_eq!(s.rho_low(&rho), first.rho_low(&rho), "{name}: {} shares its kind's ρ_low", s.name());
        }
        // `span` squeezes: the prover's next challenge is a fresh
        // transcript's after as many.
        let mut p = Prover::new(b"fixed-one", Plain);
        let _ = prove_fixed(&mut p, &layout, &vectors(&layout), &crate::keccak::live::Live::ones_of(&layout.lay));
        let mut q = Prover::new(b"fixed-one", Plain);
        q.challenges(span(&all));
        assert_eq!(p.challenge(), q.challenge(), "{name}: the claims squeeze their point");
    }
}

/// Test 4. At the measured shape a `Preimages` run whose whole batch is
/// the fixed claims lands on a claim the tables answer, and the two sides
/// squeeze the same points.
#[test]
fn the_claims_batch_through_the_selector() {
    let t = measured();
    let set = ClaimSet::new(Side::Preimages);

    let mut p = Prover::new(b"fixed-select", Plain);
    let file = vectors(&t.layout);
    let carried = prove_fixed(&mut p, &t.layout, &file, &crate::keccak::live::Live::ones_of(&t.layout.lay));
    // The `Preimages` claims; the grind's is about `Hashes`.
    let preimages = |c: Vec<Carried>| -> Vec<Carried> { c.into_iter().filter(|c| c.side == Side::Preimages).collect() };
    let carried = preimages(carried);
    let red = prove_select(&mut p, &t, &set, &carried);
    red.check(&t).expect("the landed claim is true of the tables");

    let mut v = Verifier::new(b"fixed-select", Native, morps_core::wire::ProofReader::new(p.log()));
    let cv = run_fixed(&mut v, &t.layout, &file, &crate::keccak::live::Live::ones_of(&t.layout.lay)).expect("the fixed claims");
    check_contractions(&t.layout, &cv.iter().map(|c| c.map(|x| **x)).collect::<Vec<_>>()).expect("the decider's check");
    let cv: Vec<Carried<morps_core::sym::Fixed<F128>>> = cv.into_iter().filter(|c| c.side == Side::Preimages).collect();
    assert_eq!(carried, cv.iter().map(|c| c.map(|x| **x)).collect::<Vec<_>>(), "the two sides squeeze the same points");
    // The empty set: nothing handed in.
    let vset = crate::keccak::region::bind::read_set(&v, &set, &[]);
    let redv = run_select(&mut v, &t.layout, &vset, &cv).expect("select verifies");
    assert_eq!(red, redv.map(|x| **x), "the two sides land on the same claim");
    // One output term an in-block piece, across every claim.
    let pieces: usize = specs(&t.layout).iter().filter(|s| s.kind.side() == Side::Preimages).map(|s| s.pieces.len()).sum();
    assert_eq!(crate::keccak::region::select::pieces(&red.terms).len(), pieces);
}

/// A deferred vector is its CART matrix over `X`'s index
/// (`docs/cart-format.md` §5, `docs/selector-level.md` §5): the file
/// [`crate::keccak::cart::fixed_vectors_artifact`] emits holds one one-column
/// matrix of `2^(ν + 12)` rows per vector, its content hash is
/// [`FixedVector::digest`], and its MLE is the column's. The MLE half runs
/// at the small shape only (`2^23` eq entries at the measured one); at
/// both, the decider answers each vector's contraction from the file.
#[test]
fn a_deferred_vector_is_its_cart_matrix() {
    use morps_cart::store::MatrixStore;
    use morps_core::claim::{Accumulator, DeferredCall, OwedClaim};
    use morps_decider::{Decider, matrix_mle};
    use std::path::PathBuf;

    for (name, layout) in [("small", duplex_layout()), ("measured", measured_layout())] {
        let file = vectors(&layout);
        let bytes = crate::keccak::cart::fixed_vectors_artifact(&layout).expect("the vectors emit");
        let aligned = morps_cart::AlignedBytes::from_slice(&bytes);
        let art = morps_cart::Artifact::parse(&aligned).expect("the file parses");
        assert_eq!(art.matrices.len(), file.len(), "{name}: one matrix a vector");
        println!("\nfixed vectors, {name}: {} bytes of CART", bytes.len());

        let mut rng = SplitMix(0xF11E);
        for (k, v) in file.iter().enumerate() {
            let m = art.matrix(k as u32).expect("one matrix a vector");
            assert_eq!(m.content_hash(), v.digest, "{name}: {} is its matrix", v.name);
            assert_eq!((m.num_rows(), m.num_cols()), (1u64 << v.lg, 1), "{name}: {} is a column of 2^{} entries", v.name, v.lg);
            let point = rng.point(v.lg);
            // `Σ eq(point, i)` over the column's ones, at every shape.
            let want = (0..1usize << (v.lg - STATE_VARS))
                .flat_map(|h| v.block_at(h).ones().map(move |c| (h << STATE_VARS) | c).collect::<Vec<_>>())
                .fold(F128::ZERO, |acc, i| acc + morps_core::mle::eq_at(&point, i as u64));
            assert_eq!(matrix_mle(&m, &point, &[]).expect("a vector's MLE"), want, "{name}: {} evaluates the same from the file", v.name);
        }

        // The in-memory oracle, on the claims the region states and
        // a value moved off one.
        let honest = claims_at(&layout, 0xF11E);
        check_contractions(&layout, &honest).expect("the oracle accepts the honest claims");
        let at = specs(&layout).iter().position(|s| s.vector.is_some()).expect("a claim names a vector");
        let mut tampered = honest;
        tampered[at].value += F128::ONE;
        assert!(check_contractions(&layout, &tampered).unwrap_err().contains("not the vector's"), "{name}: the oracle refuses");

        // **The decider's path**: each vector's leaf at a point, as the
        // owed claim a parent carries on it — the call names the
        // vector by digest and its contraction by param, and the store
        // resolves the file and evaluates it.
        let mut store = MatrixStore::new();
        store.add(PathBuf::from("region-fixed-vectors.cart"), morps_cart::AlignedBytes::from_slice(&bytes)).expect("the store indexes it");
        let d = Decider::new(store, morps_core::leaf::LeafTable::new(&[morps_core::leaf::KINDS, crate::keccak::leaf::KINDS]));
        let all = specs(&layout);
        let rho = point(&all, 0xF11F);
        let owed: Vec<OwedClaim> = fixed_leaves(&all, &file)
            .expect("the vectors' leaves")
            .iter()
            .map(|(leaf, s)| {
                let point = s.leaf_point(&rho).to_vec();
                let value = leaf.eval(&point)[0];
                OwedClaim { call: DeferredCall::of(leaf).expect("a leaf declares its vector"), point, value }
            })
            .collect();
        let acc = |owed: Vec<OwedClaim>| Accumulator { claims: Vec::new(), owed };
        d.decide_owed(&acc(owed.clone())).unwrap_or_else(|e| panic!("{name}: the file path rejects an honest contraction: {e}"));
        let mut moved = owed;
        moved[0].value += F128::ONE;
        assert!(
            matches!(d.decide_owed(&acc(moved)), Err(morps_decider::Error::Verify(morps_core::VerifyError::Reject { at: "owed claim", index: 0 }))),
            "{name}: the file path takes a contraction that is not the vector's"
        );
    }
}

/// The claim's weight is the column's own: [`check_contractions`]' number
/// against the dense weight over the whole of `X`'s index. Small shape
/// only.
#[test]
fn the_claims_weight_is_the_columns_own() {
    let layout = duplex_layout();
    let file = vectors(&layout);
    let claims = claims_at(&layout, 0x0C01);
    for (s, c) in specs(&layout).iter().zip(&claims) {
        let Some(k) = s.vector else { continue };
        let v = &file[k];
        let InstanceFactor::Accessor { high, rho } = &c.factor else { panic!("a fixed claim carries a box") };
        let mut w = vec![F128::ZERO; 1usize << v.lg];
        let (eq_high, eq_low) = (eq_table(rho), eq_table(&c.terms[0].rho_low));
        for (h_local, h_flat) in high.cells() {
            for p in &s.pieces {
                for (l_local, cell) in p.cells() {
                    w[(h_flat << STATE_VARS) | cell] += eq_high[h_local] * eq_low[l_local];
                }
            }
        }
        let want = v.bits().ones().fold(F128::ZERO, |a, i| a + w[i]);
        assert_eq!(want, c.value, "{}: the dense contraction", s.name());
    }
}

// ------------------------------------------- the transcript's framing

/// The framing and label claims on a real duplex transcript: the
/// schedule's image becomes two per-block specs and two deferred vectors
/// after the pad ones, every claim is true of the honest tables, the
/// vectors' rows are the image's bytes, and each vector is its CART
/// matrix. Prints which block carries which framing; run with
/// `-- --nocapture`.
#[test]
fn the_framing_claims_pin_a_duplex_schedule() {
    use crate::keccak::region::fixtures::{DUPLEX_OPENING, duplex_workload};
    use crate::keccak::region::opening::DUPLEX_LABEL;
    let w = duplex_workload();
    let layout = &w.tables.layout;
    let f = &layout.groups[0].framing;
    let blocks = layout.lay.classes[TRANSCRIPT].blocks;
    assert_eq!(f.fixed.len(), blocks, "one framing block a transcript permutation");
    println!("\nduplex framing, {blocks} blocks, payload fixed on {:?}:", f.payload);
    for (j, b) in f.fixed.iter().enumerate() {
        let lane: Vec<String> = b[MESSAGE_RATE..].iter().map(|x| format!("{x:02x}")).collect();
        let payload = b[..MESSAGE_RATE].iter().filter(|&&x| x != 0).count();
        println!("  block {j}: lane 16 = {}, {payload} fixed payload bytes", lane.join(" "));
    }
    // The label is block 0's and nothing else's: one block, and the
    // slots its bytes occupy — two, for 19 bytes.
    assert_eq!(f.payload, 0..1, "the schedule fixes payload bytes on the label's block alone");
    assert_eq!(f.slots, DUPLEX_LABEL.len().div_ceil(ELEM_BYTES), "the label's slots");

    let all = specs(layout);
    let names: Vec<String> = all.iter().filter(|s| s.class == TRANSCRIPT).map(|s| s.name()).collect();
    assert_eq!(
        names,
        ["class 2 capacity", "class 2 framing", "class 2 label", "class 2 zero bits 320..384", "class 2 zero on Hashes bits 64..68"],
        "the transcript's claims"
    );
    // The nonce: one block, the high half of its slot — a whole lane, one
    // piece — on `Preimages`, no vector: the zero claim.
    let nonce = all.iter().find(|s| s.kind.side() == Side::Preimages && matches!(s.kind, Kind::Zero { .. })).expect("a nonce claim");
    assert_eq!(nonce.kind.side(), Side::Preimages);
    let instances: usize = nonce.high.fields.iter().map(Field::count).product();
    assert_eq!((instances, nonce.vector, nonce.popcount(), nonce.pieces.len()), (1, None, 0, 1));
    let window: usize = nonce.pieces.iter().map(|p| p.fields[0].count()).sum();
    assert_eq!(window, 64, "the nonce's high eight bytes");
    // The grind: one state, lane 1's low four bits, on `Hashes`, no
    // vector — the zero claim.
    let grind = all.iter().find(|s| matches!(s.kind, Kind::Zero { side: Side::Hashes, .. })).expect("a grind claim");
    assert_eq!(grind.kind.side(), Side::Hashes);
    let instances: usize = grind.high.fields.iter().map(Field::count).product();
    assert_eq!((instances, grind.vector, grind.popcount()), (1, None, 0));
    let window: usize = grind.pieces.iter().map(|p| p.fields[0].count()).sum();
    assert_eq!(window, DUPLEX_OPENING.grind_bits as usize, "the grind bits and nothing else");
    // The row rounds' nonces and grinds, at the fixture whose rounds
    // grind: a box a round, its block, the nonce slot's high half on
    // `Preimages` and lane 3's low bits on `Hashes`, no vector — zero
    // claims, as the query phase's are. The next round's samples lie
    // between two rounds' blocks, so the rounds are not one run.
    let fold = crate::keccak::region::fixtures::duplex_fold_layout();
    let fold_specs = specs(&fold);
    let rounds = crate::keccak::region::fixtures::DUPLEX_FOLD.row_rounds;
    // The row rounds' blocks, 14 and 17 (`fixtures::duplex_opening`'s table).
    assert_eq!(rounds, 2);
    for (blocks, side, bits) in [(14, 15), (17, 18)]
        .into_iter()
        .flat_map(|b| [(b, Side::Preimages, 64), (b, Side::Hashes, crate::keccak::region::fixtures::DUPLEX_FOLD.fold_grind_bits as usize)])
    {
        let s = fold_specs
            .iter()
            .find(|s| matches!(s.kind, Kind::Zero { side: z, blocks: b, .. } if z == side && b == blocks))
            .expect("a box over a row round's block");
        assert_eq!(s.kind.side(), side, "{}", s.name());
        let instances: usize = s.high.fields.iter().map(Field::count).product();
        assert_eq!((instances, s.vector, s.popcount()), (1, None, 0), "{}", s.name());
        let window: usize = s.pieces.iter().map(|p| p.fields[0].count()).sum();
        assert_eq!(window, bits, "{}", s.name());
    }
    // Two slots are lanes 0–3, contiguous cells: one piece, over an
    // eight-bit cut axis.
    let label = all.iter().find(|s| s.kind == Kind::Label).expect("a label claim");
    assert_eq!((label.pieces.len(), label.cut_lg()), (1, 8), "the label's cut map");
    let file = vectors(layout);
    assert_eq!(file.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["region.fixed.framing", "region.fixed.label"], "the deferred list");

    // The rows are the image's bytes along each kind's cut axis.
    for (v, kind) in file.iter().zip([Kind::Framing, Kind::Label]) {
        let VectorShape { window, instances, rows } = &v.shape;
        let base = layout.lay.classes[TRANSCRIPT].base;
        let js: Vec<usize> = instances.iter().map(|h| h - base).collect();
        for (row, &j) in rows.iter().zip_eq(&js) {
            assert_eq!(row.words(), &cut_row(kind, &f.fixed[j], window.len())[..], "{} {j}", v.name);
        }
        let set: usize = rows.iter().map(Bits::count).sum();
        println!("  {:<22} {} rows x {} cells, popcount {set}, digest {}", v.name, instances.len(), window.len(), morps_field::hex::encode(&v.digest[..8]));
    }

    // Every claim is true of the honest tables, and the decider's
    // check takes their contractions.
    let claims = claims_at(layout, 0xF5A);
    for (spec, c) in all.iter().zip(&claims) {
        c.check(&w.tables).unwrap_or_else(|e| panic!("{}: {e}", spec.name()));
    }
    check_contractions(layout, &claims).expect("the decider's check");

    // Each vector is its CART matrix, and the file's size.
    let bytes = crate::keccak::cart::fixed_vectors_artifact(layout).expect("the vectors emit");
    let aligned = morps_cart::AlignedBytes::from_slice(&bytes);
    let art = morps_cart::Artifact::parse(&aligned).expect("the file parses");
    for (k, v) in file.iter().enumerate() {
        let m = art.matrix(k as u32).expect("one matrix a vector");
        assert_eq!(m.content_hash(), v.digest, "{} is its matrix", v.name);
        let mut rng = SplitMix(0xF5B + k as u64);
        let point = rng.point(v.lg);
        assert_eq!(
            morps_decider::matrix_mle(&m, &point, &[]).expect("a vector's MLE"),
            bits_mle_in(v.bits(), &point),
            "{} evaluates the same from the file",
            v.name
        );
        assert_eq!(v.shape.mle(&point), bits_mle_in(v.bits(), &point), "{}", v.name);
    }
    println!("  CART: {} bytes for two vectors", bytes.len());
}

/// Two children's transcripts, one vector each
/// (`docs/recursion.md` §10.1, §10.6): the transcript's claims
/// are one child's four with boxes one child coordinate wider; the
/// deferred list is the same two vectors, rows at both children's
/// instances; the claims hold and the decider takes them; a framing byte
/// changed on either child alone breaks the framing claim only.
#[test]
fn two_childrens_framing_is_one_vector() {
    use crate::keccak::region::fixtures::{duplex_children_workload, duplex_layout};
    let one = duplex_layout();
    let w = duplex_children_workload(2, |_, _| {});
    let layout = &w.tables.layout;
    let all = specs(layout);
    let transcript =
        |l: &HashLayout| -> Vec<(String, usize)> { specs(l).iter().filter(|s| s.class == TRANSCRIPT).map(|s| (s.name(), s.high.local_bits())).collect() };
    let (two, single) = (transcript(layout), transcript(&one));
    assert_eq!(two.len(), single.len(), "the transcript's claims are one child's");
    for ((name, bits), (n1, b1)) in two.iter().zip(&single) {
        assert_eq!((name, *bits), (n1, b1 + 1), "{name}: one child coordinate wider");
    }
    let file = vectors(layout);
    assert_eq!(
        file.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(),
        vectors(&one).iter().map(|v| v.name.as_str()).collect::<Vec<_>>(),
        "the deferred list is one child's"
    );
    let blocks = layout.groups[0].transcript_blocks;
    for v in &file {
        let VectorShape { instances, .. } = &v.shape;
        let per_child = match v.name.as_str() {
            "region.fixed.framing" => blocks,
            _ => layout.groups[0].framing.payload.len(),
        };
        assert_eq!(instances.len(), 2 * per_child, "{}: rows at both children's instances", v.name);
    }
    let claims = claims_at(layout, 0xF5D);
    for (spec, c) in all.iter().zip(&claims) {
        c.check(&w.tables).unwrap_or_else(|e| panic!("{}: {e}", spec.name()));
    }
    check_contractions(layout, &claims).expect("the decider's check");
    // Either child reframed alone: its transcript really absorbed the
    // byte, so every claim but the framing's holds — at a block past
    // the grind's, which the change would otherwise move.
    let j = layout.groups[0].framing.fixed.iter().rposition(|b| b[RATE - 1] == 0x80).expect("a closing block");
    let grind = layout.groups[0].zeros.iter().find(|z| z.side == Side::Hashes).expect("a grind").blocks.start;
    assert!(j > grind, "a closing block after the grind");
    for child in 0..2 {
        let bad = duplex_children_workload(2, |c, fixed| {
            if c == child {
                fixed[j][RATE - 1] ^= 0x80;
            }
        });
        let failing: Vec<String> = all.iter().zip(&claims).filter(|(_, c)| c.check(&bad.tables).is_err()).map(|(s, _)| s.name()).collect();
        assert_eq!(failing, ["class 2 framing"], "child {child} reframed");
    }
}

/// A per-block constant the prover chose is refused by the decider: a
/// framing row not the schedule's yields a leaf [`check_contractions`]
/// refuses.
#[test]
fn a_framing_row_the_prover_chose_is_refused_by_the_decider() {
    let layout = duplex_layout();
    let mut file = vectors(&layout);
    let honest = claims_from(&layout, 0xF5C, &file);
    check_contractions(&layout, &honest).expect("the honest file");
    let VectorShape { rows, .. } = &mut file[0].shape;
    rows[4].flip(0);
    let shape = file[0].shape.clone();
    file[0] = file[0].clone().with_shape(shape);
    let forged = claims_from(&layout, 0xF5C, &file);
    let err = check_contractions(&layout, &forged).expect_err("a forged framing row");
    assert!(err.contains("region.fixed.framing"), "{err}");
}

// ------------------------------------------------------- the census

/// Test 5. What the fixed claims cost a verifier at the measured shape,
/// counted by running [`run_fixed`] over a real wire in [`Counting`]. The
/// count does not depend on the points: [`bits_mle_in`] and
/// [`Accessor::mass`] branch on the shape, never on a coordinate.
#[test]
fn verifier_multiplication_census() {
    let layout = measured_layout();
    let all = specs(&layout);
    let file = vectors(&layout);

    // The census proper: one honest wire, read twice — once at
    // `Native` for the values, once at `Counting` for the count.
    let mut p = Prover::new(b"fixed-census", Plain);
    let _ = prove_fixed(&mut p, &layout, &file, &crate::keccak::live::Live::ones_of(&layout.lay));
    let mut nv = Verifier::new(b"fixed-census", Native, morps_core::wire::ProofReader::new(p.log()));
    let native = run_fixed(&mut nv, &layout, &file, &crate::keccak::live::Live::ones_of(&layout.lay)).expect("the census run");
    let mut c = Verifier::new(b"fixed-census", Counting, morps_core::wire::ProofReader::new(p.log()));
    Counting::reset();
    let counted_claims = run_fixed(&mut c, &layout, &file, &crate::keccak::live::Live::ones_of(&layout.lay)).expect("the census run");
    let counted = Counting::total();
    for (a, b) in native.iter().zip(&counted_claims) {
        assert_eq!(a.value, b.value.get().0, "the counted run is the real one");
    }

    println!(
        "\nfixed census, measured shape: {} claims, {} deferred vectors, \
         {counted} verifier multiplications",
        all.len(),
        file.len(),
    );

    // What the carried claims add to the `Preimages` selector:
    // `select_relation`'s batch grows by one alpha power and one
    // weighted value a claim, and its terminal by one closed form a
    // term, times that power. The body scales are one, as a region
    // piece's are, so they cost nothing there.
    let mut rng = SplitMix(0xCF);
    let r: Vec<Counted> = rng.point(layout.lay.nu).into_iter().map(Counted).collect();
    // The `Preimages` claims alone; the grind's rides the `Hashes`
    // selector.
    let counted_claims: Vec<Carried<Counted>> = counted_claims.iter().map(|c| c.map(|x| **x)).collect();
    let (all, got): (Vec<&FixedClaimSpec>, Vec<&Carried<Counted>>) = all.iter().zip(&counted_claims).filter(|(s, _)| s.kind.side() == Side::Preimages).unzip();
    Counting::reset();
    let lam = Counted(rng.f128());
    let mut alpha = vec![Counted::one()];
    for i in 1..all.len() {
        let next = alpha[i - 1].mul(&lam);
        alpha.push(next);
    }
    let mut sigma = Counted::zero();
    for (a, c) in alpha.iter().zip(got.iter()) {
        sigma = sigma.add(&a.mul(&c.value));
    }
    let batch = Counting::total();
    Counting::reset();
    for (s, c) in all.iter().zip(got.iter()) {
        let _ = alpha[0].mul(&match &c.factor {
            InstanceFactor::Accessor { high, rho } => high.eval(rho, &r),
            InstanceFactor::Lifted { .. } | InstanceFactor::Successor { .. } => {
                unreachable!("{}", s.name())
            }
        });
    }
    let terminal = Counting::total();
    println!(
        "fixed census, what {} carried claims add to the Preimages selector: \
         {} multiplications = {batch} batch + {terminal} terminal",
        all.len(),
        batch + terminal,
    );
    assert!(counted > 0 && terminal > 0);
    // No deferred constant is evaluated inline.
    assert!(counted < 300, "a deferred constant is still being evaluated: {counted}");
    assert_eq!(batch + terminal, 298, "the Preimages selector's share moved");
}

/// The row cache against the uncached contraction: for every claim naming
/// a deferred vector, on a one-child and a two-children duplex and the
/// measured layout, [`super::prove::contract`] over the vector's distinct
/// rows ([`FixedVector::rows`]) is [`super::prove::contract_by_row`] at a
/// pseudorandom point; the cache's rows are the column's
/// ([`FixedVector::block_at`]) at every instance; and a written-out
/// column is not served from it.
#[test]
fn the_row_cache_is_the_row_by_row_contraction() {
    use super::prove::{contract, contract_by_row};
    use super::vectors::VectorRows;
    use crate::keccak::region::fixtures::duplex_children_workload;
    let two = duplex_children_workload(2, |_, _| {}).tables.layout.as_ref().clone();
    let mut rng = SplitMix(0xC0_4AC7);
    for (name, layout) in [("duplex", duplex_layout()), ("two children", two), ("measured", measured_layout())] {
        let file = vectors(&layout);
        let mut checked = 0usize;
        for v in &file {
            let rows = v.rows().expect("a fresh vector is served from its factors");
            assert_eq!(rows.of.len(), 1usize << (v.lg - STATE_VARS), "{name}: {}: one entry an instance", v.name);
            for (h, &id) in rows.of.iter().enumerate() {
                let want = v.block_at(h);
                match id {
                    VectorRows::ZERO => assert!(want.live_len() == 0, "{name}: {} row {h} is not zero", v.name),
                    id => assert_eq!(rows.distinct[id as usize], want, "{name}: {} row {h}", v.name),
                }
            }
            println!("{name}: {} holds {} distinct rows", v.name, rows.distinct.len());
        }
        for s in specs(&layout) {
            let Some(k) = s.vector else { continue };
            let rho_low = rng.point(s.cut_lg());
            let rho_high = rng.point(s.high.local_bits());
            let rows = [(s.high.clone(), rho_high)];
            assert_eq!(contract(&file[k], &rows, &s.pieces, &rho_low), contract_by_row(&file[k], &rows, &s.pieces, &rho_low), "{name}: {}", s.name());
            checked += 1;
        }
        assert!(checked >= 2, "{name}: only {checked} claims name a vector");
        // A written-out column may be edited, so it is read row by row.
        let mut edited = file[0].clone();
        edited.bits_mut().flip(0);
        assert!(edited.rows().is_none(), "{name}: a written-out column bypasses the cache");
    }
}

/// **A contraction's param, as a child's tape records it, is bounded
/// before it is read** ([`FixedLeaf::of_call`]): every honest param
/// rebuilds its leaf, and a piece or field count past the param, a cut
/// wider than the vector and a piece past a block are refused, not a
/// panic or an allocation.
#[test]
fn a_contractions_param_is_bounded() {
    let layout = duplex_layout();
    let file = vectors(&layout);
    let params = contraction_params(&layout, &file).expect("the params");
    for (v, p) in file.iter().zip(&params) {
        assert_eq!(&FixedLeaf::of_call(v, p).expect("an honest param").param(), p, "{}: the param round-trips", v.name);
    }
    let n = |x: u64| F128::from_u128(x as u128);
    let (v, p) = (&file[0], &params[0]);
    assert!(p[1] != F128::ZERO, "the first accessor is a piece");
    let refused = |what: &str, why: &str, bad: &[F128]| assert!(matches!(FixedLeaf::of_call(v, bad), Err(e) if e.contains(why)), "{what} is refused");
    refused("a piece count past the param", "the param ends before bits", &[n(0), n(u64::MAX)]);
    refused("a field count past the param", "the param ends before lo", &[n(0), n(0), n(12), n(0), n(u64::MAX)]);
    let mut wide = p.clone();
    wide[0] = n(60);
    refused("a cut wider than the vector", "a box wider than the vector's", &wide);
    // The first piece's flat width and offset: a cell 2^39 into the block.
    let mut far = p.clone();
    (far[2], far[3]) = (n(40), n(1 << 39));
    refused("a piece past a block", "a piece past a block", &far);
}

/// **The opening's placement as [`Framing`] reads it**
/// (`docs/hash-function.md` §4): the key in the slots after the label's,
/// in block 0 when the label is short, in block 1 after a label of exactly
/// one block; a label over several blocks whose last it shares with the key
/// is refused, since one label window for every block would pin the key.
#[test]
fn the_framing_reads_the_opening() {
    use morps_core::trace::Event;
    use morps_core::transcript::Keyed;
    let steps = [Event::ReadMsg { tag: 0x04, arity: 1 }, Event::Squeeze];
    let item = [0x5Au8; 64];
    let framing = |label: &[u8]| Framing::of(&morps_core::absorb::place(steps, Keyed::new(label, &item)));
    let f = framing(b"short").expect("a short label");
    assert_eq!((f.payload.clone(), f.slots, f.key, f.start, f.public), (0..1, 1, 0, 1, 4));
    let f = framing(&[0x61; 128]).expect("a label of one block");
    assert_eq!((f.payload.clone(), f.slots, f.key, f.start, f.public), (0..1, 8, 1, 8, 4));
    let f = framing(&[0x61; 256]).expect("a label of two blocks");
    assert_eq!((f.payload.clone(), f.slots, f.key, f.start, f.public), (0..2, 8, 2, 16, 4));
    let err = framing(&[0x61; 130]).unwrap_err();
    assert!(err.contains("shares its last block with the public item"), "{err}");
}
