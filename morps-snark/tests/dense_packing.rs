//! **The dense layout** (`docs/hash-layout.md` §8): the maps between `D`
//! and `X`, the packer and its self-check, the constant `c`, and the
//! unpack matrix `G` over the box — against the padded `X` a deployed
//! proof would commit today.

use morps_cart::{AlignedBytes, Artifact};
use morps_core::F128;
use morps_core::absorb::{Block, Input};
use morps_core::cs::Grid;
use morps_core::cs::Pcs as _;
use morps_core::mle::eval_mle;
use morps_core::testing::SplitMix;
use morps_field::split_eq::SplitEq;
use morps_iop::keccak::cart::X_GATHER;
use morps_iop::keccak::classes::TRANSCRIPT;
use morps_iop::keccak::dense::{DenseBox, DenseFold, DenseLayout, constant_bits, constant_mle, constant_table, dense_gather_artifact_in, pack};
use morps_iop::keccak::layout::{BLOCK_CELLS, STATE_VARS};
use morps_iop::keccak::sponge::{Absorbed, HashClass, Layout, Salt, dense_inputs, layout, witness_states};
use morps_iop::keccak::{Lane, State, keccak_f};
use morps_pcs::ZkShape;
use morps_sumcheck::eqmat::EqSum;
use morps_sumcheck::matrix::CartFold;
use morps_sumcheck::matrix::FoldMatrixProver;
use morps_sumcheck::matrix::{ColumnWeight, RowWeight, SplitTerm};

/// Keccak's whole states as the shape search takes them: one state a unit,
/// which a row boundary may not split (`docs/pcs-interface.md` §4.2), and
/// `n_slots` field-valued elements.
fn keccak_witness(n_states: usize, n_slots: usize) -> morps_core::cs::Witness {
    morps_core::cs::Witness::new(n_states * BLOCK_CELLS, BLOCK_CELLS).with_slots(n_slots)
}

/// The search options this file's whole-state shapes are found under: a
/// commit-cost budget of four encoded elements per witness element.
fn search_opts() -> morps_pcs::SearchOpts {
    morps_pcs::SearchOpts { max_encode: Some(4.0), ..Default::default() }
}

/// The search `D`'s shapes are found under: rate 1/64, as a deployed
/// proof's (`morps_snark::recursion::finder::dense_search_opts`).
fn dense_shape(dense: &DenseLayout, n_slots: usize) -> Result<ZkShape, String> {
    ZkShape::search_for(&dense.witness(n_slots), &morps_pcs::SearchOpts { rate0: Some(6), ..Default::default() })
}

/// A deterministic payload.
fn payload(seed: u64, n: usize) -> Vec<u8> {
    let mut r = morps_core::testing::Xorshift(seed | 1);
    (0..n).map(|_| (r.word() >> 24) as u8).collect()
}

/// A workload of 100 one-block nodes and 8 three-block leaves, no
/// transcript.
fn deployed_classes() -> Vec<HashClass> {
    vec![
        HashClass { hashes: 100, payload_len: 65, tag: morps_hash::domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: 8, payload_len: 300, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted },
    ]
}

/// A workload with every block kind the contract names: a one-block
/// class, a multi-block class, a short one-block class, and a transcript
/// (class 3) whose block 0 is a duplex's.
fn transcript_classes() -> Vec<HashClass> {
    vec![
        HashClass { hashes: 5, payload_len: 64, tag: morps_hash::domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: 3, payload_len: 300, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted },
        HashClass { hashes: 1, payload_len: 40, tag: morps_hash::domain::MERKLE_CAP, salt: Salt::Unsalted },
        HashClass { hashes: 1, payload_len: 3 * 128, tag: 0, salt: Salt::Unsalted },
    ]
}

/// [`transcript_classes`] with a transcript of `calls`' blocks.
fn chained_classes(calls: Calls<'_>) -> Vec<HashClass> {
    let mut cs = transcript_classes();
    cs[3].payload_len = calls.blocks.len() * 128;
    cs
}

/// A transcript class: its class index and its blocks as an image places
/// them (`morps_core::absorb::Image::blocks`).
#[derive(Clone, Copy)]
struct Calls<'a> {
    class: usize,
    blocks: &'a [Block],
}

/// A block that opens a call, `slots` payload slots filled, `side` its
/// lane 16's framing.
const fn step(slots: usize, side: u64) -> Block {
    Block { input: Input::Opens { slots }, side }
}

/// A block inside a wide call, `side` its lane 16's framing.
const fn wide(side: u64) -> Block {
    Block { input: Input::Continues, side }
}

/// One wide call over the three blocks of [`transcript_classes`]' class 3.
const ONE_CALL: Calls<'static> = Calls { class: 3, blocks: &[step(8, 0x0300_0000_2C03), wide(0), wide(0x8000_0000_0000_0600)] };
/// The eight blocks of [`chained_classes`]' class 3: the opening, two steps
/// of one element, one of three, a wide call of three blocks (the
/// accumulator alone in its first), and a full step.
const CHAINED: Calls<'static> = Calls {
    class: 3,
    blocks: &[
        step(8, 0x0300_0000_2C03),
        step(3, 0x8000_0000_0604_1616),
        step(3, 0x8000_0000_0604_1616),
        step(5, 0x8000_0006_0404_1616),
        step(2, 0x16),
        wide(0x0909),
        wide(0x8000_0000_0006_0000),
        step(8, 0x8006_0404_0404_0416),
    ],
};

/// A transcript whose steps repeat: the opening, then `reps` periods of
/// three one-slot steps and a full one, which the merge rule keeps apart
/// (36 lanes, past `MERGE_BITS`).
fn periodic(reps: usize) -> Vec<Block> {
    let period = [step(2, 0x16), step(2, 0x16), step(2, 0x16), step(8, 0x8006_0404_0404_0416)];
    std::iter::once(step(8, 0x0300_0000_2C03)).chain((0..reps).flat_map(|_| period)).collect()
}

/// The periodic transcript at three repetitions.
fn periodic_workload(reps: usize) -> Workload {
    let blocks = periodic(reps);
    let calls = Calls { class: 3, blocks: &blocks };
    workload(&chained_classes(calls), Some(calls))
}

/// A transcript as `morps_core::absorb::chain` runs one: a block that opens
/// a call starts from zero, with the previous digest in lanes 0–3 past the
/// opening, its slots' lanes fresh after it; a block inside a call XORs a
/// fresh 16-lane payload into the state; each XORs its framing into lane
/// 16 and permutes.
fn duplex(seed: u64, blocks: &[Block]) -> Vec<State> {
    let mut s = SplitMix(seed);
    let mut st = State::default();
    let mut out = Vec::with_capacity(blocks.len());
    for (j, b) in blocks.iter().enumerate() {
        let fresh = match b.input {
            Input::Opens { slots } => {
                let digest = st;
                st = State::default();
                let from = if j == 0 { 0 } else { 4 };
                for &l in &Lane::ALL[..from] {
                    st[l] = digest[l];
                }
                from..2 * slots
            }
            Input::Continues => 0..16,
        };
        for l in fresh {
            st[Lane::ALL[l]] ^= s.word();
        }
        st[Lane::ALL[16]] ^= b.side;
        out.push(st);
        st = keccak_f(st);
    }
    out
}

/// The transcript's part of `c̃` at `p`, as the framing leaf's value:
/// lane 16's framing per real block, as a table over `z` and the
/// transcript's box bits ([`DenseLayout::framing_point`]), at the point.
fn framing_value(w: &Workload, p: &[F128]) -> F128 {
    let Some(t) = w.transcript else { return F128::ZERO };
    let c = &w.dense.classes[t];
    let point = w.dense.framing_point(0, p);
    let mut table = vec![F128::ZERO; 1 << point.len()];
    for j in 0..c.blocks {
        for h in 0..c.real {
            for z in (0..64).filter(|z| (c.calls[j].side >> z) & 1 == 1) {
                table[z + 64 * (h + c.hashes * j)] = F128::ONE;
            }
        }
    }
    eval_mle(&table, &point)
}

struct Workload {
    lay: Layout,
    dense: DenseLayout,
    /// The padded table, as `witness_states` builds it.
    inputs: Vec<State>,
    /// The real instances, as `dense_inputs` builds them.
    states: Vec<State>,
    /// The transcript's class, if any.
    transcript: Option<usize>,
}

fn workload(cs: &[HashClass], transcript: Option<Calls<'_>>) -> Workload {
    let lay = match transcript {
        Some(t) => layout(cs).with_calls(t.class, t.blocks),
        None => layout(cs),
    };
    let absorbed: Vec<Vec<Absorbed>> = cs
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            (0..c.hashes)
                .map(|h| {
                    if let Some(t) = transcript.filter(|t| t.class == ci) {
                        Absorbed::States(duplex(0xD0 ^ h as u64, t.blocks))
                    } else {
                        let seed = 0x1E7E ^ ((ci as u64) << 8) ^ h as u64;
                        Absorbed::payload(c.tag, payload(seed, c.payload_len))
                    }
                })
                .collect()
        })
        .collect();
    let (inputs, _) = witness_states(&lay, &absorbed);
    let states = dense_inputs(&lay, &absorbed);
    let dense = match transcript {
        Some(t) => DenseLayout::with_transcript(&lay, t.class),
        None => DenseLayout::fresh_sponge(&lay),
    };
    Workload { lay, dense, inputs, states, transcript: transcript.map(|t| t.class) }
}

fn workloads() -> Vec<(&'static str, Workload)> {
    vec![
        ("deployed", workload(&deployed_classes(), None)),
        ("with transcript", workload(&transcript_classes(), Some(ONE_CALL))),
        ("chained transcript", workload(&chained_classes(CHAINED), Some(CHAINED))),
        ("periodic transcript", periodic_workload(3)),
    ]
}

/// The padded `X` as the deployed proof commits it: lane `(x, y)` at word
/// `8y + x`, cell `(instance << 12) | cell(x, y, z)`, ghosts zero.
fn x_bits(inputs: &[State]) -> Vec<u64> {
    let mut out = Vec::with_capacity(inputs.len() * BLOCK_CELLS / 64);
    for st in inputs {
        for w in 0..64 {
            let (x, y) = (w % 8, w / 8);
            out.push(if x < 5 && y < 5 { st[Lane::xy(x, y)] } else { 0 });
        }
    }
    out
}

fn bit(words: &[u64], i: usize) -> bool {
    (words[i >> 6] >> (i & 63)) & 1 == 1
}

fn as_field(words: &[u64], n: usize) -> Vec<F128> {
    (0..n).map(|i| if bit(words, i) { F128::ONE } else { F128::ZERO }).collect()
}

/// The region a deployed PCS commits for `D` at the shape a search at a
/// deployed proof's rate returns ([`dense_shape`]), at 1,024 slots: its
/// record's, a hiding layout's pad rows included.
///
/// A toy workload — the transcript one here, 18 instances beside 1,024
/// slots — has no hiding shape under any cap tied to its size, since the
/// slots' `L`-rows and the hiding rows are most of what is encoded; there
/// the search falls back to uncapped, and says so. The region is what
/// this file tests, not the cost model.
fn searched_region(dense: &DenseLayout) -> Grid {
    let shape = dense_shape(dense, 1024).unwrap_or_else(|e| {
        println!("{} dense bits: capped search: {e:?}; searching uncapped", dense.n_bits());
        let opts = morps_pcs::SearchOpts { max_encode: None, ..search_opts() };
        ZkShape::search_for(&dense.witness(1024), &opts).expect("a shape for the dense witness")
    });
    morps_pcs::ZkPcs::build(&shape.pcs_shape()).expect("the shape builds").grid()
}

// ------------------------------------------------------------- (a)

/// **The maps are inverse and cover exactly the live bits**: every dense
/// bit lands on a cell that maps back to it, and the cells that map
/// anywhere are exactly `n_bits` in number.
#[test]
fn the_maps_are_inverse_and_cover_the_live_bits() {
    for (name, w) in workloads() {
        let d = &w.dense;
        let real: usize = w.lay.classes.iter().map(|r| r.real * r.blocks).sum();
        assert_eq!(d.instances(), real, "{name}: the layout's real instances");
        for i in 0..d.n_bits() {
            let c = d.dense_to_cell(i).unwrap_or_else(|| panic!("{name}: dense bit {i} has no cell"));
            assert_eq!(d.cell_to_dense(c), Some(i), "{name}: dense bit {i} via cell {c}");
        }
        assert_eq!(d.dense_to_cell(d.n_bits()), None, "{name}: past D");
        let covered = (0..1usize << (d.nu + STATE_VARS)).filter(|&c| d.cell_to_dense(c).is_some()).count();
        assert_eq!(covered, d.n_bits(), "{name}: cells with a dense bit");
    }
}

// ------------------------------------------------------------- (b)

/// **`pack` passes its self-check, and `G·D + c` is the padded `X`**,
/// rebuilt densely through [`DenseLayout::dense_to_cell`].
#[test]
fn packing_and_the_constant_rebuild_x() {
    for (name, w) in workloads() {
        let d = &w.dense;
        let words = pack(d, &w.states, &morps_iop::keccak::live::Live::ones(1, 0)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(words.len() * 64, d.n_bits());
        let x = x_bits(&w.inputs);
        let mut rebuilt = vec![0u64; x.len()];
        for i in 0..d.n_bits() {
            if bit(&words, i) {
                let c = d.dense_to_cell(i).unwrap();
                rebuilt[c >> 6] ^= 1 << (c & 63);
            }
        }
        for (c, v) in constant_table(d).iter().enumerate() {
            if *v == F128::ONE {
                rebuilt[c >> 6] ^= 1 << (c & 63);
            }
        }
        assert!(rebuilt == x, "{name}: G·D + c is not the padded X");

        // A dropped bit that is not c's fails the debug build's self-check,
        // by name.
        if cfg!(debug_assertions) {
            let mut bad = w.states.clone();
            bad[0][Lane::new(24)] ^= 1; // lane 24 of class 0, block 0, hash 0: capacity
            let e = std::panic::catch_unwind(|| pack(d, &bad, &morps_iop::keccak::live::Live::ones(1, 0))).expect_err("a live capacity bit");
            let e = e.downcast_ref::<String>().expect("a formatted message");
            assert!(e.contains("class 0 block 0 hash 0 lane 24"), "{name}: {e}");
        }
    }
}

/// **The lane-16 word is the tag at rate byte 128 and, on one block, the
/// padding** — as bytes, which is what `docs/hash-function.md` §4.1 says.
#[test]
fn lane_sixteen_is_the_side_channel() {
    let w = workload(&transcript_classes(), Some(ONE_CALL));
    let bits = constant_bits(&w.dense);
    let bytes = |v: u64| v.to_le_bytes();
    // One-block node: tag, 0x06 at 129, 0x80 at 135.
    assert_eq!(bytes(bits[0]), [morps_hash::domain::MERKLE_NODE, 0x06, 0, 0, 0, 0, 0, 0x80]);
    // Multi-block leaf: the tag alone on block 0.
    assert_eq!(bytes(bits[1]), [morps_hash::domain::MERKLE_LEAF, 0, 0, 0, 0, 0, 0, 0]);
    // Short one-block cap: tag, 0x06 at 129, 0x80 at 135.
    assert_eq!(bytes(bits[2]), [morps_hash::domain::MERKLE_CAP, 0x06, 0, 0, 0, 0, 0, 0x80]);
    // The transcript has no side channel.
    assert_eq!(bits[3], 0);
    // And it is what the sponge put there.
    let st = w.states[0];
    assert_eq!(st[Lane::xy(1, 3)], bits[0], "lane 16 is a[1][3]");
    assert_eq!(w.dense.lanes(0, 0), 8);
    assert_eq!(w.dense.lanes(1, 0), 16);
    assert_eq!(w.dense.lanes(2, 0), 5);
    assert_eq!(w.dense.lanes(3, 0), 16);
    assert_eq!(w.dense.lanes(1, 1), 25);
    // A chained transcript: a block that opens a call commits its filled
    // slots' lanes (16, 6, 6, 10, 4, then 16), one inside a call the whole
    // state; the merge rule takes steps 1–4 to one stretch of 10 (the two
    // 6s at 512 zero bits, then the 4 at 384), block 0 and the wide call
    // kept apart; lane 16 of every transcript block in `c`, the framing.
    let w = workload(&chained_classes(CHAINED), Some(CHAINED));
    let lanes: Vec<usize> = (0..CHAINED.blocks.len()).map(|j| w.dense.lanes(3, j)).collect();
    assert_eq!(lanes, [16, 10, 10, 10, 10, 25, 25, 16]);
    assert_eq!(w.dense.classes[3].stretches.len(), 4);
    assert_eq!(*w.dense.classes[3].calls, *CHAINED.blocks);
}

// ------------------------------------------------------------- (c)

/// **`c̃` in closed form is the MLE of `c`'s table.**
#[test]
fn the_constant_mle_is_the_tables() {
    let mut s = SplitMix(0xC0C0);
    for (name, w) in workloads() {
        let table = constant_table(&w.dense);
        for _ in 0..3 {
            let p = s.point(w.dense.nu + STATE_VARS);
            assert_eq!(
                constant_mle(&w.dense, &p, &[framing_value(&w, &p)], &morps_iop::keccak::live::Live::ones(1, w.dense.nu)),
                eval_mle(&table, &p),
                "{name}"
            );
        }
        // And at boolean points, entry for entry on a sample.
        for c in (0..table.len()).step_by(97) {
            let p: Vec<F128> = (0..w.dense.nu + STATE_VARS).map(|k| if (c >> k) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
            assert_eq!(constant_mle(&w.dense, &p, &[framing_value(&w, &p)], &morps_iop::keccak::live::Live::ones(1, w.dense.nu)), table[c], "{name}: cell {c}");
        }
    }
}

// ------------------------------------------------------------- (d)

/// **The artifact applied to `D` in the box is `X − c`, and the column
/// face is the transpose** — at the searched regions at 64 and 128.
#[test]
fn the_artifact_is_the_unpack_matrix() {
    let mut s = SplitMix(0x6A7E);
    for (name, w) in workloads() {
        let d = &w.dense;
        let words = pack(d, &w.states, &morps_iop::keccak::live::Live::ones(1, 0)).expect("pack");
        let x = x_bits(&w.inputs);
        let c = constant_table(d);
        let n_rows = 1usize << (d.nu + STATE_VARS);
        let x_minus_c: Vec<F128> = (0..n_rows).map(|i| (if bit(&x, i) { F128::ONE } else { F128::ZERO }) + c[i]).collect();

        let boxes = [("searched", DenseBox::new(&searched_region(d)))];
        for (rname, bx) in boxes {
            let bytes = dense_gather_artifact_in(&w.lay, d, bx).expect("the artifact");
            let aligned = AlignedBytes::from_slice(&bytes);
            let a = Artifact::parse(&aligned).expect("parse");
            let mx = a.matrix_named(X_GATHER).expect("x_gather");
            // The Affine body lowers to runs: one local entry per dense lane.
            let file_runs = mx.runs().expect("run-shaped");
            assert_eq!(file_runs.iter().map(|r| r.n).sum::<u64>() as usize, d.n_bits() / 64, "{name} {rname}: one entry a lane");
            println!(
                "{name} {rname}: box 2^{}, region {} bits, artifact {} bytes, \
                 {} Affine nodes ({} maximal runs)",
                bx.nu(),
                bx.capacity(),
                bytes.len(),
                mx.affine_mle().expect("an all-Affine body").nodes().len(),
                file_runs.len(),
            );

            let v = as_field(&bx.words(&words), 1 << bx.nu());
            let applied = mx.apply(&v).expect("apply");
            assert!(applied == x_minus_c, "{name} {rname}: G·D is not X − c");

            let cols = DenseFold::new(mx, d, bx).expect("the column face");
            assert_eq!((cols.nu_rows(), cols.nu_cols()), (d.nu + STATE_VARS, bx.nu()));

            let mut eq = EqSum::new();
            for _ in 0..2 {
                eq.push(s.f128(), s.point(d.nu + STATE_VARS));
            }
            let table = eq.table(d.nu + STATE_VARS);
            let want = cols.apply_transpose(&table);
            let terms: Vec<SplitTerm> = eq.terms.iter().map(|(sc, p)| SplitTerm { scale: *sc, eq: SplitEq::new(p) }).collect();
            for rw in [RowWeight::Dense(&table), RowWeight::Split { terms: &terms }] {
                for (col, &wc) in want.iter().enumerate() {
                    assert_eq!(cols.column_weight(&rw, col), wc, "{name} {rname}: column {col}");
                }
                // The lanes: a split weight's are lane terms.
                let mut lanes = morps_sumcheck::matrix::Lanes::new(want.len() / 64);
                cols.lanes(&rw, 0, &mut lanes);
                lanes.sort();
                assert_eq!(lanes.rest.is_empty(), matches!(rw, RowWeight::Split { .. }), "{name} {rname}: the lanes' form");
                assert_eq!(lanes.table(), want, "{name} {rname}: the lanes");
                // The block face, at blocks that straddle lanes and rows.
                let scale = s.f128();
                for &(c0, n) in &[(0usize, want.len()), (37, 200), (want.len() / 3, 1000), (want.len() - 70, 70)] {
                    let mut out = vec![F128::ZERO; n];
                    cols.column_weight_block(&rw, c0, scale, &mut out);
                    for (i, o) in out.iter().enumerate() {
                        assert_eq!(*o, scale * want[c0 + i], "{name} {rname}: block column {}", c0 + i);
                    }
                }
            }
        }
    }
}

/// **A period is one piece set**: the periodic transcript's unpack matrix
/// at three and five repetitions has as many `Affine` nodes as at one, at a region
/// as wide as its box, and its stretches are the exact runs (nothing in it
/// merges).
#[test]
fn a_period_is_one_piece_set() {
    let nodes = |reps: usize| {
        let w = periodic_workload(reps);
        assert_eq!(w.dense.classes[3].stretches.len(), 1 + 2 * reps, "{reps} periods");
        let n_cols = 4usize;
        let p_rows = (w.dense.n_bits().div_ceil(128 * n_cols)).next_power_of_two();
        let grid = Grid::new(p_rows, 2);
        assert_eq!(n_cols, grid.wit_cols(), "a region as wide as its box");
        let bytes = dense_gather_artifact_in(&w.lay, &w.dense, DenseBox::new(&grid)).expect("the artifact");
        let aligned = AlignedBytes::from_slice(&bytes);
        let a = Artifact::parse(&aligned).expect("parse");
        a.matrix_named(X_GATHER).expect("x_gather").affine_mle().expect("an all-Affine body").nodes().len()
    };
    assert_eq!(nodes(3), nodes(1));
    assert_eq!(nodes(5), nodes(1));
}

// ------------------------------------------------------------- (e)

/// Committed bits per instance kind, total, and against today's
/// `real × 2,048`. `transcript` lists the Fiat–Shamir duplex's class, if
/// the workload has one.
fn census(label: &str, dense: &DenseLayout, transcript: &[usize]) -> usize {
    let (mut one, mut multi0, mut tr0, mut interior) = ((0usize, 0usize), (0, 0), (0, 0), (0, 0));
    for (ci, c) in dense.classes.iter().enumerate() {
        let b0 = (c.real, c.real * 64 * c.lanes(0));
        let slot = if transcript.contains(&ci) {
            &mut tr0
        } else if c.blocks == 1 {
            &mut one
        } else {
            &mut multi0
        };
        slot.0 += b0.0;
        slot.1 += b0.1;
        interior.0 += c.real * (c.blocks - 1);
        interior.1 += c.real * 64 * (1..c.blocks).map(|j| c.lanes(j)).sum::<usize>();
    }
    let real = dense.instances();
    println!("{label}:");
    for (kind, (n, bits)) in
        [("block 0, one-block class", one), ("block 0, multi-block class", multi0), ("block 0, transcript", tr0), ("block j >= 1", interior)]
    {
        println!("  {kind:<28} {n:>6} instances  {bits:>10} bits");
    }
    println!(
        "  total {:>10} bits over {real} real instances; today {} (real × 2,048): {:.2}×",
        dense.n_bits(),
        real * 2048,
        (real * 2048) as f64 / dense.n_bits().max(1) as f64
    );
    for (ci, c) in dense.classes.iter().enumerate() {
        println!(
            "    class {ci}: real {:>5}, blocks {:>4}, L0 {:>2}, stretches {:>3}, bits {}",
            c.real,
            c.blocks,
            c.lanes(0),
            c.stretches.len(),
            c.real * 64 * (0..c.blocks).map(|j| c.lanes(j)).sum::<usize>()
        );
    }
    dense.n_bits()
}

#[test]
fn committed_bits() {
    let w = workload(&deployed_classes(), None);
    let n = census("100 nodes, 8 leaves", &w.dense, &[]);
    assert_eq!(n, 100 * 9 * 64 + 8 * (16 + 2 * 25) * 64);
    // The searched regions, the whole-state witness against D's.
    let today =
        ZkShape::search_for(&keccak_witness(w.dense.instances(), 1024), &morps_pcs::SearchOpts { max_encode: None, ..search_opts() }).expect("today's shape");
    let r0 = today.grid;
    let r1 = searched_region(&w.dense);
    println!(
        "  today's region commits {} bits ({} rows × {} cells), D's {} ({} rows × {} cells)",
        r0.committed * r0.wit_cols() * 128,
        r0.committed,
        r0.wit_cols(),
        r1.committed * r1.wit_cols() * 128,
        r1.committed,
        r1.wit_cols()
    );

    {
        let label = "L0 opening, ligero(28, 6, 4, 16, 100), 64 transcript perms";
        let shape = morps_pcs::Shape::<morps_artifact::mode::Plain>::ligero(28, 6, 4, 16, 100.0).expect("ligero shape");
        let mut classes = morps_snark::recursion::case::opening_commitment(&morps_pcs::PlainPcs::build(&shape.pcs_shape()).unwrap()).classes.to_vec();
        classes.push(HashClass { hashes: 1, payload_len: 64 * morps_hash::MESSAGE_RATE, tag: 0, salt: Salt::Unsalted });
        // Every transcript block past the opening a one-block step of
        // three elements.
        let steps: Vec<Block> = std::iter::once(step(8, 0)).chain(std::iter::repeat_n(step(5, 0), 63)).collect();
        let lay = layout(&classes).with_calls(TRANSCRIPT, &steps);
        let dense = DenseLayout::with_transcript(&lay, TRANSCRIPT);
        census(label, &dense, &[TRANSCRIPT]);
        // Both as a deployed proof commits them: the region's rows,
        // the box's rows past them virtual (docs/zk-lincheck.md §1).
        let today = ZkShape::search_for(&keccak_witness(dense.instances(), 1024), &search_opts());
        let capped = dense_shape(&dense, 1024);
        let show = |r: Result<ZkShape, String>| match r {
            Ok(s) => {
                let g = s.grid;
                format!(
                    "{} bits committed ({} rows x {} cells, box 2^{} x 2^{}, {} L-rows), encode ratio {:.2}, \
                     {:.0} encoded elements, {} queries, {:.0} opening bytes",
                    g.committed * g.wit_cols() * 128,
                    g.committed,
                    g.wit_cols(),
                    g.p_rows.trailing_zeros(),
                    g.log_wit_cols,
                    g.l_rows,
                    s.costs().encode_ratio,
                    s.costs().encode_ratio * s.witness_cells() as f64,
                    s.n_queries,
                    s.costs().proof_bytes
                )
            }
            Err(e) => e,
        };
        println!("  today {}", show(today));
        println!("  D     {}", show(capped));
    }
}

// ------------------------------------------------------------- (f)

/// **The closed form is the file's operations** (contract §5, §7): `G̃`
/// from the `Affine` nodes' walks (what `DenseFold` hands the riders and
/// the published values) against `eq(row)ᵀ · G · eq(col)` through the
/// applies the lowered runs move, and the lowered applies against the
/// nodes' instance walk, at the searched region.
#[test]
fn the_closed_form_is_the_unpack_matrix() {
    let mut s = SplitMix(0x9EC5);
    for (name, w) in workloads() {
        let d = &w.dense;
        let boxes = [("searched", DenseBox::new(&searched_region(d)))];
        for (rname, bx) in boxes {
            let bytes = dense_gather_artifact_in(&w.lay, d, bx).expect("the artifact");
            let aligned = AlignedBytes::from_slice(&bytes);
            let a = Artifact::parse(&aligned).expect("parse");
            let mx = a.matrix_named(X_GATHER).expect("x_gather");
            let fold = DenseFold::new(mx, d, bx).expect("the fold object");
            let (nr, nc) = (fold.nu_rows(), fold.nu_cols());
            let (rp, cp) = (s.point(nr), s.point(nc));
            let want = morps_sumcheck::matrix::dense_mle(&fold, &rp, &cp);
            let closed = fold.closed_mle().expect("a closed form");
            assert_eq!(closed.mle(&rp, &cp), want, "{name} {rname}: the closed form against the applies");
            let walk = a.matrix_named(X_GATHER).expect("x_gather");
            let v = s.point(1 << nc);
            assert!(walk.apply_reference(&v).expect("the walk") == fold.apply(&v), "{name} {rname}: the lowered runs against the walk");
            let rp2 = s.point(nr);
            assert_eq!(
                fold.mle_rows(&[&rp, &rp2], &cp),
                vec![want, morps_sumcheck::matrix::dense_mle(&fold, &rp2, &cp)],
                "{name} {rname}: the published values"
            );
        }
    }
}

/// **Where the block field is kept and where it is cut** (the per-class
/// decision the pieces take by `try_pair_states`): a power-of-two
/// `real`, odd and even non-dyadic ones, and a one-hash transcript of
/// many blocks, at the searched region — against the file at a
/// point, with the node count printed. Both outcomes occur:
/// `999 × 8 blocks` is two block-0 pieces and seven per-block ones, `32 ×
/// 8 blocks` keeps the field.
#[test]
fn the_block_field_is_kept_when_cheap() {
    let mut s = SplitMix(0xB10C);
    let class = |hashes: usize, payload_len: usize| HashClass { hashes, payload_len, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted };
    for (name, cs, transcript) in [
        ("real 32 x 8 blocks", vec![class(768, 65), class(32, 8 * 128)], None),
        ("real 999 x 3 blocks", vec![class(999, 300)], None),
        ("real 1000 x 3 blocks", vec![class(1000, 300)], None),
        ("real 999 x 8 blocks", vec![class(999, 8 * 128)], None),
        ("transcript 1 x 40 blocks", vec![class(5, 64), class(1, 40 * 128)], Some(1)),
    ] {
        // The transcript cut into calls: steps of one to three elements,
        // with a wide call of three blocks every eight.
        let calls: Vec<Block> = (0..40)
            .map(|j| match j % 8 {
                _ if j == 0 => step(8, 0),
                k if k < 5 => step(3 + k % 3, 0x16),
                5 => step(2, 0x16),
                _ => wide(0),
            })
            .collect();
        let (lay, dense) = match transcript {
            Some(t) => {
                let lay = layout(&cs).with_calls(t, &calls);
                let dense = DenseLayout::with_transcript(&lay, t);
                (lay, dense)
            }
            None => {
                let lay = layout(&cs);
                let dense = DenseLayout::fresh_sponge(&lay);
                (lay, dense)
            }
        };
        let region = searched_region(&dense);
        let bytes = dense_gather_artifact_in(&lay, &dense, DenseBox::new(&region)).expect("the artifact");
        let aligned = AlignedBytes::from_slice(&bytes);
        let a = Artifact::parse(&aligned).expect("parse");
        let file = CartFold { mx: a.matrix_named(X_GATHER).unwrap() };
        let closed = file.mx.affine_mle().expect("an all-Affine body");
        let (rp, cp) = (s.point(file.nu_rows()), s.point(file.nu_cols()));
        assert_eq!(closed.mle(&rp, &cp), morps_sumcheck::matrix::dense_mle(&file, &rp, &cp), "{name}");
        // A held last point: each coordinate moved in turn, the replicated
        // ones taking the held sum, every value the file's own.
        let (mut x, mut y, mut last) = (rp.clone(), cp.clone(), morps_cart::LocalSum::default());
        for k in 0..x.len() + y.len() {
            if k < x.len() {
                x[k] = s.f128()
            } else {
                y[k - x.len()] = s.f128()
            }
            assert_eq!(closed.mle_after(&mut last, &x, &y), file.mx.mle_at(&x, &y).unwrap(), "{name}: coordinate {k} moved");
        }
        let t = std::time::Instant::now();
        for _ in 0..20 {
            std::hint::black_box(closed.mle(std::hint::black_box(&rp), &cp));
        }
        let per = t.elapsed().as_secs_f64() / 20.0;
        println!(
            "{name}: region {} rows x 2^{} cells, {} Affine nodes, {:.3} ms an evaluation",
            region.committed,
            region.log_wit_cols,
            closed.nodes().len(),
            per * 1e3,
        );
    }
}
