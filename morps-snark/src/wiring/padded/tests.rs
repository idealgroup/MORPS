use super::*;
use morps_core::interp::Instance;
use morps_core::leaf::{KINDS, LINEAR_MAP};
use morps_core::sym::Leaf;
use morps_core::testing::f;
use morps_core::testing::fixture::Given;
use morps_core::trace::{Build, Event, LeafCall, Relation};
use morps_core::transcript::{Keyed, Transcript};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver};

/// **A fixture's tape in the padded meaning**, canonical and marked as an
/// artifact's, its transcript unplaced: the tape, its plan, `R`'s columns
/// fitted to its blocks ([`RestShape::fitted`]) and its `V` and `R`.
fn extract(tape: &Tape, maps: &[&LinearMap], kinds: &LeafTable) -> Result<Read, String> {
    let place = |t: &Tape| Placement::unplaced(t);
    extract_on(tape, maps, kinds, &place)
}

/// [`extract`] with the messages and challenges at `place`'s placement.
fn extract_on(tape: &Tape, maps: &[&LinearMap], kinds: &LeafTable, place: &dyn Fn(&Tape) -> Placement) -> Result<Read, String> {
    let tape = marked(tape, maps, kinds)?;
    let plan = super::plan(&tape, morps_core::artifact::Canonical::of(&tape).kinds(), kinds, place(&tape), &[])?;
    let rest = RestShape::fitted(&plan);
    let [v, r] = super::views(&tape, maps, kinds, &plan, &rest, &AppRows::default())?;
    Ok(Read { tape, plan, rest, v, r })
}

/// A fixture's tape read ([`extract`]).
struct Read {
    tape: Tape,
    plan: Plan,
    rest: RestShape,
    v: Views,
    r: Views,
}

impl Read {
    /// Whether `z` meets every constrained row and tie ([`holds`]).
    fn holds(&self, z: &[F128]) -> Result<(), String> {
        holds(&self.v, &self.r, &self.rest, &self.plan.widths, (self.plan.rows.constrained_cube(), self.plan.vblock_bases().1 as usize), z)
    }

    /// `z` from the interpreter's run of the marked tape over `fx`'s
    /// transcript at flag `live`, gathered ([`Plan::gathered`]); and the
    /// node values.
    fn filled(&self, fx: &Fixture, live: F128) -> (Vec<F128>, Vec<F128>) {
        let mle_leaf = MatrixMleLeaf { matrix: &fx.mat, digest: [0xCD; 32] };
        let leaves: [&dyn Leaf; 2] = [&fx.map, &mle_leaf];
        let inst = Instance { leaves: &leaves, inputs: &[] };
        let mut sponge = Transcript::keyed(Keyed::new(LABEL, &KEY));
        let (vals, atoms) =
            morps_core::interp::run_values(&self.tape, &inst, &mut morps_core::interp::Queries::none(), &mut sponge, Given(fx.msgs.iter().cloned().collect()))
                .expect("the run");
        (self.plan.gathered(&self.tape, &vals, &atoms, &[], live).expect("the gather"), vals)
    }
}

/// A fixture's tape canonical and marked, as an artifact's.
fn marked(tape: &Tape, maps: &[&LinearMap], kinds: &LeafTable) -> Result<Tape, String> {
    let c = morps_core::artifact::Canonical::of(tape);
    let (marks, _) = super::marks(&c, maps, kinds)?;
    Ok((*c.marked(marks)).clone())
}

fn sum(nb: &Build, xs: &[NodeId]) -> NodeId {
    xs[1..].iter().fold(xs[0], |a, &x| nb.add(a, x))
}

/// The kinds these tests' tapes call: this crate's.
fn kinds() -> LeafTable {
    LeafTable::new(&[KINDS])
}

const LABEL: &[u8] = b"masked-wiring";
const KEY: [u8; 32] = [3u8; 32];

/// A hand-built tape that reaches every case: a clear message and padded
/// ones, products of two messages, squares both ways, constants that are
/// neither zero nor one, a stated relation whose nodes a check reads, and
/// one call of each leaf role.
struct Fixture {
    tape: Tape,
    map: LinearMap,
    mat: DenseMatrix,
    msgs: Vec<(u8, Vec<F128>)>,
}

fn fixture() -> Fixture {
    let nb = Build::default();
    let r = nb.ch(1);
    let m: Vec<NodeId> = (0..6).map(|t| nb.msg(t)).collect();
    let z: Vec<NodeId> = (6..8).map(|t| nb.msg(t)).collect();
    let lin: Vec<NodeId> = (0..2).map(|o| nb.leaf(0, o)).collect();
    let deferred = nb.leaf(1, 0);
    let (sq, frob) = (nb.sq(r), nb.node(Node::Frob(nb.mul(r, m[2]), 3)));

    let map = LinearMap::new(vec![vec![f(3), f(5)], vec![f(7), f(1)]], [0xAB; 32]).unwrap();
    let mat = DenseMatrix { nu_rows: 1, nu_cols: 1, entries: vec![f(2), f(9), f(4), f(11)] };
    let mle_param = MatrixMleLeaf { matrix: &mat, digest: [0xCD; 32] }.param();

    // m0·m2 + r·m3 + 7·z0 + 5·r + r²·m4 + 9 (`m0` the clear read: a
    // clear value multiplies a blinded one freely)
    let chk0 = sum(&nb, &[nb.mul(m[0], m[2]), nb.mul(r, m[3]), nb.mul(nb.c(f(7)), z[0]), nb.mul(nb.c(f(5)), r), nb.mul(sq, m[4]), nb.c(f(9))]);
    // z1·(m1·r) + m0² + m0·m3 + deferred·m5 + (r·m2)^8·m1 + lin0·z0
    let chk1 = sum(&nb, &[nb.mul(z[1], nb.mul(m[1], r)), nb.sq(m[0]), nb.mul(m[0], m[3]), nb.mul(deferred, m[5]), nb.mul(frob, m[1]), nb.mul(lin[0], z[0])]);
    // The stated relation: `chk1` and one coefficient, `r·m0`.
    let coef = nb.mul(r, m[0]);
    // coef·r + chk1 + m1 + r²·m0
    let chk2 = sum(&nb, &[nb.mul(coef, r), chk1, m[1], nb.mul(nb.sq(r), m[0])]);
    // (m0 + r)²·r + z0·(m4 + lin1) + 1
    let chk3 = sum(&nb, &[nb.mul(nb.sq(nb.add(m[0], r)), r), nb.mul(z[0], nb.add(m[4], lin[1])), nb.c(f(1))]);

    let call = |id: &str, param: Vec<F128>, inputs: Vec<NodeId>, outs: u32, matrix: Option<u32>| LeafCall {
        id: id.into(),
        param,
        inputs: inputs.into_iter().map(Arg::Node).collect(),
        outs,
        matrix,
    };
    let tape = Tape {
        events: Vec::new(),
        marks: Vec::new(),
        msgs: 8,
        challenges: 2,
        inputs: 0,
        z_cells: 0,
        calls: vec![call(LINEAR_MAP, map.param(), vec![r, m[0]], 2, Some(0)), call("level.matrix_mle", mle_param, vec![r, m[0]], 1, Some(1))],
        checks: vec![chk0, chk2, chk3],
        relations: vec![Relation { constant: chk1, terms: vec![(3, coef)] }],
        outputs: vec![chk1, coef, nb.mul(r, m[0])],
        matrices: vec![[0xAB; 32], [0xCD; 32]],
        deferred: Vec::new(),
        query_sets: Vec::new(),
        dag: nb.dag(),
    }
    .scheduled(&[
        Event::ReadClear { tag: 0x05, arity: 1 },
        Event::Squeeze,
        Event::ReadMsg { tag: 0x04, arity: 3 },
        Event::Squeeze,
        Event::ReadMsg { tag: 0x06, arity: 4 },
    ]);
    let msgs = vec![(0x05, vec![f(0x1234)]), (0x04, vec![f(11), f(13), f(17)]), (0x06, vec![f(19), f(23), f(29), f(31)])];
    Fixture { tape, map, mat, msgs }
}

/// **The owed points are sent** (`docs/recursion.md` §4.2).
/// The deferred call's object is its digest at its param. The plan gives
/// each of its arguments a point cell in `P`, after every cell `P` held,
/// and the pass ties each by a zero row: the filled witness holds, the
/// call's point cells hold what it read, and a moved point cell breaks it.
#[test]
fn the_owed_points_are_sent() {
    let fx = fixture();
    let read = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract");
    let plan = &read.plan;
    let param = MatrixMleLeaf { matrix: &fx.mat, digest: [0xCD; 32] }.param();
    assert_eq!(*plan.owed, [DeferredCall { id: "level.matrix_mle".into(), param, digest: [0xCD; 32] }]);
    assert_eq!((plan.points.len(), plan.widths.p.points), (2, 2), "one point cell an argument");
    // At flag zero: the fixture's checks are no honest run's.
    let (z, vals) = read.filled(&fx, F128::ZERO);
    read.holds(&z).expect("the point cells are what the call read");
    let c = plan.calls.iter().position(|c| c.role == Role::Deferred).expect("the deferred call");
    let args: Vec<F128> = read.tape.calls[c]
        .inputs
        .iter()
        .map(|a| match a {
            Arg::Node(n) => vals[n.index()],
            Arg::Span { .. } => unreachable!("the fixture's call reads nodes"),
        })
        .collect();
    let first = plan.widths.p.point(0);
    let sent: Vec<F128> = plan.calls[c]
        .point
        .iter()
        .map(|k| match *k {
            Coord::Cell(j) => z[plan.widths.at(Col::new(Block::P, plan.widths.p.point(j))) as usize],
            Coord::Const(x) => x,
        })
        .collect();
    assert_eq!(sent, args, "the call reads the point it read");
    let mut moved = z.clone();
    moved[plan.widths.at(Col::new(Block::P, first)) as usize] += F128::ONE;
    assert_eq!(read.holds(&moved), Err("padded wiring: constrained row 6 does not vanish".into()), "a moved point cell");
}

/// **Every committed cell is its row, at every power it is read at**: the
/// gathered witness meets `V` and `R`, and moving any one gate or tie cell
/// breaks them, the fixture reading a Frobenius power of a gate cell.
#[test]
fn every_cell_is_its_row() {
    let fx = fixture();
    let read = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract");
    assert!(read.v.entries().any(|(_, c, _)| c % 128 > 0), "the fixture reads a Frobenius power of a gate cell");
    let (z, _) = read.filled(&fx, F128::ZERO);
    read.holds(&z).expect("the gathered witness");
    let w = read.plan.widths;
    for k in 0..w.aux {
        let mut moved = z.clone();
        moved[w.at(Col::new(Block::Aux, k)) as usize] += F128::ONE;
        assert!(matches!(read.holds(&moved), Err(e) if e.ends_with("does not vanish")), "a moved cell {k}");
    }
}

/// **On its transcript's tiles, the system is the same one.** Placed on
/// its own schedule, every message sits at its payload slot and every
/// challenge at its digest-pair half; the filled witness has the same
/// gates' cells; each slot no element, no fixed byte and no accumulator
/// fills is a zero row. The checks are decided, each a row gated by the
/// validity flag: at one they must vanish, at zero they need not.
#[test]
fn a_placed_system_is_the_same_system() {
    use morps_hash::SLOTS;
    let fx = fixture();
    let read = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract");
    // At flag zero: the fixture's checks are no honest run's.
    let (z, vals) = read.filled(&fx, F128::ZERO);
    let im = morps_core::absorb::place(fx.tape.transcript().map(|(_, e)| e), Keyed::new(LABEL, &KEY));
    let at = |t: &Tape| Placement::of(t, &im).expect("places");
    let placed = extract_on(&fx.tape, &[&fx.map], &kinds(), &at).expect("extract");
    let (zp, _) = placed.filled(&fx, F128::ZERO);
    let aux = |r: &Read, z: &[F128]| {
        let at = r.plan.widths.offset(Block::Aux) as usize;
        z[at..at + r.plan.widths.aux as usize].to_vec()
    };
    assert_eq!(aux(&placed, &zp), aux(&read, &z), "the same gates' cells");
    placed.holds(&zp).expect("the gates hold and the empty slots are zero");
    for (t, &m) in placed.plan.place.msg_at.iter().enumerate() {
        let s = im.element(t).unwrap();
        assert_eq!(m as usize, SLOTS * s.block as usize + s.byte as usize / 16, "message {t}'s slot");
    }
    let filled = (0..im.values.len() / 16).count() + im.fixed.iter().map(|f| f[..128].chunks(16).filter(|c| c.iter().any(|&b| b != 0)).count()).sum::<usize>();
    // A block that opens a chained call holds its accumulator in two slots.
    let accs = morps_hash::CHAIN_SLOTS * (1..im.fixed.len()).filter(|&b| im.chained[b]).count();
    assert!(accs > 0, "the fixture chains");
    let place = at(&placed.tape);
    assert_eq!(place.zeros(), SLOTS * im.fixed.len() - filled - accs, "one zero row an empty slot");
    assert_eq!(placed.plan.widths.msg as usize, SLOTS * im.fixed.len());
    // A nonzero empty slot breaks it.
    let mut bad = zp.clone();
    bad[placed.plan.widths.at(Col::new(Block::Msg, place.empty().next().expect("an empty slot"))) as usize] = F128::ONE;
    assert_eq!(placed.holds(&bad), Err("padded wiring: constrained row 6 does not vanish".into()));

    // The decided rows are gated by the validity flag (`docs/recursion.md`
    // §8): at one they must vanish, at zero they need not.
    let vanish = read.tape.checks.iter().all(|c| vals[c.index()].is_zero());
    let (on, _) = read.filled(&fx, F128::ONE);
    assert_eq!(read.holds(&on).is_ok(), vanish, "a live child's decided rows are asked");
    assert!(!vanish && read.holds(&z).is_ok(), "the base case asks nothing of the decided rows");
}

/// An unknown leaf is refused.
#[test]
fn what_is_refused() {
    assert!(matches!(kinds().role("pcs.queries"), Err(e) if e.contains("leaf pcs.queries has no role here")));
}

/// **A node with no value in a parent is refused**: a true value and a child cell
/// are no atoms of a level's tape (the decoder refuses a level that names
/// one), so a tape that reaches one has no system.
#[test]
fn a_true_value_or_a_child_cell_is_refused() {
    let honest = fixture();
    extract(&honest.tape, &[&honest.map], &kinds()).expect("the fixture's leaves read public values");
    let with = |input: Node| {
        let mut fx = fixture();
        fx.tape.calls[0].inputs[1] = Arg::Node(fx.tape.dag.push(input));
        extract(&fx.tape, &[&fx.map], &kinds())
    };
    for (what, input) in [("a true value", Node::Truth(1)), ("a child cell", Node::Z(0))] {
        let err = with(input).err().expect(what);
        assert!(err.contains("no public atom"), "{what}: {err}");
    }
    with(Node::Msg(1)).expect("a message is public");
}

/// **`V` is the views' `Aux` block, and its Frobenius expansion is their
/// bit form.** `V · (I ⊗ Φ)` on the bits of `z`'s `Aux` cells is `V` on
/// the cells, Frobenius terms included, and the ties' view reads no cell.
/// `V`'s own streamed columns and factored eq face are its transpose and
/// apply.
#[test]
fn the_views_are_the_bit_forms() {
    use morps_sumcheck::matrix::FrobeniusExpanded;
    use morps_sumcheck::matrix::{ColumnWeight, RowWeight};
    let fx = fixture();
    let read = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract");
    let (z, _) = read.filled(&fx, F128::ONE);
    let v = read.v.clone();
    let fe = FrobeniusExpanded::new(&v);
    let w = read.plan.widths;
    assert_eq!(v.nu_cells, log2_ceil(w.aux as usize));
    assert_eq!((fe.nu_rows(), fe.nu_cols()), (2 + v.nu_view, 7 + v.nu_cells));
    assert!(v.entries().any(|(_, c, _)| c % 128 > 0), "the fixture reads a Frobenius power of a gate cell");

    let mut s = morps_core::testing::SplitMix(0x7A11);
    let x = s.point(1 << fe.nu_cols());
    let off = w.offset(Block::Aux) as usize;
    let aux_bits: Vec<F128> =
        (0..1usize << fe.nu_cols()).map(|k| if k < 128 * w.aux as usize && z[off + k / 128].bit(k % 128) { F128::ONE } else { F128::ZERO }).collect();
    let (got, on_z) = (fe.apply(&x), fe.apply(&aux_bits));
    assert_eq!(on_z, v.on_cells(&z[off..off + w.aux as usize]), "the bit form on the bits is the field form on the cells");
    for i in 0..1usize << v.nu_view {
        assert!(got[(3 << v.nu_view) | i].is_zero(), "the ties' view reads no cell");
    }

    let table = s.point(1 << fe.nu_rows());
    let want = v.apply_transpose(&table);
    let rows = RowWeight::Dense(&table);
    let scale = s.f128();
    let mut block = vec![F128::ZERO; 1 << v.nu_cols()];
    v.column_weight_block(&rows, 0, scale, &mut block);
    for (c, (b, t)) in block.iter().zip(&want).enumerate() {
        assert_eq!(*b, scale * *t, "block column {c}");
        assert_eq!(v.column_weight(&rows, c), *t, "column {c}");
    }
    let col = s.point(v.nu_cols());
    assert_eq!(v.apply_eq(&col), v.apply(&morps_field::eq_table(&col)), "the factored eq face");
    assert_eq!(v.nnz(), v.entries().count());
}

/// **A views bit form's lanes are its transpose**: its row face in power
/// form ([`FoldMatrixProver::rider_row_fixed`]) as lanes
/// (`Lanes::power`) is `Mᵀ·eq(row)` column for column, the fixture
/// reading a power past the first so both a lane term and bit weights run.
/// Stacked two high and lifted, as the deployed lincheck holds it, a claim
/// row's streamed wire (each child's block the face at that child's `eq`
/// factor) is the dense backend's.
/// **A stack of a views' copies has its sparse rows at any column point**:
/// at a column point whose child coordinate is a challenge, the
/// stack's rows (`Stacked::rider_col_fixed`) are its dense `apply_eq`, child
/// 0's block at `1 + y_c` and child 1's at `y_c`; at child coordinate zero
/// they are the block's own.
#[test]
fn a_views_stacks_sparse_rows_are_its_rows() {
    use morps_core::testing::SplitMix;
    use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted, Stacked};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    let stack = Stacked::new(OffsetLifted::new(&bits, bits.nu_rows() + 1, bits.nu_cols() + 1, 0), 2).expect("a stack of two");
    let mut s = SplitMix(0x57A0);
    let dense = |rows: Vec<(u64, F128)>| {
        let mut out = vec![F128::ZERO; 1 << stack.nu_rows()];
        for (i, x) in rows {
            out[i as usize] += x;
        }
        out
    };
    let mut col = s.point(stack.nu_cols());
    assert_eq!(dense(stack.rider_col_fixed(&col, stack.nu_rows()).expect("rows")), stack.apply_eq(&col), "a challenge child coordinate");
    let low = 1usize << bits.nu_rows();
    assert_eq!(dense(stack.rider_col_fixed(&col, bits.nu_rows()).expect("rows"))[..low], stack.apply_eq(&col)[..low], "child 0's rows alone");
    col[bits.nu_cols()] = F128::ZERO;
    assert_eq!(dense(stack.rider_col_fixed(&col, stack.nu_rows()).expect("rows")), stack.apply_eq(&col), "child coordinate zero");
}

#[test]
fn a_views_bit_forms_lanes_are_its_transpose() {
    use morps_core::channel::Prover;
    use morps_core::sym::Plain;
    use morps_core::testing::SplitMix;
    use morps_sumcheck::linrows::{self, LinStatement, Materialized, RowClaim, Streamed};
    use morps_sumcheck::matrix::{ColumnWeight, Lanes, LinLift};
    use morps_sumcheck::matrix::{FoldMatrixProver, Stacked};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    assert!(v.entries().any(|(_, c, _)| c % 128 > 0), "the fixture reads a Frobenius power of a gate cell");
    let mut s = SplitMix(0xB17C);
    let (row, scale) = (s.point(bits.nu_rows()), s.f128());
    let mut lanes = Lanes::new(1 << (bits.nu_cols() - 6));
    lanes.power(&bits.rider_row_fixed(&row).expect("power form"), &[(0, scale)]);
    lanes.sort();
    let want: Vec<F128> = bits.apply_transpose(&morps_field::eq_table(&row)).iter().map(|&x| scale * x).collect();
    assert_eq!(lanes.table(), want, "the face's lanes");

    let stack = Stacked::new(LinLift::low(&bits, bits.nu_rows() + 1, bits.nu_cols() + 1), 2).expect("a stack of two");
    let nu = stack.nu_cols();
    let words: Vec<u64> = (0..1usize << (nu - 6)).map(|_| s.word()).collect();
    let witness: Vec<F128> = (0..1usize << nu).map(|i| F128::from_u128(u128::from((words[i / 64] >> (i % 64)) & 1))).collect();
    let row = s.point(stack.nu_rows());
    let value = morps_field::dot(&stack.apply_transpose(&morps_field::eq_table(&row)), &witness);
    let (stmt, claims) = (LinStatement { digests: vec![[7u8; 32]], nu }, vec![RowClaim::new(0, row, value)]);
    let (mut dense, mut streamed) = (Prover::new(b"views-lanes", Plain), Prover::new(b"views-lanes", Plain));
    let mats: [&dyn FoldMatrixProver; 1] = [&stack];
    let _ = linrows::prove_with_riders(&stmt, &claims, &mut [], &[], &Materialized { matrices: &mats, witness: &witness, keep: 0, faces: &[] }, &mut dense);
    let lin: [&dyn ColumnWeight; 1] = [&stack];
    let _ = linrows::prove_streamed_with_riders(
        &stmt,
        &claims,
        &mut [],
        &[],
        &Streamed { matrices: &lin, words: &words, ell: 3, keep: 0, faces: &[] },
        &mut streamed,
    );
    assert_eq!(streamed.log(), dense.log(), "the stacked claim row's wire");
}

/// **A views matrix's bit form has a closed form**, and it is the bit
/// form's extension: `ViewsBits`' closed form, its `mle_rows` and the
/// generic `FrobeniusExpanded`'s agree at random points, and lifted into
/// wider cubes the placement's closed form agrees with the placement's
/// `mle_rows`.
#[test]
fn a_views_bit_form_has_a_closed_form() {
    use morps_core::testing::SplitMix;
    use morps_sumcheck::matrix::{FoldMatrixProver, FrobeniusExpanded, OffsetLifted};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let (bits, generic) = (ViewsBits::new(&v), FrobeniusExpanded::new(&v));
    let closed = bits.closed_mle().expect("a closed form");
    let mut s = SplitMix(0xB175);
    for _ in 0..4 {
        let (r, c) = (s.point(bits.nu_rows()), s.point(bits.nu_cols()));
        let want = generic.mle_rows(&[&r], &c)[0];
        assert_eq!(closed.mle(&r, &c), want);
        assert_eq!(bits.mle_rows(&[&r], &c)[0], want);
    }
    let lifted = OffsetLifted::new(&bits, bits.nu_rows() + 2, bits.nu_cols() + 3, 0);
    let placed = lifted.closed_mle().expect("the placement keeps it");
    let (r, c) = (s.point(lifted.nu_rows()), s.point(lifted.nu_cols()));
    assert_eq!(placed.mle(&r, &c), lifted.mle_rows(&[&r], &c)[0]);
}

/// **A half fixed is the same extension**: `ViewsBits`' contracted
/// partial applications (`at_row`, `at_col`) agree with its closed form
/// at random points, the other half moving, and so do the placement's,
/// whose factors move onto the fixed half.
#[test]
fn a_views_bit_form_with_a_half_fixed_is_its_extension() {
    use morps_core::testing::SplitMix;
    use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    let lifted = OffsetLifted::new(&bits, bits.nu_rows() + 2, bits.nu_cols() + 3, 0);
    let mut s = SplitMix(0xF1CE);
    for m in [&bits as &dyn FoldMatrixProver, &lifted] {
        let closed = m.closed_mle().expect("a closed form");
        let (r, c) = (s.point(m.nu_rows()), s.point(m.nu_cols()));
        let (mut at_r, mut at_c) = (m.closed_mle().expect("closed").at_row(r.clone()), m.closed_mle().expect("closed").at_col(c.clone()));
        for _ in 0..3 {
            let (r2, c2) = (s.point(m.nu_rows()), s.point(m.nu_cols()));
            assert_eq!(at_r(&c2), closed.mle(&r, &c2), "the row fixed");
            assert_eq!(at_c(&r2), closed.mle(&r2, &c), "the column fixed");
        }
    }
}

/// **A folded rider sends the closed one's scalars**: over a views bit
/// form, placed in wider cubes and not, the sparse row half
/// ([`Rider::sparse`]) in a permuted host order and the power-form column
/// half ([`Rider::power`]) in both frames send, round by round, the
/// scalars and running values the closed-form riders do, at the same
/// challenges.
#[test]
fn folded_riders_send_the_closed_riders_scalars() {
    use morps_core::claim::coords_in_host_order;
    use morps_core::testing::SplitMix;
    use morps_sumcheck::fold::{Rider, coords_from_host_order};
    use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted, PowerFrame};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    let lifted = OffsetLifted::new(&bits, bits.nu_rows() + 2, bits.nu_cols() + 3, 0);
    let mut s = SplitMix(0x5EED);
    let run = |a: &mut Rider, b: &mut Rider, n: usize, s: &mut SplitMix| {
        for round in 0..n {
            let (fa, fb) = (a.scalar(), b.scalar());
            assert_eq!(fa, fb, "round {round}'s scalar");
            let alpha = s.f128();
            a.bind(&morps_sumcheck::fold::Challenge::new(alpha), fa);
            b.bind(&morps_sumcheck::fold::Challenge::new(alpha), fb);
            assert_eq!(a.value(), b.value(), "round {round}'s running value");
        }
    };
    for m in [&bits as &dyn FoldMatrixProver, &lifted] {
        let (nr, nc) = (m.nu_rows(), m.nu_cols());
        // The row half, in a host order that binds the low half first.
        let (row, col) = (s.point(nr), s.point(nc));
        let order: Vec<usize> = (0..nr / 2).chain((nr / 2..nr).rev()).collect();
        let c = m.closed_mle().expect("closed");
        let sigma = c.mle(&row, &col);
        let (col2, ord) = (col.clone(), order.clone());
        let eval: morps_sumcheck::matrix::RiderEval = Box::new(move |x: &[F128]| c.mle(&coords_from_host_order(x, &ord), &col2));
        let beta = coords_in_host_order(&row, &order);
        let mut closed = Rider::closed(eval, beta.clone(), sigma);
        let mut sparse = Rider::sparse(m.rider_col_fixed(&col, m.nu_rows()).expect("rows"), &order, beta, sigma);
        run(&mut closed, &mut sparse, nr, &mut s);
        // The column half, the bits low (natural order) and high.
        for (frame, order) in
            [(PowerFrame::BitsLow, (0..nc).rev().collect::<Vec<usize>>()), (PowerFrame::BitsHigh, (0..7).rev().chain((7..nc).rev()).collect())]
        {
            let c = m.closed_mle().expect("closed");
            let sigma = c.mle(&row, &col);
            let (row2, ord) = (row.clone(), order.clone());
            let eval: morps_sumcheck::matrix::RiderEval = Box::new(move |x: &[F128]| c.mle(&row2, &coords_from_host_order(x, &ord)));
            let beta = coords_in_host_order(&col, &order);
            let mut closed = Rider::closed(eval, beta.clone(), sigma);
            let mut power = Rider::power(m.rider_row_fixed(&row).expect("power form"), frame, beta, sigma);
            run(&mut closed, &mut power, nc, &mut s);
        }
    }
}

/// **A raw part is the matrix's entries in bit form** (`docs/business-logic.md`
/// §3.3): the closed MLE is the expansion's plus the entries'; the sparse
/// row half and the power column half, with the short sumcheck's bits-high
/// frame, ride it as the closed rider does, and the row and column
/// contractions agree with it.
#[test]
fn a_raw_part_rides_as_its_closed_form() {
    use morps_core::claim::coords_in_host_order;
    use morps_core::testing::SplitMix;
    use morps_field::split_eq::SplitEq;
    use morps_sumcheck::fold::{Rider, coords_from_host_order};
    use morps_sumcheck::matrix::{FoldMatrixProver, PowerFrame};
    let fx = fixture();
    let plain = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let mut s = SplitMix(0x5A1D);
    let bits = 7 + plain.nu_cells;
    let mut raw: std::collections::BTreeMap<(u32, u32), F128> = Default::default();
    for _ in 0..40 {
        let (r, c) = (s.f128().lo as u32 & ((1 << plain.nu_rows()) - 1), s.f128().lo as u32 & ((1 << bits) - 1));
        raw.insert((r, c), s.f128());
    }
    let entries: Vec<(u32, u32, F128)> = raw.iter().map(|(&(r, c), &v)| (r, c, v)).collect();
    let with = plain.clone().with_raw(entries.clone()).expect("the raw part");
    let (p, m) = (ViewsBits::new(&plain), ViewsBits::new(&with));
    let (nr, nc) = (m.nu_rows(), m.nu_cols());
    let (row, col) = (s.point(nr), s.point(nc));
    let (er, ec) = (SplitEq::new(&row), SplitEq::new(&col));
    let part = entries.iter().fold(F128::ZERO, |a, &(r, c, v)| a + v * er.at(r as usize) * ec.at(c as usize));
    let sigma = m.closed_mle().expect("closed").mle(&row, &col);
    assert_eq!(sigma, p.closed_mle().expect("closed").mle(&row, &col) + part, "the raw part adds its entries");
    let run = |a: &mut Rider, b: &mut Rider, n: usize, s: &mut SplitMix| {
        for round in 0..n {
            let (fa, fb) = (a.scalar(), b.scalar());
            assert_eq!(fa, fb, "round {round}'s scalar");
            let alpha = s.f128();
            a.bind(&morps_sumcheck::fold::Challenge::new(alpha), fa);
            b.bind(&morps_sumcheck::fold::Challenge::new(alpha), fb);
            assert_eq!(a.value(), b.value(), "round {round}'s running value");
        }
    };
    let order: Vec<usize> = (0..nr / 2).chain((nr / 2..nr).rev()).collect();
    let c = m.closed_mle().expect("closed");
    let (col2, ord) = (col.clone(), order.clone());
    let eval: morps_sumcheck::matrix::RiderEval = Box::new(move |x: &[F128]| c.mle(&coords_from_host_order(x, &ord), &col2));
    let beta = coords_in_host_order(&row, &order);
    let mut closed = Rider::closed(eval, beta.clone(), sigma);
    let mut sparse = Rider::sparse(m.rider_col_fixed(&col, m.nu_rows()).expect("rows"), &order, beta, sigma);
    run(&mut closed, &mut sparse, nr, &mut s);
    let order: Vec<usize> = (0..7).rev().chain((7..nc).rev()).collect();
    let c = m.closed_mle().expect("closed");
    let (row2, ord) = (row.clone(), order.clone());
    let eval: morps_sumcheck::matrix::RiderEval = Box::new(move |x: &[F128]| c.mle(&row2, &coords_from_host_order(x, &ord)));
    let beta = coords_in_host_order(&col, &order);
    let mut closed = Rider::closed(eval, beta.clone(), sigma);
    let mut power = Rider::power(m.rider_row_fixed(&row).expect("power form"), PowerFrame::BitsHigh, beta, sigma);
    run(&mut closed, &mut power, nc, &mut s);
}

/// **A whole element in bit form is the same matrix in field form**
/// ([`Views::with_raw_folded`]): bit-form entries holding all 128 bits of one
/// element as `v·β_u`, beside partial ones (127 bits, and 128 with one
/// coefficient off), give a matrix whose bit form — its closed form,
/// `mle_rows`, `apply` and `apply_transpose`, and the shares
/// ([`Views::on_cells`] plus [`Views::raw_shares`]) — is the plain
/// matrix's plus every entry given, evaluated densely; the whole element
/// leaves the bit-form part and is one field-form entry more.
#[test]
fn a_whole_element_in_bit_form_is_held_in_field_form() {
    use morps_cart::builtin::packing_basis;
    use morps_core::testing::SplitMix;
    use morps_field::split_eq::SplitEq;
    use morps_sumcheck::matrix::FoldMatrixProver;
    let fx = fixture();
    let plain = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let mut s = SplitMix(0x0E1E);
    let (n_rows, n_cells) = (1u32 << plain.nu_rows(), 1u32 << plain.nu_cells);
    // A row and cell the field form does not read at power zero.
    let taken: std::collections::BTreeSet<(u32, u32)> = plain.entries().map(|(r, c, _)| (r as u32, c as u32)).collect();
    let (r0, c0) = (0..n_rows).flat_map(|r| (0..n_cells).map(move |c| (r, c))).find(|&(r, c)| !taken.contains(&(r, 128 * c))).expect("a free (row, cell)");
    let mut raw: std::collections::BTreeMap<(u32, u32), F128> = Default::default();
    // The whole element.
    let v = s.f128();
    for u in 0..128 {
        raw.insert((r0, 128 * c0 + u), v * packing_basis(u as usize));
    }
    // Two partial ones on other (row, cell)s: 127 bits, and 128 bits with
    // bit 5's coefficient off.
    let (r1, c1) = ((r0 + 1) % n_rows, c0);
    let (r2, c2) = (r0, (c0 + 1) % n_cells);
    let w = s.f128();
    for u in 1..128 {
        raw.insert((r1, 128 * c1 + u), w * packing_basis(u as usize));
    }
    for u in 0..128 {
        raw.insert((r2, 128 * c2 + u), w * packing_basis(u as usize) + if u == 5 { F128::ONE } else { F128::ZERO });
    }
    // Scattered entries off those three elements.
    let blocks = [(r0, c0), (r1, c1), (r2, c2)];
    while raw.len() < 3 * 128 - 1 + 40 {
        let (r, c) = (s.f128().lo as u32 & (n_rows - 1), s.f128().lo as u32 & (128 * n_cells - 1));
        if !blocks.contains(&(r, c >> 7)) {
            raw.insert((r, c), s.f128());
        }
    }
    let entries: Vec<(u32, u32, F128)> = raw.iter().map(|(&(r, c), &v)| (r, c, v)).collect();
    let with = plain.clone().with_raw_folded(entries.clone()).expect("the raw part");
    assert_eq!(with.raw().len(), entries.len() - 128, "the whole element leaves the bit-form part, the partial ones stay");
    assert_eq!(with.nnz(), plain.nnz() + 1, "the whole element is one field-form entry");
    assert!(with.entries().any(|e| e == (r0 as usize, 128 * c0 as usize, v)), "at power zero, coefficient v");

    let (p, m) = (ViewsBits::new(&plain), ViewsBits::new(&with));
    let (nr, nc) = (m.nu_rows(), m.nu_cols());
    // The dense reference: the plain bit form plus every entry given.
    let closed = m.closed_mle().expect("closed");
    for _ in 0..3 {
        let (row, col) = (s.point(nr), s.point(nc));
        let (er, ec) = (SplitEq::new(&row), SplitEq::new(&col));
        let part = entries.iter().fold(F128::ZERO, |a, &(r, c, v)| a + v * er.at(r as usize) * ec.at(c as usize));
        let want = p.closed_mle().expect("closed").mle(&row, &col) + part;
        assert_eq!(closed.mle(&row, &col), want, "the closed form");
        assert_eq!(m.mle_rows(&[&row], &col)[0], want, "mle_rows");
    }
    let x: Vec<F128> = (0..1usize << nc).map(|_| s.f128()).collect();
    let mut want = p.apply(&x);
    for &(r, c, v) in &entries {
        want[r as usize] += v * x[c as usize];
    }
    assert_eq!(m.apply(&x), want, "apply");
    let y: Vec<F128> = (0..1usize << nr).map(|_| s.f128()).collect();
    let mut want = p.apply_transpose(&y);
    for &(r, c, v) in &entries {
        want[c as usize] += v * y[r as usize];
    }
    assert_eq!(m.apply_transpose(&y), want, "apply_transpose");
    // The shares off a cells vector: its bits are the bit form's columns.
    let cells: Vec<F128> = (0..n_cells).map(|_| s.f128()).collect();
    let bit = |col: usize| if (cells[col >> 7].to_u128() >> (col & 127)) & 1 == 1 { F128::ONE } else { F128::ZERO };
    let bits: Vec<F128> = (0..1usize << nc).map(bit).collect();
    let mut got = with.on_cells(&cells);
    for (r, x) in with.raw_shares(bit) {
        got[r as usize] += x;
    }
    let mut want = plain.on_cells(&cells);
    for &(r, c, v) in &entries {
        want[r as usize] += v * bits[c as usize];
    }
    assert_eq!(got, want, "the shares");
}

/// **The views' one-pass faces are the walks they replace**, on the
/// fixture's `V` (which reads a power past the first): several claims' row
/// halves in a host's order at once ([`ViewsBits::rows_in_host_order`]) are
/// each claim's [`FoldMatrixProver::rider_col_fixed`] list moved into that
/// order and sorted, in the order the matrix keeps and in another, and a
/// presorted rider over one sends the scalars of [`Rider::sparse`] over the
/// other; the cell-walked power form
/// ([`FoldMatrixProver::rider_row_fixed`]) is the entries contracted
/// against `eq(row, ·)` and summed column by column; and the shares at a
/// point ([`Views::eq_dot_on_conjugates`]), off weighted conjugates
/// ([`Conjugates::weighted`]), are the weighted shares' dot with `eq`.
#[test]
fn the_one_pass_views_faces_are_the_walks() {
    use morps_core::testing::SplitMix;
    use morps_sumcheck::fold::Rider;
    use morps_sumcheck::matrix::FoldTable;
    use std::collections::BTreeMap;
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    let (nr, nc) = (bits.nu_rows(), bits.nu_cols());
    let mut s = SplitMix(0x0E5A);

    // The row halves: the host order the SC consumer rides in, then
    // another (placed afresh), then the first again (the kept placement).
    let cols: Vec<Vec<F128>> = (0..3).map(|_| s.point(nc)).collect();
    let col_refs: Vec<&[F128]> = cols.iter().map(Vec::as_slice).collect();
    let sc_order: Vec<usize> = (0..nr - 2).rev().chain([nr - 2, nr - 1]).collect();
    let other: Vec<usize> = (0..nr / 2).chain((nr / 2..nr).rev()).collect();
    for order in [&sc_order, &other, &sc_order] {
        let fused = bits.rows_in_host_order(&col_refs, order);
        assert_eq!(fused.len(), cols.len());
        for (col, got) in cols.iter().zip(&fused) {
            let rows = bits.rider_col_fixed(col, bits.nu_rows()).expect("rows");
            let n = order.len();
            let moved: Vec<(u64, F128)> = rows.iter().map(|&(x, val)| ((0..n).fold(0u64, |y, b| y | (((x >> order[n - 1 - b]) & 1) << b)), val)).collect();
            let FoldTable::Sparse { entries: want, .. } = FoldTable::sparse(n, moved) else { unreachable!() };
            assert_eq!(*got, want, "a claim's rows in the host's order");
            let beta = s.point(n);
            let sigma = s.f128();
            let mut a = Rider::sparse(rows, order, beta.clone(), sigma);
            let mut b = Rider::sparse_presorted(got.clone(), beta, sigma);
            for round in 0..n {
                let (fa, fb) = (a.scalar(), b.scalar());
                assert_eq!(fa, fb, "round {round}'s scalar");
                let alpha = s.f128();
                a.bind(&morps_sumcheck::fold::Challenge::new(alpha), fa);
                b.bind(&morps_sumcheck::fold::Challenge::new(alpha), fb);
            }
            assert_eq!(a.value(), b.value());
        }
    }

    // The power form, at two rows (the second past the row cache).
    for _ in 0..2 {
        let row = s.point(nr);
        let er = morps_field::eq_table(&row);
        let mut want: BTreeMap<u64, F128> = BTreeMap::new();
        for (r, c, coef) in v.entries() {
            *want.entry(c as u64).or_insert(F128::ZERO) += coef * er[r];
        }
        let want: Vec<(u64, F128)> = want.into_iter().filter(|e| !e.1.is_zero()).collect();
        let got = bits.rider_row_fixed(&row).expect("power form");
        assert_eq!((got.nu_cols, &*got.entries), (nc, &want), "the power form is the row's contraction");
    }

    // The shares at a point, off two cells vectors weighted.
    let cells: Vec<Vec<F128>> = (0..2).map(|_| s.point(1 << v.nu_cells)).collect();
    let (x0, x1) = (v.conjugates(&cells[0]), v.conjugates(&cells[1]));
    let w = [s.f128(), s.f128()];
    let x = Conjugates::weighted(&[(w[0], &x0), (w[1], &x1)]);
    let (on0, on1) = (v.on_cells(&cells[0]), v.on_cells(&cells[1]));
    let n = 1usize << v.nu_view;
    let point = s.point(v.nu_view);
    let e = morps_field::eq_table(&point);
    for vi in 0..4 {
        let want = (0..n).fold(F128::ZERO, |a, i| a + e[i] * (w[0] * on0[vi * n + i] + w[1] * on1[vi * n + i]));
        assert_eq!(v.eq_dot_on_conjugates(&x, vi * n, &point), want, "view {vi}'s shares at the point");
    }
    // The conjugates over the kept read columns are the terms' powers.
    let mut want = vec![F128::ZERO; on0.len()];
    for (r, c, coef) in v.entries() {
        want[r] += coef * cells[0][c >> 7].frobenius((c & 127) as u32);
    }
    assert_eq!(on0, want, "the shares are the terms at their powers");
}

/// **A bit form's row face is its extension at the row** (`PowerTable::mle`):
/// the power table `rider_row_fixed` builds, read at a column point, is
/// `mle_rows` there, for the bit form and for it lifted into a larger cube.
#[test]
fn a_power_table_reads_the_bit_forms_extension() {
    use morps_core::testing::SplitMix;
    use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted};
    let fx = fixture();
    let v = extract(&fx.tape, &[&fx.map], &kinds()).expect("extract").v;
    let bits = ViewsBits::new(&v);
    let lifted = OffsetLifted::new(&bits, bits.nu_rows() + 2, bits.nu_cols() + 3, 0);
    let mut s = SplitMix(0xFACE);
    for m in [&bits as &dyn FoldMatrixProver, &lifted] {
        for _ in 0..3 {
            let (row, col) = (s.point(m.nu_rows()), s.point(m.nu_cols()));
            let face = m.rider_row_fixed(&row).expect("power form");
            assert_eq!(face.mle(&col), m.mle_rows(&[&row], &col)[0], "the face at the column point");
        }
    }
}

/// **An application's atom and its column invert** (`RestShape::atom_of`):
/// every atom of each tile, the one, the network parameter and the own state
/// come back from their column, and a column inside no block, or past one,
/// names none; a parameter past the public block's has no column. The
/// atoms' order is their columns' order, strictly.
#[test]
fn an_atoms_column_reads_back() {
    let rest = RestShape { app: Some(AppBlocks { lg_pre: 5, lg_dig: 3, lg_child: 2 }), lg_msg: 6, lg_ch: 4, lg_f: 3, lg_g: 3, lg_tie: 2, params: 1 };
    assert!(rest.atom_col(Atom::Param(1)).is_err(), "a second parameter of a block of one");
    let tile = |lg: usize| 0..(128u32 << lg);
    let atoms = [Atom::One, Atom::Param(0), Atom::Own(0), Atom::Own(1)]
        .into_iter()
        .chain(tile(5).map(Atom::Preimage))
        .chain(tile(3).map(Atom::Digest))
        .chain(tile(2).map(Atom::ChildState));
    let mut last = None;
    for a in atoms {
        let col = rest.atom_col(a).expect("a column");
        assert_eq!(rest.atom_of(col), Ok(a), "{a:?}");
        assert!(last.is_none_or(|(l, c)| l < a && c < col), "{a:?} after {last:?}: the atoms' order is the columns'");
        last = Some((a, col));
    }
    let past = (rest.app_at() + (1 << 5) + (1 << 3) + (1 << 2)) << 7;
    for col in [1, rest.public(0).expect("the one") << 7 | 1, rest.msg(0).expect("a message") << 7, past] {
        assert!(matches!(rest.atom_of(col), Err(e) if e.contains("is no application atom's")), "column {col} names an atom");
    }
    assert!(matches!(RestShape { app: None, ..rest }.atom_of(0), Err(e) if e.contains("a shape with no application")), "no application, no atom");
}
