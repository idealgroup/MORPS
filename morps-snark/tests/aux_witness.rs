//! **The child verifier's `Aux`, as the parent commits it**: the
//! deployed workload's child, its compiled tape extracted in its padded
//! meaning as `V` and `R` (`morps_snark::recursion::honest::views`), and the matrices
//! the SC consumer claims on, emitted as CART files and read back by the
//! decider.

use crate::scratch::Scratch;

use morps_cart::store::MatrixStore;
use morps_cart::{AlignedBytes, Artifact};
use morps_core::F128;
use morps_core::claim::MapVal;
use morps_core::testing::SplitMix;
use morps_decider::matrix_mle;
use morps_snark::recursion::cart::{FROBENIUS, SC_REST, SC_REST_BITS, SC_VIEWS, SC_VIEWS_BITS, frobenius_artifact, sc_digests, sc_matrices_artifact};
use morps_snark::recursion::consumer::Sc;
use morps_snark::recursion::fixtures::deployed_case;
use morps_snark::wiring::padded::AppRows;
use morps_sumcheck::matrix::{FoldMatrixProver, FrobeniusExpanded, frobenius_encode};

use crate::workload::deployed as workload;

/// **The child's verifier fills from its proof.** The deployed workload's
/// child — a padded selector level, its compiled tape recorded through its
/// opening's row half — extracts, and `z` filled from the child's own proof, its
/// deferred calls answered from its matrices and vectors, satisfies every
/// gate. `Aux` is the gates' cells; `V` is its views' `Aux` block. The
/// sizes are printed.
#[test]
fn the_childs_verifier_fills_from_its_proof() {
    let child = &workload().children[0];
    child.gates(child.z()).expect("the gates hold on the child's own values");
    let widths = &child.plan.widths;
    assert_eq!(child.aux().len(), widths.aux as usize);
    let (_, [v, _]) = child.own_views();
    assert!(v.entries().all(|(_, c, _)| c >> 7 < widths.aux as usize), "every entry of V on an Aux cell");
    println!(
        "child: Aux {} cells = {} bits, widths {:?}; V: {} rows × {} columns, nnz {}, {} distinct powers",
        widths.aux,
        128 * widths.aux as usize,
        widths,
        1usize << v.nu_rows(),
        1usize << v.nu_cols(),
        v.nnz(),
        v.entries().map(|(_, c, _)| c % 128).collect::<std::collections::BTreeSet<_>>().len(),
    );
}

/// **The SC consumer's matrices, from files.** `V` and `R`
/// ([`sc_matrices_artifact`]) and `Φ` ([`frobenius_artifact`]) parse, each
/// under its name, and a decider's store holding the two files evaluates
/// each by its content hash to the extension of the object it was emitted
/// from. The digests a level declares for them are the two bit forms' and
/// the child's `level.system`'s, a file of its own ([`sc_digests`]). And the split a consumer runs on `V`'s bit form closes on the
/// files alone: `Ṽ_bits(r, (s, c)) = Σ_k Ṽ(r, (k, c))·Φ̃(k, s)`, the
/// right side read from the two files.
#[test]
fn the_sc_matrices_are_read_back_from_their_files() {
    let w = workload();
    let child = &w.children[0];
    let row = Sc::row_map(&child.plan, &w.layout, 0).expect("the child's row map");
    let rest_shape = Sc::of(&w.layout, 0, &Default::default(), &child.plan, row).expect("the consumer").shape.rest;
    let [v, rest] = morps_snark::recursion::honest::views(&child.artifact, &child.plan, &rest_shape, &AppRows::default()).expect("V and R");
    let (sc, phi) = (sc_matrices_artifact(&v, &rest).expect("the SC matrices emit"), frobenius_artifact().expect("Φ emits"));
    let hash = |bytes: &[u8], name: &str| {
        let a = AlignedBytes::from_slice(bytes);
        let art = Artifact::parse(&a).expect("parses");
        let m = art.matrix_named(name).expect(name);
        m.content_hash()
    };
    let mut store = MatrixStore::new();
    store.add("sc.cart".into(), AlignedBytes::from_slice(&sc)).expect("the SC file indexes");
    store.add("frobenius.cart".into(), AlignedBytes::from_slice(&phi)).expect("Φ's file indexes");
    let file = |name: &str, bytes: &[u8], x: &[F128], y: &[F128]| {
        store.with_matrix(&hash(bytes, name), |m| matrix_mle(m, x, y).expect("evaluates")).expect("the store holds it")
    };

    let mut s = SplitMix(0x5CA7);
    let (x, y) = (s.point(v.nu_rows()), s.point(v.nu_cols()));
    assert_eq!(file(SC_VIEWS, &sc, &x, &y), v.mle_rows(&[&x], &y)[0], "V");
    let (k, u) = (s.point(7), s.point(7));
    assert_eq!(file(FROBENIUS, &phi, &k, &u), frobenius_encode().mle(&k, &u), "Φ");
    let (x, y) = (s.point(rest.nu_rows()), s.point(rest.nu_cols()));
    assert_eq!(file(SC_REST, &sc, &x, &y), rest.mle_rows(&[&x], &y)[0], "R");
    // The digests a level declares: the two bit forms' and the child's
    // `level.system`'s.
    let [dv, dw, dr] = sc_digests(&sc, &child.middle).expect("the SC digests");
    let (_, system_hash) = child.files.system.as_ref().expect("the child's level.system");
    assert_eq!(&dw, system_hash, "the middle matrix is the child's level.system");
    let over = |bits: &[u8; 32], field: &str| store.with_matrix(bits, |m| m.content_hash_over(&hash(&sc, field))).expect("the store holds it");
    assert_eq!(over(&dv, SC_VIEWS), Some(dv), "V's bit form is a Frob over V");
    assert_eq!(over(&dr, SC_REST), Some(dr), "R's bit form is a Frob over R");
    assert!(dv != dr && dv != hash(&sc, SC_VIEWS), "a bit form's digest is its own");

    // The split's terminal, from the files: one claim on V at each
    // Boolean power, one on Φ at that power.
    let (r, col) = (s.point(v.nu_rows()), s.point(v.nu_cols()));
    let bits = FrobeniusExpanded::new(&v).mle_rows(&[&r], &col)[0];
    let (slot, cells) = col.split_at(7);
    let powers: std::collections::BTreeSet<usize> = v.entries().map(|(_, c, _)| c % 128).collect();
    let at = |k: usize| -> Vec<F128> { (0..7).map(|b| if (k >> b) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect() };
    let split = powers.iter().fold(F128::ZERO, |acc, &k| {
        let kp = at(k);
        let on_v = file(SC_VIEWS, &sc, &r, &[kp.as_slice(), cells].concat());
        acc + on_v * file(FROBENIUS, &phi, &kp, slot)
    });
    assert_eq!(split, bits, "V_bits' extension is Σ_k Ṽ(r, (k, c))·Φ̃(k, s) over the files");
    println!(
        "SC file {} bytes (V nnz {}, {} powers; the middle matrix, the child's level.system, {} nonzeros), Φ file {} bytes",
        sc.len(),
        v.nnz(),
        powers.len(),
        child.middle.nonzeros().iter().sum::<usize>(),
        phi.len()
    );
}

/// **The SC consumer's bit forms are `Frob` nodes in the SC file**
/// (`docs/cart-format.md` §5.5). Each hashes to the digest a level declares
/// for its bit form, a `Frob` over its field form; the store's evaluation of
/// it at random points is the live prover-side object's, `FrobeniusExpanded`
/// over the views, and the file's own operations apply it as the live object
/// does.
#[test]
fn the_bit_forms_are_frob_nodes_a_store_answers() {
    use morps_core::claim::Placement;
    let w = workload();
    let child = &w.children[0];
    let row = Sc::row_map(&child.plan, &w.layout, 0).expect("the child's row map");
    let rest_shape = Sc::of(&w.layout, 0, &Default::default(), &child.plan, row).expect("the consumer").shape.rest;
    let [v, rest] = morps_snark::recursion::honest::views(&child.artifact, &child.plan, &rest_shape, &AppRows::default()).expect("V and R");
    let sc = sc_matrices_artifact(&v, &rest).expect("the SC matrices emit");
    let hash = |bytes: &[u8], name: &str| {
        let a = AlignedBytes::from_slice(bytes);
        let art = Artifact::parse(&a).expect("parses");
        art.matrix_named(name).expect(name).content_hash()
    };
    let dir = Scratch::new("aux-witness-bits");
    dir.put("sc.cart", &sc);
    let store = MatrixStore::from_files(morps_decider::Dir::read(dir.dir()).expect("the directory reads").carts).expect("the directory's store");
    let [dv, _, dr] = sc_digests(&sc, &child.middle).expect("the SC digests");
    let mut s = SplitMix(0xB175);
    for (name, bits, inner, form) in [(SC_VIEWS, dv, SC_VIEWS_BITS, &v), (SC_REST, dr, SC_REST_BITS, &rest)] {
        let field = hash(&sc, name);
        assert_eq!(hash(&sc, inner), bits, "{name}: the node is what the level declares");
        assert_eq!(store.with_matrix(&bits, |m| m.content_hash_over(&field)).expect("held"), Some(bits), "{name}: a Frob over its field form");
        let live = FrobeniusExpanded::new(form);
        let (x, y) = (s.point(live.nu_rows()), s.point(live.nu_cols()));
        let got = morps_decider::leaf::mle(&store, &bits, Placement::Own, &x, &y).expect("the store evaluates the bit form");
        assert_eq!(got, live.mle_rows(&[&x], &y)[0], "{name}: the bit form's extension is the live object's");
    }
    // The file's applies are the live object's, both ways.
    {
        let a = AlignedBytes::from_slice(&sc);
        let sa = Artifact::parse(&a).expect("parses");
        let bits = sa.matrix_named(SC_VIEWS_BITS).expect("the bit form");
        let live = FrobeniusExpanded::new(&v);
        let u = s.point(1usize << live.nu_cols());
        assert_eq!(bits.apply(&u).expect("applies"), live.apply(&u), "apply");
        let r = s.point(1usize << live.nu_rows());
        assert_eq!(bits.apply_transpose(&r).expect("applies"), live.apply_transpose(&r), "the transpose");
    }
}

/// **The deployed proof commits `Aux`, then `D`, and one lincheck reads
/// `Aux` through its views**.
///
/// The committed run ([`morps_snark::recursion::proof::deployed_words`]) is the
/// child verifier's `Aux` cells, 128 bits each in the packing basis, then
/// `D` from [`morps_iop::keccak::dense::DenseLayout::start`], and at a
/// full-width region the run is the box's own bits. The views' bit form,
/// `V · (I ⊗ Φ)`, lifted into the level's witness cube at its low corner
/// ([`LinLift`]), is one more matrix of the level's lincheck: a claim
/// row on it, valued from the field side alone — each stacked row's
/// `Aux` share ([`morps_snark::wiring::padded::Views::on_cells`]) at the
/// row point — rides the streamed prover over the real `2^22` bits and
/// verifies, and the one evaluation it leaves is the committed bits' own
/// `w̃(r)`. So a view's claim is affine in `Aux`'s share, and nothing
/// but the lincheck's rows are added.
#[test]
fn the_deployed_run_is_aux_then_d_and_the_lincheck_reads_aux() {
    use morps_core::channel::{Prover, Verifier};
    use morps_core::mle::eval_bits;
    use morps_core::sym::{Native, Plain};
    use morps_core::testing::bound;
    use morps_field::eq_table;
    use morps_iop::keccak::dense::pack;
    use morps_snark::PackedWitness;
    use morps_snark::recursion::proof::deployed_words;
    use morps_sumcheck::linrows::{self, LinStatement, RowClaim, Streamed};
    use morps_sumcheck::matrix::{ColumnWeight, LinLift};

    let w = workload();
    let (_, [v, _]) = w.children[0].own_views();
    let fe = FrobeniusExpanded::new(&v);
    let c = deployed_case(w);
    let grid = morps_core::cs::Pcs::grid(&c.pcs);
    assert_eq!(c.case.unpack.dense.aux_cells(), c.aux.len());
    assert_eq!(c.aux, w.children[0].aux(), "the case commits the child's own Aux");
    let words = deployed_words(&c.case.unpack.dense, &grid, &c.dense, &c.aux, &morps_iop::keccak::live::Live::ones(1, 0)).expect("the run packs");
    let nu = c.case.cfg.dims.1;
    assert_eq!(words.len() * 64, 1usize << nu, "the words are the witness cube");
    assert!(v.nu_cols() <= nu, "the views' bit form fits the cube");

    // The run: Aux's cells, then D, at the box's own bits.
    for (k, x) in c.aux.iter().enumerate() {
        assert_eq!((words[2 * k], words[2 * k + 1]), (x.lo, x.hi), "Aux cell {k}");
    }
    let d = pack(&c.case.unpack.dense, &c.dense, &morps_iop::keccak::live::Live::ones(1, 0)).expect("D packs");
    let s = c.case.unpack.dense.start() / 64;
    assert_eq!(&words[s..s + d.len()], &d[..], "D from the start");
    assert!(words[s + d.len()..].iter().all(|&x| x == 0), "nothing past the run");

    // One claim row on the lifted views, valued in the field.
    let lifted = LinLift::low(&fe, v.nu_rows(), nu);
    let shares = v.on_cells(&c.aux);
    let mut rng = SplitMix(0xA0C5 ^ 128);
    let row = rng.point(v.nu_rows());
    let value = eq_table(&row).iter().zip(&shares).fold(F128::ZERO, |a, (e, x)| a + *e * *x);
    let claims = vec![RowClaim::new(0, row, value)];
    let stmt = LinStatement { digests: vec![[0xA5; 32]], nu };
    let lmats: Vec<&dyn ColumnWeight> = vec![&lifted];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&lifted];
    let t0 = std::time::Instant::now();
    let mut tp = Prover::over(bound(b"aux-lincheck", &(&stmt, &claims)), Plain);
    let (pout, _) = linrows::prove_streamed_with_riders(
        &stmt,
        &claims,
        &mut [],
        &[],
        &Streamed { matrices: &lmats, words: &words, ell: PackedWitness::ell_for(nu), keep: 0, faces: &[] },
        &mut tp,
    );
    let took = t0.elapsed();
    let mut tv = Verifier::over(bound(b"aux-lincheck", &(&stmt, &claims)), Native, morps_core::wire::ProofReader::new(tp.log()));
    let tv_claims = claims.assume_fixed();
    let out = linrows::check(&stmt, &tv_claims, &mats, &mut tv).expect("the lincheck verifies").read_out();
    assert_eq!(out, pout);
    assert_eq!(out.eval, eval_bits(&words, nu, &out.r), "the one w̃(r) is the committed bits'");
    let mut bad = claims.clone();
    bad[0].value += F128::ONE;
    let mut tb = Verifier::over(bound(b"aux-lincheck", &(&stmt, &bad)), Native, morps_core::wire::ProofReader::new(tp.log()));
    let tb_claims = bad.assume_fixed();
    assert_eq!(linrows::check(&stmt, &tb_claims, &mats, &mut tb).err(), Some(morps_core::VerifyError::Reject { at: "lincheck", index: 0 }), "a moved share");
    println!(
        "run {} bits ({} Aux + {} D) in a 2^{nu} cube; the Aux views' claim row streamed in {took:?}",
        c.case.unpack.dense.run_bits(),
        c.case.unpack.dense.start(),
        c.case.unpack.dense.n_bits()
    );
}
