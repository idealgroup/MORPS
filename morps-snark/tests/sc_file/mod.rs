//! **The SC file against the writers that make it** (`docs/setup-phase.md`
//! §3.1): the prover's copy of `V`, `R` and the child's `level.system` reads
//! back from its CART file and folds as the extraction's and the compile's
//! do. Shared by `all` and the slow `fixed_point` binary.

use morps_core::F128;
use morps_core::testing::SplitMix;
use morps_snark::recursion::cart::{sc_digests, sc_matrices_artifact, views_of};
use morps_snark::recursion::consumer::ScMatrices;
use morps_snark::system::{system_artifact, system_of};
use morps_snark::wiring::padded::{Views, ViewsBits};
use morps_sumcheck::matrix::FoldMatrixProver;

/// `a` and `b`, the same matrix read two ways: their faces equal at random
/// points, field and bit form, the closed MLE among them.
fn folds_alike(a: &Views, b: &Views, what: &str, s: &mut SplitMix) {
    assert_eq!((a.nu_rows(), a.nu_cols()), (b.nu_rows(), b.nu_cols()), "{what}: its dims");
    let w: Vec<F128> = (0..1usize << a.nu_cols()).map(|_| s.f128()).collect();
    assert!(a.apply(&w) == b.apply(&w), "{what}: apply");
    let w: Vec<F128> = (0..1usize << a.nu_rows()).map(|_| s.f128()).collect();
    assert!(a.apply_transpose(&w) == b.apply_transpose(&w), "{what}: apply_transpose");
    let (r, c) = (s.point(a.nu_rows()), s.point(a.nu_cols()));
    assert!(a.apply_eq(&c) == b.apply_eq(&c), "{what}: apply_eq");
    let (ba, bb) = (ViewsBits::new(a), ViewsBits::new(b));
    assert_eq!(ba.closed_mle().expect("a closed form").mle(&r, &c), bb.closed_mle().expect("a closed form").mle(&r, &c), "{what}: closed MLE");
    assert_eq!(ba.rider_col_fixed(&c, ba.nu_rows()), bb.rider_col_fixed(&c, bb.nu_rows()), "{what}: rider_col_fixed");
}

/// `mats`, the prover's copy, is the extraction's `views` and `rest` and
/// the compile's `level.system`: [`views_of`] over their file gives the
/// extraction's matrices, entry for entry, slot for slot; both fold as the
/// extraction's, at random points; the digests are the file's; and the file
/// written back from the copy is the file, byte for byte. Then
/// [`system_of`] round-trips `level.system`.
pub fn agrees(mats: &ScMatrices, views: &Views, rest: &Views, seed: u64) {
    let mut s = SplitMix(seed);
    let bytes = sc_matrices_artifact(views, rest).expect("the SC file emits");
    let [(v, dv), (r, dr)] = views_of(&bytes, (views.nu_view, views.nu_cells, rest.nu_cells)).expect("the SC file reads back");
    assert!(v == *views, "views_of's V is the extraction's");
    assert!(r == *rest, "views_of's R is the extraction's");
    assert!(*mats.views == v, "the prover's V is the file's");
    assert!(*mats.rest == r, "the prover's R is the file's");
    for (a, b, what) in [(&*mats.views, views, "V"), (&*mats.rest, rest, "R")] {
        folds_alike(a, b, what, &mut s);
    }
    assert_eq!([dv, dr], [mats.digests.views, mats.digests.rest], "the bit forms' digests are the file's");
    assert_eq!(sc_digests(&bytes, &mats.middle).expect("the digests"), mats.digests.into_array());
    assert_eq!(sc_matrices_artifact(&mats.views, &mats.rest).expect("the copy writes"), bytes, "the copy writes the file back");
    let bytes = morps_cart::AlignedBytes::from_slice(&system_artifact(&mats.middle).expect("level.system emits"));
    let file = morps_cart::CartFile::new(bytes).expect("level.system parses");
    let (system, id) = system_of(&file).expect("level.system reads back");
    assert!(system == *mats.middle, "system_of round-trips level.system");
    assert_eq!(file.artifact().matrix(id).expect("its matrix").content_hash(), mats.digests.middle, "its digest");
}
