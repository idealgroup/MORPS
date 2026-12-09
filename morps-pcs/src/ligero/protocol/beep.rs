//! The opening's out-of-domain samples (`docs/beep-opening.md`): a round's
//! points and answers ([`RoundSamples`]), the prover's row values and sample
//! tables ([`row_values`], [`SampleTables`]), and the terminal's `B̃(ξ)`
//! ([`b_tilde`]). The commitment's sample (round 1) is
//! [`crate::zk::Pcs`]'s `sample`; rounds 2 … ν run in the row rounds
//! ([`super::prove_committed`], [`super::verify_row_half`]), §3.2.

use super::*;
use crate::ligero::layout::SAMPLES;
use morps_core::cs::SampleAnswers;
use morps_field::ZipEq;
use morps_sumcheck::sumcheck::pair_sums;

/// One fold round's samples (`docs/beep-opening.md` §2): the points
/// `z_{j,s}` and the answers `b_{j,s,i}`, sample `s` on half `i` of `g_{j−1}`.
#[derive(Clone, Debug)]
pub struct RoundSamples<V> {
    /// The points, `z_{j,1}` then `z_{j,2}`.
    pub z: [V; SAMPLES],
    /// The answers, `b[s][i]`.
    pub b: [[V; 2]; SAMPLES],
}

impl<V: Arith> RoundSamples<V> {
    /// The round's points and its [`SampleAnswers`]' elements.
    pub fn of(z: [V; SAMPLES], m: &[V]) -> Self {
        Self { z, b: [[m[0].clone(), m[1].clone()], [m[2].clone(), m[3].clone()]] }
    }

    /// The commitment's sample as [`morps_core::cs::read_sample`] read it.
    ///
    /// # Errors
    ///
    /// A sample of another shape than [`sample_shape`]'s.
    pub fn read(s: &morps_core::cs::Sample<V>) -> Result<Self, VerifyError> {
        match (&s.points[..], &s.answers[..]) {
            ([z1, z2], m) if m.len() == SampleAnswers::ARITY => Ok(Self::of([z1.clone(), z2.clone()], m)),
            _ => Err(VerifyError::Setup(format!("a commitment's sample of {} points and {} answers", s.points.len(), s.answers.len()))),
        }
    }

    /// The round's addition to the running claim once `γ_j` is drawn
    /// (§3.1): `Σ_s γ_{j,s}·(b_{j,s,0} + α_j·(b_{j,s,0} + b_{j,s,1}))`.
    pub fn claim(&self, alpha: &V, gamma: &[V; SAMPLES]) -> V {
        self.b.iter().zip_eq(gamma).fold(V::zero(), |acc, ([b0, b1], g)| acc.add(&g.mul(&b0.add(&alpha.mul(&b0.add(b1))))))
    }
}

/// The commitment's sample's shape: two points and one [`SampleAnswers`].
pub const fn sample_shape() -> morps_core::cs::SampleShape {
    morps_core::cs::SampleShape { points: SAMPLES, answers: 1 }
}

/// **The commitment's sample**, the prover's half (`docs/beep-opening.md`
/// §3.2 rows 1–2), on the handle that sent the cap: two points squeezed,
/// then the evader on the commitment's two halves sent in the clear.
/// Returns the points, which [`super::prove_committed`] takes.
pub fn send_sample<S: morps_core::sym::Sinks>(cmt: &Committed, p: &mut Prover<S>) -> [F128; SAMPLES] {
    let nu_c = cmt.layout.nu_cols();
    p.run_phase(morps_core::cs::SAMPLE, 1, |k| {
        let z = [k.challenge(), k.challenge()];
        let [b1, b2] = z.map(|z| halves(&folded_values(&cmt.layout, &cmt.cells, z, &[]), (0..nu_c).fold(z, |x, _| x.square())));
        k.clear_message(SampleAnswers::new([b1[0], b1[1], b2[0], b2[1]]));
        z
    })
}

/// **`B̃(ξ)`** (`docs/beep-opening.md` §3.1): `Σ_{j,s} γ_{j,s}·R_{j,s}·C_{j,s}`
/// over the rounds' points `z` and batches `gamma` (round `j` at index
/// `j − 1`), the row challenges `alphas` in binding order and the column
/// point `xi_lsb`; `ν_c = |ξ|`. Squares are free (AGENTS §7): every
/// `z^{2^e}` is one.
pub fn b_tilde<V: Arith>(z: &[[V; SAMPLES]], gamma: &[[V; SAMPLES]], alphas: &[V], xi_lsb: &[V]) -> V {
    let (nu, nu_c) = (alphas.len(), xi_lsb.len());
    let mut out = V::zero();
    for (j, (zj, gj)) in z.iter().zip_eq(gamma).enumerate() {
        for (z, g) in zj.iter().zip_eq(gj) {
            // `z^{2^e}` for `e < ν_c + ν − j − 1`, by squaring.
            let mut pow = Vec::with_capacity(nu_c + nu);
            pow.push(z.clone());
            for e in 1..nu_c + nu - j - 1 {
                pow.push(pow[e - 1].square());
            }
            let one = V::one();
            let factor = |x: &V, p: &V| one.add(&x.mul(&one.add(p)));
            // `C`: column bit `b` weighs `z^{2^b}`.
            let c = xi_lsb.iter().enumerate().map(|(b, x)| factor(x, &pow[b])).reduce(|a, f| a.mul(&f)).unwrap_or_else(V::one);
            // `R`: row bit `x_{j+1+b}` weighs `z^{2^{ν_c + ν − j − 2 − b}}`
            // (round `j + 1`, 1-based, is `alphas[j]`).
            let r = alphas[j + 1..].iter().enumerate().map(|(b, a)| factor(a, &pow[nu_c + nu - j - 2 - b])).reduce(|a, f| a.mul(&f));
            let rc = r.map_or(c.clone(), |r| r.mul(&c));
            out = out.add(&g.mul(&rc));
        }
    }
    out
}

/// **The row values** `E_y(z) = Σ_c m_y[c]·z^{π(c)}` of every committed row
/// (`docs/beep-opening.md` §5.1), over the row's whole message. One pass
/// over the cells against a table of `z`'s powers at the positions.
pub(super) fn row_values(layout: &Layout, cells: &Cells, z: F128) -> Vec<F128> {
    let pw = position_powers(layout, z);
    (0..layout.n_rows).map(|y| morps_field::dot(cells.row(y), &pw)).collect()
}

/// `z^{π(pc)}` for every coefficient `pc < K` ([`Layout::position`]): the
/// powers `z^k`, `k < 2^{ν_c}`, by one product each, then gathered.
pub(super) fn position_powers(layout: &Layout, z: F128) -> Vec<F128> {
    let mut pows = Vec::with_capacity(1usize << layout.nu_cols());
    let mut x = F128::ONE;
    for _ in 0..1usize << layout.nu_cols() {
        pows.push(x);
        x *= z;
    }
    (0..layout.msg_len()).map(|pc| pows[layout.position(pc)]).collect()
}

/// A word's evader `φ_z` on its two halves (§2), the word given by its rows'
/// values `g` (`2·half` of them, ghost rows zero): row `k` of a half weighs
/// `zrow^k`, `zrow = z^{2^{ν_c}}`.
pub(super) fn halves(g: &[F128], zrow: F128) -> [F128; 2] {
    let half = g.len() / 2;
    let mut out = [F128::ZERO; 2];
    for (o, h) in out.iter_mut().zip_eq(g.chunks(half)) {
        let mut w = F128::ONE;
        for &v in h {
            *o += w * v;
            w *= zrow;
        }
    }
    out
}

/// The row values of `z` folded by `alphas` ([`row_values`], then
/// [`fold_column`] a challenge): `g_j`'s rows' values, `2^{ν−j}` of them.
pub(super) fn folded_values(layout: &Layout, cells: &Cells, z: F128, alphas: &[F128]) -> Vec<F128> {
    let mut g = row_values(layout, cells, z);
    g.resize(1usize << layout.nu(), F128::ZERO);
    for &a in alphas {
        let half = g.len() / 2;
        fold_column(&mut g, half, a);
        g.truncate(half);
    }
    g
}

/// **The sample terms' tables** (`docs/beep-opening.md` §3.1, §5.1 item 2):
/// per sample with `γ` drawn, its word's row values `g` and its row weights
/// `w = γ·zrow^k`, both over the remaining row cube; a row round adds their
/// pair sums to the round's and folds them by its challenge. `w` ends at
/// `γ·R`, the sample's column weight's scale.
#[derive(Default)]
pub(super) struct SampleTables {
    tabs: Vec<(Vec<F128>, Vec<F128>, F128)>,
}

impl SampleTables {
    /// A sample whose `γ` was drawn: its folded values `g` and point `z`.
    pub(super) fn push(&mut self, g: Vec<F128>, z: F128, gamma: F128, nu_c: usize) {
        let zrow = (0..nu_c).fold(z, |x, _| x.square());
        let mut w = Vec::with_capacity(g.len());
        let mut x = gamma;
        for _ in 0..g.len() {
            w.push(x);
            x *= zrow;
        }
        self.tabs.push((g, w, z));
    }

    /// The round's `[c₀, lead]` over the tables at their current length.
    pub(super) fn sums(&self) -> [F128; 2] {
        self.tabs.iter().fold([F128::ZERO; 2], |acc, (g, w, _)| {
            let h = g.len() / 2;
            let [c0, lead] = pair_sums(&g[..h], &g[h..], &w[..h], &w[h..]);
            [acc[0] + c0, acc[1] + lead]
        })
    }

    /// The round's `g(1) = Σ g_hi·w_hi`, for the honest checks.
    #[cfg(debug_assertions)]
    pub(super) fn g1(&self) -> F128 {
        self.tabs.iter().fold(F128::ZERO, |acc, (g, w, _)| {
            let h = g.len() / 2;
            g[h..].iter().zip_eq(&w[h..]).fold(acc, |a, (&x, &y)| a + x * y)
        })
    }

    /// Fold every table by `a`.
    pub(super) fn fold(&mut self, a: F128) {
        for (g, w, _) in &mut self.tabs {
            let half = g.len() / 2;
            fold_column(g, half, a);
            fold_column(w, half, a);
            g.truncate(half);
            w.truncate(half);
        }
    }

    /// The column weights after the row rounds: `B(c) = Σ γ·R·z^c` over the
    /// `2^{ν_c}` cube, added into `mu`.
    pub(super) fn add_columns(&self, mu: &mut [F128]) {
        for (g, w, z) in &self.tabs {
            debug_assert!(g.len() == 1 && w.len() == 1, "the row rounds bound every row variable");
            let mut x = w[0];
            for m in mu.iter_mut() {
                *m += x;
                x *= *z;
            }
        }
    }
}
