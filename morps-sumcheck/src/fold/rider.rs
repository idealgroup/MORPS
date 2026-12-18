//! Committed claims riding another sumcheck's rounds.

use super::*;
use morps_field::ZipEq;

/// A committed claim riding another sumcheck's rounds
/// (`docs/matrix-folding.md` §3 "Riders", §13): the prover's half of §3's
/// stream, carried by the IOP sumcheck that already walks the claim's
/// variables, one `Rider` a stage (rows, then columns). Each round it sends
/// one scalar after the host's message and before the host's challenge, and
/// binds the host's variable with the host's challenge.
///
/// ## Bodies
///
/// The identity a rider runs on names its table only through its
/// multilinear extension `t̃`. With `α_0 … α_{k−1}` the challenges bound so
/// far and `β` the zeroizers, after `k` rounds the running value is
///
/// $$ \sigma_k = \tilde t(\beta_0, …, \beta_{n-1-k}, \alpha_{k-1}, …, \alpha_0) $$
///
/// and round `k`'s scalar is that evaluation summed over the variable at
/// position `n − 1 − k`:
///
/// $$ f_k = \tilde t(x \mid b = 0) + \tilde t(x \mid b = 1), \quad
///    x_l = \beta_l \ (l < n-1-k), \quad x_{n-1-i} = \alpha_i \ (i < k). $$
///
/// So a rider needs an evaluator, `β` and the challenges, not a table.
/// [`Rider::new`] folds the dense table; [`Rider::closed`] evaluates a
/// closure once a round (and once more at round 0 for the offset). Both
/// send the same scalars and carry the same running value.
///
/// ## A false claim
///
/// A rider proves what it is given: the step `σ + (α + β)·f` keeps the
/// **offset** `σ_k − t̃(x_k)` the same every round (`docs/matrix-folding.md`
/// §3), so a false claim's offset reaches the terminal, where the verifier
/// refuses it. A setup's filler proves over such claims by design
/// (`docs/setup-phase.md` §3.3). A closed body reads the offset once, at round
/// 0, and sends `f = (σ + offset + u)·β⁻¹`, the table's scalar at any
/// offset. Debug builds check that every round keeps the offset.
pub struct Rider {
    body: RiderBody,
    beta: Vec<F128>,
    sigma: F128,
    round: usize,
    /// `σ − t̃` at the rider's point, read at round 0 ([`keep_offset`]).
    offset: F128,
}

/// A [`Rider`]'s ways of holding its table.
enum RiderBody {
    /// The table itself, folded a variable a round, beside `eq(β, ·)`
    /// over the variables still unbound ([`StrippedStream`]).
    Dense(StrippedStream),
    /// The extension as a closure over the rider's own variable order,
    /// LSB-first, beside the challenges bound so far in binding order.
    Closed { eval: RiderEval, alphas: Vec<F128> },
    /// The table's nonzeros, held weighted by the rider's point and folded
    /// a variable a round ([`Rider::sparse`], [`Weighted`]).
    Sparse(Weighted),
    /// A bit form's column half while its cell variables bind, the bits low
    /// ([`PowerFrame::BitsLow`]): `a(c) = Σ_k (Φ·eq(β_bits))[k]·W(k, c)`
    /// folded over the cells. When the cells are bound, `W` (shared) is read
    /// once more at their point (`alphas`) and the body becomes
    /// [`RiderBody::Dense`] over the bits.
    PowerLow { a: Weighted, entries: std::sync::Arc<Vec<(u64, F128)>>, raw: std::sync::Arc<Vec<(u64, F128)>>, alphas: Vec<F128> },
    /// A bit form's column half while its bit variables bind, the bits high
    /// ([`PowerFrame::BitsHigh`]): `Φ` folded over the bound bits (`phi`, `len`
    /// entries a power, borrowed from [`frobenius_encode`] until the first bit
    /// binds), the cells' zeroizers applied to `W` once (`omega`). When the
    /// bits are bound it becomes [`RiderBody::Sparse`] over the cells.
    PowerHigh { entries: std::sync::Arc<Vec<(u64, F128)>>, omega: Vec<F128>, phi: std::borrow::Cow<'static, [F128]>, len: usize, z: Zeroizer },
    /// Two tables summed: a bit form's power half and its raw entries, each
    /// bound as its own body ([`Rider::power`] with [`PowerTable::raw`]).
    Both(Box<RiderBody>, Box<RiderBody>),
}

impl Rider {
    /// A claim's row half as a rider over its host's rounds. The table is
    /// `M·eq(cols)` cut to the host's low `2^n_host` rows
    /// (`n_host = order.len()`, the claim's own rows) and permuted into the
    /// host's binding order; a sparse table when the matrix offers one
    /// ([`FoldMatrixProver::rider_col_fixed`]); or, with a closed form, no
    /// table: the point is zero-extended to the matrix's rows ([`cube_point`])
    /// and the permutation moves onto the point ([`coords_from_host_order`]).
    /// Its zeroizers are the claim's rows in the host's order
    /// ([`RiderIn::rows_of`] is the verifier's side). `order` is the host's
    /// binding order over the low `n_host` row variables.
    pub fn rows_of(m: &dyn FoldMatrixProver, claim: &MatClaim, order: &[usize]) -> Self {
        let (n_host, col_point, value) = (order.len(), claim.at.cols(), claim.value);
        let beta = claim.at.rows_in(order);
        // A table the rider folds, where the matrix has one.
        if let Some(rows) = m.rider_col_fixed(&cube_point(col_point, m.nu_cols()), n_host) {
            return Self::sparse(rows, order, beta, value);
        }
        match m.closed_mle() {
            Some(c) => {
                let col = cube_point(col_point, m.nu_cols());
                let nu_r = m.nu_rows();
                let order = order.to_vec();
                let mut f = c.at_col(col);
                Self::closed(Box::new(move |x: &[F128]| f(&cube_point(&coords_from_host_order(x, &order), nu_r))), beta, value)
            }
            None => {
                let mut t = m.apply_eq(col_point);
                t.truncate(1 << n_host);
                Self::new(in_host_order(&t, order), beta, value)
            }
        }
    }

    /// A claim's column half, riding a host over the columns (the lincheck)
    /// from `sigma`, the value its row half left: the table is `Mᵀ·eq(row)` at
    /// the host's landing row, a bit form's power form
    /// ([`FoldMatrixProver::rider_row_fixed`]), or the closed form's
    /// `M̃(row, ·)`; its zeroizers are `col_point`, bound in natural order, top
    /// first. `row` spans the matrix's rows ([`crate::eqmat::EqSum::table`]
    /// asserts the length).
    pub fn cols_of(m: &dyn FoldMatrixProver, row: &[F128], col_point: &[F128], sigma: F128) -> Self {
        if let Some(t) = (col_point.len() == m.nu_cols()).then(|| m.rider_row_fixed(&cube_point(row, m.nu_rows()))).flatten() {
            return Self::power(t, PowerFrame::BitsLow, col_point.to_vec(), sigma);
        }
        match m.closed_mle() {
            Some(c) => {
                let nu_c = m.nu_cols();
                let mut f = c.at_row(cube_point(row, m.nu_rows()));
                Self::closed(Box::new(move |x: &[F128]| f(&cube_point(x, nu_c))), col_point.to_vec(), sigma)
            }
            None => {
                let mut at = crate::eqmat::EqSum::new();
                at.push(F128::ONE, row.to_vec());
                Self::new(m.transpose_eq(&at), col_point.to_vec(), sigma)
            }
        }
    }

    /// A stage over `table` (`2^n` entries) with zeroizers `beta` (`n`
    /// coordinates, LSB-first) and running value `sigma`.
    pub fn new(table: Vec<F128>, beta: Vec<F128>, sigma: F128) -> Self {
        assert_eq!(table.len(), 1usize << beta.len(), "a rider's table spans its variables");
        Self::start(RiderBody::Dense(StrippedStream::new(table, &beta)), beta, sigma)
    }

    /// Every body's stage at round 0.
    fn start(body: RiderBody, beta: Vec<F128>, sigma: F128) -> Self {
        Self { body, beta, sigma, round: 0, offset: F128::ZERO }
    }

    /// The same stage with no table: `eval` is the table's multilinear
    /// extension at a point in the rider's own variable order (LSB-first, as
    /// `beta`), and `sigma` the running value entering the host: `eval(β)` for
    /// a true claim, off it by the claim's offset for a false one ([`Rider`],
    /// "A false claim").
    pub fn closed(eval: RiderEval, beta: Vec<F128>, sigma: F128) -> Self {
        Self::start(RiderBody::Closed { eval, alphas: Vec::new() }, beta, sigma)
    }

    /// The same stage over a sparse table: `entries` the table's nonzeros in
    /// its natural variable order, `(index, value)` sorted by index, and
    /// `order` the host's binding order over its first `order.len()` variables
    /// ([`morps_core::claim::coords_in_host_order`]); an entry with an index bit past them is
    /// dropped (the zero coordinate a closed form pads there). `beta` is in the
    /// host's order. The table folds over its nonzeros alone and the zeroizers
    /// are held in two halves; the scalars are the dense stage's.
    pub fn sparse(entries: Vec<(u64, F128)>, order: &[usize], beta: Vec<F128>, sigma: F128) -> Self {
        let n = order.len();
        assert_eq!(beta.len(), n, "a rider's zeroizers span its host's variables");
        let identity = order.iter().enumerate().all(|(i, &o)| o == n - 1 - i);
        let moved: Vec<(u64, F128)> = entries
            .into_iter()
            .filter(|e| e.0 >> n == 0)
            .map(|(x, v)| {
                if identity {
                    return (x, v);
                }
                let y = (0..n).fold(0u64, |y, b| y | (((x >> order[n - 1 - b]) & 1) << b));
                (y, v)
            })
            .collect();
        let FoldTable::Sparse { entries, .. } = FoldTable::sparse(n, moved) else { unreachable!("a sparse table") };
        Self::sparse_presorted(entries, beta, sigma)
    }

    /// [`Self::sparse`] over entries already in the host's order: the
    /// table's nonzeros indexed in the host's binding order (the top bit
    /// bound first), sorted, each index once — what [`Self::sparse`] builds
    /// from a table in its natural order, here with no permutation and no
    /// sort. A fixed matrix whose rows' host order is known ahead emits its
    /// table so (`morps_snark::wiring::padded::ViewsBits::rows_in_host_order`).
    /// `beta` is in the host's order and spans the table's variables.
    pub fn sparse_presorted(entries: Vec<(u64, F128)>, beta: Vec<F128>, sigma: F128) -> Self {
        let n = beta.len();
        debug_assert!(
            entries.windows(2).all(|w| w[0].0 < w[1].0) && entries.iter().all(|e| e.0 >> n == 0 && !e.1.is_zero()),
            "a presorted rider's entries are nonzero, sorted, each once, inside the cube"
        );
        Self::start(RiderBody::Sparse(Weighted::new(entries, &beta)), beta, sigma)
    }

    /// A bit form's column half over its power form ([`PowerTable`]): `beta`
    /// in the rider's own order, which `frame` names. The same scalars as the
    /// dense or closed stage over `M̃(row, ·)`, from `W`'s nonzeros and `Φ`,
    /// never a table over the bits.
    pub fn power(table: PowerTable, frame: PowerFrame, beta: Vec<F128>, sigma: F128) -> Self {
        let n = table.nu_cols;
        assert_eq!(beta.len(), n, "a rider's zeroizers span the matrix's columns");
        assert!(n >= LOG_PACKING, "a bit form has seven bit variables");
        let m = n - LOG_PACKING;
        let phi = frobenius_encode();
        let raw_entries = table.raw.clone();
        let body = match frame {
            PowerFrame::BitsLow => {
                // A cell's value: its powers against `Φ·eq(β_bits)`, its raw
                // entries against `eq(β_bits)`, the two lists merged by cell.
                let eq_beta = eq_table(&beta[..LOG_PACKING]);
                let phi_beta = crate::matrix::power_weights(&beta[..LOG_PACKING]);
                let at = |x: u64, w: &[F128]| w[(x as usize) & (PACKING - 1)];
                let mut raw = raw_entries.iter().map(|&(x, v)| (x >> LOG_PACKING, v * at(x, &eq_beta))).peekable();
                let mut a: Vec<(u64, F128)> = Vec::new();
                for &(x, v) in table.entries.iter() {
                    let c = x >> LOG_PACKING;
                    crate::matrix::sum_runs(std::iter::from_fn(|| raw.next_if(|e| e.0 < c)), &mut a);
                    crate::matrix::sum_runs([(c, v * at(x, &phi_beta))], &mut a);
                }
                crate::matrix::sum_runs(raw, &mut a);
                a.retain(|e| !e.1.is_zero());
                let body = RiderBody::PowerLow { a: Weighted::new(a, &beta[LOG_PACKING..]), entries: table.entries, raw: raw_entries, alphas: Vec::new() };
                return Self::start(if m == 0 { Self::power_low_done(body, &beta) } else { body }, beta, sigma);
            }
            PowerFrame::BitsHigh => {
                // `ω[k] = Σ_c eq(β_cells, c)·W(k, c)`, one pass.
                let omega = cell_contraction(&table.entries, &beta[..m]);
                RiderBody::PowerHigh {
                    entries: table.entries,
                    omega,
                    phi: std::borrow::Cow::Borrowed(&phi.entries),
                    len: PACKING,
                    z: Zeroizer::dense(&beta[m..]),
                }
            }
        };
        let body = if raw_entries.is_empty() {
            body
        } else {
            // The rider's order is the cells low, the bits above: the list,
            // sorted by `128·c + u`, dealt out by bit keeps each bit's cells
            // in order, so it is sorted with no sort.
            let mut start = [0usize; PACKING + 1];
            for &(x, _) in raw_entries.iter() {
                start[(x as usize & (PACKING - 1)) + 1] += 1;
            }
            for u in 0..PACKING {
                start[u + 1] += start[u];
            }
            let mut at: Vec<(u64, F128)> = vec![(0, F128::ZERO); raw_entries.len()];
            for &(x, v) in raw_entries.iter() {
                let u = x as usize & (PACKING - 1);
                at[start[u]] = ((x >> LOG_PACKING) | ((u as u64) << m), v);
                start[u] += 1;
            }
            debug_assert!(at.windows(2).all(|w| w[0].0 < w[1].0), "a bit form's raw entries, sorted and each once");
            RiderBody::Both(Box::new(body), Box::new(RiderBody::Sparse(Weighted::new(at, &beta))))
        };
        Self::start(body, beta, sigma)
    }

    /// [`RiderBody::PowerLow`] once its cells are bound: `W` at the cells'
    /// point is one value a power, and the table over the bits is `Φ` applied
    /// to it.
    fn power_low_done(body: RiderBody, beta: &[F128]) -> RiderBody {
        let RiderBody::PowerLow { entries, raw, alphas, .. } = body else { unreachable!("a PowerLow body") };
        // The cells bind top first: the point, LSB-first, is `alphas`
        // reversed.
        let point: Vec<F128> = alphas.iter().rev().copied().collect();
        let wf: [F128; PACKING] = cell_contraction(&entries, &point).try_into().expect("a cell's powers");
        // The raw entries are over the bits already.
        let mut table = cell_contraction(&raw, &point);
        for (t, w) in table.iter_mut().zip_eq(morps_cart::builtin::phi_combine(&wf)) {
            *t += w;
        }
        RiderBody::Dense(StrippedStream::new(table, &beta[..LOG_PACKING]))
    }

    /// This round's scalar: `Σ_j eq(β_low, j)·(t_lo[j] + t_hi[j])`, the
    /// eq-stripped round message of §3.
    pub fn scalar(&mut self) -> F128 {
        let Self { body, beta, sigma, round, offset } = self;
        let cur = beta.len() - 1 - *round;
        match body {
            RiderBody::Dense(stream) => {
                let f = stream.scalar();
                #[cfg(debug_assertions)]
                keep_offset(offset, *sigma, stream.low_dot() + beta[cur] * f, *round);
                f
            }
            RiderBody::Closed { eval, alphas } => {
                // `x = β_{<cur} ‖ b ‖ α_{k−1} … α_0`: the low
                // coordinates zeroized, this round's at `cur`, the bound
                // challenges above it newest-first.
                let mut x = Vec::with_capacity(beta.len());
                x.extend_from_slice(&beta[..cur]);
                x.push(F128::ZERO);
                x.extend(alphas.iter().rev().copied());
                let u = eval(&x);
                // One evaluation a round: the table's value at `x | b = β_cur` is
                // `u + β_cur·f`, which is `σ` plus the offset, so
                // `f = (σ + offset + u)·β_cur⁻¹`. At `β_cur = 0` the second evaluation
                // is taken.
                if *round == 0 {
                    *offset = *sigma + eval(beta);
                }
                let f = match beta[cur].invert() {
                    Some(inv) => (*sigma + *offset + u) * inv,
                    None => {
                        x[cur] = F128::ONE;
                        u + eval(&x)
                    }
                };
                if cfg!(debug_assertions) {
                    x[cur] = F128::ONE;
                    assert_eq!(f, u + eval(&x), "a closed rider's scalar at round {round} is not its table's");
                }
                f
            }
            part => {
                let (u, f) = Self::part_scalars(part);
                if cfg!(debug_assertions) {
                    keep_offset(offset, *sigma, u + beta[cur] * f, *round);
                }
                f
            }
        }
    }

    /// A sparse-like body's `(u, f)`: the round's two sums.
    fn part_scalars(body: &mut RiderBody) -> (F128, F128) {
        match body {
            RiderBody::PowerLow { a: w, .. } | RiderBody::Sparse(w) => w.scalars(),
            RiderBody::PowerHigh { omega, phi, len, z, .. } => {
                z.sum_top();
                let h = *len / 2;
                let (mut u, mut f) = (Acc256::zero(), Acc256::zero());
                for (k, &o) in omega.iter().enumerate() {
                    if o.is_zero() {
                        continue;
                    }
                    let row = &phi[k * *len..(k + 1) * *len];
                    let (mut lo, mut both) = (Acc256::zero(), Acc256::zero());
                    z.mac_run(0, &row[..h], &[], &mut lo);
                    z.mac_run(0, &row[..h], &row[h..], &mut both);
                    u.mac(o, lo.reduce());
                    f.mac(o, both.reduce());
                }
                (u.reduce(), f.reduce())
            }
            RiderBody::Both(a, b) => {
                let ((ua, fa), (ub, fb)) = (Self::part_scalars(a), Self::part_scalars(b));
                (ua + ub, fa + fb)
            }
            RiderBody::Dense(_) | RiderBody::Closed { .. } => unreachable!("a dense or closed rider has no part scalars"),
        }
    }

    /// Bind a sparse-like body's top variable; a power-high body whose bits
    /// are bound becomes sparse over the cells (`beta` the rider's zeroizers).
    fn bind_part(body: &mut RiderBody, c: &Challenge, beta: &[F128]) {
        let alpha = c.alpha;
        match body {
            RiderBody::Sparse(w) => w.fold(c),
            RiderBody::PowerHigh { entries, phi, len, .. } => {
                let h = *len / 2;
                *phi = std::borrow::Cow::Owned(morps_core::mle::fold_rows(phi, *len, alpha));
                *len = h;
                if h == 1 {
                    // The bits are bound: the table over the cells is `W`
                    // against `Φ` at their point.
                    let m = beta.len() - LOG_PACKING;
                    let cells = entries.iter().map(|&(x, v)| (x >> LOG_PACKING, v * phi[(x as usize) & (PACKING - 1)])).collect();
                    let FoldTable::Sparse { entries, .. } = FoldTable::sparse(m, cells) else { unreachable!("a sparse table") };
                    *body = RiderBody::Sparse(Weighted::new(entries, &beta[..m]));
                }
            }
            RiderBody::Both(a, b) => {
                Self::bind_part(a, c, beta);
                Self::bind_part(b, c, beta);
            }
            _ => unreachable!("a body with no part binding"),
        }
    }

    /// Bind the round's variable to the host's challenge.
    pub fn bind(&mut self, c: &Challenge, f: F128) {
        let alpha = c.alpha;
        let cur = self.beta.len() - 1 - self.round;
        self.sigma = rider_step(&self.sigma, &alpha, &self.beta[cur], &f);
        match &mut self.body {
            RiderBody::Dense(stream) => stream.bind(alpha),
            RiderBody::Closed { alphas, .. } => alphas.push(alpha),
            RiderBody::PowerLow { a, alphas, .. } => {
                a.fold(c);
                alphas.push(alpha);
                if a.log_len == 0 {
                    let body = std::mem::replace(&mut self.body, RiderBody::Closed { eval: Box::new(|_| F128::ZERO), alphas: Vec::new() });
                    self.body = Self::power_low_done(body, &self.beta);
                }
            }
            part => Self::bind_part(part, c, &self.beta),
        }
        self.round += 1;
    }

    /// The running value: after every round, the table's value at the
    /// host's point.
    pub fn value(&self) -> F128 {
        self.sigma
    }
}

/// A host round's challenge `α` as its riders bind it, with `1/(1 + α)`
/// inverted at most once a round, by the first weighted rider that folds
/// (docs/weighted-riders.md §3); `None` at `α = 1`.
pub struct Challenge {
    alpha: F128,
    inv: std::sync::OnceLock<Option<F128>>,
}

impl Challenge {
    /// The round's challenge, nothing inverted yet.
    pub fn new(alpha: F128) -> Self {
        Self { alpha, inv: std::sync::OnceLock::new() }
    }

    /// `α`.
    pub fn alpha(&self) -> F128 {
        self.alpha
    }

    /// `1/(1 + α)`, `None` at `α = 1`.
    fn one_plus_inv(&self) -> Option<F128> {
        *self.inv.get_or_init(|| (F128::ONE + self.alpha).invert())
    }
}

/// Where a coordinate of a rider's point is `0` or `1`, [`Weighted`]
/// weights at this public element instead (docs/weighted-riders.md §3).
const OFF_CUBE: F128 = F128::new(2, 0);

/// A sparse table held weighted by its point `β` (docs/weighted-riders.md
/// §3): the entries of `W̃ = T·eq(β′, ·)/scale`, `β′` the point with its
/// coordinates in `{0, 1}` moved to [`OFF_CUBE`], whose indicator is a mask
/// on the index. A round's scalar is sums over the entries and three
/// products; a fold is one product by a constant an entry with a high half.
struct Weighted {
    log_len: usize,
    entries: Vec<(u64, F128)>,
    scale: F128,
    coords: Vec<Coord>,
    /// The coordinates of `β` in `{0, 1}`, and `β`'s bits there.
    mask: u64,
    bits: u64,
}

/// A [`Weighted`] table's coordinate `i`: `β′_i`, `[1/(1 + β′_i), 1/β′_i]`,
/// and the product of `1/eq(β′_j, β_j)` over the coordinates `j < i` in
/// `{0, 1}`, the factor the mask fixes.
struct Coord {
    point: F128,
    inv: [F128; 2],
    fixed: F128,
}

impl Weighted {
    /// Sorted nonzero `entries` over `2^{β.len()}` indices, weighted: two
    /// products an entry, and one batch inversion.
    fn new(entries: Vec<(u64, F128)>, beta: &[F128]) -> Self {
        let on_cube = |b: F128| b.is_zero() || b == F128::ONE;
        let point: Vec<F128> = beta.iter().map(|&b| if on_cube(b) { OFF_CUBE } else { b }).collect();
        let (mut mask, mut bits) = (0u64, 0u64);
        for (i, &b) in beta.iter().enumerate().filter(|(_, b)| on_cube(**b)) {
            mask |= 1 << i;
            bits |= u64::from(b == F128::ONE) << i;
        }
        let eq = morps_field::split_eq::SplitEq::new(&point);
        let entries = entries.into_iter().map(|(x, v)| (x, v * eq.at(x as usize))).collect();
        let mut flat: Vec<F128> = point.iter().flat_map(|&b| [F128::ONE + b, b]).collect();
        morps_field::kernels::invert_all(&mut flat).expect("a point off the cube has no zero factor");
        let mut fixed = F128::ONE;
        let coords = point
            .iter()
            .zip_eq(flat.as_chunks::<2>().0)
            .enumerate()
            .map(|(i, (&point, &inv))| {
                let c = Coord { point, inv, fixed };
                if (mask >> i) & 1 == 1 {
                    fixed *= inv[((bits >> i) & 1) as usize];
                }
                c
            })
            .collect();
        Self { log_len: beta.len(), entries, scale: F128::ONE, coords, mask, bits }
    }

    /// The round's `(u, f)`: the low half's share of the running value and
    /// the scalar, both today's (docs/weighted-riders.md §3).
    fn scalars(&self) -> (F128, F128) {
        let c = self.log_len - 1;
        let h = 1u64 << c;
        let (m, p) = (self.mask & (h - 1), self.bits & (h - 1));
        let split = self.entries.partition_point(|e| e.0 < h);
        let sum = |es: &[(u64, F128)]| es.iter().filter(|e| e.0 & m == p).fold(F128::ZERO, |a, e| a + e.1);
        let Coord { inv: [i0, i1], fixed, .. } = self.coords[c];
        let s = self.scale * fixed;
        let u = s * i0 * sum(&self.entries[..split]);
        (u, u + s * i1 * sum(&self.entries[split..]))
    }

    /// Bind the top variable at `alpha`: `W̃′ = W̃_0 + κ·W̃_1`, the factor
    /// into `scale`; at `alpha = 1` the high half alone.
    fn fold(&mut self, ch: &Challenge) {
        let alpha = ch.alpha;
        let c = self.log_len - 1;
        let h = 1u64 << c;
        let Coord { point, inv: [i0, i1], .. } = self.coords[c];
        self.entries = match ch.one_plus_inv() {
            Some(a1) => {
                let kappa = alpha * (F128::ONE + point) * i1 * a1;
                self.scale *= (F128::ONE + alpha) * i0;
                morps_field::by_constant!(kappa, self.entries.len(), |mul| merge_halves(&self.entries, h, |lo, hi| if hi.is_zero() {
                    lo
                } else {
                    lo + mul(hi)
                }))
            }
            None => {
                self.scale *= i1;
                let split = self.entries.partition_point(|e| e.0 < h);
                self.entries[split..].iter().map(|&(x, v)| (x - h, v)).collect()
            }
        };
        self.log_len -= 1;
    }
}

/// `ω[k] = Σ_c eq(point, c)·W(k, c)` over a power form's sorted entries
/// `(128·c + k, value)`: a cell's entries are consecutive, so its zeroizer
/// value is read once for the run.
fn cell_contraction(entries: &[(u64, F128)], point: &[F128]) -> Vec<F128> {
    let zc = Zeroizer::split(point);
    let mut out = vec![F128::ZERO; PACKING];
    let mut i = 0;
    while i < entries.len() {
        let c = entries[i].0 >> LOG_PACKING;
        let e = zc.at(c as usize);
        while i < entries.len() && entries[i].0 >> LOG_PACKING == c {
            let (x, v) = entries[i];
            out[(x as usize) & (PACKING - 1)] += v * e;
            i += 1;
        }
    }
    out
}

/// A rider's round, checked in debug builds ([`Rider`], "A false claim"):
/// `at = u + β·f` is the table's value at the rider's point entering the
/// round; `σ − at` is the claim's offset, read at round 0, and every later
/// round must keep it.
fn keep_offset(offset: &mut F128, sigma: F128, at: F128, round: usize) {
    if round == 0 {
        *offset = sigma + at;
    }
    assert_eq!(sigma + at, *offset, "rider out of sync at round {round}");
}

/// A table in a host's binding order. A [`Rider`] binds its top variable
/// each round; a host that binds `order[i]` at round `i` (a permutation of
/// the table's variables, LSB-first) is ridden by the table whose top bit
/// is `order[0]`, next `order[1]`, and so on.
pub fn in_host_order<T: Clone + Default>(table: &[T], order: &[usize]) -> Vec<T> {
    let n = order.len();
    assert_eq!(table.len(), 1usize << n, "a host order names every variable");
    let mut out = vec![T::default(); table.len()];
    for (j, t) in table.iter().enumerate() {
        let k = order.iter().enumerate().fold(0usize, |acc, (i, &c)| acc | (((j >> c) & 1) << (n - 1 - i)));
        out[k] = t.clone();
    }
    out
}

/// [`morps_core::claim::coords_in_host_order`]'s inverse: a point in a host's binding order,
/// back in the table's own variable order. A closed-form [`Rider`] applies
/// it before it evaluates.
pub fn coords_from_host_order<T: Clone + Default>(host: &[T], order: &[usize]) -> Vec<T> {
    let n = order.len();
    assert_eq!(host.len(), n, "a host order names every coordinate");
    let mut out = vec![T::default(); n];
    for (b, x) in host.iter().enumerate() {
        out[order[n - 1 - b]] = x.clone();
    }
    out
}

/// A rider as the verifier holds it: its zeroizers over the host's
/// variables (LSB-first, in the verifier's domain) and its running value
/// entering the host.
#[derive(Clone, Debug)]
pub struct RiderIn<V> {
    /// One zeroizer per variable of the host.
    pub betas: Vec<V>,
    /// The running value entering the host.
    pub sigma: V,
}

impl<V> morps_core::claim::MapVal for RiderIn<V> {
    type V = V;
    type Out<W> = RiderIn<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<RiderIn<W>, E> {
        Ok(RiderIn { betas: self.betas.iter().map(&mut *f).collect::<Result<_, E>>()?, sigma: f(&self.sigma)? })
    }
}

impl<V: Clone> RiderIn<V> {
    /// A claim's row half riding a host that binds its rows in `order`
    /// ([`Rider::rows_of`]): the claim's rows in the host's order, from
    /// its value.
    pub fn rows_of(claim: &MatClaim<V>, order: &[usize]) -> Self {
        Self { betas: claim.at.rows_in(order), sigma: claim.value.clone() }
    }
}

/// The verifier's rider round, in any domain: `σ + (α + β)·f`.
pub fn rider_step<V: Arith>(sigma: &V, alpha: &V, beta: &V, f: &V) -> V {
    sigma.add(&alpha.add(beta).mul(f))
}

/// Riders' scalars for one round, as their own phase of [`FOLD_SHAPE`]
/// between the host's message and its challenge (no phase without riders).
/// Returns the scalars as computed, which the riders bind with.
pub fn send_rider_scalars<S: Sinks>(riders: &mut [Rider], ch: &mut Prover<S>) -> Vec<F128> {
    if riders.is_empty() {
        return Vec::new();
    }
    let fs: Vec<F128> = riders.iter_mut().map(|r| r.scalar()).collect();
    ch.run_phase(FOLD_SHAPE, fs.len(), |k| {
        for &f in &fs {
            k.message(FoldScalar::new([f]));
        }
    });
    fs
}

/// The verifier's half of [`send_rider_scalars`]: read one round's `n`
/// rider scalars off the handle's stream; no phase when `n` is zero.
pub fn read_rider_scalars<D: Domain>(v: &mut Verifier<D>, n: usize) -> Result<Vec<D::Val>, VerifyError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    v.run_phase(FOLD_SHAPE, n, |src| (0..n).map(|_| Ok(src.scalar::<FoldScalar>()?)).collect())
}

/// One host round's riders, prover side, after the host's message: their
/// scalars ([`send_rider_scalars`]), the host's challenge, and every rider
/// bound with it. Returns the challenge.
pub fn ride<S: Sinks>(riders: &mut [Rider], ch: &mut Prover<S>) -> F128 {
    let fs = send_rider_scalars(riders, ch);
    let alpha = Challenge::new(ch.challenge());
    for (rd, &f) in riders.iter_mut().zip_eq(&fs) {
        rd.bind(&alpha, f);
    }
    alpha.alpha
}

/// One host round's riders, verifier side ([`ride`]'s mirror): read their
/// scalars (one per entry of `values`), squeeze the host's challenge, then
/// advance each rider's running value by [`rider_step`] at its zeroizer for
/// host round `round` (`betas[len − 1 − round]`). Returns the challenge
/// (the `draw` of [`Verifier::phased_sum_rounds`]).
pub fn ride_check<'a, D: Domain>(
    v: &mut Verifier<D>,
    riders: impl IntoIterator<Item = &'a RiderIn<D::Val>>,
    values: &mut [D::Val],
    round: usize,
) -> Result<D::Val, VerifyError>
where
    D::Val: 'a,
{
    let fs = read_rider_scalars(v, values.len())?;
    let alpha = v.challenge();
    for ((val, f), rd) in values.iter_mut().zip_eq(&fs).zip_eq_lazy(riders) {
        *val = rider_step(val, &alpha, &rd.betas[rd.betas.len() - 1 - round], f);
    }
    Ok(alpha)
}

/// **Two riders of one host whose claims are at one point**
/// (`docs/matrix-folding.md` §13.14): each round the pair's chain
/// `σ_first + w·σ_second` receives exactly one prover scalar,
/// `f_first + w·f_second`, and advances at that round's one zeroizer, which
/// both members share. Which riders pair is the caller's shape: the
/// verifier's step reads the first's zeroizer for both, so a pair of claims
/// apart on a coordinate does not land.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RiderPair {
    /// The first rider, by index into the host's riders.
    pub first: usize,
    /// The second, past the first.
    pub second: usize,
}

impl RiderPair {
    /// Whether `pairs` are pairs of `n` riders, no rider in two.
    pub fn well_formed(pairs: &[RiderPair], n: usize) -> bool {
        let mut seen = vec![false; n];
        pairs
            .iter()
            .all(|p| p.first < p.second && p.second < n && !std::mem::replace(&mut seen[p.first], true) && !std::mem::replace(&mut seen[p.second], true))
    }

    /// The scalars `n` riders under `pairs` send a round.
    pub fn round_scalars(pairs: &[RiderPair], n: usize) -> usize {
        n - pairs.len()
    }
}

/// The riders' chains under `pairs`: each rider alone, or a pair at its
/// first's place.
pub fn units(n: usize, pairs: &[RiderPair]) -> Vec<(usize, Option<&RiderPair>)> {
    (0..n).filter(|i| pairs.iter().all(|p| p.second != *i)).map(|i| (i, pairs.iter().find(|p| p.first == i))).collect()
}

/// [`ride`] under `pairs` at the weight `w`: a pair's one scalar at its
/// first's place, every other rider's own.
pub fn ride_paired<S: Sinks>(riders: &mut [Rider], pairs: &[RiderPair], w: F128, ch: &mut Prover<S>) -> F128 {
    let fs: Vec<F128> = riders.iter_mut().map(|r| r.scalar()).collect();
    send_paired(&fs, pairs, w, ch);
    let alpha = Challenge::new(ch.challenge());
    for (rd, &f) in riders.iter_mut().zip_eq(&fs) {
        rd.bind(&alpha, f);
    }
    alpha.alpha
}

/// One round's scalars under `pairs`, prover side, as their own phase of
/// [`FOLD_SHAPE`] (none without riders): from each rider's own scalar `fs`,
/// a pair's one at its first's place.
pub fn send_paired<S: Sinks>(fs: &[F128], pairs: &[RiderPair], w: F128, ch: &mut Prover<S>) {
    if fs.is_empty() {
        return;
    }
    ch.run_phase(FOLD_SHAPE, RiderPair::round_scalars(pairs, fs.len()), |k| {
        for (a, pair) in units(fs.len(), pairs) {
            k.message(FoldScalar::new([pair.map_or(fs[a], |p| fs[a] + w * fs[p.second])]));
        }
    });
}

/// The riders' chains' heads under `pairs` ([`ride_check_paired`]): a
/// rider's value, a pair's `σ_first + w·σ_second`.
pub fn paired_heads<V: Arith>(riders: &[&RiderIn<V>], pairs: &[RiderPair], w: &V) -> Vec<V> {
    units(riders.len(), pairs)
        .into_iter()
        .map(|(a, pair)| match pair {
            Some(p) => riders[a].sigma.add(&w.mul(&riders[p.second].sigma)),
            None => riders[a].sigma.clone(),
        })
        .collect()
}

/// What each chain of [`paired_heads`] lands on, from what each rider
/// would alone (`landing`, one a rider): a pair's `t_first + w·t_second`.
pub fn paired_landings<V: Arith>(landing: &[V], pairs: &[RiderPair], w: &V) -> Vec<V> {
    units(landing.len(), pairs)
        .into_iter()
        .map(|(a, pair)| match pair {
            Some(p) => landing[a].add(&w.mul(&landing[p.second])),
            None => landing[a].clone(),
        })
        .collect()
}

/// [`ride_check`] under `pairs` ([`ride_paired`]'s mirror) for host round
/// `round`: `values` is one a chain ([`paired_heads`]).
pub fn ride_check_paired<D: Domain>(
    v: &mut Verifier<D>,
    riders: &[&RiderIn<D::Val>],
    pairs: &[RiderPair],
    values: &mut [D::Val],
    round: usize,
) -> Result<D::Val, VerifyError> {
    let Some(coord) = riders.first().map(|r| r.betas.len() - 1 - round) else {
        return Ok(v.challenge());
    };
    let fs = read_rider_scalars(v, RiderPair::round_scalars(pairs, riders.len()))?;
    let alpha = v.challenge();
    step_paired(riders, pairs, values, coord, (&alpha, fs));
    Ok(alpha)
}

/// Every chain of [`paired_heads`] advanced by the round that binds
/// `coord`, from its scalars `fs` (one a chain) and its challenge:
/// [`rider_step`] at the chain's first rider's zeroizer.
pub fn step_paired<V: Arith>(riders: &[&RiderIn<V>], pairs: &[RiderPair], values: &mut [V], coord: usize, (alpha, fs): (&V, Vec<V>)) {
    for ((val, (a, _)), f) in values.iter_mut().zip_eq(units(riders.len(), pairs)).zip_eq(&fs) {
        *val = rider_step(val, alpha, &riders[a].betas[coord], f);
    }
}
