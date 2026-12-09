use super::*;
use morps_field::ZipEq;

/// Claim rows at the level's dims, zero-extended to `dims.0` (a claim on a
/// matrix in the low row corner holds at the padded point); the outgoing
/// claim cuts the padding off ([`HostedOut`]). A stacked matrix's claim row
/// ([`FoldMatrixProver::diagonal`], `docs/recursion.md` §10.2)
/// also carries its child's coordinates above the claim rows, cut off the
/// same way.
pub(super) fn place_rows<V: Arith>(
    cfg: &ProofConfig,
    hosting: &Hosting,
    matrices: &[&dyn FoldMatrixProver],
    rows: Vec<RowClaim<V>>,
) -> Result<Vec<RowClaim<V>>, String> {
    rows.into_iter()
        .map(|mut c| {
            if c.matrix >= cfg.n_matrices() {
                return Err(format!("a claim row names matrix {}, which the level does not have", c.matrix));
            }
            let (claim_rows, diag) = (hosting.claim_dims[c.matrix].0, matrices[c.matrix].diagonal());
            if c.row.len() > claim_rows + diag.len() || diag.iter().any(|&(a, _)| a < claim_rows || a >= c.row.len()) {
                return Err(format!("a claim row is wider than matrix {}'s claim rows", c.matrix));
            }
            c.row.resize(cfg.dims.0, V::zero());
            Ok(c)
        })
        .collect()
}

/// A hosted claim's row as a rider reads it: the claim row with a stacked
/// matrix's child coordinates zero (child 0's block,
/// [`morps_sumcheck::matrix::Stacked`]).
fn rider_row(m: &dyn FoldMatrixProver, row: &[F128]) -> Vec<F128> {
    let mut out = row.to_vec();
    for (a, _) in m.diagonal() {
        out[a] = F128::ZERO;
    }
    out
}

/// The faces of the statement's claim rows (`linrows::RowFace`), each built
/// at most once, on the first column rider that lands on its row: `M̃(x₀, ·)`
/// in power form ([`FoldMatrixProver::rider_row_fixed`]) at the row as a
/// rider reads it ([`rider_row`]). The riders on the row ride it, and the
/// lincheck's terminal reads the row's leaf off it.
pub(super) struct RowFaces(Vec<std::cell::OnceCell<Option<morps_sumcheck::matrix::PowerTable>>>);

impl RowFaces {
    /// No face built, for `rows` claim rows.
    pub(super) fn new(rows: usize) -> Self {
        Self((0..rows).map(|_| std::cell::OnceCell::new()).collect())
    }

    /// A column rider on `m` landing on claim row `i` (its point `row`), its
    /// column point `col` and running value `value`: on the row's face when
    /// `m` has a power form and `col` spans its columns, as
    /// [`Rider::cols_of`] would build it; otherwise [`Rider::cols_of`].
    pub(super) fn rider(&self, m: &dyn FoldMatrixProver, i: usize, row: &[F128], col: &[F128], value: F128) -> Rider {
        let x0 = rider_row(m, row);
        if col.len() == m.nu_cols() {
            let face = self.0[i].get_or_init(|| m.rider_row_fixed(&morps_sumcheck::matrix::cube_point(&x0, m.nu_rows())));
            if let Some(t) = face {
                return Rider::power(t.clone(), morps_sumcheck::matrix::PowerFrame::BitsLow, col.to_vec(), value);
            }
        }
        Rider::cols_of(m, &x0, col, value)
    }

    /// The faces built, by claim row.
    pub(super) fn into_faces(self) -> Vec<linrows::RowFace> {
        self.0.into_iter().enumerate().filter_map(|(claim, f)| f.into_inner().flatten().map(|face| linrows::RowFace { claim, face })).collect()
    }
}

/// The claim rows numbered by position in [`ProofConfig::lin_matrices`]. A
/// row on another matrix is refused.
pub(super) fn lin_rows<V: Clone>(cfg: &ProofConfig, rows: &[RowClaim<V>]) -> Result<Vec<RowClaim<V>>, String> {
    let lin = cfg.lin_matrices();
    rows.iter()
        .map(|c| {
            let at = lin
                .iter()
                .position(|&d| d == c.matrix)
                .ok_or_else(|| format!("a claim row names matrix {}, which is not carried at the level's dims", c.matrix))?;
            Ok(RowClaim { matrix: at, ..c.clone() })
        })
        .collect()
}

/// A committed claim: child `child`'s on `matrix`, at `at` in the
/// child-major numbering, one claim a matrix a child (`docs/matrix-folding.md`
/// §13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClaimIx {
    /// Its index among the committed claims.
    pub(super) at: usize,
    pub(super) matrix: MatrixId,
}

impl ClaimIx {
    /// Child `child`'s claim on `matrix`, `width` claims a child.
    fn new(child: usize, matrix: MatrixId, width: usize) -> Self {
        Self { at: child * width + matrix.0, matrix }
    }

    /// Every child's claim on each of `matrices`, child-major in their order.
    fn on(matrices: &[MatrixId], children: usize, width: usize) -> Vec<Self> {
        (0..children).flat_map(|c| matrices.iter().map(move |&m| Self::new(c, m, width))).collect()
    }
}

/// How a level splits its committed claims (`docs/matrix-folding.md` §13):
/// the children's claims on the statement's hosted matrices ride its host
/// and continue in the lincheck; every other claim stays with the fold,
/// renumbered locally.
#[derive(Clone, Debug, Default)]
pub(super) struct Hosting {
    /// The matrices the statement's host hosts; empty without one.
    stmt_hosted: Vec<Hosted>,
    /// The matrices the statement accumulates entirely
    /// ([`StatementHost::folded`]).
    pub(super) stmt_folded: Vec<MatrixId>,
    /// The committed claims on `stmt_folded`, child-major in its order.
    stmt_folds: Vec<ClaimIx>,
    /// The matrices the fold keeps, increasing: its local numbering.
    pub(super) fold_defs: Vec<MatrixId>,
    /// The committed claims the fold keeps, increasing.
    pub(super) folded: Vec<ClaimIx>,
    /// Claims one child's accumulator carries: one per matrix.
    width: usize,
    children: usize,
    /// The statement's committed block ([`StatementHost::cells`]): the
    /// first cells of the `z` numbering.
    pub(super) cells: usize,
    /// Its claims on the block ([`StatementHost::cell_claims`]).
    pub(super) cell_claims: usize,
    /// Each matrix's **claim dims** `(row vars, col vars)`, in config
    /// order ([`LevelShape::claim_dims`](crate::LevelShape::claim_dims)).
    pub(super) claim_dims: Vec<(usize, usize)>,
}

impl Hosting {
    pub(super) fn of(cfg: &ProofConfig, host: &StatementHost) -> Result<Self, String> {
        let (width, children) = (cfg.n_matrices(), cfg.children);
        let id = |d: MatrixId, what: &str| {
            if d.0 < width { Ok(d) } else { Err(format!("{what} matrix {} is not one of the level's", d.0)) }
        };
        let stmt_folded: Vec<MatrixId> = host.folded.iter().map(|f| id(f.matrix, "statement-folded")).collect::<Result<_, _>>()?;
        // A folded matrix's claims are carried at its own cubes, which sit
        // inside the level's unless the configuration carries the matrix
        // at them ([`morps_core::claim::Placed::Own`]).
        let at_master_dims = |d: MatrixId| cfg.placed.get(d.0) == Some(&morps_core::claim::Placed::Master);
        if host.folded.iter().any(|f| at_master_dims(f.matrix) && (f.dims.0 > cfg.dims.0 || f.dims.1 > cfg.dims.1)) {
            return Err("a folded matrix's dims do not fit the level's".into());
        }
        for Hosted { order, .. } in &host.hosted {
            let mut sorted = order.clone();
            sorted.sort_unstable();
            if sorted != (0..order.len()).collect::<Vec<_>>() || order.len() > cfg.dims.0 {
                return Err("a statement host's order is not a permutation of rows".into());
            }
        }
        let stmt_defs: Vec<MatrixId> = host.hosted.iter().map(|h| id(h.matrix, "statement-hosted")).collect::<Result<_, _>>()?;
        // A matrix carried at its own cubes is one the statement
        // accumulates entirely, at exactly those cubes: nothing else in the
        // level reads a matrix that is not at its dims.
        for d in 0..width {
            if let Some(&morps_core::claim::Placed::Own(r, c)) = cfg.placed.get(d)
                && !host.folded.contains(&Folded { matrix: MatrixId(d), dims: (r, c) })
            {
                return Err(format!(
                    "matrix {d} is carried at its own cubes ({r}, {c}), which only a matrix the statement \
                     accumulates there may be"
                ));
            }
        }
        let mut all: Vec<MatrixId> = stmt_defs.iter().chain(&stmt_folded).copied().collect();
        all.sort_unstable();
        all.dedup();
        if all.len() != stmt_defs.len() + stmt_folded.len() {
            return Err("a matrix is hosted twice".into());
        }
        let fold_defs: Vec<MatrixId> = (0..width).map(MatrixId).filter(|d| !all.contains(d)).collect();
        // Each matrix's claims at the cubes its host walks: the
        // statement host's rows and the lincheck's columns — the level's
        // witness cube — for a rider; its own cubes for a matrix the
        // statement folds; the fold's master dims for one the fold keeps.
        let mut claim_dims = vec![cfg.dims; width];
        for h in &host.hosted {
            claim_dims[h.matrix.0] = (h.order.len(), cfg.dims.1);
        }
        for f in &host.folded {
            claim_dims[f.matrix.0] = f.dims;
        }
        Ok(Self {
            claim_dims,
            width,
            children,
            cells: host.cells,
            cell_claims: host.cell_claims,
            folded: ClaimIx::on(&fold_defs, children, width),
            stmt_folds: ClaimIx::on(&stmt_folded, children, width),
            fold_defs,
            stmt_hosted: host.hosted.clone(),
            stmt_folded,
        })
    }

    /// The committed claims' z numbering: the statement's committed block, then
    /// every committed child's accumulator, each claim at its matrix's claim
    /// dims.
    pub(super) fn z(&self) -> ZNumbering {
        ZNumbering::after(self.cells, (0..self.children).flat_map(|_| self.claim_dims.iter().copied()).collect())
    }

    /// The statement host's riders as the verifier holds them: row zeroizers in
    /// the host's order, values the incoming claims'.
    pub(super) fn stmt_riders_in<V: Clone>(&self, incoming: &[MatClaim<V>]) -> PerHost<Vec<RiderIn<V>>> {
        self.per_host(|k, order| RiderIn::rows_of(&incoming[k.at], order))
    }

    /// The statement host's riders, per hosted matrix in child order, each built
    /// from the committed claim and its host's row order.
    pub(super) fn per_host<T>(&self, mut rider: impl FnMut(ClaimIx, &[usize]) -> T) -> PerHost<Vec<T>> {
        PerHost(
            self.stmt_hosted.iter().map(|h| (h.matrix, (0..self.children).map(|c| rider(ClaimIx::new(c, h.matrix, self.width), &h.order)).collect())).collect(),
        )
    }

    /// Each incoming rider's column half in the lincheck's order (child-major
    /// over the hosted matrices): the committed claim, the claim row it lands
    /// on ([`landing_rows`]) and its value.
    ///
    /// # Errors
    ///
    /// If the values are not one per child per hosted matrix.
    pub(super) fn col_rides<V>(&self, landing: &[usize], values: PerHost<Vec<V>>) -> Result<Vec<(ClaimIx, usize, V)>, String> {
        if values.0.iter().map(|(d, _)| *d).ne(self.stmt_hosted.iter().map(|h| h.matrix)) || values.0.iter().any(|(_, v)| v.len() != self.children) {
            return Err("the statement's riders are not one a child per hosted matrix".into());
        }
        let mut per: Vec<std::vec::IntoIter<V>> = values.0.into_iter().map(|(_, v)| v.into_iter()).collect();
        let mut out = Vec::with_capacity(self.children * per.len());
        for c in 0..self.children {
            for (h, host) in self.stmt_hosted.iter().enumerate() {
                out.push((ClaimIx::new(c, host.matrix, self.width), landing[h], per[h].next().expect("a value a child")));
            }
        }
        Ok(out)
    }

    /// The incoming claims on the matrices the statement accumulates entirely,
    /// child-major, at the matrices' own cubes (`docs/matrix-folding.md`
    /// §13.12).
    pub(super) fn stmt_folded_in<V: Clone>(&self, incoming: &[MatClaim<V>]) -> Vec<(MatrixId, MatClaim<V>)> {
        self.stmt_folds.iter().map(|k| (k.matrix, incoming[k.at].clone())).collect()
    }

    /// The hosted matrices' outgoing claims, both sides: each at its claim row
    /// ([`Self::claim_row`]) and the lincheck's point, valued
    /// by its claim row's deferred call.
    pub(super) fn hosted<V: Arith>(&self, row_claims: &[RowClaim<V>], landing: &[usize], r: &[V], leaves: &[V]) -> Vec<HostedOut<V>> {
        self.stmt_hosted
            .iter()
            .zip_eq(landing)
            .map(|(h, &i)| HostedOut {
                matrices: vec![h.matrix.0],
                row: self.claim_row(h.matrix, &row_claims[i].row),
                col: r.to_vec(),
                values: vec![leaves[i].clone()],
            })
            .collect()
    }

    /// Where matrix `d` is among the statement host's, if it is hosted.
    fn host_of(&self, d: usize) -> Option<usize> {
        self.stmt_hosted.iter().position(|h| h.matrix == MatrixId(d))
    }

    /// A hosted matrix's outgoing row point: its claim row at the level's rows
    /// ([`place_rows`]), cut back to the matrix's claim rows.
    fn claim_row<V: Clone>(&self, d: MatrixId, row: &[V]) -> Vec<V> {
        row[..self.claim_dims[d.0].0].to_vec()
    }

    pub(super) fn local(&self, d: MatrixId) -> usize {
        self.fold_defs.iter().position(|&x| x == d).expect("a folded matrix")
    }

    /// The fold's statement: the folded committed claims, each its own stream,
    /// nothing batched.
    pub(super) fn fold_statement(&self, cfg: &ProofConfig) -> fold::FoldStatement {
        let matrix_of: Vec<usize> = self.folded.iter().map(|k| self.local(k.matrix)).collect();
        fold::FoldStatement { n_matrices: self.fold_defs.len(), dims: cfg.dims, matrix_of, n_committed: self.folded.len(), clear: fold::PublicStream::Batched }
    }

    /// The fold's terminals: one leaf per matrix it keeps, in its local
    /// numbering, declared by digest.
    pub(super) fn fold_leaves<'a>(&self, cfg: &ProofConfig, deferred: &[&'a dyn FoldMatrixProver]) -> Vec<MatrixMleLeaf<'a>> {
        self.fold_defs.iter().map(|&d| MatrixMleLeaf { matrix: deferred[d.0], digest: cfg.digests[d.0] }).collect()
    }
}

/// The context's matrices against the configuration: one per matrix, at the
/// dims its placement declares ([`ProofConfig::matrix_dims`]): the master
/// dims (its file's, or at the low corner) or its own cubes.
pub(super) fn check_deferred(cfg: &ProofConfig, deferred: &[&dyn FoldMatrixProver]) -> Result<(), String> {
    if deferred.len() != cfg.n_matrices()
        || cfg.placed.len() != cfg.n_matrices()
        || deferred.iter().enumerate().any(|(d, m)| (m.nu_rows(), m.nu_cols()) != cfg.matrix_dims(d))
    {
        return Err(format!("the context holds {} matrices for {} at their declared dims", deferred.len(), cfg.n_matrices()));
    }
    if let Some(d) = deferred.iter().position(|m| matches!(m.placement(), morps_core::claim::Placement::Lifted { col_offset, .. } if col_offset != 0)) {
        return Err(format!("matrix {d} is placed off the low corner, which the configuration cannot declare"));
    }
    Ok(())
}

/// The statement's claim row on each hosted matrix, by index into its rows:
/// exactly one each, at the host's landing point.
pub(super) fn landing_rows<V>(hosting: &Hosting, rows: &[RowClaim<V>]) -> Result<Vec<usize>, String> {
    for RowClaim { matrix: d, .. } in rows {
        // A claim row on any other matrix would leave a published claim
        // the accumulator has no place for: a child's shape is one claim
        // per matrix.
        if hosting.host_of(*d).is_none() {
            return Err(format!("a statement claim row names matrix {d}, which its host does not host"));
        }
    }
    hosting
        .stmt_hosted
        .iter()
        .map(|h| {
            let at: Vec<usize> = rows.iter().enumerate().filter(|(_, c)| c.matrix == h.matrix.0).map(|(i, _)| i).collect();
            match at[..] {
                [i] => Ok(i),
                _ => Err(format!("the statement has {} claim rows on its hosted matrix {}", at.len(), h.matrix.0)),
            }
        })
        .collect()
}

/// Where a late rider lands: the statement's claim row on its matrix
/// ([`landing_rows`]). Refuses a matrix the host does not host, or a column
/// point other than the lincheck's.
pub(super) fn late_landing<V>(hosting: &Hosting, landing: &[usize], l: &LateRider<V>, nu_c: usize) -> Result<usize, String> {
    match hosting.host_of(l.matrix) {
        Some(i) if l.col.len() == nu_c => Ok(landing[i]),
        Some(_) => Err(format!("a late rider on matrix {} is not at the lincheck's columns", l.matrix)),
        None => Err(format!("a late rider names matrix {}, which the statement does not host", l.matrix)),
    }
}

/// A hosted matrix group's outgoing claims: its matrices, the host's row
/// point at their claim rows, and one value per matrix, its claim row's
/// published value.
#[derive(Clone, Debug)]
#[must_use = "the hosted group's outgoing claims: hand them on"]
pub struct HostedOut<V> {
    /// The group's matrices.
    pub matrices: Vec<usize>,
    /// Their row point, at their claim rows.
    pub row: Vec<V>,
    /// Their column point: the lincheck's.
    pub col: Vec<V>,
    /// Their claims' values, in `matrices` order
    /// ([`linrows::LinOutput::leaves`]).
    pub values: Vec<V>,
}

morps_core::map_val!(HostedOut { clone matrices, vec row, vec col, vec values });
