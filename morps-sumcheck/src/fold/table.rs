//! The prover's tables: phase-one and phase-two tables, zeroizers, batch weights.

use super::*;
use morps_core::mle::product;
use morps_field::ZipEq;

/// One column term's weight extension at the landing point `rho`:
/// `eq(point, rho)` outside the block, times the table's multilinear
/// extension over the block, `Σ_i table[i]·eq(rho_block, i)`, read off
/// the block's eq table (built once per block into `blocks`).
pub(super) fn term_extension<V: Arith>(
    point: &TermPoint<V>,
    table: Option<&SparseTable<V>>,
    rho: &[V],
    blocks: &mut BTreeMap<(usize, usize), Vec<V>>,
    origins: &mut BTreeMap<(usize, usize), V>,
) -> V {
    let (lo, log) = table.map_or((0, 0), |t| (t.lo_bit, t.log_len));
    // The coordinates outside the table's block.
    let outside = |l: usize| !(lo..lo + log).contains(&l);
    let mut w = match point {
        TermPoint::At(p) => product(p.iter().zip_eq(rho).enumerate().filter(|(l, _)| outside(*l)).map(|(_, (b, r))| V::one().add(b).add(r))),
        // Every origin term against this landing point and block has the same
        // tensor: built once for the whole check.
        TermPoint::Origin => {
            origins.entry((lo, log)).or_insert_with(|| product(rho.iter().enumerate().filter(|(l, _)| outside(*l)).map(|(_, r)| V::one().add(r)))).clone()
        }
    };
    if let Some(t) = table {
        let eq = blocks.entry((lo, log)).or_insert_with(|| morps_core::mle::eq_table_in(&rho[lo..lo + log]));
        let mut ext = V::zero();
        for (i, e) in &t.entries {
            ext = ext.add(&e.mul(&eq[*i]));
        }
        w = w.mul(&ext);
    }
    w
}

/// A dense table's eq-stripped degree-1 rounds (`docs/matrix-folding.md`
/// §3): each round one scalar, `Σ_low eq(β_low, low)·(t_lo + t_hi)(low)`,
/// the top variable bound first, against a `Zeroizer` over the point
/// (`Zeroizer::new`). The stream behind a dense [`Rider`] and the SC
/// consumer's `ũ` stream.
pub struct StrippedStream {
    table: Vec<F128>,
    z: Zeroizer,
    /// The round's scalar, when the bind that opened it computed it in
    /// its pass ([`morps_core::kernels::round_pass`]); the zeroizer is summed
    /// for it already.
    next: Option<F128>,
}

impl StrippedStream {
    /// The stream over `table` (`2^n` entries) at the zeroizers `beta` (`n`
    /// coordinates, LSB-first).
    pub fn new(table: Vec<F128>, beta: &[F128]) -> Self {
        assert_eq!(table.len(), 1usize << beta.len(), "a stripped stream's table spans its variables");
        Self { table, z: Zeroizer::new(beta), next: None }
    }

    /// The round's scalar. Called once a round, before its [`Self::bind`].
    pub fn scalar(&mut self) -> F128 {
        if let Some(f) = self.next.take() {
            return f;
        }
        self.z.sum_top();
        zeroized_scalar(&self.table, &self.z)
    }

    /// Bind the round's (top) variable to `r`, and when a round is left
    /// after it, compute that round's scalar in the same pass
    /// ([`morps_core::kernels::round_pass`]), which [`Self::scalar`] then
    /// returns.
    pub fn bind(&mut self, r: F128) {
        if self.table.len() > 2 {
            self.z.sum_top();
            self.next = Some(morps_core::kernels::round_pass(self.table.len(), [&mut self.table], r, &self.z)[0]);
        } else {
            fold_top_par(&mut self.table, r);
        }
    }

    /// The table at the current binding.
    pub fn table(&self) -> &[F128] {
        &self.table
    }

    /// `Σ_low z(low)·t_lo(low)` at the current round, after its scalar.
    #[cfg(debug_assertions)]
    pub(super) fn low_dot(&self) -> F128 {
        low_dot(&self.table, &self.z)
    }
}

/// The batching point for `n_clear` clear claims, squeezed after the
/// statement bind and before the first round, and its [`tensor_weights`].
/// No squeeze when at most one claim batches.
pub(super) fn batch_weights<K: Sink>(n_clear: usize, sink: &mut K) -> Vec<F128> {
    tensor_weights(&sink.challenges(log2_ceil(n_clear)), n_clear)
}
