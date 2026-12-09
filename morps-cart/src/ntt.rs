//! The additive-FFT builtin (§6).
//!
//! A named matrix is never stored: its `Ntt` node is the whole definition.
//! This module holds the node's descriptor and its bounds, and hands the
//! matrix to `morps_ntt`, the one NTT: the entry formula `E[j, i] =
//! X̂_i(ω_j)`, the row evaluation, the transposed network and the closed
//! forms the fold reads are `morps_ntt::basis::Matrix`'s (through
//! [`AdditiveNtt`]'s `Deref`), and right multiplication is the fast forward
//! transform ([`AdditiveNtt::apply`]). They are tested against the entry
//! formula in `morps_ntt::basis`.

use std::ops::Deref;

use morps_field::F128;
use morps_ntt::basis::{Domain, Matrix};

use crate::error::{Error, Result};

use crate::format::types::{MAX_NTT_DIM, ntt_domain};

/// An `Ntt` node's three parameters (§6): two sizes and a domain determine
/// the `2^log_code × 2^log_msg` encoding matrix `E[j, i] = X̂_i(ω_j)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NttDesc {
    /// `k`: the matrix has `2^k` columns (novel-basis coefficients).
    pub log_msg: u32,
    /// `n`: the matrix has `2^n` rows (evaluations). `k ≤ n ≤ MAX_NTT_DIM`.
    pub log_code: u32,
    /// An [`ntt_domain`] discriminant.
    pub domain: u32,
}

/// Reject anything §6's bounds rule out. `id` names the node in the error; a
/// descriptor built by hand rather than loaded can pass `0`.
pub fn check_desc(d: &NttDesc, id: u32) -> Result<()> {
    let bad = |what: &'static str| Error::BadNode { node: id, what };
    if d.domain != ntt_domain::STANDARD_COSET && d.domain != ntt_domain::SUBSPACE {
        return Err(bad("an NTT over an unknown evaluation domain"));
    }
    // The cap is the coset offset's, `x^64`: the basis must stop short of
    // it or the "coset" is the span itself.
    if d.log_code > MAX_NTT_DIM {
        return Err(bad("an NTT whose log_code exceeds 64"));
    }
    if d.log_msg > d.log_code {
        return Err(bad("an NTT whose log_msg exceeds log_code"));
    }
    Ok(())
}

/// The additive-FFT encoding matrix `E` of a checked descriptor: `2^log_code`
/// rows by `2^log_msg` columns, over the basis `β_t = x^t`, evaluated on the
/// coset `u₀ + span(β_0 … β_{n-1})` or on the plain subspace. Its
/// operations are [`Matrix`]'s.
#[derive(Clone, Debug)]
pub struct AdditiveNtt {
    desc: NttDesc,
    matrix: Matrix,
}

impl AdditiveNtt {
    /// The matrix of a descriptor, checking it first.
    pub fn from_desc(desc: &NttDesc, id: u32) -> Result<Self> {
        check_desc(desc, id)?;
        let domain = match desc.domain {
            ntt_domain::STANDARD_COSET => Domain::StandardCoset,
            _ => Domain::Subspace,
        };
        Ok(Self { desc: *desc, matrix: Matrix::new(desc.log_msg as usize, desc.log_code as usize, domain) })
    }

    /// Build from the three numbers directly (`domain` an
    /// [`ntt_domain`] discriminant), for a consumer with no file — the
    /// same bounds as [`Self::from_desc`] apply.
    pub fn new(log_msg: u32, log_code: u32, domain: u32) -> Result<Self> {
        Self::from_desc(&NttDesc { log_msg, log_code, domain }, 0)
    }

    /// The descriptor this instance realizes.
    pub fn desc(&self) -> &NttDesc {
        &self.desc
    }

    /// `E · m`: the codeword of the message `m` (`2^log_msg` coefficients),
    /// by the fast forward transform (`morps_ntt::transform::encode`).
    pub fn apply(&self, msg: &[F128]) -> Vec<F128> {
        assert_eq!(msg.len(), self.matrix.num_cols(), "message length");
        morps_ntt::transform::encode(&self.matrix, msg)
    }
}

impl Deref for AdditiveNtt {
    type Target = Matrix;

    fn deref(&self) -> &Matrix {
        &self.matrix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_are_checked() {
        let mk = |log_msg, log_code, domain| NttDesc { log_msg, log_code, domain };
        let bad = |what| Err(Error::BadNode { node: 0, what });
        assert!(AdditiveNtt::from_desc(&mk(3, 5, 0), 0).is_ok());
        assert_eq!(check_desc(&mk(3, 5, 4), 0), bad("an NTT over an unknown evaluation domain"));
        // 2 and 3, the retired subfield cosets, are reserved: unknown.
        assert_eq!(check_desc(&mk(3, 5, 2), 0), bad("an NTT over an unknown evaluation domain"));
        assert_eq!(check_desc(&mk(3, 5, 3), 0), bad("an NTT over an unknown evaluation domain"));
        assert_eq!(check_desc(&mk(3, 65, 0), 0), bad("an NTT whose log_code exceeds 64"));
        assert_eq!(check_desc(&mk(6, 5, 0), 0), bad("an NTT whose log_msg exceeds log_code"));
        // The bound itself is legal on both domains.
        assert!(AdditiveNtt::new(0, 64, ntt_domain::STANDARD_COSET).is_ok());
        assert!(AdditiveNtt::new(64, 64, ntt_domain::SUBSPACE).is_ok());
    }

    /// The descriptor's domain is the matrix's: column 1 is `ω_j`, shifted by
    /// `x^64` on the coset.
    #[test]
    fn a_descriptor_names_its_domain() {
        let coset = AdditiveNtt::new(3, 3, ntt_domain::STANDARD_COSET).unwrap();
        let plain = AdditiveNtt::new(3, 3, ntt_domain::SUBSPACE).unwrap();
        for j in 0..8u64 {
            assert_eq!(plain.entry(j, 1), F128::new(j, 0));
            assert_eq!(coset.entry(j, 1), F128::new(j, 1));
        }
    }
}
