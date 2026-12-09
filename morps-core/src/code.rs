//! The Encode matrix `E[j, k] = X̂_k(ω_j)` as an opening's code
//! ([`OpeningCode`]): its identity, the content hash of its CART file, and
//! its rows at queried positions. The matrix is the CART builtin's
//! (`morps_cart::AdditiveNtt`, `docs/cart-format.md` §6), whose operations
//! are `morps_ntt`'s, the one NTT.

use crate::F128;
use morps_cart::AdditiveNtt;
use morps_cart::{Builder, NttDomain};

/// The Encode matrix of an opening: `E[j, k]`, `2^log_encode_len` codeword
/// rows by `2^log_row_len` message columns, on the standard coset
/// (`morps_ntt::AdditiveNttF128::standard_coset`). It is the matrix
/// [`encode_matrix_hash`] names, which a query set records as its code
/// ([`crate::query::Code`]). Never dense: a row is evaluated from its
/// position (`morps_ntt::basis::Matrix::code_at`).
pub struct OpeningCode {
    ntt: AdditiveNtt,
    log_encode_len: usize,
    log_row_len: usize,
    digest: [u8; 32],
}

/// Its dimensions; the NTT's tables are not printed.
impl std::fmt::Debug for OpeningCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpeningCode").field("log_encode_len", &self.log_encode_len).field("log_row_len", &self.log_row_len).finish_non_exhaustive()
    }
}

impl OpeningCode {
    /// The `2^log_encode_len × 2^log_row_len` encoder on the standard coset,
    /// with its CART content hash.
    ///
    /// # Errors
    ///
    /// If the message is longer than the codeword, or the matrix does not
    /// emit.
    pub fn new(log_encode_len: usize, log_row_len: usize) -> Result<Self, String> {
        if log_row_len > log_encode_len {
            return Err(format!("a message of 2^{log_row_len} does not encode to 2^{log_encode_len}"));
        }
        let digest = encode_matrix_hash(log_row_len as u32, log_encode_len as u32)?;
        let domain = morps_cart::NttDomain::StandardCoset.code();
        let ntt = AdditiveNtt::new(log_row_len as u32, log_encode_len as u32, domain).map_err(|e| e.to_string())?;
        Ok(Self { ntt, log_encode_len, log_row_len, digest })
    }

    /// The CART file its content hash ([`crate::query::Code::matrix`]) names,
    /// for a decider's store.
    ///
    /// # Errors
    ///
    /// If the matrix does not emit.
    pub fn artifact(&self) -> Result<Vec<u8>, String> {
        encode_matrix_artifact(self.log_row_len as u32, self.log_encode_len as u32)
    }
}

/// `pcs.encode` as a query set's code ([`crate::query::Code`]): `(E·u)[p]` at the queried positions of
/// a message of at most `2^log_row_len` (zero-extended), each a row of `E`
/// dotted with `u` (`morps_ntt::basis::Matrix::code_at`); no codeword is
/// built. Named by the matrix's content hash.
impl crate::query::Code for OpeningCode {
    fn matrix(&self) -> [u8; 32] {
        self.digest
    }
    fn at(&self, u: &[F128], positions: &[u64]) -> Result<Vec<F128>, String> {
        if u.len() as u128 > 1u128 << self.log_row_len {
            return Err(format!("table: a message of {} past a code of {} columns", u.len(), 1u128 << self.log_row_len));
        }
        if positions.iter().any(|&p| p as u128 >= 1u128 << self.log_encode_len) {
            return Err(format!("table: position past a code of {}", 1u128 << self.log_encode_len));
        }
        Ok(self.ntt.code_at(u, positions))
    }
}

/// The name the encoder carries in the emitted artifact.
pub const ENCODER: &str = "pcs.encode";

/// The content hash of the additive-FFT encoder at explicit dimensions
/// `(log_msg, log_code)` — the committed message width and the domain's
/// size — on the standard coset
/// (`docs/packing-field.md` §4.2). A matrix hash covers the matrix, not the
/// file, so two shapes that commit with the same code hash the same.
pub fn encode_matrix_hash(log_msg: u32, log_code: u32) -> Result<[u8; 32], String> {
    morps_cart::content_hash_of(&encode_matrix_artifact(log_msg, log_code)?, ENCODER).map_err(|e| e.to_string())
}

/// The file [`encode_matrix_hash`] hashes: the encoder at explicit
/// dimensions on the standard coset, a CART artifact of one matrix named
/// [`ENCODER`]; what a decider's store holds for a deferred Encode matrix.
pub fn encode_matrix_artifact(log_msg: u32, log_code: u32) -> Result<Vec<u8>, String> {
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    let msg = b.space("message", &[("coefficient", log_msg)]).map_err(err)?;
    let code = b.space("codeword", &[("position", log_code)]).map_err(err)?;
    let ntt = b.ntt(log_msg, log_code, NttDomain::StandardCoset).map_err(err)?;
    b.matrix(ENCODER, code, msg, &[], ntt).map_err(err)?;
    Ok(b.build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Xorshift;
    use morps_cart::{AlignedBytes, Artifact};
    use morps_field::eq_table;

    /// The declared file is the matrix: the digest is the content hash of
    /// [`OpeningCode::artifact`], and the file's matrix applied to an eq table is
    /// the code's extension.
    #[test]
    fn encode_fold_declares_its_file() {
        use morps_cart::{AlignedBytes, Artifact};
        let mut rng = Xorshift(0xE4C0_DE05);
        let (n_e, n_r) = (6usize, 4usize);
        let fast = OpeningCode::new(n_e, n_r).expect("the encoder");
        let bytes = AlignedBytes::from_slice(&fast.artifact().expect("the file"));
        let a = Artifact::parse(&bytes).expect("parses");
        let m = a.matrix(a.matrix_by_name(ENCODER).expect("named")).expect("matrix");
        assert_eq!(m.content_hash(), crate::query::Code::matrix(&fast), "the digest is the file's");
        let (rp, cp): (Vec<F128>, Vec<F128>) = ((0..n_e).map(|_| rng.f128()).collect(), (0..n_r).map(|_| rng.f128()).collect());
        let left = m.apply_transpose(&eq_table(&rp)).expect("the file applies");
        let from_file = left.iter().zip(eq_table(&cp)).fold(F128::ZERO, |acc, (x, y)| acc + *x * y);
        assert_eq!(from_file, fast.ntt.mle_eval(&rp, &cp), "the file's extension is the code's");
    }

    /// Statements differing only in message width do not share a matrix.
    #[test]
    fn the_dimensions_determine_the_matrix() {
        let at = |log_code: u32, log_msg: u32| encode_matrix_hash(log_msg, log_code).unwrap();
        assert_ne!(at(5, 3), at(5, 4), "message width is part of the identity");
        assert_ne!(at(5, 3), at(6, 3), "code width is part of the identity");
    }

    /// The file's size does not grow with the matrix it names.
    #[test]
    fn the_file_is_small() {
        let bytes = encode_matrix_artifact(15, 17).unwrap();
        let aligned = AlignedBytes::from_slice(&bytes);
        let a = Artifact::parse(&aligned).unwrap();
        let m = a.matrix(0).unwrap();
        // 2^17 x 2^15 = 2^32 entries, described in well under a kilobyte.
        assert_eq!((m.num_rows(), m.num_cols()), (1 << 17, 1 << 15));
        assert!(bytes.len() < 1024, "{} bytes", bytes.len());

        // A bigger witness is the same file with different numbers in it.
        assert_eq!(encode_matrix_artifact(21, 23).unwrap().len(), bytes.len());
    }
}
