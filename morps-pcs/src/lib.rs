//! The MORPS polynomial commitment: a **linear-query oracle** over a
//! committed bit-witness, with a caller-specified (or searched) shape
//! (`docs/pcs-interface.md`).
//!
//! ```text
//! commit(bits)                        -> Commitment, ProverData
//! open(&[Constraint], &mut Prover)    -> Opened
//! verify(cap, &[Constraint], Opened, &mut Verifier)
//! ```
//!
//! A [`Constraint`] (`morps_core::cs`, `docs/pcs-interface.md` §2) is the
//! one claim type; a linear query is a [`LinearClaim`] turned into one by
//! [`Constraint::linear`], and a point evaluation is the case where the
//! weights are an eq tensor ([`morps_field::eq_table`]).
//!
//! Every [`Shape`] is Ligero, specified or searched (`docs/pcs-interface.md`
//! §4). The mode is a zero-sized marker at the construction boundary
//! ([`mode`]): [`PlainPcs`] = `Pcs<Plain>` commits the witness rows only,
//! [`ZkPcs`] = `Pcs<Hiding>` adds the mask region; both run the same prover
//! and verifier, at the level mode [`morps_artifact::mode::PadMode`] names
//! (`docs/pcs-interface.md` §5).
//!
//! ```no_run
//! # use morps_artifact::mode::Plain;
//! # use morps_core::cs::Witness;
//! # use morps_pcs::{PlainPcs, Shape, SearchOpts, Objective};
//! // caller-specified: 2^6 rows, rate 1/16, 16 bits of PoW
//! let pcs = PlainPcs::build(&Shape::<Plain>::ligero(24, 6, 4, 16, 100.0).unwrap().pcs_shape()).unwrap();
//! // or searched: minimal verifier hashes for 2^24 bits in 2^12-bit units
//! let opts = SearchOpts { objective: Objective::VerifierPerms, ..Default::default() };
//! let shape = Shape::<Plain>::search_for(&Witness::new(1 << 24, 1 << 12), &opts).unwrap();
//! let pcs = PlainPcs::build(&shape.pcs_shape()).unwrap();
//! ```
//!
//! Commit, open and verify on one shared Fiat-Shamir stream, which the
//! caller has made send the cap and bind the claimed values first (here the test
//! helpers `testing::opening_prover` and `testing::opening_verifier`, feature
//! `testing`):
//!
//! ```
//! use morps_core::F128;
//! use morps_core::sym::Native;
//! use morps_pcs::testing::{opening_prover, opening_verifier};
//! use morps_core::cs::{lift_batch, Constraint, LinearClaim};
//! use morps_field::LOG_PACKING;
//! use morps_core::cs::Pcs as _;
//! use morps_core::cs::Grid;
//! use morps_artifact::mode::Plain;
//!
//! // Ligero over 2^20 bits: 2^4 interleaved rows of 2^9 cells, domain 2^12
//! // (rate 1/8), 8 queries.
//! let pcs = morps_pcs::testing::pcs::<Plain>(Grid::new(16, 9), 12, 8)?;
//! let mut packed = vec![F128::ZERO; pcs.grid().packed_len()];
//! packed[0] = F128::ONE;
//! // Plain draws nothing from the seed — the commitment is a function of
//! // the witness (`plain_is_not_hiding`) — but the interface still asks
//! // for one, because a hiding backend must be *given* its randomness.
//! let (commitment, prover_data) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(0));
//!
//! // A point evaluation of the bit-MLE at (intra ‖ elem): the witness has
//! // one set bit (bit 0 of element 0), so the value is eq(·, 0).
//! let n = 20 - LOG_PACKING;
//! let point: Vec<F128> = (0..n).map(|k| F128::new(3 * k as u64 + 1, k as u64)).collect();
//! let intra: Vec<F128> = (0..LOG_PACKING).map(|b| F128::new(7, b as u64 + 1)).collect();
//! let weights = morps_field::eq_table(&intra);
//! let value = point.iter().chain(&intra).fold(F128::ONE, |acc, &c| acc * (F128::ONE + c));
//! let claim = LinearClaim { point, weights, value };
//! let batch = [Constraint::linear(&claim, &pcs.grid())?];
//!
//! // Prover: a transcript that sends the cap and binds the claimed value,
//! // then the opening on it. Inside a level the level's own transcript binds
//! // them.
//! let (mut tp, sampled) = opening_prover(&pcs, b"doc", &commitment, &prover_data, &batch);
//! let opened = pcs.open(&prover_data, &sampled, &batch, &[], &mut tp);
//!
//! // Verifier: the same label and batch; it reads the cap and the proof:
//! // the prover's log is the opening's stream, and the opened columns are
//! // the trailer.
//! let (mut tv, cap) = opening_verifier(&pcs, b"doc", Native, tp.log(), &batch)?;
//! pcs.verify(&cap, &lift_batch(&batch, &tv), &opened, &mut tv)?;
//! // Both sponges advanced identically: the caller can keep composing.
//! assert_eq!(tp.snapshot().challenge(), tv.challenge());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The hiding mode is the same code at the other marker: `commit` draws
//! from the proof's seed (`morps_hash::prg`), the opened columns are padded, and the batch
//! carries the backend's three mask constraints beside the caller's.
//!
//! ```
//! use morps_core::F128;
//! use morps_core::sym::Native;
//! use morps_pcs::testing::{opening_prover, opening_verifier};
//! use morps_core::cs::{lift_batch, Constraint, LinearClaim};
//! use morps_field::LOG_PACKING;
//! use morps_core::cs::Pcs as _;
//! use morps_core::cs::Grid;
//! use morps_artifact::mode::Hiding;
//!
//! // 2^13 bits as a 2^2-row × 2^4-column grid, domain 2^7, 4 queries.
//! // (`Shape::search_for` derives the query count and PoW from a target.)
//! let pcs = morps_pcs::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4)?;
//! let mut packed = vec![F128::ZERO; pcs.grid().packed_len()];
//! packed[0] = F128::ONE;
//! // The proof's seed: fresh OS randomness in production
//! // (`morps_hash::prg`), the public pinned seed here.
//! let (commitment, prover_data) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(0));
//!
//! let n = 13 - LOG_PACKING;
//! let point: Vec<F128> = (0..n).map(|k| F128::new(5 * k as u64 + 2, 1)).collect();
//! let intra: Vec<F128> = (0..LOG_PACKING).map(|b| F128::new(b as u64, 9)).collect();
//! let weights = morps_field::eq_table(&intra);
//! let value = point.iter().chain(&intra).fold(F128::ONE, |acc, &c| acc * (F128::ONE + c));
//! let claim = LinearClaim { point, weights, value };
//! let batch = [Constraint::linear(&claim, &pcs.grid())?];
//!
//! let (mut tp, sampled) = opening_prover(&pcs, b"doc-zk", &commitment, &prover_data, &batch);
//! let opened = pcs.open(&prover_data, &sampled, &batch, &[], &mut tp);
//!
//! // The opening's verifier is generic over `morps_core::sym::Domain`:
//! // `Native` decides here, `Trace` would record the same walk as a tape
//! // (`docs/pcs-interface.md` §6).
//! // It reads the proof's bytes: the prover's log is the opening's
//! // stream, and the opened columns are the trailer.
//! let (mut tv, cap) = opening_verifier(&pcs, b"doc-zk", Native, tp.log(), &batch)?;
//! pcs.verify(&cap, &lift_batch(&batch, &tv), &opened, &mut tv)?;
//! assert_eq!(tp.snapshot().challenge(), tv.challenge());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The opening runs on the caller's sponge and binds nothing of its own
//! (`docs/pcs-interface.md` §3); the backend, the code and the leaf are §4.3;
//! names this crate shares with the workspace (`m`, `k`, `Plain`, bit
//! order) are `docs/design.md` §3.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod geometry;
mod ligero;
/// The PCS mode: two zero-sized markers at the construction boundary.
pub mod mode;
pub mod msg;
pub mod shape;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod zk;

pub use shape::{Costs, Objective, SearchOpts, Shape};

pub use zk::{Pcs, PlainPcs, ZkPcs, ZkProverData, ZkShape};
#[cfg(any(test, feature = "testing"))]
pub use zk::{ProofBreakdown, ZkProof};

#[cfg(doc)]
use morps_core::cs::{Constraint, LinearClaim};
