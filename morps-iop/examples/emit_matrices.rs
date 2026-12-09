//! Emit the CART matrices a recursive verifier of one opening needs,
//! as files a `morps_cart::store::MatrixStore` can read.
//!
//!     cargo run -p morps-iop --example emit_matrices [outdir]
//!
//! `outdir` defaults to `artifacts/`. Writes two files and prints every
//! matrix's content hash, which is how a tape names it — the filename is
//! for humans and nothing resolves by it.
//!
//! The bytes are constants: `keccak.m` is Keccak's, and the untwisted
//! duals are the field's and the packing basis's. The opening's Merkle path
//! emits no file: its parent halves, selector and child digest are tiles
//! (`docs/matrix-catalog.md` §7).

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_cart::{AlignedBytes, Artifact};
use morps_field::hex::encode as hex;
use morps_iop::keccak::cart::keccak_m_artifact;

fn emit(dir: &std::path::Path, name: &str, bytes: Vec<u8>) {
    let path = dir.join(name);
    std::fs::write(&path, &bytes).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));

    let aligned = AlignedBytes::from_slice(&bytes);
    let a = Artifact::parse(&aligned).expect("the file we just wrote must parse");
    println!("{}  {} bytes", path.display(), bytes.len());
    println!("  file      {}", hex(&a.digest()));
    for id in 0..a.matrices.len() as u32 {
        let m = a.matrix(id).expect("validated");
        println!("  [{id}] {:<22} {}", m.name().unwrap_or("(unnamed)"), hex(&m.content_hash()));
    }
}

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "artifacts".to_string());
    let dir = std::path::Path::new(&out);
    std::fs::create_dir_all(dir).expect("mkdir outdir");

    // The round map: one matrix, a Keccak constant, the same file for
    // every shape. The chain's accumulation names it by hash.
    emit(dir, "keccak-m.cart", keccak_m_artifact().expect("emit keccak.m"));

    // The path family has no file: `Aᴴ`, `Bᴴ`, `Sel` and `H` are the
    // `Path.Preimages`, `PCS.Sel` and `Path.Children` tiles the steering
    // claims directly (`docs/matrix-catalog.md` §7, retired).

    // The terminal weight's linear map: a 128 x 128 constant of the
    // field and the packing basis, the same file for every shape
    // (`docs/matrix-catalog.md` §4.12). A `core.linear_map` call names it
    // by hash, so a decider needs it on disk beside the rest.
    emit(dir, "pcs-untwisted-duals.cart", morps_artifact::leaf::untwisted_duals_artifact());
}
