//! `cart` — identify and inspect a matrix artifact.
//!
//! The digest this prints is plain SHA3-256 over the file's bytes, so it is
//! the same value `sha3sum -a 256` or `openssl dgst -sha3-256` prints. The
//! tool exists for convenience and for `verify`'s exit code, never because the
//! value needs this crate to compute it.

use std::process::ExitCode;

use morps_cart::{AlignedBytes, Artifact, file_digest};

use morps_field::hex::encode as hex;

fn unhex(s: &str) -> Option<[u8; 32]> {
    let s = s.trim().strip_prefix("0x").unwrap_or(s.trim());
    morps_field::hex::decode(s)?.try_into().ok()
}

fn usage() -> ExitCode {
    eprintln!(
        "usage:
  cart digest <file.cart>            print the file's SHA3-256
  cart verify <file.cart> <sha3-hex> check it against a reference, exit 1 on mismatch
  cart show   <file.cart>            list the matrices, their expressions and content hashes

The digest is plain SHA3-256 over the file, identical to
  sha3sum -a 256 <file.cart>
  openssl dgst -sha3-256 <file.cart>
  python3 -c 'import hashlib,sys; print(hashlib.sha3_256(open(sys.argv[1],\"rb\").read()).hexdigest())' <file.cart>"
    );
    ExitCode::from(2)
}

fn read(path: &str) -> Result<Vec<u8>, ExitCode> {
    std::fs::read(path).map_err(|e| {
        eprintln!("cart: {path}: {e}");
        ExitCode::FAILURE
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["digest", path] => match read(path) {
            Err(c) => c,
            Ok(bytes) => {
                // Deliberately does not parse: a file that fails validation
                // still has an identity, and saying which file you have is a
                // different question from whether it is well formed.
                println!("{}", hex(&file_digest(&bytes)));
                ExitCode::SUCCESS
            }
        },
        ["verify", path, expected] => {
            let Some(want) = unhex(expected) else {
                eprintln!("cart: {expected:?} is not 32 bytes of hex");
                return ExitCode::from(2);
            };
            match read(path) {
                Err(c) => c,
                Ok(bytes) => {
                    let got = file_digest(&bytes);
                    if got == want {
                        println!("{path}: OK");
                        ExitCode::SUCCESS
                    } else {
                        eprintln!("{path}: MISMATCH\n  expected {}\n  found    {}", hex(&want), hex(&got));
                        ExitCode::FAILURE
                    }
                }
            }
        }
        ["show", path] => match AlignedBytes::read_file(path) {
            Err(e) => {
                eprintln!("cart: {path}: {e}");
                ExitCode::FAILURE
            }
            Ok(bytes) => {
                let a = match Artifact::parse(&bytes) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!("cart: {path}: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                println!("file      {}", hex(&a.digest()));
                println!("matrices  {}", a.matrices.len());
                for id in 0..a.matrices.len() as u32 {
                    let m = a.matrix(id).expect("validated");
                    let name = m.name().unwrap_or("");
                    println!(
                        "  [{id}] {name}  {} x {}  ({} instance(s) of {} x {})  {}",
                        m.num_rows(),
                        m.num_cols(),
                        m.instances(),
                        m.local_rows(),
                        m.local_cols(),
                        hex(&m.content_hash())
                    );
                    println!("      {}", m.describe());
                }
                ExitCode::SUCCESS
            }
        },
        _ => usage(),
    }
}
