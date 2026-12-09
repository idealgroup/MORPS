//! **The bench in a browser page** (README.md): `morps_bench::page` over
//! its workloads, behind three
//! wasm-bindgen functions that take and return text. It is a bench, not an
//! API: an embedder calls the library `morps`. `www/` is the page.

#![cfg(target_arch = "wasm32")]

use morps_bench::{Workload, page};
use wasm_bindgen::prelude::*;

pub use wasm_bindgen_rayon::init_thread_pool;

#[wasm_bindgen]
extern "C" {
    /// `performance.now()`, in a worker as on the main thread.
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// Every workload the page offers.
fn workloads() -> Vec<Workload> {
    morps_bench::generic::WORKLOADS.into_iter().collect()
}

/// The command line `args`, in words.
fn words(args: &str) -> Vec<String> {
    args.split_whitespace().map(String::from).collect()
}

/// The cells of the command line `args` on a machine of `all` threads
/// ([`page::cells`]); throws what is wrong with it, or the usage.
#[wasm_bindgen]
pub fn cells(args: &str, all: usize) -> Result<String, JsError> {
    page::cells(&workloads(), &words(args), all).map_err(|e| JsError::new(&e))
}

/// One cell over its workload's key directory ([`page::cell`]), on the pool
/// this worker started.
#[wasm_bindgen]
pub fn cell(cell: &str, keys: &[u8]) -> Result<String, JsError> {
    morps_core::testing::meter::install_clock(|| now() * 1e-3);
    page::cell(&workloads(), cell, keys).map_err(|e| JsError::new(&e))
}

/// The report of the cells' outputs ([`page::report`]).
#[wasm_bindgen]
pub fn report(args: &str, all: usize, outputs: &str) -> Result<String, JsError> {
    page::report(&workloads(), &words(args), all, outputs).map_err(|e| JsError::new(&e))
}
