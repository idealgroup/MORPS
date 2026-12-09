//! The SC consumer's matrices as CART artifacts — the Frobenius-encode
//! matrix `Φ` ([`frobenius_artifact`]) and the SC consumer's file
//! ([`sc_matrices_artifact`]). The configuration that declares them is
//! [`crate::recursion::lower::Lowered::config`].

use crate::system::SystemFileError;
use crate::wiring::padded::Views;
use morps_cart::Builder;
use morps_core::F128;
use std::sync::Arc;

// ------------------------------------------ the SC consumer's matrices

/// The Frobenius-encode matrix `Φ`
/// ([`morps_sumcheck::matrix::frobenius_encode`]): power `k` to slot `u`.
pub const FROBENIUS: &str = "field.frobenius";
/// A child verifier's views, `Aux` block, in field form
/// ([`crate::wiring::padded::Views`]).
pub const SC_VIEWS: &str = "sc.views";
/// `R`: a child verifier's views, every block but `Aux`, in field form,
/// its columns the transcript's tiles and the field block
/// ([`crate::wiring::padded::views`]): what keygen writes.
pub const SC_REST: &str = "sc.rest";
/// `V`'s bit form, `V·(I⊗Φ)`: a `Frob` node in the SC file
/// (`docs/cart-format.md` §5.5), the matrix the level declares.
pub const SC_VIEWS_BITS: &str = "sc.views.bits";
/// `R`'s bit form, `R·(I⊗Φ)`, likewise; with an application the sum of that
/// and the application's rows ([`SC_REST_APP`]).
pub const SC_REST_BITS: &str = "sc.rest.bits";
/// An application's rows, in bit form over `R`'s columns
/// (`docs/business-logic.md` §7).
pub const SC_REST_APP: &str = "sc.rest.app";

/// The digests a level declares for the SC consumer's three matrices, in
/// declaration order: the views' bit form and `R`'s off the SC file
/// `bytes` ([`sc_matrices_artifact`]), the child's `level.system`'s by its own
/// content hash (its file is its own, `crate::system::system_artifact`).
///
/// # Errors
///
/// If the file does not parse or lacks a matrix.
#[cfg(any(test, feature = "fixtures"))]
pub fn sc_digests(bytes: &[u8], system: &crate::system::Stack) -> Result<[[u8; 32]; 3], String> {
    let hash = file_hash(bytes)?;
    Ok([hash(SC_VIEWS_BITS)?, crate::system::system_hash(system)?, hash(SC_REST_BITS)?])
}

/// A named matrix's content hash in the CART file `bytes`.
#[cfg(any(test, feature = "fixtures"))]
fn file_hash(bytes: &[u8]) -> Result<impl Fn(&str) -> Result<[u8; 32], String>, String> {
    let aligned = morps_cart::AlignedBytes::from_slice(bytes);
    let hashes: Vec<(String, [u8; 32])> = {
        let a = morps_cart::Artifact::parse(&aligned).map_err(|e| e.to_string())?;
        [SC_VIEWS_BITS, SC_REST_BITS]
            .iter()
            .filter_map(|name| a.matrix_by_name(name).map(|id| (name, id)))
            .map(|(name, id)| a.matrix(id).map(|m| ((*name).to_string(), m.content_hash())).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?
    };
    Ok(move |name: &str| hashes.iter().find(|(n, _)| n == name).map(|(_, h)| *h).ok_or_else(|| format!("the SC file has no {name}")))
}

/// `Φ` as a CART file: `2^7 × 2^7`, `Φ[k, u] = x^(u·2^k)` (row `k` a
/// Frobenius power, column `u` a slot), the builtin `Phi(128)`
/// (`docs/cart-format.md` §6.1). A claim on a bit form `V · (I ⊗ Φ)` splits
/// into one on `V` and one on `Φ` ([`morps_sumcheck::matrix::FrobeniusExpanded`]);
/// the claim on `Φ` is deferred and the decider evaluates it from this file.
pub fn frobenius_artifact() -> Result<Vec<u8>, String> {
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    let rows = b.space("power", &[("power", 7)]).map_err(err)?;
    let cols = b.space("slot", &[("slot", 7)]).map_err(err)?;
    let body = b.phi();
    b.matrix(FROBENIUS, rows, cols, &[], body).map_err(err)?;
    Ok(b.build())
}

/// The matrices the SC consumer claims on but the child's `level.system`,
/// as one CART file: a child verifier's views `V` ([`SC_VIEWS`]), its rest
/// `R` ([`SC_REST`]) over the tiles its shape lays out, and the two bit
/// forms the level declares, `V·(I⊗Φ)` and `R·(I⊗Φ)` ([`SC_VIEWS_BITS`],
/// [`SC_REST_BITS`]), as `Frob` nodes over the field forms' `Csr` nodes
/// (`docs/cart-format.md` §5.5). All at their own cubes.
///
/// * `V` is field form: rows `("row", ν_view), ("view", 2)`, columns
///   `("power", 7), ("cell", ν_cells)`, entry `coef·x^(2^k)` of cell `c` at
///   column `k + 128·c`.
/// * `R` is field form over `V`'s rows, columns `("power", 7),
///   ("elem", lg_msg + 1)` (`SC.Messages`' elements, `SC.Challenges`', the
///   field block, the tie block;
///   [`crate::wiring::padded::RestShape`]).
/// * The two bit forms over `V`'s and `R`'s spaces, a slot block in place
///   of the power block.
///
/// The child's `level.system` is a file of its own
/// (`crate::system::system_artifact`).
///
/// # Errors
///
/// If a matrix does not build.
pub fn sc_matrices_artifact(views: &crate::wiring::padded::Views, rest: &crate::wiring::padded::Views) -> Result<Vec<u8>, String> {
    stacked_artifact(&[views], rest)
}

/// **[`sc_matrices_artifact`] over groups** (`docs/stacked-groups.md` §3):
/// `V` block-diagonal over the groups' views `views` (each over one row
/// count), group `g`'s block at its rows and columns with a `("group", γ)`
/// coordinate above each space, its cells at the widest's; `R` the groups'
/// rest stacked by its caller. At one group the file is
/// [`sc_matrices_artifact`]'s, no group coordinate.
///
/// # Errors
///
/// If the groups' views are not over one row count, or a matrix does not
/// build.
pub fn stacked_artifact(views: &[&crate::wiring::padded::Views], rest: &crate::wiring::padded::Views) -> Result<Vec<u8>, String> {
    let err = |e: morps_cart::Error| e.to_string();
    let nu_view = views.first().ok_or("an SC file of no group")?.nu_view;
    if views.iter().any(|v| v.nu_view != nu_view) {
        return Err("the groups' views are not over one row count".into());
    }
    let nu_cells = views.iter().map(|v| v.nu_cells).max().expect("a group");
    let mut b = Builder::new();
    // `(name, row space, column space, cell axis)`: the field form as a
    // `Csr`, and its bit form a `Frob` over the same node on the slot block
    // where the field form has its powers (`docs/cart-format.md` §5.5); a
    // group coordinate above both spaces past one group.
    let mut emit = |names: [&'static str; 5], blocks: &[&crate::wiring::padded::Views], nu_cells: usize, app: Option<&str>| -> Result<(), String> {
        let [name, bits, row_space, col_space, cell] = names;
        let gamma = morps_core::mle::log2_ceil(blocks.len()) as u32;
        let group = |mut axes: Vec<(&'static str, u32)>| {
            if gamma > 0 {
                axes.push(("group", gamma));
            }
            axes
        };
        let rows = b.space(row_space, &group(vec![("row", nu_view as u32), ("view", 2)])).map_err(err)?;
        let cols = b.space(col_space, &group(vec![("power", 7), (cell, nu_cells as u32)])).map_err(err)?;
        let (row_len, col_len) = (4usize << nu_view, 128usize << nu_cells);
        let mut by_row: Vec<Vec<(u32, F128)>> = vec![Vec::new(); row_len << gamma];
        for (g, v) in blocks.iter().enumerate() {
            for (r, c, coef) in v.entries() {
                by_row[g * row_len + r].push(((g * col_len + c) as u32, coef));
            }
        }
        let body = b.csr(2 + nu_view as u32 + gamma, &by_row);
        b.matrix(name, rows, cols, &[], body).map_err(err)?;
        let slot_cols = b.space(&format!("{row_space}.slots"), &group(vec![("slot", 7), (cell, nu_cells as u32)])).map_err(err)?;
        let frob = b.frob(body);
        let v = blocks[0];
        let bit_form = match app.filter(|_| !v.raw().is_empty()) {
            Some(name) => {
                // `Views::with_raw` keeps the entries in the file's normal
                // form, by row and column, summed and nonzero: their row
                // starts alone, not a list a row of the matrix.
                let mut starts = vec![0u32];
                for (k, &(r, _, _)) in v.raw().iter().enumerate() {
                    starts.resize((r as usize + 1).max(starts.len()), k as u32);
                }
                starts.push(v.raw().len() as u32);
                let entries: Vec<(u32, F128)> = v.raw().iter().map(|&(_, c, coef)| (c, coef)).collect();
                let raw = b.csr_normal(2 + v.nu_view as u32, &starts, &entries);
                b.matrix(name, rows, slot_cols, &[], raw).map_err(err)?;
                b.sum(frob, raw)
            }
            None => frob,
        };
        b.matrix(bits, rows, slot_cols, &[], bit_form).map_err(err)?;
        Ok(())
    };
    emit([SC_VIEWS, SC_VIEWS_BITS, "views", "powers", "cell"], views, nu_cells, None)?;
    emit([SC_REST, SC_REST_BITS, "rest", "rest.powers", "elem"], &[rest], rest.nu_cells, Some(SC_REST_APP))?;
    Ok(b.build())
}

/// **`V` and `R` read back from the SC matrices' CART file** (`bytes`,
/// [`sc_matrices_artifact`]'s) at the dimensions `dims`, each beside the
/// content hash of its bit form, the digest a level declares ([`views_in`]),
/// its bit forms checked ([`bit_forms_in`]).
///
/// # Errors
///
/// If the file does not parse ([`SystemFileError::Cart`]), and as
/// [`views_in`] and [`bit_forms_in`].
#[cfg(any(test, feature = "testing"))]
pub fn views_of(bytes: &[u8], dims: (usize, usize, usize)) -> Result<[(Views, [u8; 32]); 2], SystemFileError> {
    let bytes = morps_cart::AlignedBytes::from_slice(bytes);
    let a = morps_cart::Artifact::parse(&bytes).map_err(SystemFileError::Cart)?;
    let hashes = morps_cart::canon::content_hashes(&a).map_err(SystemFileError::Cart)?;
    let views = views_in(&a, &hashes, dims)?;
    bit_forms_in(&a, &hashes)?;
    Ok(views)
}

/// **`V` and `R` read from the parsed SC file `a`** of content hashes
/// `hashes` (a store's), each beside its bit form's hash in `hashes`: no
/// hash computed and the bit forms not checked, which [`bit_forms_in`] does.
///
/// # Errors
///
/// If a matrix is missing ([`SystemFileError::Cart`]), or is not of
/// `dims` (the row variables of one view, `V`'s cell variables, the child's
/// `Aux` block's, and `R`'s element variables), or its entries are not a
/// views matrix's
/// ([`SystemFileError::Shape`]). A matrix's dimensions are checked before
/// its entries are read.
pub fn views_in(
    a: &morps_cart::Artifact<'_>,
    hashes: &[[u8; 32]],
    (nu_view, nu_aux, nu_elems): (usize, usize, usize),
) -> Result<[(Views, [u8; 32]); 2], SystemFileError> {
    let shape = |s: String| SystemFileError::Shape(s);
    let field = |field: &str, nu_cells: usize| -> Result<morps_cart::Matrix<'_>, SystemFileError> {
        let m = a.matrix_named(field).map_err(SystemFileError::Cart)?;
        if m.instances() != 1 || (m.local_rows(), m.local_cols()) != (1u64 << (2 + nu_view), 1u64 << (7 + nu_cells)) {
            return Err(shape(format!("{field}: not of {} rows and {} columns' variables", 2 + nu_view, 7 + nu_cells)));
        }
        Ok(m)
    };
    let v = field(SC_VIEWS, nu_aux)?;
    let read = |m: morps_cart::Matrix<'_>, field: &str, bits: &str, nu_cells: usize| -> Result<(Views, [u8; 32]), SystemFileError> {
        let b = a.matrix_named(bits).map_err(SystemFileError::Cart)?;
        let csr = m.csr().ok_or_else(|| shape(format!("{field}: not a Csr body")))?;
        let views = Views::from_csr(nu_view, nu_cells, csr).map_err(shape)?;
        let Some(raw) = a.matrix_by_name(SC_REST_APP).filter(|_| field == SC_REST) else { return Ok((views, hashes[b.id() as usize])) };
        let mut at = Vec::new();
        a.matrix(raw).map_err(SystemFileError::Cart)?.walk_local(|r, c, v| at.push((r as u32, c as u32, v))).map_err(SystemFileError::Cart)?;
        Ok((views.with_raw(at).map_err(shape)?, hashes[b.id() as usize]))
    };
    let views = read(v, SC_VIEWS, SC_VIEWS_BITS, nu_aux)?;
    Ok([views, read(field(SC_REST, nu_elems)?, SC_REST, SC_REST_BITS, nu_elems)?])
}

/// **Each group's `V` read from a stacked SC file** `a`
/// ([`stacked_artifact`]'s past one group, `docs/family-setup.md` §6.5),
/// of content hashes `hashes`, group `g` at its own dimensions `dims[g]`
/// (as [`views_in`]'s): the stacked `V`'s block `g`, each row back at its
/// group's row bits; and the stacked matrices as the file holds them,
/// `V`'s blocks at the widest group's row bits, `R` and the bit forms'
/// digests, which [`crate::recursion::consumer::StackedMats::of`] writes.
/// Each group's columns of `R` fit its rows, so its own `R` cuts from the
/// stacked one when read
/// ([`crate::recursion::consumer::StackedMats::group_rest`]). Each `V`
/// is one `held` holds if it holds its entries (`held_or_built`). The
/// bit forms are not checked ([`bit_forms_in`]); a level's own digests of
/// the stacked file hold the split to it (`crate::recursion::cache::admitted`).
///
/// # Errors
///
/// As [`views_in`], and a group's `R` past its rows.
pub fn split_in(
    a: &morps_cart::Artifact<'_>,
    hashes: &[[u8; 32]],
    dims: &[(usize, usize, usize)],
    held: &mut Vec<Arc<Views>>,
) -> Result<(Vec<Arc<Views>>, crate::recursion::consumer::StackedMats), SystemFileError> {
    let shape = |s: String| SystemFileError::Shape(s);
    let max = |f: fn(&(usize, usize, usize)) -> usize| dims.iter().map(f).max().ok_or_else(|| shape("an SC file of no group".into()));
    let (nu, cells, elems, gamma) = (max(|d| d.0)?, max(|d| d.1)?, max(|d| d.2)?, morps_core::mle::log2_ceil(dims.len()));
    let field = |field: &str, nu_view: usize, nu_cells: usize| -> Result<morps_cart::Matrix<'_>, SystemFileError> {
        let m = a.matrix_named(field).map_err(SystemFileError::Cart)?;
        if m.instances() != 1 || (m.local_rows(), m.local_cols()) != (1u64 << (2 + nu_view), 1u64 << (7 + nu_cells)) {
            return Err(shape(format!("{field}: not of {} rows and {} columns' variables", 2 + nu_view, 7 + nu_cells)));
        }
        match m.csr() {
            Some(_) => Ok(m),
            None => Err(shape(format!("{field}: not a Csr body"))),
        }
    };
    let v = field(SC_VIEWS, nu + gamma, cells + gamma)?;
    let r = field(SC_REST, nu, elems + gamma)?;
    // The application's rows, group 0's (`docs/business-logic.md`
    // §5.4), in bit form at the stacked rows, as the file holds them.
    let mut raw = Vec::new();
    if let Some(m) = a.matrix_by_name(SC_REST_APP) {
        a.matrix(m).map_err(SystemFileError::Cart)?.walk_local(|r, c, x| raw.push((r as u32, c as u32, x))).map_err(SystemFileError::Cart)?;
    }
    let r = Views::from_csr(nu, elems + gamma, r.csr().expect("checked a Csr body")).map_err(shape)?.with_raw(raw).map_err(shape)?;
    // A group's `R` columns at its own rows, group 0's application rows at
    // its rows and elements; past its elements a column is another group's.
    let low = (1usize << nu) - 1;
    let past = |g: usize, row: usize| row & low >= 1 << dims[g].0;
    if let Some(g) = dims.iter().enumerate().position(|(g, _)| r.entries().any(|e| e.1 >> (7 + elems) == g && past(g, e.0))) {
        return Err(shape(format!("sc.rest: group {g}'s columns past its rows")));
    }
    if r.raw().iter().any(|&(row, c, _)| past(0, row as usize) || c as usize >> (7 + dims[0].2) != 0) {
        return Err(shape("sc.rest.app: an application row past group 0's rows or elements".into()));
    }
    // A stacked row `v·2^ν + j` back at `v·2^{ν_g} + j`.
    let back = |nu_g: usize, row: u64| (row >> nu) << nu_g | (row & ((1 << nu) - 1));
    let rows = 4u64 << nu;
    // Group `g`'s block of `V`, at the widest group's row bits, walked off
    // the file. A column of another group's block wraps past every column,
    // which `Views::from_walk` refuses.
    let mut blocks = Vec::with_capacity(dims.len());
    for (g, &(_, cells_g, _)) in dims.iter().enumerate() {
        let off = (g as u64) << (7 + cells);
        let vg = |f: &mut dyn FnMut(u64, u64, F128)| {
            v.walk_local(|row, c, x| {
                if row / rows == g as u64 {
                    f(row % rows, c.wrapping_sub(off), x)
                }
            })
            .expect("a Csr body walks")
        };
        blocks.push(held_or_built(held, (nu, cells_g), vg).map_err(shape)?);
    }
    // A group at the widest row bits holds its block as its own `V`.
    let mut groups = Vec::with_capacity(dims.len());
    for (g, &(nu_g, cells_g, _)) in dims.iter().enumerate() {
        groups.push(match nu_g == nu {
            true => blocks[g].clone(),
            false => {
                let walk = |f: &mut dyn FnMut(u64, u64, F128)| blocks[g].entries().for_each(|(row, c, x)| f(back(nu_g, row as u64), c as u64, x));
                held_or_built(held, (nu_g, cells_g), walk).map_err(shape)?
            }
        });
    }
    let digest = |bits: &str| a.matrix_named(bits).map(|m| hashes[m.id() as usize]).map_err(SystemFileError::Cart);
    let digests = [digest(SC_VIEWS_BITS)?, digest(SC_REST_BITS)?];
    let stacked = crate::recursion::consumer::StackedMats { views: blocks, rest: r.warmed(), digests };
    Ok((groups, stacked))
}

/// **The views matrix `walk` hands the entries of, at `dims`**: one `held`
/// holds, compared entry by entry before anything is built, or built,
/// warmed and held. A setup's roles can read one `V` or `R` twice: a group
/// past one verifies the children another role's level does
/// (`crate::recursion::cache::objects`).
///
/// # Errors
///
/// As [`Views::from_walk`].
pub(crate) fn held_or_built(
    held: &mut Vec<Arc<Views>>,
    (nu_view, nu_cells): (usize, usize),
    walk: impl Fn(&mut dyn FnMut(u64, u64, F128)),
) -> Result<Arc<Views>, String> {
    let same = |h: &Views| {
        let (mut entries, mut eq) = (h.entries(), (h.nu_view, h.nu_cells) == (nu_view, nu_cells) && h.raw().is_empty());
        if eq {
            walk(&mut |r, c, x| eq &= entries.next() == Some((r as usize, c as usize, x)));
        }
        eq && entries.next().is_none()
    };
    if let Some(h) = held.iter().find(|h| same(h)) {
        return Ok(h.clone());
    }
    let v = Arc::new(Views::from_walk(nu_view, nu_cells, &walk)?.warmed());
    held.push(v.clone());
    Ok(v)
}

/// **The SC file `a`'s bit forms are its field forms' expansions by `Φ`**,
/// by its content hashes `hashes`: each a `Frob` node over its field form's
/// on its own spaces, `R`'s summed with the application's rows when the file
/// holds them. Every reader but a prover key's setup checks it after
/// [`views_in`] (`docs/setup-phase.md` §3.6).
///
/// # Errors
///
/// A matrix missing ([`SystemFileError::Cart`]), or a bit form that is not
/// its field form's expansion ([`SystemFileError::Shape`]).
pub fn bit_forms_in(a: &morps_cart::Artifact<'_>, hashes: &[[u8; 32]]) -> Result<(), SystemFileError> {
    let named = |n: &str| a.matrix_named(n).map_err(SystemFileError::Cart);
    let hash = |m: &morps_cart::Matrix<'_>| hashes[m.id() as usize];
    for (field, bits) in [(SC_VIEWS, SC_VIEWS_BITS), (SC_REST, SC_REST_BITS)] {
        let (m, b) = (named(field)?, named(bits)?);
        let tail = a.matrix_by_name(SC_REST_APP).filter(|_| field == SC_REST).map(|_| named(SC_REST_APP).map(|raw| hash(&raw))).transpose()?;
        if (tail.is_none() && b.instances() != 1) || b.sum_tail_hash() != tail || b.content_hash_over(&hash(&m)) != Some(hash(&b)) {
            return Err(SystemFileError::Shape(format!("{bits} is not {field}'s expansion by Φ and the application's rows it holds")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_cart::{AlignedBytes, Artifact};
    use morps_field::F128;

    /// A views matrix of entries `(row, column)`, each with coefficient `v`.
    fn small(nu_view: usize, nu_cells: usize, v: F128, entries: &[(u64, u64)]) -> Views {
        Views::from_entries(nu_view, nu_cells, entries.iter().map(|&(r, c)| (r, c, v))).expect("the entries fit")
    }

    /// [`views_of`] reads the file back, slot for slot, each beside its bit
    /// form's digest, and refuses, by name, a file that does not parse, one
    /// without a matrix, a bit form naming another field form, and a matrix
    /// not of the dimensions asked for; and a views matrix refuses a column
    /// repeated within a row, keeping a row's columns in the file's order.
    #[test]
    fn views_of_reads_the_file_and_refuses_another() {
        let (v, r) = (small(1, 2, F128::ONE, &[(0, 0), (0, 129), (7, 300)]), small(1, 1, F128::from_u128(7), &[(1, 3), (4, 200)]));
        let bytes = sc_matrices_artifact(&v, &r).expect("emits");
        let dims = (1, 2, 1);
        let [(gv, dv), (gr, dr)] = views_of(&bytes, dims).expect("reads back");
        assert!(gv == v && gr == r, "the entries, slot for slot");
        assert_eq!(dv, morps_cart::content_hash_of(&bytes, SC_VIEWS_BITS).expect("V's bit form"));
        assert_eq!(dr, morps_cart::content_hash_of(&bytes, SC_REST_BITS).expect("R's bit form"));

        assert!(matches!(views_of(b"not a CART file", dims), Err(SystemFileError::Cart(_))), "garbage");
        assert!(
            matches!(views_of(&frobenius_artifact().expect("Φ emits"), dims), Err(SystemFileError::Cart(morps_cart::Error::NoMatrix(_)))),
            "a CART file without sc.views"
        );
        // A bit form over another node than its field form's.
        let other = {
            let mut b = Builder::new();
            let (rows, cols, slots) = (
                b.space("views", &[("row", 1), ("view", 2)]).expect("space"),
                b.space("powers", &[("power", 7), ("cell", 2)]).expect("space"),
                b.space("slots", &[("slot", 7), ("cell", 2)]).expect("space"),
            );
            let (rr, rc, rs) = (
                b.space("rest", &[("row", 1), ("view", 2)]).expect("space"),
                b.space("rest.powers", &[("power", 7), ("elem", 1)]).expect("space"),
                b.space("rest.slots", &[("slot", 7), ("elem", 1)]).expect("space"),
            );
            let entries = |d: u32| vec![vec![(d, F128::ONE)]];
            let (field, stray, rest) = (b.csr(3, &entries(0)), b.csr(3, &entries(1)), b.csr(3, &entries(0)));
            let (frob, frob_rest) = (b.frob(stray), b.frob(rest));
            b.matrix(SC_VIEWS, rows, cols, &[], field).expect("builds");
            b.matrix(SC_VIEWS_BITS, rows, slots, &[], frob).expect("builds");
            b.matrix(SC_REST, rr, rc, &[], rest).expect("builds");
            b.matrix(SC_REST_BITS, rr, rs, &[], frob_rest).expect("builds");
            b.build()
        };
        assert!(matches!(views_of(&other, dims), Err(SystemFileError::Shape(_))), "a bit form over another field form");
        for wrong in [(2, 2, 1), (1, 40, 1), (1, 2, 2)] {
            assert!(matches!(views_of(&bytes, wrong), Err(SystemFileError::Shape(_))), "another shape: {wrong:?}");
        }
        let of = |entries: &[(u64, u64)]| Views::from_entries(1, 1, entries.iter().map(|&(r, c)| (r, c, F128::ONE)));
        assert!(matches!(of(&[(0, 5), (0, 5)]), Err(e) if e.contains("a column repeated within a row")), "a repeated column");
        assert!(matches!(of(&[(1, 0), (0, 3)]), Err(e) if e.contains("entries are not row-major")), "not row-major");
        assert_eq!(of(&[(0, 5), (0, 3)]).expect("a row in the file's order").entries().map(|e| e.1).collect::<Vec<_>>(), [5, 3]);
        // Too few rows and columns: a field form narrower than a views matrix.
        let mut b = Builder::new();
        let (rows, cols) = (b.space("r", &[("row", 1)]).expect("space"), b.space("c", &[("col", 3)]).expect("space"));
        let (zero, zero_child) = (b.csr(1, &[]), b.csr(1, &[]));
        let slots = b.space("s", &[("slot", 7)]).expect("space");
        let bits = b.frob(zero_child);
        b.matrix(SC_VIEWS, rows, cols, &[], zero).expect("builds");
        b.matrix(SC_VIEWS_BITS, rows, slots, &[], bits).expect("builds");
        b.matrix(SC_REST, rows, cols, &[], zero).expect("builds");
        b.matrix(SC_REST_BITS, rows, slots, &[], bits).expect("builds");
        assert!(matches!(views_of(&b.build(), dims), Err(SystemFileError::Shape(_))), "a matrix that is not a views matrix");
    }

    /// `field.frobenius` is `Φ`, and its hash is pinned: row `k` applied to a
    /// cell's bits is the cell's `2^k`-th power, and the content hash is the
    /// fixed matrix's.
    #[test]
    fn the_frobenius_file_is_phi_and_its_hash_is_pinned() {
        let bytes = AlignedBytes::from_slice(&frobenius_artifact().expect("Φ emits"));
        let a = Artifact::parse(&bytes).expect("parses");
        let m = a.matrix_named(FROBENIUS).expect("named");
        assert_eq!((m.num_rows(), m.num_cols()), (128, 128));
        let x = F128::new(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
        let bits: Vec<F128> = (0..128).map(|u| if x.bit(u) { F128::ONE } else { F128::ZERO }).collect();
        let mut p = x;
        for (k, pk) in m.apply(&bits).expect("applies").into_iter().enumerate() {
            assert_eq!(pk, p, "row {k} is not the 2^{k}-th power");
            p = p.square();
        }
        let hex = morps_field::hex::encode(&m.content_hash());
        // `field.frobenius`'s content hash (`docs/matrix-catalog.md` §4.16).
        expect_test::expect!["143b5ff6a1881b94ea9a09336bdf6316a12e8fc18edf01992f14376a58f913b5"].assert_eq(&hex);
    }
}
