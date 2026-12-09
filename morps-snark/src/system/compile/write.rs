//! The compile's writer (`docs/zk-pads.md` §4.4, §3.5 pass 2): the pass's
//! terms renamed onto `p`'s layout, put in gate order and written once as
//! `level.system`'s rows, in their final columns, into its CART file.
//! Entry point [`system`].

use morps_core::F128;

use super::pass::Terms;
use super::{CompileError, Entry, ULayout};
use crate::system::{RunOf, Stack, ULayoutError, system_file, system_of};

/// What a compile counts of its terms, for the census (§4.4): product and
/// linear terms, and those whose coefficient is one primitive at a constant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// The product terms and the linear terms.
    pub terms: (usize, usize),
    /// The terms whose coefficient is one primitive at a constant.
    pub single: usize,
}

/// **`level.system` of `terms`**, `prim` each graph node's `p` index and
/// `p_of` each program operation's, `u` laid out by `layout` at the live
/// gates' count: product terms, then linear terms, each in operand order
/// (§4.4), each gate's coefficient and operands runs of two arenas; the
/// rows written into one `Csr` body and the file read back once
/// ([`system_of`]) for the stack and its content hash.
///
/// # Errors
///
/// A layout that does not hold the gates.
pub(super) fn system(
    terms: &Terms,
    prim: &[u32],
    p_of: &[u32],
    layout: impl FnOnce(usize) -> Result<ULayout, ULayoutError>,
) -> Result<(Stack, [u8; 32], ULayout, Counts), CompileError> {
    let mut ents: Vec<(Entry, F128)> = Vec::new();
    let mut coefs: Vec<(u32, F128)> = Vec::new();
    // A form renamed (`Prim` to its `p` index) and sorted; a coefficient
    // over `p`'s indices, ascending: each a run of its arena.
    let mut form = |f: &[(Entry, F128)]| {
        let at = ents.len();
        ents.extend(f.iter().map(|&(e, c)| (if let Entry::Prim(i) = e { Entry::Prim(prim[i as usize]) } else { e }, c)));
        ents[at..].sort_unstable();
        at..ents.len()
    };
    let mut coef = |lc: &super::program::LinComb| {
        let at = coefs.len();
        coefs.extend(lc.iter().map(|(&o, &c)| (p_of[o as usize], c)));
        coefs[at..].sort_unstable_by_key(|&(k, _)| k);
        at..coefs.len()
    };
    let mut gates = Vec::with_capacity(terms.prod.len() + terms.lin.len());
    for ((a, b), lc) in terms.prod.iter().filter(|(_, lc)| !lc.is_empty()) {
        gates.push([coef(lc), form(a), form(b)]);
    }
    let one = form(&[(Entry::One, F128::ONE)]);
    let prods = gates.len();
    for (&e, lc) in terms.lin.iter().filter(|(_, lc)| !lc.is_empty()) {
        gates.push([coef(lc), form(&[(e, F128::ONE)]), one.clone()]);
    }
    let ent = |r: &std::ops::Range<usize>| &ents[r.clone()];
    for g in &mut gates[..prods] {
        if ent(&g[1]) > ent(&g[2]) {
            g.swap(1, 2);
        }
    }
    // One stable sort of each list (of gates, not of entries), the terms'
    // map order breaking a tie.
    gates[..prods].sort_by(|g, h| (ent(&g[1]), ent(&g[2])).cmp(&(ent(&h[1]), ent(&h[2]))));
    gates[prods..].sort_by_key(|g| ent(&g[1])[0].0);
    let single = gates.iter().filter(|g| g[0].len() == 1).count();
    let counts = Counts { terms: (prods, gates.len() - prods), single };
    let l = layout(gates.len() + 2).map_err(|_| CompileError::Malformed("u's layout"))?;
    debug_assert!(gates.len() + 2 <= 1 << l.n_g, "the layout's gate box holds the gates");
    // `u`'s columns by table, read off its layout once.
    let m: Vec<u32> = (0..l.n_pads).map(|t| l.col_m(t) as u32).collect();
    let z = if l.runs.iter().any(|r| r.of == RunOf::Block) { l.col_z(0) as u32 } else { 0 };
    let x = if l.n_pads > 0 { l.col_x(0) as u32 } else { 0 };
    let d = [l.col_d(0) as u32, l.col_d(1) as u32];
    let col = |e: Entry| match e {
        Entry::One => 0,
        Entry::Prim(k) => k,
        Entry::V(t) => m[t as usize],
        Entry::Z(k) => z + k,
    };
    // A form's row, ascending: `p`'s columns, `x`'s, then the pads and the
    // block's cells merged, each ascending in its index (§2.3).
    let row = |f: &[(Entry, F128)], out: &mut Vec<(u32, F128)>| {
        let v = f.partition_point(|(e, _)| matches!(e, Entry::One | Entry::Prim(_)));
        let zs = v + f[v..].partition_point(|(e, _)| matches!(e, Entry::V(_)));
        out.extend(f[..v].iter().map(|&(e, c)| (col(e), c)));
        out.extend(f[v..zs].iter().map(|&(e, c)| (x + if let Entry::V(t) = e { t } else { 0 }, c)));
        let (mut i, mut j) = (v, zs);
        while i < zs || j < f.len() {
            let k = if j == f.len() || (i < zs && col(f[i].0) < col(f[j].0)) { &mut i } else { &mut j };
            out.push((col(f[*k].0), f[*k].1));
            *k += 1;
        }
    };
    // Block `k` of `[U;A;B]`: the gates' rows, the free pair's (`j_A`'s `A`
    // and `j_B`'s `B` a free cell), the rest empty.
    let (mut starts, mut out) = (vec![0u32], Vec::with_capacity(coefs.len() + 2 * ents.len() + 2));
    for k in 0..3 {
        starts.resize((k << l.n_g) + 1, out.len() as u32);
        for g in &gates {
            match k {
                0 => out.extend_from_slice(&coefs[g[0].clone()]),
                _ => row(ent(&g[k]), &mut out),
            }
            starts.push(out.len() as u32);
        }
        for free in 1..=2 {
            if k == free {
                out.push((d[free - 1], F128::ONE));
            }
            starts.push(out.len() as u32);
        }
    }
    let malformed = CompileError::Malformed("level.system's file");
    let bytes = system_file(l.n_g, l.n_y, |b| b.csr_normal(l.n_g as u32 + 2, &starts, &out)).map_err(|_| malformed.clone())?;
    let file = morps_cart::CartFile::new(morps_cart::AlignedBytes::from_slice(&bytes)).map_err(|_| malformed.clone())?;
    let (stack, id) = system_of(&file).map_err(|_| malformed.clone())?;
    Ok((stack, file.artifact().matrix(id).map_err(|_| malformed)?.content_hash(), l, counts))
}
