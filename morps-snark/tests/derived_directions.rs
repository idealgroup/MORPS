//! The derived-values audit's tamper directions, one list for every level shape:
//! the moves along each challenge combination's constant direction, as
//! [`morps_core::testing::tamper::lies`] takes them.

use morps_core::F128;
use morps_core::testing::tamper::{Record, tag_name};

/// One direction: a name and the `(message, element, delta)` moved.
pub type Direction = (String, Vec<(usize, usize, F128)>);

/// The `nth` message of kind `tag` whose segment contains `seg`.
fn at(rec: &Record, seg: &str, tag: &str, nth: usize) -> usize {
    rec.sent
        .iter()
        .enumerate()
        .filter(|(_, s)| s.segment.contains(seg) && tag_name(s.tag) == tag)
        .nth(nth)
        .unwrap_or_else(|| panic!("no message {tag} #{nth} in {seg}"))
        .0
}

/// The directions of a level of `children` children, over an honest run's
/// record and stream.
pub fn directions(rec: &Record, stream: &[u8], children: usize) -> Vec<Direction> {
    let value = |k: usize, e: usize| -> F128 {
        let i = (rec.sent[..k].iter().map(|s| s.arity as usize).sum::<usize>() + e) * morps_field::ELEM_BYTES;
        F128::from_le_bytes(stream[i..i + 16].try_into().expect("sixteen bytes"))
    };
    let delta = F128::new(0x1234_5678_9ABC_DEF1, 0x0FED_CBA9_8765_4321);
    let mut dirs: Vec<Direction> = Vec::new();
    // `t_eval` and `row_eval`, then the lookup and cap, then the first
    // product layer's pair.
    let outer = at(rec, "", "Evals", 0);
    let (t, row) = (value(outer, 0), value(outer, 1));
    dirs.push(("t_eval along e0 (start = t_eval + λ·top)".into(), vec![(outer, 0, delta)]));
    let row2 = (t * row) * (t + delta).inv();
    dirs.push(("t_eval along e0, row_eval moved to keep t·row".into(), vec![(outer, 0, delta), (outer, 1, row2 + row)]));
    let gkr = at(rec, "", "Evals", 2);
    let (e0, e1) = (value(gkr, 0), value(gkr, 1));
    dirs.push(("a product layer's pair swapped: (δ,δ), δ = e0+e1, the product kept".into(), vec![(gkr, 0, e0 + e1), (gkr, 1, e0 + e1)]));
    // `top`, then one sum a child.
    let top = at(rec, "", "ClaimedSum", 0);
    dirs.push(("the query's top".into(), vec![(top, 0, delta)]));
    dirs.push(("the query's first sum".into(), vec![(top + 1, 0, delta)]));
    dirs.push(("the children's sums along all-ones".into(), (1..=children).map(|c| (top + c, 0, delta)).collect()));
    // The SC landing, in wire order: A, B, C, P, then the four shares.
    let land = at(rec, "sc.land", "ClaimedSum", 0);
    let (a, b) = (value(land, 0), value(land + 1, 0));
    dirs.push(("the SC shares along all-ones".into(), (4..8).map(|i| (land + i, 0, delta)).collect()));
    let mut joint: Vec<(usize, usize, F128)> = (0..8).map(|i| (land + i, 0, delta)).collect();
    joint[3] = (land + 3, 0, (a + delta) * (b + delta) + a * b);
    dirs.push(("the SC views and shares by δ, P kept A·B (V's claim unchanged)".into(), joint));
    // The opening's orbit values along all-ones.
    let orbit: Vec<(usize, usize, F128)> = rec
        .sent
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(&*tag_name(s.tag), "SHatHead" | "SHat"))
        .flat_map(|(k, s)| (0..s.arity as usize).map(move |e| (k, e, delta)))
        .collect();
    dirs.push(("the opening's orbit values along all-ones".into(), orbit));
    // The split: `σ_X` and `u` together, `scale·u = value` kept.
    let (sx, xv) = (at(rec, "region.split", "ClaimedSum", 0), at(rec, "region.x_value", "ClaimedSum", 0));
    let ratio = value(xv, 0) * value(sx, 0).inv();
    dirs.push(("σ_X and u together (scale·u = value kept; σ_Y = γ + σ_X moved)".into(), vec![(sx, 0, delta), (xv, 0, delta * ratio)]));
    dirs
}
