//! The toy system the fragment's tests (`src/system/tests.rs`) run,
//! included by path:
//! random sparse relations over `u = (p ‖ x ‖ m ‖ z ‖ d)` that a witness
//! satisfies, from a seed, each relation a [`Gate`] of `[U;A;B]`. The
//! includer has the system's `Stack`, `system_file`, `system_of` and
//! `ULayout` in scope.

use morps_field::ZipEq;

use super::{Stack, ULayout, system_file, system_of};
use morps_core::F128;
use morps_core::testing::SplitMix;

/// A satisfiable system and its witness: the textbook values `v`, the IOP's
/// pads `m` and elements as sent `x = v + m`, the block `z`, the free cells
/// `d`, the primitives `p`.
pub struct Toy {
    /// The layout of `u`.
    pub layout: ULayout,
    /// The stacked matrix of `gates`.
    pub stack: Stack,
    /// The relations `stack` stacks, in order.
    pub gates: Vec<Gate>,
    /// The primitives, `p_0 = 1`.
    pub p: Vec<F128>,
    /// The textbook values.
    pub v: Vec<F128>,
    /// The IOP's pads.
    pub m: Vec<F128>,
    /// The elements as sent, `v + m`.
    pub x: Vec<F128>,
    /// The block.
    pub z: Vec<F128>,
    /// The free cells.
    pub d: [F128; 2],
    /// The elements each product relation defines, `v_c = (v_a + z_k)·(v_b + p_j)`.
    pub outputs: Vec<usize>,
}

/// Shape of a toy: the gate box, the `p` and `x` boxes, the padded IOP
/// elements, the block.
#[derive(Clone, Copy, Debug)]
pub struct ToyShape {
    /// `log₂` of the gate box.
    pub n_g: usize,
    /// `log₂` of `p`'s box.
    pub l_p: usize,
    /// `log₂` of `x`'s box.
    pub l_x: usize,
    /// The padded IOP elements.
    pub n_pads: usize,
    /// `log₂` of the block.
    pub log_block: usize,
}

fn rand_nonzero(rng: &mut SplitMix) -> F128 {
    loop {
        let x = rng.f128();
        if x != F128::ZERO {
            return x;
        }
    }
}

impl Toy {
    /// Random relations of both kinds filling the gate box: product
    /// relations `v_c = (v_a + z_k)·(v_b + p_j)` (a product term and a linear
    /// term), and linear ones `z_k = c·(v_a + v_b)` (one linear term, a
    /// multi-entry form). Each relation's coefficient is a sum of two
    /// primitives, the second at a constant (a row of `U` with two entries).
    pub fn new(shape: ToyShape, seed: u64) -> Self {
        let ToyShape { n_g, l_p, l_x, n_pads, log_block } = shape;
        let layout = ULayout::new(n_g, l_p, l_x, n_pads, Some(log_block)).unwrap();
        let mut rng = SplitMix(seed);
        let n_prim = 1 << l_p;
        let mut p: Vec<F128> = (0..n_prim).map(|_| rng.f128()).collect();
        p[0] = F128::ONE;
        let mut v: Vec<F128> = (0..n_pads).map(|_| rng.f128()).collect();
        let n_block = 1usize << log_block;
        let mut z: Vec<F128> = (0..n_block).map(|_| rng.f128()).collect();
        let budget = (1usize << n_g) - 2;
        let n_prod = (budget / 3).min(n_pads / 3).max(1);
        let n_lin = (budget - 2 * n_prod).min(n_block / 2);
        let n_in = n_pads - n_prod;
        let below = |rng: &mut SplitMix, n: usize| (rng.word() % n as u64) as usize;
        let prim = |rng: &mut SplitMix| 1 + (rng.word() % (n_prim as u64 - 1)) as usize;
        let col = |c: usize| c as u32;
        let hid = |t: usize, c: F128| [(col(layout.col_x(t)), c), (col(layout.col_m(t)), c)];
        let one = F128::ONE;
        let mut gates = Vec::new();
        let mut outputs = Vec::new();
        for r in 0..n_prod {
            let (a, b, c) = (below(&mut rng, n_in), below(&mut rng, n_in), n_in + r);
            let (k, j) = (below(&mut rng, n_block / 2), prim(&mut rng));
            v[c] = (v[a] + z[k]) * (v[b] + p[j]);
            outputs.push(c);
            let coef = vec![(col(prim(&mut rng)), one), (col(prim(&mut rng)), rng.f128())];
            let mut fa: SparseRow = hid(a, one).to_vec();
            fa.push((col(layout.col_z(k)), one));
            let mut fb: SparseRow = hid(b, one).to_vec();
            fb.push((col(j), one));
            gates.push(Gate { u: coef.clone(), a: fa, b: fb });
            gates.push(Gate { u: coef, a: hid(c, one).to_vec(), b: vec![(0, one)] });
        }
        for r in 0..n_lin {
            let (a, b, k) = (below(&mut rng, n_in), below(&mut rng, n_in), n_block / 2 + r);
            let c = rand_nonzero(&mut rng);
            z[k] = v[a] + v[b];
            let coef = vec![(col(prim(&mut rng)), one), (col(prim(&mut rng)), rng.f128())];
            let mut fa: SparseRow = hid(a, c).to_vec();
            fa.extend(hid(b, c));
            fa.push((col(layout.col_z(k)), c));
            gates.push(Gate { u: coef, a: fa, b: vec![(0, one)] });
        }
        let stack = stack_of(&layout, &gates);
        let m: Vec<F128> = (0..n_pads).map(|_| rng.f128()).collect();
        let x = v.iter().zip_eq(&m).map(|(a, b)| *a + *b).collect();
        let d = [rng.f128(), rng.f128()];
        let toy = Self { layout, stack, gates, p, v, m, x, z, d, outputs };
        assert_eq!(toy.stack.gate_sum(&toy.u()), F128::ZERO, "the toy's witness satisfies its system");
        toy
    }

    /// The committed vector `u`.
    pub fn u(&self) -> Vec<F128> {
        self.layout.u(&self.p, &self.x, &self.m, &self.z, self.d)
    }

    /// The statement a standalone run binds: `p ‖ x`.
    pub fn statement(&self) -> Vec<F128> {
        self.p.iter().chain(&self.x).copied().collect()
    }

    /// The same system with relation `r`'s output moved by `delta` (a wrong
    /// product in the witness): `x` moves, the pads stay.
    pub fn with_wrong_product(&self, r: usize, delta: F128) -> Self {
        let c = self.outputs[r];
        let mut v = self.v.clone();
        v[c] += delta;
        let x = v.iter().zip_eq(&self.m).map(|(a, b)| *a + *b).collect();
        Self {
            layout: self.layout.clone(),
            stack: self.stack.clone(),
            gates: self.gates.clone(),
            p: self.p.clone(),
            v,
            m: self.m.clone(),
            x,
            z: self.z.clone(),
            d: self.d,
            outputs: self.outputs.clone(),
        }
    }

    /// Fresh system pads over the fragment's slots, the landing's left zero.
    pub fn pads(&self, seed: u64) -> Vec<F128> {
        let mut rng = SplitMix(seed);
        let landing = self.layout.landing_slots();
        (0..self.layout.slots()).map(|t| if landing.contains(&t) { F128::ZERO } else { rng.f128() }).collect()
    }
}

/// One sparse row: `(column of u, coefficient)`.
pub type SparseRow = Vec<(u32, F128)>;

/// One term of the system (`docs/zk-pads.md` §4.4): its coefficient row
/// over `p` (`U`) and its two operand rows over `u` (`A`, `B`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gate {
    /// The coefficient over `p`'s columns.
    pub u: SparseRow,
    /// The first operand over `u`.
    pub a: SparseRow,
    /// The second operand over `u`.
    pub b: SparseRow,
}

/// The stack of `gates` on `layout`, the free gates appended
/// (`docs/zk-pads.md` §4.4's table), its rows normalised by
/// [`morps_cart::Builder::csr`] and read back.
fn stack_of(layout: &ULayout, gates: &[Gate]) -> Stack {
    let (n, n_g) = (gates.len(), layout.n_g);
    assert!(n + 2 <= 1 << n_g, "the toy's gates and the free pair fit its box");
    let mut rows: Vec<SparseRow> = vec![Vec::new(); (2 << n_g) + n + 2];
    for (j, g) in gates.iter().enumerate() {
        (rows[j], rows[(1 << n_g) + j], rows[(2 << n_g) + j]) = (g.u.clone(), g.a.clone(), g.b.clone());
    }
    rows[(1 << n_g) + n] = vec![(layout.col_d(0) as u32, F128::ONE)];
    rows[(2 << n_g) + n + 1] = vec![(layout.col_d(1) as u32, F128::ONE)];
    let file = system_file(n_g, layout.n_y, |b| b.csr(n_g as u32 + 2, &rows)).expect("the toy's level.system");
    system_of(&morps_cart::CartFile::new(morps_cart::AlignedBytes::from_slice(&file)).expect("the toy's file")).expect("the toy's level.system").0
}
