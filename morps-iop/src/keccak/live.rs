//! **The scale of a level's hash constants along the instance axis**
//! (`docs/recursion.md` §8): a value per child that multiplies every
//! constant of that child's hashes — the round constants, the lane-16
//! bytes, the fixed vectors — so a child whose scale is zero hashes zero
//! to zero. The children are copies of one child's instance axis
//! (`docs/hash-layout.md` §3), so the scale at an instance point is the
//! flags' extension at its top coordinates, but for one window kept at one
//! (an application's class, which is no child's).
//!
//! A layout of several groups (`docs/lowering.md` §5.2, G5) holds one
//! scale a group, each over its own window, and the axis's scale is their
//! table at the finest copy ([`Live::stacked`]): at one group that table is
//! the group's flags.
//!
//! Entry points: [`Live::ones`], [`Live::of`], [`Live::stacked`],
//! [`Live::group`], [`Live::child`], [`Live::at`], and for a prover
//! [`Live::on`]. Protocol code takes a `Live` from its caller and names no
//! flag.

use morps_core::F128;
use morps_core::sym::Arith;

/// An aligned window of the instance axis: instances `base .. base + 2^lg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Its first instance, a multiple of its size.
    pub base: usize,
    /// `log₂` of its size.
    pub lg: usize,
}

/// The scale ([module docs](self)).
#[derive(Clone, Debug)]
pub struct Live<V> {
    /// Each child's scale; `None` when every constant is itself.
    flags: Option<Vec<V>>,
    /// The children: the copies of one child's axis.
    copies: usize,
    /// `log₂` of one child's axis: the child is the coordinates from here.
    lg_copy: usize,
    /// The window whose constants are themselves whatever the flags.
    clear: Option<Window>,
    /// Each group's own scale ([`Self::group`]), for two groups or more;
    /// empty for one, which is its own.
    groups: Vec<Live<V>>,
}

impl<V: Arith> Live<V> {
    /// Every constant itself, over `copies` children of `2^lg_copy`
    /// instances each: a statement that verifies no child, or a test's.
    pub fn ones(copies: usize, lg_copy: usize) -> Self {
        Self { flags: None, copies, lg_copy, clear: None, groups: Vec::new() }
    }

    /// Every constant itself over `lay`'s groups, each of its copies.
    pub fn ones_of(lay: &crate::keccak::sponge::Layout) -> Self {
        Self::stacked(lay, lay.groups.iter().map(|a| Self::ones(a.copies, a.lg_copy)).collect())
    }

    /// **The scale of `lay`'s groups**, group `g`'s `parts[g]` over its
    /// window (`docs/lowering.md` §5.2, G5): the table of every copy
    /// slot's flag at the finest copy, a group's flag repeated over its
    /// copy's slots, zero outside every group; a stack of one group is that
    /// group's scale, as a stack of one matrix is the matrix.
    ///
    /// # Panics
    ///
    /// The window a group keeps clear (an application's,
    /// `docs/business-logic.md` §5.4) stays clear on the axis.
    ///
    /// # Panics
    ///
    /// If `parts` is not one a group, a part is itself a stack, two keep a
    /// window clear, or a clear window is wider than the finest copy.
    pub fn stacked(lay: &crate::keccak::sponge::Layout, mut parts: Vec<Self>) -> Self {
        assert_eq!(parts.len(), lay.groups.len(), "Live::stacked: one scale a group");
        if parts.len() == 1 {
            return parts.swap_remove(0);
        }
        assert!(parts.iter().all(|p| p.groups.is_empty()), "Live::stacked: a stack of stacks");
        let lg = parts.iter().map(|p| p.lg_copy).min().expect("a group");
        let mut clear = parts.iter().filter_map(|p| p.clear);
        let (window, more) = (clear.next(), clear.next());
        assert!(more.is_none() && window.is_none_or(|w| w.lg <= lg), "Live::stacked: a clear window a stack, inside the finest copy");
        let mut table = vec![V::zero(); 1 << (lay.nu - lg)];
        for (a, p) in morps_field::ZipEq::zip_eq(lay.groups.iter(), &parts) {
            for c in 0..1usize << (a.lg - p.lg_copy) {
                let flag = match &p.flags {
                    Some(f) => f.get(c).cloned().unwrap_or_else(V::zero),
                    None if c < p.copies => V::one(),
                    None => V::zero(),
                };
                let at = (a.base + (c << p.lg_copy)) >> lg;
                table[at..at + (1 << (p.lg_copy - lg))].fill(flag);
            }
        }
        Self { copies: table.len(), flags: Some(table), lg_copy: lg, clear: window, groups: parts }
    }

    /// Group `g`'s own scale, over its copies: this one at one group.
    ///
    /// # Panics
    ///
    /// If there is no group `g`.
    pub fn group(&self, g: usize) -> &Self {
        match self.groups.get(g) {
            Some(p) => p,
            None => {
                assert!(g == 0 && self.groups.is_empty(), "Live::group: group {g} of {}", self.groups.len().max(1));
                self
            }
        }
    }

    /// The children's scales `flags`, child `c` the instances
    /// `c ≪ lg_copy ..`, `clear` kept at one. A copy past the last child
    /// has scale zero.
    pub fn of(flags: Vec<V>, lg_copy: usize, clear: Option<Window>) -> Self {
        Self { copies: flags.len(), flags: Some(flags), lg_copy, clear, groups: Vec::new() }
    }

    /// The child's coordinates: `⌈lg K⌉`.
    pub fn lg_k(&self) -> usize {
        morps_core::mle::log2_ceil(self.copies.max(1))
    }

    /// The scales' extension at the child coordinates `bits`:
    /// `Σ_c flag_c · eq(c, bits)`, every flag one without flags (the
    /// children's mass).
    ///
    /// # Panics
    ///
    /// If `bits` is not [`Self::lg_k`] coordinates.
    pub fn child(&self, bits: &[V]) -> V {
        assert_eq!(bits.len(), self.lg_k(), "Live::child: one coordinate per child bit");
        let Some(flags) = &self.flags else {
            let field = morps_cart::affine::Field::range(bits.len(), 0, self.copies.max(1), 1);
            return if field.is_full() { V::one() } else { crate::keccak::region::range_mass(&field, bits) };
        };
        let mut acc: Vec<V> = flags.clone();
        for b in bits {
            // A pair `(a, b)` folds to `a + (a + b)·r`; a last one alone to
            // `a + a·r`, its partner the zero of no child.
            acc = acc.chunks(2).map(|p| p[0].add(&p.get(1).map_or_else(|| p[0].clone(), |q| p[0].add(q)).mul(b))).collect();
        }
        acc.swap_remove(0)
    }

    /// `v` times [`Self::child`] at `bits`: `v` itself where that is the
    /// constant one, with no multiplication.
    pub fn scaled(&self, v: &V, bits: &[V]) -> V {
        if self.flags.is_none() && self.copies.max(1).is_power_of_two() { v.clone() } else { v.mul(&self.child(bits)) }
    }

    /// The scale's multilinear extension at the instance point `inst`
    /// (LSB-first): the flags' at its top coordinates, plus, for the clear
    /// window, its indicator's times one plus the flag of the child whose
    /// copy holds it. One without flags.
    pub fn at(&self, inst: &[V]) -> V {
        let Some(flags) = &self.flags else { return V::one() };
        let s = self.child(&inst[self.lg_copy..]);
        let Some(w) = self.clear else { return s };
        let one = V::one();
        let on = inst[w.lg..].iter().enumerate().fold(one.clone(), |a, (k, r)| a.mul(&if (w.base >> (w.lg + k)) & 1 == 1 { r.clone() } else { one.add(r) }));
        match flags.get(w.base >> self.lg_copy) {
            Some(f) => s.add(&one.add(f).mul(&on)),
            None => s.add(&on),
        }
    }
}

impl Live<F128> {
    /// Whether instance `i`'s constants are themselves: a prover's flags
    /// are zero or one.
    pub fn on(&self, i: usize) -> bool {
        let Some(flags) = &self.flags else { return true };
        self.clear.is_some_and(|w| i >> w.lg == w.base >> w.lg) || flags.get(i >> self.lg_copy).is_some_and(|f| !f.is_zero())
    }

    /// Whether any child's scale is zero.
    pub fn any_off(&self) -> bool {
        self.flags.as_ref().is_some_and(|f| f.iter().any(|x| x.is_zero()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scale at a Boolean instance is the instance's child's flag, one
    /// on the clear window and zero past the last child; [`Live::on`] is
    /// its support.
    #[test]
    fn the_scale_at_an_instance_is_its_childs_flag() {
        let f = F128::from_u128;
        let (nu, lg_copy, clear) = (6usize, 4usize, Window { base: 8, lg: 2 });
        let flags = [f(7), f(0), f(11)];
        let live = Live::of(flags.to_vec(), lg_copy, Some(clear));
        for i in 0..1usize << nu {
            let p: Vec<F128> = morps_core::mle::index_point(i, nu);
            let want = if (8..12).contains(&i) { F128::ONE } else { flags.get(i >> lg_copy).copied().unwrap_or(F128::ZERO) };
            assert_eq!(live.at(&p), want, "instance {i}");
            assert_eq!(live.on(i), !want.is_zero(), "instance {i}");
        }
        // And it is that table's extension off the cube.
        let table: Vec<F128> =
            (0..1usize << nu).map(|i| if (8..12).contains(&i) { F128::ONE } else { flags.get(i >> lg_copy).copied().unwrap_or(F128::ZERO) }).collect();
        let p: Vec<F128> = (0..nu as u128).map(|k| f(0x1234 + 77 * k)).collect();
        assert_eq!(live.at(&p), morps_core::mle::eval_mle(&table, &p), "the extension");
        let ones = Live::<F128>::ones(3, 4);
        assert_eq!(ones.at(&[f(3); 6]), F128::ONE);
        let p = [f(5), f(9)];
        assert_eq!(ones.child(&p), (0..3usize).map(|c| morps_field::eq_table(&p)[c]).fold(F128::ZERO, |a, b| a + b), "the children's mass");
        assert!(ones.on(63) && !ones.any_off() && live.any_off());
    }

    /// **Two groups' scale** (`docs/lowering.md` §5.2, G5): a group of one
    /// child of `2^4` instances and one of three children of `2^2`, stacked,
    /// is each instance's child's flag, zero in the gap and past the last
    /// child, and that table's extension; each group keeps its own scale,
    /// and group 0's clear window (an application's) stays clear.
    #[test]
    fn two_groups_scale_by_their_own_flags() {
        use crate::keccak::sponge::{HashClass, Layout, Salt, layout};
        let f = F128::from_u128;
        let class = |hashes| HashClass { hashes, payload_len: 16, tag: 1, salt: Salt::Unsalted };
        let (a, b) = (layout(&[class(16)]), layout(&[class(4)]).copies(3));
        let lay = Layout::stacked(vec![a, b]);
        let (ga, gb) = (lay.groups[0], lay.groups[1]);
        assert_eq!((ga.base, ga.lg, gb.base, gb.lg, lay.nu), (0, 4, 16, 4, 5), "group 1 at its own size past group 0");
        let flags = [f(9), f(5), f(0)];
        for clear in [None, Some(Window { base: 4, lg: 2 })] {
            let live = Live::stacked(&lay, vec![Live::of(vec![f(7)], ga.lg_copy, clear), Live::of(flags.to_vec(), gb.lg_copy, None)]);
            let want = |i: usize| match i {
                4..8 if clear.is_some() => F128::ONE,
                0..16 => f(7),
                _ => flags.get((i - 16) >> 2).copied().unwrap_or(F128::ZERO),
            };
            let table: Vec<F128> = (0..32).map(want).collect();
            for (i, &t) in table.iter().enumerate() {
                let p: Vec<F128> = (0..5).map(|k| if (i >> k) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
                assert_eq!(live.at(&p), t, "instance {i}");
                assert_eq!(live.on(i), !t.is_zero(), "instance {i}");
            }
            let p: Vec<F128> = (0..5u128).map(|k| f(0x77 + 13 * k)).collect();
            assert_eq!(live.at(&p), morps_core::mle::eval_mle(&table, &p), "the extension");
            let q = [f(3), f(4)];
            assert_eq!(live.group(1).child(&q), Live::of(flags.to_vec(), 2, None).child(&q), "group 1's own scale");
        }
    }
}
