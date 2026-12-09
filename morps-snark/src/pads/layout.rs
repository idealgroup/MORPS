use super::*;
use sym::PadScale as _;

/// One run of the IOP pads in the grid (`docs/zk-pads.md` §2.1): pads
/// `first .. first + 2^log_len` in transcript order, an aligned run of
/// element cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadRun {
    /// The pad index (compact element index) of the run's first cell.
    pub first: usize,
    /// `log₂` of its length.
    pub log_len: usize,
    /// Its cells.
    pub region: Span,
}

/// **Where a pure-pad level commits everything** (`docs/zk-pads.md` §2.1):
/// the witness's aligned bit block; the IOP pads as the dyadic runs of `u`'s
/// hidden half ([`ULayout::runs`]), each aligned to its size; the committed
/// block `z` — the statement's block, then the children's claims — as one
/// aligned run; the two free cells; and the system run, the `3n_g + 2n_y + 1`
/// system pads in their slots' order, the landing's three slots skipped. The
/// clear twin places the witness and the block only. Element runs are placed
/// in descending size, so none wastes cells to align.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Witness bit-cube variables.
    pub nu_wit: usize,
    /// The witness's aligned block, in bits.
    pub witness: Span,
    /// The cap's slots, `Slot::Msg(t)` for `t < n_cap`: claimed, no cell.
    pub n_cap: usize,
    /// The IOP's padded elements past the cap (`x`'s length, `ULayout::n_pads`).
    pub n_iop: usize,
    /// The IOP pads' runs; none under the clear twin.
    pub pads: Vec<PadRun>,
    /// The committed block's run, `2^⌈log₂ n_z⌉` cells (empty when `n_z = 0`).
    pub z: Span,
    /// Committed block cells (`Slot::Z(k)`, `k < n_z`).
    pub n_z: usize,
    /// The statement's own block among them: `Z(0 .. n_block)`.
    pub n_block: usize,
    /// `d_A`, `d_B`; empty under the clear twin.
    pub free: Span,
    /// The system pads' run; empty under the clear twin.
    pub system: Span,
    /// `u`'s layout, the compile's (§4.6).
    pub u: ULayout,
    /// Committed elements the layout uses: the grid must have this many.
    pub n_cells: usize,
}

/// **`level.pads`** (`docs/zk-pads.md` §2.1): the IOP pads `m`, the system
/// pads `h`, the free cells `d_A`, `d_B`.
pub(crate) struct PadLayout {
    pub(super) m: Vec<F128>,
    pub(super) h: Vec<F128>,
    pub(super) d: [F128; 2],
}

impl PadLayout {
    /// The pads of a level laid out as `lay`, off `rng` in that order (zeros,
    /// nothing drawn, under the clear twin).
    pub(super) fn draw<M: Draw>(lay: &Layout, rng: &mut PrgStream) -> Self {
        let (m, h, d) = (M::pads(lay.n_iop, rng), M::pads(lay.u.system_pads(), rng), M::pads(2, rng));
        Self { m, h, d: [d[0], d[1]] }
    }

    /// The pads `prove` draws for a level laid out as `lay` under
    /// `seed`: [`Self::draw`] off its `level.pads` stream.
    pub(super) fn of_seed<M: Draw>(lay: &Layout, seed: &ProverSeed) -> Self {
        Self::draw::<M>(lay, &mut seed.stream("level.pads"))
    }

    /// **Each slot's pad**, in transcript order: none on the cap's, the
    /// IOP's `m`, the system's `h`, none on the landing's three. Slot `t` is
    /// the stream's element `t` (the [`sym::Padding`] sink adds a slot's
    /// pad to each element out, and skips one for each element sent clear).
    pub(super) fn by_slot(&self, lay: &Layout) -> Vec<Option<F128>> {
        let mut by_slot = vec![None; lay.n_cap];
        by_slot.extend(self.m.iter().map(|&m| Some(m)));
        by_slot.extend((0..lay.u.slots()).map(|s| lay.system_pad(s).map(|i| self.h[i])));
        by_slot
    }
}

/// **The pad of every slot a level's prover sends** (`docs/zk-pads.md`
/// §2.1), for a harness that holds the run's seed: what
/// [`super::prove`] draws under `seed` for a level laid out as `lay`
/// and adds to the stream's element `t` (`None` for an element sent clear,
/// the cap's and the landing's). The sent value minus its pad is the value
/// the prover computed. Read-only: the prover draws them once, here. A
/// harness's (`testing`): no production caller reads a run's pads.
#[cfg(any(test, feature = "testing"))]
pub fn slot_pads<M: Draw>(lay: &Layout, seed: &ProverSeed) -> Vec<Option<F128>> {
    PadLayout::of_seed::<M>(lay, seed).by_slot(lay)
}

/// One run to place.
enum Place {
    Pads(usize, usize),
    Z,
    Free,
    System,
}

impl Layout {
    /// The layout of a level whose compiled system has `u` on `regions`, at
    /// mode `M`: `n_cap` cap slots, `n_z` block cells of which the
    /// statement's are the first `n_block`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::Refused`] for a statement block that is not a power of
    /// two beside children's claims (the block run is one aligned run of `u`,
    /// so the statement's tensor over its own `2^⌈log₂ n_block⌉` cells must
    /// not reach a child's), and a `u` whose hidden half does not hold the
    /// block.
    pub fn laid<M: Draw>(regions: &mut Regions, nu_wit: usize, n_cap: usize, (n_z, n_block): (usize, usize), u: ULayout) -> Result<Self, LayoutError> {
        if n_block > 0 && n_z > n_block && !n_block.is_power_of_two() {
            return Err(LayoutError::Refused(format!(
                "a pure-pad level: a statement block of {n_block} cells beside children's claims must be a power of two"
            )));
        }
        let block_run = u.runs.iter().find(|r| r.of == crate::system::RunOf::Block);
        let want = (n_z > 0).then(|| morps_core::mle::log2_ceil(n_z) as usize);
        if block_run.map(|r| r.log_len) != want {
            return Err(LayoutError::Refused(format!("a pure-pad level: u's block run is not the {n_z} cells' aligned run")));
        }
        let witness = witness_block(regions, nu_wit);
        let mut todo: Vec<(usize, Place)> = Vec::new();
        for r in &u.runs {
            match r.of {
                crate::system::RunOf::Pads { first } => todo.extend(M::Scale::pad(|| (r.log_len, Place::Pads(first, r.log_len)))),
                crate::system::RunOf::Free => todo.extend(M::Scale::pad(|| (1, Place::Free))),
                crate::system::RunOf::Block => todo.push((r.log_len, Place::Z)),
            }
        }
        todo.extend(M::Scale::pad(|| (morps_core::mle::log2_ceil(u.system_pads()) as usize, Place::System)));
        // One block aligned to the largest run, the runs packed in it.
        let lgs: Vec<usize> = todo.iter().map(|(lg, _)| *lg).collect();
        let (offsets, end) = crate::system::pack_descending(0, &lgs);
        let (block, _) = regions.elements_aligned(end, lgs.iter().copied().max().unwrap_or(0));
        let empty = regions.run_at(0, 0);
        let (mut pads, mut z, mut free, mut system) = (Vec::new(), empty, empty, empty);
        for ((lg, what), at) in todo.into_iter().zip_eq(offsets) {
            let region = Span::new(block.base + at * morps_field::PACKING, morps_field::PACKING << lg);
            match what {
                Place::Pads(first, log_len) => pads.push(PadRun { first, log_len, region }),
                Place::Z => z = region,
                Place::Free => free = region,
                Place::System => system = region,
            }
        }
        pads.sort_by_key(|r| r.first);
        let ends = pads.iter().map(|r| r.region.end()).chain([witness.end(), z.end(), free.end(), system.end()]);
        let n_cells = ends.max().expect("the witness").div_ceil(morps_field::PACKING);
        let n_iop = u.n_pads;
        Ok(Self { nu_wit, witness, n_cap, n_iop, pads, z, n_z, n_block, free, system, u, n_cells })
    }

    /// Check the layout fits a grid of `n_cells` elements.
    ///
    /// # Errors
    ///
    /// [`LayoutError::Grid`] if it needs more.
    pub fn fits(&self, n_cells: usize) -> Result<(), LayoutError> {
        if self.n_cells > n_cells {
            return Err(LayoutError::Grid { needs: self.n_cells, grid: n_cells });
        }
        Ok(())
    }

    /// **The layout's zero-knowledge facts** (`docs/zk-pads.md` §2.1), which
    /// [`super::CompiledShape::derived`] makes true at setup: the runs placed are
    /// `u`'s — a region a pad
    /// run of `u`'s hidden half at its length, the free cells and the system
    /// run, at the padded mode only, and the block at `2^⌈log₂ n_z⌉` cells —
    /// and they and the witness are pairwise disjoint and inside `grid`.
    ///
    /// # Errors
    ///
    /// The first fact that fails.
    pub fn check_zk<M: Draw>(&self, grid: Grid) -> Result<(), String> {
        use morps_core::mle::log2_ceil;
        use morps_field::PACKING;
        let mut want: Vec<(usize, usize)> = self
            .u
            .runs
            .iter()
            .filter_map(|r| match r.of {
                crate::system::RunOf::Pads { first } => M::Scale::pad(|| (first, r.log_len)),
                _ => None,
            })
            .collect();
        want.sort_unstable();
        let got: Vec<(usize, usize)> = self.pads.iter().map(|p| (p.first, p.log_len)).collect();
        let lens = self.pads.iter().all(|p| p.region.len == PACKING << p.log_len);
        if got != want || !lens {
            return Err(format!("the pad runs placed are {got:?}, u's at the mode are {want:?}"));
        }
        let z_cells = if self.n_z == 0 { 0 } else { 1 << log2_ceil(self.n_z) };
        let sized = [
            (self.z, z_cells * PACKING),
            (self.free, M::Scale::pad(|| 2 * PACKING).unwrap_or(0)),
            (self.system, M::Scale::pad(|| PACKING << log2_ceil(self.u.system_pads())).unwrap_or(0)),
        ];
        if self.n_block > self.n_z || sized.iter().any(|(r, n)| r.len != *n) {
            return Err("the block, the free cells or the system run is not the size the mode places".into());
        }
        let mut placed: Vec<Span> = self.pads.iter().map(|p| p.region).chain([self.witness, self.z, self.free, self.system]).filter(|r| r.len > 0).collect();
        placed.sort_by_key(|r| r.base);
        if let Some(p) = placed.windows(2).find(|p| p[0].end() > p[1].base) {
            return Err(format!("two runs overlap: {:?} and {:?}", p[0], p[1]));
        }
        let end = placed.last().map_or(0, Span::end);
        if end > grid.packed_len() * PACKING {
            return Err(format!("the layout ends at bit {end}, past the grid's {} cells", grid.packed_len()));
        }
        Ok(())
    }

    /// The system's first slot: the cap's and the IOP's before it.
    pub fn system_slot(&self) -> usize {
        self.n_cap + self.n_iop
    }

    /// Slots the whole level claims before its opening: the cap's, the
    /// IOP's, the system's.
    pub fn slots(&self) -> usize {
        self.system_slot() + self.u.slots()
    }

    /// The slot of `y_hid`, the level's last before its opening.
    pub fn y_slot(&self) -> u32 {
        (self.slots() - 1) as u32
    }

    /// The slot of the IOP's padded element `c`, past the cap's.
    pub fn iop_slot(&self, c: usize) -> u32 {
        (self.n_cap + c) as u32
    }

    /// The element holding IOP pad `c` (compact index), when placed.
    pub fn pad_cell(&self, c: usize) -> Option<usize> {
        let (run, k) = self.u.run_of_pad(c)?;
        Some(self.region_of(run.of)?.element(k))
    }

    /// The element holding block cell `Z(k)`.
    pub fn z_cell(&self, k: usize) -> Option<usize> {
        (k < self.n_z).then(|| self.z.element(k))
    }

    /// The element holding system pad `i` (the `i`-th system slot past the
    /// landing's three), when placed.
    pub fn system_cell(&self, i: usize) -> Option<usize> {
        (i < self.u.system_pads() && self.system.len > 0).then(|| self.system.element(i))
    }

    /// The system pad a system slot `s` (from the system's first) holds:
    /// none for the landing's.
    pub fn system_pad(&self, s: usize) -> Option<usize> {
        let landing = self.u.landing_slots();
        if landing.contains(&s) || s >= self.u.slots() {
            None
        } else if s < landing.start {
            Some(s)
        } else {
            Some(s - ULayout::LANDING)
        }
    }

    /// **The element holding a slot's pad** (`docs/zk-pads.md` §2.1, §5.5):
    /// an IOP element's in its pad run, a system element's in the system run
    /// (the landing's none), the cap's none. `None` for a slot the mode does
    /// not place: every slot under the clear twin.
    pub fn slot_cell(&self, s: &Slot) -> Option<usize> {
        let Slot::Msg(t) = *s else { return None };
        let t = t as usize;
        if t < self.n_cap {
            None
        } else if t < self.system_slot() {
            self.pad_cell(t - self.n_cap)
        } else {
            self.system_pad(t - self.system_slot()).and_then(|i| self.system_cell(i))
        }
    }

    /// **The packed grid**: the witness's words in its block, the pads in
    /// their runs, the block's cells, the free cells and the system pads, zero
    /// elsewhere; cells outside the layout left as they are. Under the clear
    /// twin only the witness and the block are placed.
    pub(crate) fn pack_words_into(&self, packed: &mut [F128], words: &[u64], z: &[F128], PadLayout { m, h, d }: &PadLayout) {
        assert!(packed.len() >= self.n_cells);
        assert_eq!(words.len(), (1usize << self.nu_wit).div_ceil(64), "the packed witness is not 2^nu_wit bits");
        let wit = self.witness.element_base();
        for y in 0..self.witness.elements() {
            packed[wit + y] = F128::new(words[2 * y], words[2 * y + 1]);
        }
        assert_eq!(z.len(), self.n_z, "one value a block cell");
        for (k, &v) in z.iter().enumerate() {
            packed[self.z.element(k)] = v;
        }
        if !self.pads.is_empty() {
            assert_eq!(m.len(), self.n_iop, "one pad an IOP element");
            for (c, &v) in m.iter().enumerate() {
                packed[self.pad_cell(c).expect("a pad's run")] = v;
            }
        }
        if self.free.len > 0 {
            packed[self.free.element(0)] = d[0];
            packed[self.free.element(1)] = d[1];
        }
        if self.system.len > 0 {
            assert_eq!(h.len(), self.u.system_pads(), "one system pad a padded system slot");
            for (i, &v) in h.iter().enumerate() {
                packed[self.system.element(i)] = v;
            }
        }
    }

    /// The run of `u_hid` a hidden tensor reads, as grid cells: its region,
    /// when the mode places it.
    fn region_of(&self, of: crate::system::RunOf) -> Option<Span> {
        match of {
            crate::system::RunOf::Pads { first } => self.pads.iter().find(|r| r.first == first).map(|r| r.region),
            crate::system::RunOf::Block => (self.n_z > 0).then_some(self.z),
            crate::system::RunOf::Free => (self.free.len > 0).then_some(self.free),
        }
    }

    /// **The hidden half's claim as field tensors** (`docs/zk-pads.md` §5.6,
    /// constraint 4): one a run of `u_hid` the mode places
    /// ([`ULayout::hidden_tensors`]), a run longer than a row of committed
    /// cells split at the row (§14 U7): sub-run `j` of `2^c` cells at
    /// `r′_{<c}` with the coefficient times `eq(r′_{c..k}, j)`.
    pub fn hidden_tensors<V: Arith>(&self, grid: &Grid, r: &[V]) -> Vec<FieldTensor<V>> {
        let mut out = Vec::new();
        for t in self.u.hidden_tensors(r) {
            let Some(region) = self.region_of(t.run.of) else { continue };
            let k = t.run.log_len;
            let row = grid.wit_cols();
            let c = (row.trailing_zeros() as usize).min(k);
            if k == c {
                out.push(FieldTensor { first: region.element(0), point: t.point, coeff: t.coeff });
                continue;
            }
            // One multiplication a sub-run: the coefficient is the seed.
            let w = morps_core::mle::eq_table_scaled_in(&morps_core::sym::ArithOps, &t.point[c..], t.coeff);
            for (j, coeff) in w.into_iter().enumerate() {
                let first = region.element(j << c);
                out.push(FieldTensor { first, point: t.point[..c].to_vec(), coeff });
            }
        }
        out
    }
}
