use super::*;

/// Which field block a cell of `One`, `Z` or `P` is in, and where
/// ([`Widths::field_cell`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldCell {
    /// Cell `c` of the committed block: what the parent commits, in its
    /// `z` region, and claims on as one block (`docs/recursion.md` §3.2,
    /// §3.6).
    Committed(u32),
    /// Cell `c` of the public block: the one and what the parent's public
    /// input sets, which its verifier evaluates itself.
    Public(u32),
}

/// **A tape's transcript on its tiles** (`docs/recursion.md` §2.2): the
/// cell [`views`](super::views) emits each message and
/// challenge at, and the rows the placement asks to vanish.
///
/// - **`Msg`** is every payload slot of every block, empty ones included:
///   the element at rate byte `16·s` of block `b` is cell `s + 8·b`,
///   `SC.Messages`' element index.
/// - **`Ch`** is every challenge position of every state a squeeze can read:
///   the challenge at rate byte `16·h` of the state after permutation
///   `b − 1` (the image's block `b`) is cell `h + 2·(b − 1)`,
///   `SC.Challenges`' element index.
/// - **A zero row** `e_slot` for each slot no element and no fixed byte
///   fills: the zero fill of `docs/hash-function.md` §4. The first two
///   slots of a block that opens a chained call hold the accumulator and
///   have none: the parent's accumulator pair binds them
///   (`docs/hash-layout.md` §6).
/// - **A row an input** tying the absorbed public item to the inputs,
///   `Msg[slot_i] + P[i]`, when the tape reads its public item
///   ([`Self::public_cells`], `docs/recursion.md` §7.2): the state's two
///   zero rows, the key's and the parameters' gated by the validity flag
///   ([`Self::keyed`], `docs/network-parameters.md` §3.1); and **three
///   nulled rows**, `(1 + live)·P[2 + n_π + i]` forcing a dummy's state to
///   zero and `(1 + live)·live` the flag to a bit (§8).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    /// Each message's `Msg` cell.
    pub msg_at: Box<[u32]>,
    /// Each challenge's `Ch` cell.
    pub ch_at: Box<[u32]>,
    /// The `Msg` block's width.
    pub(super) msg: u32,
    /// The `Ch` block's width.
    pub(super) ch: u32,
    /// The empty slots, each a zero row on its `Msg` cell: bit `e % 64` of
    /// word `e / 64` set when cell `e` is one.
    pub(super) empty: Box<[u64]>,
    /// How many there are.
    pub(super) n_empty: u32,
    /// The public item's `Msg` cells when the tape reads it, one an input:
    /// its ties to the inputs and the dummy's two state rows.
    pub(super) public: Option<Box<[Col]>>,
}

impl Placement {
    /// `tape`'s transcript placed by `im`, the image of the whole transcript
    /// the child's sponge ran (this tape's schedule, and whatever follows it
    /// on the duplex), so a slot filled after the tape is not taken for an
    /// empty one. The tape's messages are the stream's first elements and
    /// its challenges the first squeezes.
    ///
    /// # Errors
    ///
    /// If `im` does not start with this tape's transcript, a challenge is read
    /// from outside the digest pair, or the tape reads a public item that
    /// `im`'s does not hold.
    pub fn of(tape: &Tape, im: &Image) -> Result<Self, String> {
        use morps_hash::SLOTS;
        let (n_msg, n_ch) = (tape.msgs as usize, tape.challenges as usize);
        if im.values.len() < ELEM_BYTES * n_msg || im.squeezed.len() < ELEM_BYTES * n_ch {
            return Err("padded wiring: the image does not carry this tape's transcript".into());
        }
        // The absorbed blocks: a transcript's last state is squeezed from and
        // never absorbed into, so it holds no slot. A tape that ends on an
        // absorb has no such state, so the last absorbed element's block
        // counts.
        let absorbed = (0..im.values.len() / ELEM_BYTES).filter_map(|k| im.element(k)).map(|s| s.block as usize + 1).max();
        let blocks = im.perms().max(absorbed.unwrap_or(0));
        let slot = |k: usize| im.element(k).map(|s| SLOTS * s.block as usize + s.byte as usize / ELEM_BYTES);
        let msg_at = (0..n_msg).map(|k| slot(k).expect("checked above") as u32).collect();
        let ch_at = (0..n_ch)
            .map(|c| {
                let s = im.challenge(c).expect("checked above");
                let half = s.byte as usize / ELEM_BYTES;
                if s.block == 0 || half >= 2 {
                    return Err(format!("padded wiring: challenge {c} is not read from a digest pair"));
                }
                Ok((half + 2 * (s.block as usize - 1)) as u32)
            })
            .collect::<Result<_, String>>()?;
        // The slots an element or an opaque item fills; the rest are empty. An
        // opaque item (the label) fills its length's slots from slot 0 of the
        // block its header opens, and the opening's public item (the verifier
        // key) the slots after the label's, whatever their bytes: a zero
        // placeholder key must not zero-fill its slots, or the system would move
        // with the key (`docs/recursion.md` §7.4).
        let mut filled = vec![false; SLOTS * blocks];
        for k in 0..im.values.len() / ELEM_BYTES {
            filled[slot(k).expect("inside the stream")] = true;
        }
        for b in 0..blocks {
            if let Some(len) = im.opaque_len(b) {
                let end = (SLOTS * b + len.div_ceil(ELEM_BYTES)).min(filled.len());
                filled[SLOTS * b..end].iter_mut().for_each(|f| *f = true);
            }
        }
        if let Some((start, len)) = im.public_item() {
            let end = (start + len.div_ceil(ELEM_BYTES)).min(filled.len());
            filled[start.min(end)..end].iter_mut().for_each(|f| *f = true);
        }
        // The accumulator slots: no zero row (the type's doc).
        for b in (1..blocks).filter(|&b| im.chained.get(b).copied().unwrap_or(false)) {
            filled[SLOTS * b..SLOTS * b + morps_hash::CHAIN_SLOTS].iter_mut().for_each(|f| *f = true);
        }
        // A tape reading its public item reads it as inputs the parent
        // supplies, so what its transcript absorbed must be those inputs, a
        // zero row each (`docs/recursion.md` §7.2), and a dummy's state is
        // zero (§8).
        let n_params = morps_core::channel::n_params(tape.inputs);
        let public = if tape.inputs as usize >= morps_core::channel::public_elems(0) { Some(Self::public_cells(im, n_params)?.collect()) } else { None };
        Ok(Self {
            msg_at,
            ch_at,
            msg: (SLOTS * blocks) as u32,
            ch: (2 * blocks) as u32,
            empty: filled.chunks(64).map(|c| c.iter().enumerate().filter(|(_, f)| !**f).fold(0u64, |w, (i, _)| w | 1 << i)).collect(),
            n_empty: filled.iter().filter(|f| !**f).count() as u32,
            public,
        })
    }

    /// The zero rows: one an empty slot, and the state's two ties.
    pub fn zeros(&self) -> usize {
        self.n_empty as usize + self.public.as_ref().map_or(0, |_| morps_core::channel::STATE_ELEMS)
    }

    /// The key's and the parameters' ties, `(Msg[slot_i] + P[i])·live`:
    /// gated by the validity flag as the checks are, so a dummy absorbs no
    /// key and no parameters (`docs/recursion.md` §8,
    /// `docs/network-parameters.md` §3.1).
    pub fn keyed(&self) -> usize {
        self.public.as_ref().map_or(0, |c| c.len() - morps_core::channel::STATE_ELEMS)
    }

    /// The empty slots' `Msg` cells, increasing.
    pub fn empty(&self) -> impl Iterator<Item = u32> + '_ {
        self.empty.iter().enumerate().flat_map(|(w, &bits)| (0..64).filter(move |i| bits >> i & 1 == 1).map(move |i| (64 * w + i) as u32))
    }

    /// The rows of `B` one plus the flag: a dummy's state is zero,
    /// `(1 + live)·P[2 + i]`, and the flag is a bit, `(1 + live)·live`.
    pub fn nulled(&self) -> usize {
        self.public.as_ref().map_or(0, |_| morps_core::channel::STATE_ELEMS + 1)
    }

    /// The public item's ties, each public cell plus its input: the key's
    /// two, the parameters', then the state's.
    fn ties(&self) -> impl Iterator<Item = [(Key, F128); 2]> + '_ {
        self.public.iter().flat_map(|c| c.iter().enumerate().map(|(i, &cell)| [(key(cell, 0), F128::ONE), (key(Col::new(Block::P, i as u32), 0), F128::ONE)]))
    }

    /// The zero rows' forms, in order: each empty slot's `Msg` cell, then
    /// the state's ties.
    pub(super) fn zero_rows(&self) -> impl Iterator<Item = [(Key, F128); 2]> + '_ {
        const NONE: (Key, F128) = (0, F128::ZERO);
        let empty = self.empty().map(|e| [(key(Col::new(Block::Msg, e), 0), F128::ONE), NONE]);
        empty.chain(self.ties().skip(self.keyed()))
    }

    /// The key's and the parameters' ties' forms ([`Self::keyed`]).
    pub(super) fn key_rows(&self) -> impl Iterator<Item = [(Key, F128); 2]> + '_ {
        self.ties().take(self.keyed())
    }

    /// The tape's transcript where it sent it: each message at its index,
    /// each challenge at its, and no row to vanish.
    #[cfg(test)]
    pub fn unplaced(tape: &Tape) -> Self {
        Self { msg_at: (0..tape.msgs).collect(), ch_at: (0..tape.challenges).collect(), msg: tape.msgs, ch: tape.challenges, ..Self::default() }
    }

    /// The `Msg` cells of the public item a placed transcript absorbed
    /// (`docs/recursion.md` §7.2): its key's two slots, its `n_params`
    /// parameters', then its state's (the payload slots after the label's,
    /// in the opening, [`Image::public_item`]), in the order of the tape's
    /// inputs.
    ///
    /// # Errors
    ///
    /// If `im`'s public item is not a key, `n_params` parameters and a state.
    pub fn public_cells(im: &Image, n_params: usize) -> Result<impl ExactSizeIterator<Item = Col> + Clone, String> {
        let n = morps_core::channel::public_elems(n_params);
        match im.public_item() {
            Some((start, len)) if len == morps_core::transcript::public_bytes(n_params) => Ok((start..start + n).map(|i| Col::new(Block::Msg, i as u32))),
            _ => Err(format!("padded wiring: the transcript's public item is not a key, {n_params} parameters and a state")),
        }
    }
}

/// **An application's tile blocks in `R`'s columns**: `log₂` of each tile's
/// 128-bit elements, each aligned, `App.Preimages` first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppBlocks {
    /// `App.Preimages`' elements.
    pub lg_pre: usize,
    /// `App.Digests`' elements.
    pub lg_dig: usize,
    /// `App.ChildState`'s elements.
    pub lg_child: usize,
}

/// `R`'s columns (`docs/recursion.md` §3.5): an
/// element cube of `lg_msg + 1` bits holding five blocks, each an aligned
/// sub-cube, and a seven-bit power axis below it, as `V`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestShape {
    /// An application's tile blocks, in a top half of the element cube, or
    /// none (`docs/business-logic.md` §5.3).
    pub app: Option<AppBlocks>,
    /// `log₂` of `SC.Messages`' elements.
    pub lg_msg: usize,
    /// `log₂` of `SC.Challenges`' elements.
    pub lg_ch: usize,
    /// `log₂` of the committed block.
    pub lg_f: usize,
    /// `log₂` of the public block.
    pub lg_g: usize,
    /// `log₂` of the tie block (`docs/recursion.md` §3.5).
    pub lg_tie: usize,
    /// The public block's parameter elements, between the key's and the
    /// proof's own state's (`docs/network-parameters.md` §2.4).
    pub params: u32,
}

impl RestShape {
    /// **`R`'s columns fitted to `plan`'s blocks**, no application: each
    /// block the least aligned sub-cube that holds it and nests
    /// ([`Self::check`]), where no parent's layout cuts its tiles.
    pub fn fitted(plan: &Plan) -> Self {
        let w = &plan.widths;
        let lg_tie = log2_ceil(plan.rows.ties as usize);
        let lg_g = log2_ceil(w.n_public() as usize);
        let lg_f = log2_ceil(w.n_committed() as usize).max(lg_g);
        let lg_ch = log2_ceil(w.ch as usize).max(lg_f + 1).max(lg_tie.saturating_sub(1));
        Self { app: None, lg_msg: log2_ceil(w.msg as usize).max(lg_ch + 2), lg_ch, lg_f, lg_g, lg_tie, params: w.p.params() }
    }

    /// The element cube's variables.
    pub fn nu_elems(&self) -> usize {
        self.lg_msg + 1 + usize::from(self.app.is_some())
    }

    /// The first element of the application's top half.
    pub fn app_at(&self) -> u32 {
        2u32 << self.lg_msg
    }

    /// The bit-form column of an application's atom.
    ///
    /// # Errors
    ///
    /// With no application's blocks, or an atom past its block (a
    /// parameter past the public block's).
    pub fn atom_col(&self, atom: Atom) -> Result<u32, String> {
        let a = self.app.ok_or("padded wiring: an application's atom in a shape with no application")?;
        let top = self.app_at();
        let tile = |lg: usize, at: u32, i: u32, what: &str| -> Result<u32, String> {
            if (i as usize) >> (lg + 7) != 0 {
                return Err(format!("padded wiring: {what} bit {i} is past its block's 2^{lg} elements"));
            }
            Ok((at << 7) | i)
        };
        match atom {
            Atom::One => Ok(self.public(0)? << 7),
            Atom::Own(i) => Ok(self.own(u32::from(i))? << 7),
            Atom::Param(i) => Ok(self.param(u32::from(i))? << 7),
            Atom::Preimage(i) => tile(a.lg_pre, top, i, "App.Preimages"),
            Atom::Digest(i) => tile(a.lg_dig, top + (1u32 << a.lg_pre), i, "App.Digests"),
            Atom::ChildState(i) => tile(a.lg_child, top + (1u32 << a.lg_pre) + (1u32 << a.lg_dig), i, "App.ChildState"),
        }
    }

    /// The atom of a bit-form column, [`Self::atom_col`] inverted.
    ///
    /// # Errors
    ///
    /// With no application's blocks, or a column no atom names.
    pub fn atom_of(&self, col: u32) -> Result<Atom, String> {
        let a = self.app.ok_or("padded wiring: an application's column in a shape with no application")?;
        let (e, top) = (col >> 7, self.app_at());
        let (pre, dig, child) = (1u32 << a.lg_pre, 1u32 << a.lg_dig, 1u32 << a.lg_child);
        let (own, param) = (|i: u32| self.own(i).ok(), |i: u32| self.param(i).ok());
        let atom = match e.checked_sub(top) {
            Some(t) if t < pre => Some(Atom::Preimage(col - (top << 7))),
            Some(t) if t < pre + dig => Some(Atom::Digest(col - ((top + pre) << 7))),
            Some(t) if t < pre + dig + child => Some(Atom::ChildState(col - ((top + pre + dig) << 7))),
            Some(_) => None,
            None if col & 127 != 0 => None,
            None if Some(e) == self.public(0).ok() => Some(Atom::One),
            None => (0..2)
                .find(|&i| own(i) == Some(e))
                .map(|i| Atom::Own(i as u8))
                .or_else(|| (0..self.params).find(|&i| param(i) == Some(e)).map(|i| Atom::Param(i as u8))),
        };
        atom.ok_or_else(|| format!("padded wiring: R's bit-form column {col} is no application atom's"))
    }

    /// `R`'s column variables: the power axis, then the elements.
    pub fn nu_cols(&self) -> usize {
        7 + self.nu_elems()
    }

    /// Checks the blocks nest (the type's header).
    ///
    /// # Errors
    ///
    /// If they do not.
    pub fn check(&self) -> Result<(), String> {
        if self.lg_ch + 2 > self.lg_msg || self.lg_f >= self.lg_ch || self.lg_g > self.lg_f || self.lg_tie > self.lg_ch + 1 {
            return Err(format!("padded wiring: R's blocks do not nest: {self:?}"));
        }
        if let Some(a) = self.app
            && (a.lg_pre > self.lg_msg || a.lg_dig >= a.lg_pre || a.lg_child >= a.lg_dig)
        {
            return Err(format!("padded wiring: the application's blocks do not nest: {self:?}"));
        }
        Ok(())
    }

    fn within(i: u32, lg: usize, what: &str) -> Result<u32, String> {
        if (i as usize) < 1usize << lg { Ok(i) } else { Err(format!("padded wiring: {what} element {i} is past its block's 2^{lg}")) }
    }

    /// The element of `SC.Messages`' element `e`.
    pub fn msg(&self, e: u32) -> Result<u32, String> {
        Self::within(e, self.lg_msg, "Msg")
    }

    /// The element of `SC.Challenges`' element `e`.
    pub fn ch(&self, e: u32) -> Result<u32, String> {
        Ok((1u32 << self.lg_msg) + Self::within(e, self.lg_ch, "Ch")?)
    }

    /// The element of the committed block's cell `c`.
    pub fn field(&self, c: u32) -> Result<u32, String> {
        Ok((1u32 << self.lg_msg) + (1u32 << self.lg_ch) + Self::within(c, self.lg_f, "the committed block's")?)
    }

    /// The first element of the tie block.
    pub fn tie_at(&self) -> u32 {
        (1u32 << self.lg_msg) + (2u32 << self.lg_ch)
    }

    /// The element of tie `t`.
    pub fn tie(&self, t: u32) -> Result<u32, String> {
        Ok(self.tie_at() + Self::within(t, self.lg_tie, "the tie block's")?)
    }

    /// The element of the proof's own state's element `i`, in the public
    /// block after the one, the key and the parameters.
    ///
    /// # Errors
    ///
    /// If the public block does not hold it.
    pub fn own(&self, i: u32) -> Result<u32, String> {
        self.public(1 + morps_core::channel::KEY_ELEMS as u32 + self.params + i)
    }

    /// The element of network parameter `i`, in the public block after the
    /// one and the key (`docs/network-parameters.md` §2.4).
    ///
    /// # Errors
    ///
    /// If the public block holds fewer parameters.
    pub fn param(&self, i: u32) -> Result<u32, String> {
        if i >= self.params {
            return Err(format!("padded wiring: network parameter {i} of a public block of {}", self.params));
        }
        self.public(1 + morps_core::channel::KEY_ELEMS as u32 + i)
    }

    /// The element of the public block's cell `c`.
    pub fn public(&self, c: u32) -> Result<u32, String> {
        Ok((1u32 << self.lg_msg) + (1u32 << self.lg_ch) + (1u32 << self.lg_f) + Self::within(c, self.lg_g, "the public block's")?)
    }
}
