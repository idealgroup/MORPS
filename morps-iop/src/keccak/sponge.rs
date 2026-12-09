//! The hashes a proof lays out, and the sponge that fills them.
//!
//! A batch of hashes is laid out by length class ([`HashClass`]): classes
//! occupy aligned power-of-two regions of the instance axis ([`layout`]),
//! and instance `(class, block j, hash h)` sits at `base + j·hashes + h`.
//! Pad blocks (`j >= blocks`) and pad hashes hold the zero state.
//!
//! The sponge side builds each hash's chain of permutation inputs in the
//! fresh-sponge format (`docs/hash-function.md` §4.1), whose blocks are
//! `morps_hash::rate_blocks`'s, and [`Absorbed`] is one hash as a payload
//! or as a supplied chain.
//! `witness_states` places every chain on the padded axis (tests), and
//! [`dense_inputs`] lists the real ones densely (what a level commits).

use morps_core::absorb::{Block, Input};
use std::ops::Range;

use crate::keccak::{State, keccak_f};
use morps_hash::{MESSAGE_RATE, RATE, SALT_BYTES, hash_permutations, rate_blocks, salted_permutations};

/// What a class's side channel carries besides the tag and the padding: a
/// hiding Merkle leaf's salt, or nothing. Shape, like the tag (it fixes the
/// block count and which side lanes are witness); the salt bytes are
/// witness and ride [`Absorbed::Salted`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Salt {
    /// No salt. Every hash but a hiding leaf.
    Unsalted,
    /// A 16-byte salt in the side lanes of blocks `B−3` and `B−2`. A salted
    /// message runs at least four blocks; a shorter one is zero-extended, so
    /// its payload ends before the closing block and the closing block's
    /// `0x06` sits at payload byte 0.
    Salted,
}

impl Salt {
    /// The blocks whose side lanes hold the salt: `B−3` and `B−2` of a salted
    /// hash of `blocks` blocks, and an empty range at `B−1` for an unsalted
    /// one. The block builder writes the salt here and `region::fixed` leaves
    /// these lanes unclaimed.
    pub fn lanes(self, blocks: usize) -> std::ops::Range<usize> {
        match self {
            Salt::Unsalted => blocks - 1..blocks - 1,
            Salt::Salted => blocks - 3..blocks - 1,
        }
    }

    /// Permutations a hash of `payload_len` payload bytes runs
    /// (`morps_hash::hash_permutations` / `salted_permutations`).
    pub fn blocks(self, payload_len: usize) -> usize {
        let t = match self {
            Salt::Unsalted => hash_permutations(payload_len),
            Salt::Salted => salted_permutations(payload_len),
        };
        t as usize
    }
}

/// Payload bytes block `j` carries: what is left of the payload at block
/// `j` (from byte 0 of block 0, [`MESSAGE_RATE`] per block), at most a
/// block's worth; zero on the blocks a short salted message was extended
/// by.
pub(crate) fn payload_in_block(payload_len: usize, j: usize) -> usize {
    payload_len.saturating_sub(j * MESSAGE_RATE).min(MESSAGE_RATE)
}

/// One length class: `hashes` hashes of `payload_len` payload bytes each,
/// under domain `tag`, salted or not. `payload_len` excludes the tag and
/// the salt (side channel), the same convention as
/// `morps_hash::hash_permutations` (`sponge_inputs_agree_with_the_hashers`
/// pins them equal; `classes.rs` writes the real lengths). The tag and
/// whether the class is salted are class data, constants of the shape; the
/// salt bytes are per hash ([`Absorbed::Salted`]). `hashes` need not be a
/// power of two: the axis rounds up and the extra slots are committed as
/// the zero state.
#[derive(Clone, Debug)]
pub struct HashClass {
    /// Hashes in the class. Any count; the axis rounds up around it.
    pub hashes: usize,
    /// Payload bytes per hash, tag, salt and padding excluded.
    pub payload_len: usize,
    /// The fresh-sponge domain byte (`morps_hash::domain`), at rate byte 128
    /// of every hash's block 0.
    pub tag: u8,
    /// Whether every hash in the class carries a salt in its side channel.
    pub salt: Salt,
}

impl HashClass {
    /// Permutations per hash ([`Salt::blocks`]).
    pub fn blocks(&self) -> usize {
        self.salt.blocks(self.payload_len)
    }
}

/// A class's resolved region of the instance axis.
#[derive(Clone, Debug)]
pub struct ClassRegion {
    /// First instance index of the region (aligned to its size).
    pub base: usize,
    /// Hash-axis width: `2^lg_h`, the class's real count rounded up.
    /// Slots from [`Self::real`] to here are committed zero states.
    pub hashes: usize,
    /// Real hashes, before the axis rounds up.
    pub real: usize,
    /// `log2(hashes)`: the width of the hash axis.
    pub lg_h: usize,
    /// Permutations per hash ([`HashClass::blocks`]).
    pub blocks: usize,
    /// Payload bytes per hash ([`HashClass::payload_len`]).
    pub payload_len: usize,
    /// The class's fresh-sponge domain byte ([`HashClass::tag`]).
    pub tag: u8,
    /// Whether the class's hashes are salted ([`HashClass::salt`]).
    pub salt: Salt,
    /// The block ranges whose input continues the block before, as target
    /// blocks `j` (`Preimages_j = X_j ⊕ Y_{j−1}`): `1..t_pad` for a
    /// fresh-sponge class, pads included; for the transcript the blocks of
    /// a wide call past its first ([`Layout::with_calls`],
    /// `docs/hash-layout.md` §6).
    pub shifted: Vec<Range<usize>>,
    /// A chain of calls' blocks as its image places them, one per block
    /// ([`Layout::with_calls`]); empty for a fresh-sponge class.
    pub calls: std::sync::Arc<[Block]>,
}

impl ClassRegion {
    /// Whether every child has the class: all but an application's, which
    /// is the level's own (`docs/business-logic.md` §5).
    pub fn per_child(&self) -> bool {
        self.tag != morps_hash::domain::APPLICATION
    }

    /// Where block `j` of hash `h` sits on the instance axis:
    /// `base + j·hashes + h`.
    #[inline]
    pub fn instance(&self, j: usize, h: usize) -> usize {
        self.base + j * self.hashes + h
    }

    /// The shape's own bytes in one of the class's hashes, as rate blocks:
    /// `morps_hash::rate_blocks` over `payload_len` zero payload bytes, salt
    /// lanes zero — the tag, `pad10*1` and the `0x06` where the format puts
    /// them. `region::fixed` and `dense` read their constants out of this.
    pub(crate) fn shape_blocks(&self) -> Vec<[u8; RATE]> {
        let zero_salt = (self.salt == Salt::Salted).then_some(&[0u8; SALT_BYTES]);
        rate_blocks(self.tag, &vec![0u8; self.payload_len], zero_salt)
    }
}

/// The resolved instance-axis layout: public shape data.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Instance-axis width: `2^nu` permutation instances, pads included.
    pub nu: usize,
    /// Instances the classes occupy, before the axis rounds up. The tail to
    /// `2^nu` need not be committed as `X`: every slice claim's eq indicator
    /// vanishes outside its class, and the chain's terminal claim is
    /// discharged by opening whatever is committed there.
    pub instances: usize,
    /// One region per input class of each group, group by group: a group's
    /// own, then each further child's copy of the classes a child has
    /// ([`Layout::copies`], [`Layout::region`]).
    pub classes: Vec<ClassRegion>,
    /// The groups, in group order ([`Layout::stacked`],
    /// `docs/lowering.md` §5.2): one for a layout of one artifact's
    /// children.
    pub groups: Vec<Axis>,
}

/// **One group's part of the instance axis** (`docs/lowering.md` §5.2,
/// G1): its children, copies of one child's axis side by side
/// (`docs/hash-layout.md` §3), in an aligned window of `2^lg` instances
/// from `base`, its regions a run of [`Layout::classes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    /// Its first instance, a multiple of `2^lg`.
    pub base: usize,
    /// `log₂` of its window: one child's axis and the child bits.
    pub lg: usize,
    /// Its first region in [`Layout::classes`].
    pub first: usize,
    /// Its input classes: the regions before the copies.
    pub one: usize,
    /// The children. One without [`Layout::copies`].
    pub copies: usize,
    /// `log₂` of one child's axis: child `c`'s copy of a class is the class
    /// moved by `c ≪ lg_copy` instances.
    pub lg_copy: usize,
}

impl Axis {
    /// The child axis's width: `⌈log₂ K⌉` coordinates above [`Self::lg_copy`].
    pub fn lg_k(&self) -> usize {
        morps_core::mle::log2_ceil(self.copies)
    }

    /// The group's regions of [`Layout::classes`]: its input classes, then
    /// its copies.
    pub fn regions(&self, classes: &[ClassRegion]) -> Range<usize> {
        let n = self.one + (self.copies - 1) * classes[self.first..self.first + self.one].iter().filter(|c| c.per_child()).count();
        self.first..self.first + n
    }
}

/// Resolve classes into aligned regions and the total nu.
pub fn layout(classes: &[HashClass]) -> Layout {
    let mut regions = Vec::with_capacity(classes.len());
    let mut cursor = 0usize;
    for c in classes {
        // A class with no real hashes is all pad slots, which is a
        // legitimate shape: a tree whose cap covers every level has no
        // path nodes to hash. The axis still needs one slot.
        let padded = c.hashes.max(1).next_power_of_two();
        let t_pad = c.blocks().next_power_of_two();
        let size = t_pad * padded;
        // An application class goes in the first aligned gap the classes
        // before it left (`docs/business-logic.md` §5.2): after the
        // transcript it would land past the axis and double it.
        let base = if c.tag == morps_hash::domain::APPLICATION {
            let clear = |b: usize| regions.iter().all(|r: &ClassRegion| b + size <= r.base || r.base + r.blocks.next_power_of_two() * r.hashes <= b);
            (0..).map(|i| i * size).find(|&b| clear(b)).expect("an aligned gap past every class")
        } else {
            cursor.next_multiple_of(size)
        };
        regions.push(ClassRegion {
            base,
            hashes: padded,
            real: c.hashes,
            lg_h: padded.trailing_zeros() as usize,
            blocks: c.blocks(),
            payload_len: c.payload_len,
            tag: c.tag,
            salt: c.salt,
            shifted: if t_pad > 1 { std::iter::once(1..t_pad).collect() } else { Vec::new() },
            calls: std::sync::Arc::from([]),
        });
        cursor = cursor.max(base + size);
    }
    let nu = morps_core::mle::log2_ceil(cursor);
    let one = regions.len();
    Layout { nu, instances: cursor, classes: regions, groups: vec![Axis { base: 0, lg: nu, first: 0, one, copies: 1, lg_copy: nu }] }
}

impl Layout {
    /// **This one child's layout as `k` children's**: `k` copies of the
    /// axis side by side, the child the instance index's top
    /// `⌈log₂ k⌉` bits, so every instance of a child, its pads among them,
    /// is in one aligned box (`docs/hash-layout.md` §3). A class that is no
    /// child's (an application's, by its domain byte) stays where it is, in
    /// the first copy, and is not copied. The copies' regions follow the
    /// input classes' ([`Self::region`]).
    ///
    /// # Panics
    ///
    /// If `k` is zero, the layout is copied already or holds two groups.
    pub fn copies(mut self, k: usize) -> Self {
        let [g] = &mut self.groups[..] else { panic!("copies: a layout of {} groups", self.groups.len()) };
        assert!(k >= 1 && g.copies == 1, "copies: {k} copies of a layout of {}", g.copies);
        let per_child: Vec<ClassRegion> = self.classes.iter().filter(|c| c.per_child()).cloned().collect();
        for c in 1..k {
            self.classes.extend(per_child.iter().cloned().map(|mut r| {
                r.base += c << g.lg_copy;
                r
            }));
        }
        g.copies = k;
        if k > 1 {
            self.instances += (k - 1) << g.lg_copy;
            self.nu = g.lg_copy + morps_core::mle::log2_ceil(k);
        }
        g.lg = self.nu;
        self
    }

    /// **Groups on one instance axis** (`docs/lowering.md` §5.2, G1): each
    /// layout's window whole, in the order given, at the next multiple of
    /// its own size; every region of group `g` moves by its base, and
    /// nothing inside a group moves. One layout is itself.
    ///
    /// # Panics
    ///
    /// If there is no layout, or one already holds two groups.
    pub fn stacked(parts: Vec<Layout>) -> Self {
        assert!(!parts.is_empty(), "stacked: no group");
        let (mut classes, mut groups, mut end, mut instances) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for part in parts {
            let [a] = part.groups[..] else { panic!("stacked: a part of {} groups", part.groups.len()) };
            let base = end.next_multiple_of(1 << a.lg);
            groups.push(Axis { base, first: classes.len(), ..a });
            classes.extend(part.classes.into_iter().map(|mut r| {
                r.base += base;
                r
            }));
            (end, instances) = (base + (1 << a.lg), base + part.instances);
        }
        Layout { nu: morps_core::mle::log2_ceil(end), instances, classes, groups }
    }

    /// The group whose regions hold `region`.
    ///
    /// # Panics
    ///
    /// If `region` is no region of the layout.
    pub fn group_of(&self, region: usize) -> usize {
        self.groups.iter().position(|g| g.regions(&self.classes).contains(&region)).expect("a region of a group")
    }

    /// The region of group `g`'s input class `class` in child `child`'s copy;
    /// an unshared class's own for any child.
    ///
    /// # Panics
    ///
    /// If `child` is no copy.
    pub fn region(&self, g: usize, class: usize, child: usize) -> usize {
        let a = &self.groups[g];
        assert!(child < a.copies, "region: child {child} of {}", a.copies);
        let input = &self.classes[a.first..a.first + a.one];
        if child == 0 || !input[class].per_child() {
            return a.first + class;
        }
        let rank = input[..class].iter().filter(|c| c.per_child()).count();
        let per_child = input.iter().filter(|c| c.per_child()).count();
        a.first + a.one + (child - 1) * per_child + rank
    }

    /// The window of the class that is no child's, if the layout has one
    /// ([`ClassRegion::per_child`]): what a child's scale leaves alone
    /// ([`crate::keccak::live::Live`]).
    pub fn unshared(&self) -> Option<crate::keccak::live::Window> {
        self.groups
            .iter()
            .flat_map(|a| &self.classes[a.first..a.first + a.one])
            .find(|c| !c.per_child())
            .map(|c| crate::keccak::live::Window { base: c.base, lg: (c.blocks.next_power_of_two() * c.hashes).trailing_zeros() as usize })
    }

    /// The input class region `region` is a copy of, inside its group.
    pub fn class_of(&self, region: usize) -> usize {
        let a = &self.groups[self.group_of(region)];
        let local = region - a.first;
        if local < a.one {
            return local;
        }
        let input = &self.classes[a.first..a.first + a.one];
        let rank = (local - a.one) % input.iter().filter(|c| c.per_child()).count();
        (0..a.one).filter(|&c| input[c].per_child()).nth(rank).expect("a copied class")
    }

    /// This layout with class `class` a chain of calls
    /// (`docs/hash-function.md` §3–§4) whose blocks are `calls`
    /// (`morps_core::absorb::Image::blocks`): its shift is on the real blocks
    /// that continue a call ([`Input::Continues`]), in maximal ranges, and on
    /// no pad block. A layout of one group's.
    ///
    /// # Panics
    ///
    /// If `calls` does not cover the class's blocks, or the layout holds two
    /// groups.
    pub fn with_calls(mut self, class: usize, calls: &[Block]) -> Self {
        assert_eq!(self.groups.len(), 1, "with_calls: a layout of one group");
        for child in 0..self.groups[0].copies {
            let r = self.region(0, class, child);
            let c = &mut self.classes[r];
            assert!(calls.len() >= c.blocks, "with_calls: {} blocks placed for {}", calls.len(), c.blocks);
            c.calls = calls[..c.blocks].into();
            c.shifted = Vec::new();
            for j in (1..c.blocks).filter(|&j| calls[j].input == Input::Continues) {
                match c.shifted.last_mut() {
                    Some(r) if r.end == j => r.end += 1,
                    _ => c.shifted.push(j..j + 1),
                }
            }
        }
        self
    }
}

// ------------------------------------------------------- sponge side

/// Run the XOR sponge over one message's padded blocks: the permutation
/// input state per block, and the digest (first 32 bytes of the final
/// output's rate).
fn run_sponge(blocks: Vec<[u8; RATE]>) -> (Vec<State>, [u8; 32]) {
    let mut st = State::default();
    let mut ins = Vec::with_capacity(blocks.len());
    for blk in blocks {
        st ^= State::from_le_bytes(&blk);
        ins.push(st);
        st = keccak_f(st);
    }
    (ins, digest_of(&st))
}

/// A permutation output's digest: the first 32 bytes of its rate.
fn digest_of(st: &State) -> [u8; 32] {
    st.to_le_bytes()[..32].try_into().expect("32 bytes")
}

/// One hash's contribution to the committed table: a chain of permutation
/// inputs, known from its payload (and a hiding leaf's salt) or supplied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Absorbed {
    /// A flat fresh-sponge absorb of this payload (a Merkle node, a plain
    /// leaf). The payload bytes only; the tag and padding are
    /// `morps_hash::rate_blocks`'s.
    Payload {
        /// The class's domain byte, here too so the variant resolves without a
        /// layout; `witness_states` checks it against the class.
        tag: u8,
        /// The payload, `payload_len` bytes.
        bytes: Vec<u8>,
    },
    /// A hiding Merkle leaf: a payload as [`Absorbed::Payload`] and a salt in
    /// the side lanes [`Salt::lanes`] names, in a [`Salt::Salted`] class.
    Salted {
        /// The class's domain byte, as [`Absorbed::Payload::tag`].
        tag: u8,
        /// The payload, `payload_len` bytes.
        bytes: Vec<u8>,
        /// The salt: witness, one per hash, drawn at commit time.
        salt: [u8; SALT_BYTES],
    },
    /// The chain itself: for the Fiat–Shamir duplex, which closes its message
    /// at every squeeze and so is not a flat absorb. `morps_core::absorb::chain`
    /// produces it from a tape's transcript.
    States(Vec<State>),
    /// Permutations `perms` of a shared record, inputs and images
    /// (`docs/setup-phase.md` §3.2).
    Recorded {
        /// The run's record.
        record: std::sync::Arc<morps_hash::Record>,
        /// This hash's permutations in it.
        perms: Range<u32>,
    },
}

impl Absorbed {
    /// The duplex chain a tape's transcript runs (`morps_core::absorb`), as
    /// one hash's input: the transcript class.
    pub fn from_chain(chain: &morps_core::absorb::Chain) -> Self {
        Self::States(chain.inputs.iter().map(|b| State::from_le_bytes(b)).collect())
    }

    /// An unsalted payload hash — the ordinary constructor.
    pub fn payload(tag: u8, bytes: Vec<u8>) -> Self {
        Self::Payload { tag, bytes }
    }

    /// A hiding leaf: the same payload with a salt in the last two interior
    /// side lanes; its block count is the plain leaf's except below the salted
    /// floor ([`Salt::blocks`]).
    pub fn salted(tag: u8, bytes: Vec<u8>, salt: [u8; SALT_BYTES]) -> Self {
        Self::Salted { tag, bytes, salt }
    }

    /// Permutations this hash runs ([`HashClass::blocks`] for a payload).
    pub fn blocks(&self) -> usize {
        match self {
            Self::Payload { bytes, .. } => Salt::Unsalted.blocks(bytes.len()),
            Self::Salted { bytes, .. } => Salt::Salted.blocks(bytes.len()),
            Self::States(s) => s.len(),
            Self::Recorded { perms, .. } => perms.len(),
        }
    }

    /// The rate blocks this hash absorbs, salt placed, for a payload hash;
    /// `None` for a supplied chain.
    pub fn rate_blocks(&self) -> Option<Vec<[u8; RATE]>> {
        match self {
            Self::Payload { tag, bytes } => Some(rate_blocks(*tag, bytes, None)),
            Self::Salted { tag, bytes, salt } => Some(rate_blocks(*tag, bytes, Some(salt))),
            Self::States(_) | Self::Recorded { .. } => None,
        }
    }

    /// Check this hash against its class: its block count, and for a payload
    /// hash its payload length, domain byte and salt.
    fn check_in(&self, r: &ClassRegion, what: &str) {
        assert_eq!(self.blocks(), r.blocks, "{what}: block count");
        let (tag, bytes, salt) = match self {
            Self::Payload { tag, bytes } => (tag, bytes, Salt::Unsalted),
            Self::Salted { tag, bytes, .. } => (tag, bytes, Salt::Salted),
            Self::States(_) | Self::Recorded { .. } => return,
        };
        assert_eq!(bytes.len(), r.payload_len, "{what}: payload length");
        assert_eq!(*tag, r.tag, "{what}: domain tag");
        assert_eq!(salt, r.salt, "{what}: salt");
    }

    /// The digest this hash outputs: the first thirty-two bytes of its final
    /// output's rate.
    pub fn digest(&self) -> [u8; 32] {
        self.resolve().1
    }

    /// The chain and the digest (first thirty-two bytes of the final output's
    /// rate), by one rule for every variant: a recorded hash's copied, any
    /// other's permuted here.
    pub fn resolve(&self) -> (Vec<State>, [u8; 32]) {
        match self {
            Self::Payload { .. } | Self::Salted { .. } => run_sponge(self.rate_blocks().expect("a payload hash has rate blocks")),
            Self::States(ins) => {
                let last = *ins.last().expect("a chain has at least one permutation");
                (ins.clone(), digest_of(&keccak_f(last)))
            }
            Self::Recorded { record, perms } => {
                let r = perms.start as usize..perms.end as usize;
                let last = *record.outputs[r.clone()].last().expect("a chain has at least one permutation");
                (record.inputs[r].iter().map(|l| State::from_lanes(*l)).collect(), digest_of(&State::from_lanes(last)))
            }
        }
    }
}

/// The real permutation inputs, densely packed: class-major, then block,
/// then hash, the order the unpack matrix
/// ([`crate::keccak::dense::dense_gather_artifact_in`]) scatters from, so applying
/// it to these states' live lanes plus the constant is `witness_states`'
/// table (`morps-snark/tests/dense_packing.rs`). What a level commits
/// (`crate::keccak::dense::pack`, `docs/hash-layout.md` §8).
pub fn dense_inputs(lay: &Layout, absorbed: &[Vec<Absorbed>]) -> Vec<State> {
    let mut out = Vec::new();
    for (ci, r) in lay.classes.iter().enumerate() {
        assert_eq!(absorbed[ci].len(), r.real, "class {ci}: hash count");
        for (h, a) in absorbed[ci].iter().enumerate() {
            a.check_in(r, &format!("class {ci} hash {h}"));
        }
        let chains: Vec<Vec<State>> = absorbed[ci].iter().map(|a| a.resolve().0).collect();
        for j in 0..r.blocks {
            for c in &chains {
                out.push(c[j]);
            }
        }
    }
    out
}

/// The padded input table: every permutation input in layout position,
/// pads zero, plus each hash's digest. This is `X`; a level commits
/// [`dense_inputs`] and reads it back through the unpack matrix, and its
/// prover builds it from the records
/// ([`crate::keccak::witness::Permuted::from_records`]), which this checks.
#[cfg(any(test, feature = "testing"))]
pub fn witness_states(lay: &Layout, absorbed: &[Vec<Absorbed>]) -> (Vec<State>, Vec<Vec<[u8; 32]>>) {
    // Every instance of the axis, pads included: the zero slots inside
    // a class and the tail past the last one alike.
    let hcount = 1usize << lay.nu;
    let mut inputs: Vec<State> = vec![State::default(); hcount];
    let mut digests: Vec<Vec<[u8; 32]>> = Vec::with_capacity(lay.classes.len());
    for (ci, r) in lay.classes.iter().enumerate() {
        // The real hashes. Slots past them stay the zero state.
        assert_eq!(absorbed[ci].len(), r.real, "class {ci}: hash count");
        let mut ds = Vec::with_capacity(r.hashes);
        for (h, a) in absorbed[ci].iter().enumerate() {
            a.check_in(r, &format!("class {ci} hash {h}"));
            let (ins, d) = a.resolve();
            debug_assert_eq!(ins.len(), r.blocks);
            for (j, st) in ins.into_iter().enumerate() {
                inputs[r.instance(j, h)] = st;
            }
            ds.push(d);
        }
        digests.push(ds);
    }
    (inputs, digests)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::Lane;

    /// This module's sponge pass over an `Absorbed::Payload` is the hash
    /// `morps_hash` performs (same block count, same digest) for each of the
    /// four fresh-sponge classes of an opening, salted leaf included, at
    /// the lengths the level proves (a 64-byte node, 1,024- and 528-byte
    /// column leaves, a 256-entry cap) and across every block boundary.
    #[test]
    fn sponge_inputs_agree_with_the_hashers() {
        use morps_hash::{domain, hash_cap, hash_leaf, hash_leaf_salted, hash_node, hash_permutations, salted_permutations};

        let check = |tag: u8, m: &[u8], salt: Option<[u8; SALT_BYTES]>, want: [u8; 32], what: &str| {
            let (a, class_salt, perms) = match salt {
                Some(s) => (Absorbed::salted(tag, m.to_vec(), s), Salt::Salted, salted_permutations(m.len())),
                None => (Absorbed::payload(tag, m.to_vec()), Salt::Unsalted, hash_permutations(m.len())),
            };
            let (ins, digest) = a.resolve();
            assert_eq!(digest, want, "{what}: digest");
            assert_eq!(ins.len(), a.blocks(), "{what}: chain length");
            assert_eq!(a.blocks() as u64, perms, "{what}: block count");
            assert_eq!(HashClass { hashes: 1, payload_len: m.len(), tag, salt: class_salt }.blocks(), a.blocks(), "{what}: class block count");
        };

        // PATH_NODES: left ‖ right from byte 0, no header.
        let (l, r) = ([7u8; 32], [9u8; 32]);
        let mut node = l.to_vec();
        node.extend_from_slice(&r);
        check(domain::MERKLE_NODE, &node, None, hash_node(&l, &r), "node");

        // LEAVES, and `hash_cap`'s long flat absorb: both multi-block,
        // across every boundary the format has (128 payload bytes
        // exactly fills a block). No class hashes the cap any more — the
        // child's transcript absorbs it — but the builder is still the
        // hash's own for any flat payload.
        for len in [0usize, 40, 64, 127, 128, 129, 224, 256, 257, 528, 1024] {
            let body: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
            check(domain::MERKLE_LEAF, &body, None, hash_leaf(&body), &format!("leaf {len}"));
        }
        for entries in [1usize, 3, 4, 64, 256] {
            let cap: Vec<[u8; 32]> = (0..entries).map(|i| [i as u8; 32]).collect();
            let flat: Vec<u8> = cap.iter().flatten().copied().collect();
            check(domain::MERKLE_CAP, &flat, None, hash_cap(&cap), &format!("cap {entries}"));
        }

        // **A HIDING leaf**: the salt is in the side channel, so the
        // payload length is the plain leaf's. Above the floor so is the
        // block count and only the digest differs; below it the hash
        // extends the leaf to four blocks, and the class says so too.
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| (i as u8) * 7 + 2);
        for len in [0usize, 16, 112, 128, 129, 272, 384, 385, 513, 528, 1024, 1056, 4096] {
            let body: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
            check(domain::MERKLE_LEAF, &body, Some(salt), hash_leaf_salted(&salt, &body), &format!("salted leaf {len}"));
        }
    }

    /// A rate block's bytes fill the rate lanes `5y + x` for `0..17`
    /// (FIPS lane order); the capacity stays zero.
    #[test]
    fn rate_block_lanes() {
        const RATE_LANES: usize = RATE / 8;
        let mut blk = [0u8; RATE];
        for (i, b) in blk.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let st = State::from_le_bytes(&blk);
        for l in 0..RATE_LANES {
            assert_eq!(st[Lane::new(l)], u64::from_le_bytes(blk[8 * l..8 * l + 8].try_into().unwrap()));
        }
        // Capacity lanes stay zero.
        for l in RATE_LANES..25 {
            assert_eq!(st[Lane::new(l)], 0);
        }
    }
}
