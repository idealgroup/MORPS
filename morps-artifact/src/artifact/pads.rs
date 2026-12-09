//! **A pure-pad level's artifact**, `MORPSA20` for [`Pads`](crate::mode::Pads) and `MORPSC20`
//! for [`Clear`](crate::mode::Clear) (`docs/zk-pads.md` §9.1,
//! `docs/verifier-artifact-format.md` §10): the compiled tape under the
//! mode's magic, then its level part:
//!
//! | section | contents |
//! | --- | --- |
//! | groups | `G`, then each group's role, arity, mode and capacity ([`Group`]) |
//! | application | `lg_rows`, `lg_t`, `hashes` ([`Application`]) |
//! | walk | `eval_slot`, `n_block`, the block slots ([`WalkFacts`]) |
//! | geometry record | `p_rows`, `l_rows`, `log_rows`, `log_cols`, `b`, `b'`, `n_units`, the pattern ([`Geometry`]) |
//!
//! A verifier reads the tape alone: [`Artifact::decode`] checks its
//! level rules on it (L1, L10, L11), and skips the geometry, which a setup
//! builds the level's `Pcs` from with the opening's numbers the tape states
//! (`Pcs::of_artifact`).

use super::*;
use crate::family::RoleId;
use crate::mode::{ModeTag, OpeningMode, PadMode};
use morps_core::query::QuerySet;

/// **A pure-pad level's artifact as data, whatever its mode**: what a parent
/// reads of a child and a setup of its own level, once decoded
/// (`docs/mixed-modes.md` §3). The mode is [`Artifact`]'s.
#[derive(Clone, Debug)]
pub struct Content {
    /// The compiled tape.
    pub tape: Tape,
    /// Its groups (§10): each its children's role, arity, mode and
    /// capacity, in group order; `K` is their arities' sum (§13).
    pub groups: Vec<Group>,
    /// The application the level proves (§10.5), which only a setup reads.
    pub application: Application,
    /// The facts of the level's walk (§10.6), which only a setup reads.
    pub walk: WalkFacts,
    /// The geometry record, which only a setup reads (`Pcs::of_artifact`).
    pub geometry: Geometry,
    /// The tape's node records counted by kind, its header's.
    pub kinds: morps_core::artifact::Kinds,
    /// The opening's query set, the tape's one.
    pub query: QuerySet,
    /// The opening's numbers, read off the tape ([`crate::security::OpeningDims::of_set`]).
    pub dims: crate::security::OpeningDims,
    /// `morps_core::artifact::hash` of the whole artifact's bytes, which a
    /// proof's header names; the key is its family's (`docs/family-key.md` §3).
    pub hash: [u8; 32],
}

/// **One group of a level** (`docs/verifier-artifact-format.md` §10, L16):
/// the children of one artifact, named by its role in the level's family,
/// `RoleId::NONE` for a stand-in group, whose children are no artifact's
/// proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    /// The children's artifact's role.
    pub role: RoleId,
    /// The children, at least one.
    pub arity: usize,
    /// The children's mode.
    pub mode: ModeTag,
    /// The cells the group's last child's `Aux` block is committed at; zero
    /// exactly for a stand-in group.
    pub capacity: u32,
}

impl Group {
    /// Read the groups: `G`, then four `u32` a group, each group L16's.
    fn read_all(r: &mut Rdr<'_>) -> Result<Vec<Self>, ArtifactError> {
        let n = r.at("the groups").u32()?;
        ensure(n as usize <= r.0.left() / 16, || Rule::Truncated.err("the groups run past the bytes"))?;
        (0..n)
            .map(|g| {
                let [role, arity, mode, capacity] = [(); 4].map(|_| r.at("the groups").u32());
                let (role, arity, mode, capacity) = (RoleId(role?), arity?, mode?, capacity?);
                let mode = ModeTag::of_word(mode).ok_or_else(|| ArtifactError { rule: Rule::L16, msg: format!("group {g}'s mode {mode} is no mode") })?;
                ensure(arity >= 1, || Rule::L16.err(format!("group {g} of no child")))?;
                ensure((role == RoleId::NONE) == (capacity == 0), || {
                    Rule::L16.err(format!("group {g}: role {} at a capacity of {capacity}; a stand-in group's is zero and only its", role.0))
                })?;
                Ok(Self { role, arity: arity as usize, mode, capacity })
            })
            .collect()
    }

    /// Write the groups.
    fn write_all(groups: &[Self], w: &mut W) {
        w.u32(groups.len());
        for g in groups {
            for v in [g.role.0, u32::try_from(g.arity).expect("an arity that fits a u32"), g.mode.word(), g.capacity] {
                w.0.u32(v);
            }
        }
    }
}

/// A pure-pad level's artifact at mode `M`, decoded and validated: its
/// [`Content`], shared with whoever holds it as data ([`Self::content`]),
/// read under `M`'s magic.
#[derive(Debug)]
pub struct Artifact<M: PadMode> {
    content: std::sync::Arc<Content>,
    mode: std::marker::PhantomData<M>,
}

impl<M: PadMode> std::ops::Deref for Artifact<M> {
    type Target = Content;
    fn deref(&self) -> &Content {
        &self.content
    }
}

impl<M: PadMode> std::ops::DerefMut for Artifact<M> {
    fn deref_mut(&mut self) -> &mut Content {
        std::sync::Arc::make_mut(&mut self.content)
    }
}

impl<M: PadMode> KeyedTape for Artifact<M> {
    fn tape(&self) -> &Tape {
        &self.tape
    }
    fn hash(&self) -> [u8; 32] {
        self.hash
    }
}

impl<M: PadMode> Artifact<M> {
    /// Its content, shared, the mode dropped: what a parent holds of a
    /// child once it is decoded (`docs/mixed-modes.md` §3).
    pub fn content(&self) -> std::sync::Arc<Content> {
        self.content.clone()
    }

    /// The artifact's bytes.
    pub fn encode(&self) -> Vec<u8> {
        Self::assemble_canonical(&morps_core::artifact::Canonical::of(&self.tape), &self.groups, self.application, &self.walk, &self.geometry)
    }

    /// The bytes of the artifact of the canonical tape `tape` (its marks its
    /// own, `morps_core::artifact::Canonical::marked`), verifying `groups`
    /// and proving `application`, its walk's facts `walk` and its
    /// geometry record `geometry`: what [`Self::decode`] validates.
    pub fn assemble_canonical(
        tape: &morps_core::artifact::Canonical,
        groups: &[Group],
        application: Application,
        walk: &WalkFacts,
        geometry: &Geometry,
    ) -> Vec<u8> {
        let mut w = W::default();
        w.0.bytes(&tape.bytes(M::MAGIC));
        Group::write_all(groups, &mut w);
        for v in [application.lg_rows, application.lg_t, application.hashes] {
            w.0.u32(v);
        }
        for v in [walk.eval_slot, walk.block_slots.len() as u32].into_iter().chain(walk.block_slots.iter().copied()) {
            w.0.u32(v);
        }
        geometry.write(&mut w);
        w.0.into_vec()
    }

    /// **The artifact [`Self::assemble_canonical`] writes of `tape`**, and its
    /// bytes, made from what was written, not decoded.
    ///
    /// # Errors
    ///
    /// [`Rule::L10`] for a tape without exactly one query set.
    pub fn emitted(
        tape: morps_core::artifact::Canonical,
        groups: Vec<Group>,
        application: Application,
        walk: WalkFacts,
        geometry: Geometry,
    ) -> Result<(Vec<u8>, Self), ArtifactError> {
        let bytes = Self::assemble_canonical(&tape, &groups, application, &walk, &geometry);
        let kinds = tape.kinds();
        Self::of_parts((tape.into_tape(), kinds), groups, application, walk, geometry, morps_core::artifact::hash(&bytes)).map(|art| (bytes, art))
    }

    /// [`Self::decode_hashed`] of `bytes`, hashed here.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_hashed`].
    pub fn decode(bytes: &[u8]) -> Result<Self, ArtifactError> {
        Self::decode_hashed(morps_core::artifact::Hashed::of(bytes))
    }

    /// Decode and validate `art`'s bytes, the artifact's hash the one `art`
    /// carries.
    ///
    /// # Errors
    ///
    /// The first rule the bytes break: [`Rule::Tape`] for the tape part (the
    /// mode's magic, another magic refused), [`Rule::L1`] for a tape that
    /// reads no cap or whose `Cap` reads are not its first events, clear, of
    /// arity 2, a power of two of them, [`Rule::L10`] for query sets that
    /// are not one opening's over the tape's own reads,
    /// [`Rule::L11`] for the row half's param, [`Rule::L16`] for the
    /// groups, [`Rule::L13`] for the application, [`Rule::L14`] for
    /// the walk, [`Rule::Truncated`] for a level part that ends early, and
    /// [`Rule::L9`] for bytes after it.
    pub fn decode_hashed(art: morps_core::artifact::Hashed<'_>) -> Result<Self, ArtifactError> {
        let (tape, kinds, end) = decode_tape_as(art.bytes(), M::MAGIC).map_err(|msg| ArtifactError { rule: Rule::Tape, msg })?;
        morps_core::artifact::check_perms(art.bytes(), &tape).map_err(|msg| ArtifactError { rule: Rule::Tape, msg })?;
        admit::<M>(&tape)?;
        Self::level_part(tape, kinds, &art.bytes()[end..], art.hash())
    }

    /// **`bytes` decoded, of hash `hash`, as a holder vouches for them** (a
    /// trusting prover's setup over its key directory, `docs/setup-phase.md`
    /// §3.2): the tape part read checking no rule ([`Rule::Tape`],
    /// `decode_tape_vouched`) and the level part ([`Rule::L16`], [`Rule::L13`], [`Rule::Truncated`],
    /// [`Rule::L9`]), the opening's numbers off its one query set
    /// ([`Rule::L10`] for another count), no level rule checked.
    ///
    /// # Errors
    ///
    /// As above.
    pub fn decode_held(bytes: &[u8], hash: [u8; 32]) -> Result<Self, ArtifactError> {
        let (tape, kinds, end) = morps_core::artifact::decode_tape_vouched(bytes, M::MAGIC).map_err(|msg| ArtifactError { rule: Rule::Tape, msg })?;
        Self::level_part(tape, kinds, &bytes[end..], hash)
    }

    /// The artifact of `tape`, counted `kinds`, its level part `rest`, of hash `hash`.
    fn level_part(tape: Tape, kinds: morps_core::artifact::Kinds, rest: &[u8], hash: [u8; 32]) -> Result<Self, ArtifactError> {
        let mut r: Rdr = Need::new(rest, |what| Rule::Truncated.err(format!("the level part ends in {what}")));
        let groups = Group::read_all(&mut r)?;
        let application = Application::read(&mut r)?;
        let walk = WalkFacts::read(&mut r, &tape)?;
        let geometry = Geometry::read(&mut r)?;
        ensure(r.0.left() == 0, || Rule::L9.err(format!("{} bytes after the level part", r.0.left())))?;
        Self::of_parts((tape, kinds), groups, application, walk, geometry, hash)
    }

    /// The artifact of its parts, the opening's numbers off its one query set.
    fn of_parts(
        (tape, kinds): (Tape, morps_core::artifact::Kinds),
        groups: Vec<Group>,
        application: Application,
        walk: WalkFacts,
        geometry: Geometry,
        hash: [u8; 32],
    ) -> Result<Self, ArtifactError> {
        let [query] = &tape.query_sets[..] else {
            return Err(ArtifactError { rule: Rule::L10, msg: format!("the query set: {} sets, and an opening is one", tape.query_sets.len()) });
        };
        let (query, dims) = (query.clone(), crate::security::OpeningDims::of_set(query, &tape));
        Ok(Self {
            content: std::sync::Arc::new(Content { tape, groups, application, walk, geometry, kinds, query, dims, hash }),
            mode: std::marker::PhantomData,
        })
    }
}

impl Content {
    /// **The shape of a proof this artifact reads**
    /// ([`FileShape::of_tape`](crate::file::FileShape::of_tape) of its hash,
    /// tape, query half and opening's numbers), the salt its query set's.
    ///
    /// # Errors
    ///
    /// If the schedule does not end on the nonce.
    pub fn file_shape(&self) -> Result<crate::file::FileShape, crate::file::FileError> {
        crate::file::FileShape::of_tape(self.hash, &self.tape, &self.query, &self.dims)
    }

    /// **Its bytes at `mode`**: the bytes an [`Artifact`] of this content at
    /// that mode encodes, for a holder of a child's content that writes it
    /// out (a family directory) and knows its mode from its parent's group.
    pub fn bytes_at(&self, mode: ModeTag) -> Vec<u8> {
        let tape = morps_core::artifact::Canonical::of(&self.tape);
        match mode {
            ModeTag::Pads => Artifact::<crate::mode::Pads>::assemble_canonical(&tape, &self.groups, self.application, &self.walk, &self.geometry),
            ModeTag::Clear => Artifact::<crate::mode::Clear>::assemble_canonical(&tape, &self.groups, self.application, &self.walk, &self.geometry),
        }
    }

    /// `K`, the children the level verifies: its groups' arities' sum (§13).
    pub fn arity(&self) -> usize {
        self.groups.iter().map(|g| g.arity).sum()
    }

    /// **`level.system`'s content hash** (`docs/zk-pads.md` §3.2): the matrix
    /// of the system's terminal call, the one before its `level.coeff_mle`.
    ///
    /// # Errors
    ///
    /// [`Rule::Setup`] for a tape whose call there names no matrix.
    pub fn system_hash(&self) -> Result<[u8; 32], ArtifactError> {
        let calls = &self.tape.calls;
        let call = calls.iter().position(|c| c.id == morps_core::leaf::COEFF_MLE).and_then(|k| k.checked_sub(1));
        let m = call.and_then(|k| self.tape.matrix_of(&calls[k]));
        m.copied().ok_or_else(|| ArtifactError { rule: Rule::Setup, msg: "the call before level.coeff_mle names no matrix: no level.system".into() })
    }
}

/// The level rules on a decoded tape ([`Artifact::decode_hashed`]): L1,
/// L10 and L11.
fn admit<M: PadMode>(tape: &Tape) -> Result<(), ArtifactError> {
    ensure(reads_cap(tape), || Rule::L1.err("the tape reads no Cap: it has no level part"))?;
    let cap_len = cap_reads(tape);
    ensure(cap_len.is_power_of_two(), || Rule::L1.err(format!("{cap_len} Cap reads, not a power of two")))?;
    let cap_read = Event::ReadClear { tag: Tag::Cap as u8, arity: 2 };
    let schedule = tape.schedule();
    ensure(schedule.iter().take(cap_len).all(|e| *e == cap_read), || Rule::L1.err("the Cap reads are not the tape's first events, clear, of arity 2"))?;
    check_query_set::<M::Pcs>(tape, &schedule, cap_len)?;
    check_row_half(tape)
}

/// The `Cap` reads' count.
pub fn cap_reads(tape: &Tape) -> usize {
    tape.reads().filter(|e| e.read().is_some_and(|(tag, _)| tag == Tag::Cap as u8)).count()
}

/// **L10, the query set is the tape's** (§11, `docs/query-sets.md` §6):
/// one set, at its opening's numbers ([`crate::security::OpeningDims::of_set`]),
/// over the tape's own reads: its root the `Cap` reads' elements, its
/// message the `UBar` reads' with `pcs.encode` at `(log_domain, ⌈log₂
/// msg_len⌉)`, its point the row rounds' `α`, its leaves salted exactly
/// under a hiding mode; its `PowNonce` the one clear `PowNonce` read, the
/// tape's last, and its fold nonces every `FoldNonce` read. The security a
/// decider reports and the proof file's shape are read off these.
fn check_query_set<H: OpeningMode>(tape: &Tape, schedule: &[Event], cap_len: usize) -> Result<(), ArtifactError> {
    let l10 = |cond: bool, msg: &dyn Fn() -> String| ensure(cond, || Rule::L10.err(format!("the query set: {}", msg())));
    let fail = |e: String| ArtifactError { rule: Rule::L10, msg: format!("the query set: {e}") };
    let [q] = &tape.query_sets[..] else { return Err(fail(format!("{} sets, and an opening is one", tape.query_sets.len()))) };

    // The `UBar` reads' elements, and the row rounds' `α`: the squeeze
    // after each clear `RoundPair` read (after its `FoldNonce`, when the
    // fold grinds), of which the row rounds are the first `ν`.
    // The nonces' elements: the query nonce's, clear of arity one, and the
    // row rounds'.
    let (mut elem, mut squeezes, mut pair, mut row, mut rounds) = (0u32, 0u32, false, Vec::new(), Vec::new());
    let (mut nonces, mut fold_nonces, mut last) = (Vec::new(), Vec::new(), None);
    for e in schedule {
        if let Some((tag, arity)) = e.read() {
            if tag == Tag::UBar as u8 {
                row.extend(elem..elem + u32::from(arity));
            }
            if tag == Tag::PowNonce as u8 {
                nonces.push((elem, *e == Event::ReadClear { tag, arity: 1 }));
            }
            if tag == Tag::FoldNonce as u8 {
                fold_nonces.extend(elem..elem + u32::from(arity));
            }
            last = Some(tag);
            elem += u32::from(arity);
            pair = (matches!(e, Event::ReadClear { .. }) && tag == Tag::RoundPair as u8) || (pair && tag == Tag::FoldNonce as u8);
        } else if *e == Event::Squeeze {
            if pair {
                rounds.push(squeezes);
            }
            (pair, squeezes) = (false, squeezes + 1);
        }
    }
    let morps_core::query::Target::Code { matrix, message } = &q.target;
    l10(q.root == (0..2 * cap_len as u32), &|| format!("its root is elements {:?}, the Cap reads are 0..{}", q.root, 2 * cap_len))?;
    l10(message.clone().eq(row.iter().copied()), &|| format!("its message is elements {message:?}, which are not the UBar reads"))?;
    let code = morps_core::code::encode_matrix_hash(morps_core::mle::log2_ceil(message.len()) as u32, u32::from(q.log_domain)).map_err(fail)?;
    l10(tape.matrices.get(*matrix as usize) == Some(&code), &|| "its matrix is not pcs.encode at the tape's numbers".into())?;
    l10(q.salted == (H::SALT_BYTES > 0), &|| format!("leaves salted {}, the mode's are not", q.salted))?;
    l10(q.point.iter().rev().eq(rounds.iter().take(q.point.len())) && rounds.len() >= q.point.len(), &|| {
        format!("its point is challenges {:?}, not the row rounds' α", q.point)
    })?;
    let (pow, folds) = q.nonces(&morps_core::query::before(schedule.iter().copied())).map_err(fail)?;
    l10(nonces == [(pow, true)] && last == Some(Tag::PowNonce as u8), &|| {
        format!("the PowNonce reads {nonces:?} are not one clear read, the tape's last, at its nonce {pow}")
    })?;
    l10(folds == fold_nonces, &|| format!("its fold nonces {folds:?} are not the FoldNonce reads {fold_nonces:?}"))?;
    Ok(())
}

/// **L11, the row half's params** (`docs/verifier-artifact-format.md` §11):
/// one `pcs.row_mle` call, its lane map inside its cube and inside the row
/// the `UBar` reads hold ([`crate::leaf::row_pieces`]), `ξ` its `ν_c`
/// inputs; and no slot named by two relations, so each pad the batch reads
/// as a row cell is one relation's.
fn check_row_half(tape: &Tape) -> Result<(), ArtifactError> {
    let l11 = |r: Result<(), String>| r.map_err(|msg| ArtifactError { rule: Rule::L11, msg });
    let calls = |id: &str| tape.calls.iter().filter(|c| c.id == id).collect::<Vec<_>>();
    let n_row = tape.reads().filter_map(|e| e.read()).filter(|(tag, _)| *tag == Tag::UBar as u8).map(|(_, a)| a as usize).sum();
    let [row] = calls(crate::leaf::ROW_MLE)[..] else { return l11(Err("a level makes one pcs.row_mle call".into())) };
    let (nu_c, _) = crate::leaf::row_pieces(&row.param, n_row).map_err(|msg| ArtifactError { rule: Rule::L11, msg })?;
    l11(if row.inputs.len() == nu_c { Ok(()) } else { Err("pcs.row_mle's point is not its ν_c coordinates".into()) })?;
    let mut slots: Vec<u32> = tape.relations.iter().flat_map(|r| r.terms.iter().map(|&(s, _)| s)).collect();
    slots.sort_unstable();
    l11(if slots.windows(2).any(|w| w[0] == w[1]) { Err("two relations name one slot".into()) } else { Ok(()) })
}

/// **The application a level proves** (§10.5): its shape, which fixes its
/// hash class, its tiles and its row block, and with which a setup reads its
/// rows back from the SC consumer's CART file. No application is
/// [`Application::NONE`], its one encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Application {
    /// `log₂` of a transition's rows.
    pub lg_rows: u32,
    /// `log₂` of the transitions.
    pub lg_t: u32,
    /// The application's hashes, a power of two; zero with no application.
    pub hashes: u32,
}

impl Application {
    /// No application: every field zero.
    pub const NONE: Self = Self { lg_rows: 0, lg_t: 0, hashes: 0 };

    /// Whether this is no application.
    pub fn is_none(&self) -> bool {
        self.hashes == 0
    }

    /// Read the record: three `u32`, refused unless canonical (L13).
    fn read(r: &mut Rdr<'_>) -> Result<Self, ArtifactError> {
        let mut f = [0u32; 3];
        for x in &mut f {
            *x = r.at("the application").u32()?;
        }
        let [lg_rows, lg_t, hashes] = f;
        let app = Self { lg_rows, lg_t, hashes };
        let ok = if hashes == 0 { app == Self::NONE } else { hashes.is_power_of_two() && hashes >= 4 && lg_t <= 6 && lg_rows < 31 - lg_t };
        ensure(ok, || {
            Rule::L13
                .err(format!("the application {app:?}: not none, nor a power of two of at least 4 hashes with a block of u32 rows and a one-lane selector"))
        })?;
        Ok(app)
    }
}

/// **The facts of a level's walk** (`docs/verifier-artifact-format.md`
/// §10.6): what its prover reads and its tape does not state. No verifier
/// reads them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkFacts {
    /// The lincheck's evaluation element.
    pub eval_slot: u32,
    /// Each block claim's value element, in claim order.
    pub block_slots: Vec<u32>,
}

impl WalkFacts {
    /// Read the record over its tape: every slot an element a kind-0 read
    /// read, none twice (L14).
    fn read(r: &mut Rdr<'_>, tape: &Tape) -> Result<Self, ArtifactError> {
        let (eval_slot, n) = (r.at("the walk").u32()?, r.at("the walk").u32()?);
        ensure(n as usize <= r.0.left() / 4, || Rule::Truncated.err("the walk's block slots run past the bytes"))?;
        let block_slots = (0..n).map(|_| r.at("the walk").u32()).collect::<Result<Vec<_>, _>>()?;
        let mut padded = Vec::with_capacity(tape.msgs as usize);
        for e in tape.reads() {
            if let Event::ReadMsg { arity, .. } | Event::ReadClear { arity, .. } = e {
                padded.extend(std::iter::repeat_n(matches!(e, Event::ReadMsg { .. }), arity as usize));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for &t in std::iter::once(&eval_slot).chain(&block_slots) {
            ensure(padded.get(t as usize).copied().unwrap_or(false), || Rule::L14.err(format!("the walk names element {t}, which no kind-0 read reads")))?;
            ensure(seen.insert(t), || Rule::L14.err(format!("the walk names element {t} twice")))?;
        }
        Ok(Self { eval_slot, block_slots })
    }
}

/// **The geometry record as read** (§10.2): its numbers, not yet a grid,
/// which only a setup builds (`morps_pcs::geometry::PcsShape::of_artifact`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// The committed `P`-rows.
    pub p_rows: usize,
    /// The `L`-rows.
    pub l_rows: usize,
    /// The row box's `log₂`.
    pub log_rows: usize,
    /// The box's columns' `log₂`.
    pub log_cols: usize,
    /// The record's column map, `None` for the whole box row (`b = b' = 0`,
    /// `2^log_cols` units, the pattern `[0]`), the one a setup builds.
    narrower: Option<ColumnMap>,
}

/// A column map other than the whole box row, as read: admitted by a
/// decoder and refused by a setup ([`Geometry::grid`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct ColumnMap {
    b: usize,
    b_prime: usize,
    n_units: usize,
    /// `π`, `2^b` entries.
    pattern: Vec<u16>,
}

impl Geometry {
    /// **The record of `grid`** (§10.2): `p_rows` its committed `P`-rows,
    /// `l_rows`, `log_rows` its box's, `log_cols`, and the whole box row.
    ///
    /// # Errors
    ///
    /// [`Rule::Emit`] if the grid's `P`-rows are no row box: a PCS the record
    /// does not rebuild.
    pub fn of(grid: &morps_core::cs::Grid) -> Result<Self, ArtifactError> {
        ensure(grid.p_rows.is_power_of_two(), || {
            Rule::Emit.err(format!("the grid's {} P-rows are no row box: a PCS the record does not rebuild", grid.p_rows))
        })?;
        let log_rows = grid.p_rows.trailing_zeros() as usize;
        Ok(Self { p_rows: grid.committed, l_rows: grid.l_rows, log_rows, log_cols: grid.log_wit_cols, narrower: None })
    }

    /// **The witness's box and the region committed in it**
    /// ([`morps_core::cs::Grid`], `docs/pcs-interface.md` §1.4), read off the
    /// record: the box's `2^log_rows` `P`-rows of `2^log_cols` cells, the
    /// first `p_rows` committed, the `l_rows` `L`-rows after them.
    ///
    /// # Errors
    ///
    /// [`Rule::Setup`] for a column map other than the whole box row, a box
    /// past `2^MAX_LOG` columns or cells, or one its `P`-rows do not fit.
    pub fn grid(&self) -> Result<morps_core::cs::Grid, ArtifactError> {
        let Self { p_rows, l_rows, log_rows, log_cols, .. } = *self;
        ensure(log_cols <= MAX_LOG, || Rule::Setup.err(format!("2^{log_cols} columns, past 2^{MAX_LOG}")))?;
        if let Some(ColumnMap { b, b_prime, n_units, .. }) = self.narrower {
            return Err(ArtifactError {
                rule: Rule::Setup,
                msg: format!(
                    "a column map of (b, b', units) = ({b}, {b_prime}, {n_units}) over 2^{log_cols} columns: the commitment carries the whole box row"
                ),
            });
        }
        ensure(log_rows + log_cols <= MAX_LOG && p_rows <= 1usize << log_rows, || Rule::Setup.err(format!("{p_rows} P-rows in a 2^{log_rows}-row box")))?;
        Ok(morps_core::cs::Grid { p_rows: 1usize << log_rows, committed: p_rows, l_rows, log_wit_cols: log_cols })
    }

    /// Write the record: seven `u32` — `p_rows`, `l_rows`, `log_rows`,
    /// `log_cols`, `b`, `b'`, `n_units` — then the pattern's `2^b` `u16`.
    fn write(&self, w: &mut W) {
        let whole = ColumnMap { b: 0, b_prime: 0, n_units: 1usize << self.log_cols, pattern: vec![0] };
        let map = self.narrower.as_ref().unwrap_or(&whole);
        for v in [self.p_rows, self.l_rows, self.log_rows, self.log_cols, map.b, map.b_prime, map.n_units] {
            w.u32(v);
        }
        for &p in &map.pattern {
            w.0.u16(p);
        }
    }

    /// Read the record [`Self::write`] writes, `b ≤ 7` (a larger `b` is a
    /// pattern past any record, refused as truncated).
    fn read(r: &mut Rdr<'_>) -> Result<Self, ArtifactError> {
        let mut f = [0usize; 7];
        for x in &mut f {
            *x = r.at("the geometry record").u32()? as usize;
        }
        let [p_rows, l_rows, log_rows, log_cols, b, b_prime, n_units] = f;
        ensure(b <= 7, || Rule::Truncated.err(format!("a pattern of 2^{b} entries")))?;
        let pattern = (0..1usize << b).map(|_| r.at("the pattern").read(Reader::u16)).collect::<Result<Vec<_>, _>>()?;
        let map = ColumnMap { b, b_prime, n_units, pattern };
        let whole = b == 0 && b_prime == 0 && Some(n_units) == 1usize.checked_shl(log_cols as u32) && map.pattern == [0];
        Ok(Self { p_rows, l_rows, log_rows, log_cols, narrower: (!whole).then_some(map) })
    }
}

/// The bound on a codeword's and a grid's `log₂` (`Pcs::build`'s on the
/// domain): a query set's ([`morps_core::query::MAX_LOG_DOMAIN`]).
pub const MAX_LOG: usize = morps_core::query::MAX_LOG_DOMAIN as usize;
