//! **Query sets** (`docs/query-sets.md`): an opening's authenticated reads
//! of a committed oracle, one typed record a set.
//!
//! [`QuerySet`] is the tape's form, its atoms by index; [`Opening`] the
//! handle's, the domain's values in place of the atoms
//! ([`crate::channel::Verifier::query_set`]). [`check`] is the one
//! implementation every reader runs: the deciding domains as the verifier
//! runs, [`crate::interp`] over a tape. `admit` is the decoder's rules on
//! a tape's sets (§6), [`QuerySet::nonces`] and [`QuerySet::zeros`] what a
//! reader derives from the schedule (§2). A set's hashes go to a
//! [`HashSink`], every leaf in squeeze order, then every path node,
//! query-major, leaf level first (§3.1); its columns and siblings are the
//! proof's trailer ([`Opened`]), read through [`Advice`] (§3.3).

use std::collections::BTreeMap;
use std::ops::Range;

use morps_field::ZipEq;
use morps_hash::domain::{MERKLE_LEAF, MERKLE_NODE};
use morps_hash::{Digest, Framed, SALT_BYTES};

use crate::F128;
use crate::error::VerifyError;
use crate::trace::{Event, Node, Tape};

// A salt is one element's bytes.
const _: () = assert!(SALT_BYTES == 16);

/// The bound on a set's `log_domain`, which keeps every position a `u64`.
pub const MAX_LOG_DOMAIN: u8 = 40;

/// **A set's code** ([`Target::Code`]): a matrix `M` named by its content
/// hash, asked only for `M·u` at positions. A code answers by rows, never by
/// the whole product: what a decider asks of the encoder is a few dozen
/// codeword positions, not the codeword.
pub trait Code {
    /// The content hash of `M` (`docs/verifier-artifact-format.md` §6): what
    /// a recorder interns into the tape's matrix table, and an interpreter
    /// finds the code by.
    fn matrix(&self) -> [u8; 32];
    /// `(M·u)[p]` at each position `p`, `u` zero-extended to `M`'s columns.
    ///
    /// # Errors
    ///
    /// A message longer than `M`'s columns, or a position past its rows.
    fn at(&self, u: &[F128], positions: &[u64]) -> Result<Vec<F128>, String>;
}

/// Where a set's hashes go: one call a hash, `tag` its class's domain byte
/// (`morps_hash::domain`), the salt in the side channel
/// (`morps_hash::framed`). [`PlainHash`] hashes; [`RecordHash`] also keeps
/// every instance, [`RecordStates`] every permutation.
pub trait HashSink {
    /// Whether [`check`] decides the set into this sink: its nonces', grinds',
    /// tops' and folds' checks made. A sink that does not only witnesses
    /// ([`Undecided`]).
    const DECIDES: bool = true;
    /// The digest of `payload` under `tag`, salted by `salt`.
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest;
}

impl<H: HashSink + ?Sized> HashSink for &mut H {
    const DECIDES: bool = H::DECIDES;
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest {
        (**self).hash(tag, salt, payload)
    }
}

/// **`H`'s hashes, the set not decided**: [`check`] reads and hashes the
/// advice into `H` and checks none of its values, for a reader that takes
/// the proof as valid and wants only its hash witness (a production
/// prover's child, `docs/setup-phase.md` §3.2). The advice's shape is still
/// checked: malformed bytes are refused, never read past.
#[derive(Clone, Debug, Default)]
pub struct Undecided<H>(pub H);

impl<H: HashSink> HashSink for Undecided<H> {
    const DECIDES: bool = false;
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest {
        self.0.hash(tag, salt, payload)
    }
}

/// Hash, and keep nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlainHash;

impl HashSink for PlainHash {
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest {
        let mut f = Framed::new(tag).with_salt(salt, payload.len());
        f.absorb(payload);
        f.finish()
    }
}

/// One hash a [`RecordHash`] kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// The salt, for a salted hash.
    pub salt: Option<[u8; SALT_BYTES]>,
    /// The preimage's payload.
    pub payload: Vec<u8>,
    /// The digest.
    pub digest: Digest,
}

/// Hash, and keep every instance by class (its tag) in the order made: a
/// parent's hash witness (`docs/query-sets.md` §8).
#[derive(Clone, Debug, Default)]
pub struct RecordHash {
    /// The instances of each class, in the order made.
    pub classes: BTreeMap<u8, Vec<Instance>>,
}

impl HashSink for RecordHash {
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest {
        let digest = PlainHash.hash(tag, salt, payload);
        self.classes.entry(tag).or_default().push(Instance { salt: salt.copied(), payload: payload.to_vec(), digest });
        digest
    }
}

/// **Hash through a recorded sponge** (`docs/query-sets.md` §8): every
/// permutation the hashes ran kept in one [`morps_hash::Record`], hash after
/// hash, and each class's hashes (by tag) as the record's range of each, in
/// the order made. A parent's hash witness, copied into its tables rather
/// than permuted again (`docs/setup-phase.md` §3.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordStates {
    /// Every permutation the hashes ran.
    pub record: morps_hash::Record,
    /// Each class's hashes, in the order made: the record's range of each.
    pub classes: BTreeMap<u8, Vec<Range<u32>>>,
}

impl HashSink for RecordStates {
    fn hash(&mut self, tag: u8, salt: Option<&[u8; SALT_BYTES]>, payload: &[u8]) -> Digest {
        let from = self.record.len() as u32;
        let mut f = Framed::new_in(tag, &mut self.record).with_salt(salt, payload.len());
        f.absorb(payload);
        let digest = f.finish();
        self.classes.entry(tag).or_default().push(from..self.record.len() as u32);
        digest
    }
}

/// The trailer, decoded (`docs/proof-format.md` §3.5): the distinct opened
/// columns in ascending position, each its salt (zero under a plain layout,
/// which salts no leaf) and one symbol per committed row, and their
/// siblings, column `i`'s `L` digests leaf level first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opened {
    /// The opened columns, in ascending position.
    pub columns: Vec<ColumnData>,
    /// Their Merkle siblings, column by column, leaf level first.
    pub siblings: Vec<Digest>,
}

impl Opened {
    /// From parts: each column's salt and symbols, and the siblings flat.
    /// Checked when written.
    pub fn from_parts(columns: Vec<([u8; SALT_BYTES], Vec<F128>)>, siblings: Vec<Digest>) -> Self {
        let columns = columns.into_iter().map(|(salt, symbols)| ColumnData { salt, symbols }).collect();
        Self { columns, siblings }
    }

    /// The columns: each one's salt and its symbols, one a committed row.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = (&[u8; SALT_BYTES], &[F128])> {
        self.columns.iter().map(|c| (&c.salt, c.symbols.as_slice()))
    }

    /// The siblings, flat: column `i`'s path is `[i·L .. (i + 1)·L]`.
    pub fn siblings(&self) -> &[Digest] {
        &self.siblings
    }

    /// The trailer read as advice.
    pub fn advice(&self) -> Advice<'_> {
        Advice(Some(self))
    }
}

/// One opened column: its salt (all zeros and unread when
/// `Layout::salt_bytes` is 0) and symbols. The position is implicit (the
/// verifier re-derives the positions and aligns columns to them ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnData {
    /// The leaf's salt.
    pub salt: [u8; SALT_BYTES],
    /// One codeword symbol per committed row.
    pub symbols: Vec<F128>,
}

/// The wire's column order from the squeeze order: ascending, each
/// distinct position once. The prover opens these columns, and
/// [`Advice::open`] expands them back to squeeze order.
pub fn wire_positions(squeezed: &[usize]) -> Vec<usize> {
    let mut positions = squeezed.to_vec();
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// **Where a set's advice comes from** (`docs/query-sets.md` §3.3): the
/// proof's data the transcript never absorbs, the trailer's one block
/// ([`Opened::advice`]), or none ([`Self::none`]), which runs out at once.
#[derive(Clone, Copy, Debug)]
pub struct Advice<'a>(Option<&'a Opened>);

impl Advice<'_> {
    /// No advice: what a tape that opens nothing reads.
    pub fn none() -> Self {
        Self(None)
    }

    /// The block's columns (one symbol a row), then its salts when
    /// `salted`, then its siblings (two elements a digest, leaf level
    /// first), each in squeeze order with repeats, opened at positions
    /// `at`. Other columns than the positions' are the proof's fault: more
    /// are what no query reads, fewer run out; a second block runs out. The
    /// set's shape is checked against what this returns ([`check`]).
    ///
    /// # Errors
    ///
    /// [`crate::StreamError::Exhausted`] with tag `0`, which no message
    /// has, for the advice running out; [`crate::StreamError::Trailing`]
    /// for columns no query reads.
    pub fn open(&mut self, at: &[usize], salted: bool) -> Result<Vec<F128>, VerifyError> {
        use crate::StreamError::{Exhausted, Trailing};
        let opened = self.0.ok_or(Exhausted { tag: 0 })?;
        let (wire, cols) = (wire_positions(at), &opened.columns);
        if wire.len() < cols.len() {
            return Err(Trailing.into());
        }
        if wire.len() > cols.len() {
            return Err(Exhausted { tag: 0 }.into());
        }
        self.0 = None;
        let path = opened.siblings.len() / cols.len();
        let col = |p: &usize| wire.binary_search(p).expect("a squeezed position is among the distinct ones");
        let mut out: Vec<F128> = at.iter().flat_map(|p| cols[col(p)].symbols.iter().copied()).collect();
        if salted {
            out.extend(at.iter().map(|p| F128::from_le_bytes(cols[col(p)].salt)));
        }
        for p in at {
            let sibs = &opened.siblings[col(p) * path..(col(p) + 1) * path];
            out.extend(sibs.iter().flat_map(|d| crate::channel::bytes_as_elements(d)));
        }
        Ok(out)
    }

    /// Whether every block was read.
    pub fn done(&self) -> bool {
        self.0.is_none()
    }
}

/// **One authenticated query set**, the tape's form (`docs/query-sets.md`
/// §2): atoms by index, its nonces derived ([`Self::nonces`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuerySet {
    /// Read elements: the oracle's cap, two an entry.
    pub root: Range<u32>,
    /// Challenges: one a query, in squeeze order, repeats kept.
    pub queries: Range<u32>,
    /// A position is bits `0..log_domain` of its challenge.
    pub log_domain: u8,
    /// Bits `64..64 + grind` of the first query challenge are zero.
    pub grind: u8,
    /// Symbols in an opened column: the oracle's committed rows.
    pub rows: u32,
    /// Each leaf hashed with a salt read from the advice.
    pub salted: bool,
    /// Challenges: the fold point, LSB-first.
    pub point: Vec<u32>,
    /// Bits `64..64 + fold_grind` of the challenge after each point
    /// challenge are zero.
    pub fold_grind: u8,
    /// What the folds are compared with.
    pub target: Target,
}

/// **A set's target** (`docs/query-sets.md` §2). The design's `Sent`
/// (stage 2) has no reader yet and is not a variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// `E·message` at the positions: the matrix by its index in the tape's
    /// matrix table, the message read elements.
    Code {
        /// Index into [`Tape::matrices`].
        matrix: u32,
        /// The message's elements.
        message: Range<u32>,
    },
}

/// Whether a zero claim is on a challenge or on a read element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitsOf {
    /// Challenges, by squeeze index.
    Challenge,
    /// Read elements, by element index.
    Msg,
}

/// One zero claim a set makes, derived ([`QuerySet::zeros`]): bits `bits`
/// of challenge or read element `atom` are zero (a nonce's high half, a
/// grind's bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroBits {
    /// Whether the atom is a challenge or a read element.
    pub of: BitsOf,
    /// The atom's index ([`Node::Challenge`], [`Node::Msg`]).
    pub atom: usize,
    /// The bits, of the atom's 128.
    pub bits: Range<usize>,
}

/// The elements read before each squeeze of `schedule`, by challenge index.
pub fn before(schedule: impl IntoIterator<Item = Event>) -> Vec<u32> {
    let (mut read, mut out) = (0u32, Vec::new());
    for e in schedule {
        match e.read() {
            Some((_, arity)) => read += u32::from(arity),
            None => out.push(read),
        }
    }
    out
}

impl QuerySet {
    /// `L`, the path's levels below the cap: `log_domain − log₂(root.len() / 2)`.
    pub fn path_levels(&self) -> usize {
        (self.log_domain as usize).saturating_sub((self.root.len() / 2).max(1).trailing_zeros() as usize)
    }

    /// The message's elements.
    pub fn message(&self) -> &Range<u32> {
        let Target::Code { message, .. } = &self.target;
        message
    }

    /// **The nonces' elements** (`docs/query-sets.md` §2), `before` the
    /// schedule's ([`before`]): the `PowNonce`, the last element read before
    /// the first query squeeze; and, when the fold grinds, each point
    /// challenge's `FoldNonce`, the last element read before it, in round
    /// order (the point reversed).
    ///
    /// # Errors
    ///
    /// A squeeze past the schedule, or one no element is read before.
    pub fn nonces(&self, before: &[u32]) -> Result<(u32, Vec<u32>), String> {
        let last = |c: u32| before.get(c as usize).and_then(|n| n.checked_sub(1)).ok_or_else(|| format!("no element is read before squeeze {c}"));
        let folds = if self.fold_grind > 0 { self.point.iter().rev().map(|&c| last(c)).collect::<Result<_, _>>()? } else { Vec::new() };
        Ok((last(self.queries.start)?, folds))
    }

    /// **The set's zero claims**, in check order (§3.1): the nonces' high
    /// halves, then the grinds' bits (the first query's, then each point
    /// challenge's successor's, in round order).
    ///
    /// # Errors
    ///
    /// As [`Self::nonces`].
    pub fn zeros(&self, before: &[u32]) -> Result<Vec<ZeroBits>, String> {
        let (pow, folds) = self.nonces(before)?;
        let zero = |of, atom: u32, len: u8| ZeroBits { of, atom: atom as usize, bits: 64..64 + len as usize };
        let mut out: Vec<ZeroBits> = std::iter::once(pow).chain(folds).map(|a| zero(BitsOf::Msg, a, 64)).collect();
        if self.grind > 0 {
            out.push(zero(BitsOf::Challenge, self.queries.start, self.grind));
        }
        if self.fold_grind > 0 {
            out.extend(self.point.iter().rev().map(|&c| zero(BitsOf::Challenge, c + 1, self.fold_grind)));
        }
        Ok(out)
    }
}

/// **One query set at the handle** (`docs/query-sets.md` §3.2): the
/// domain's values in place of [`QuerySet`]'s atoms, its nonces and grind
/// challenges among them, and its code.
pub struct Opening<'a, V> {
    /// The cap's elements, two an entry.
    pub root: Vec<V>,
    /// The query challenges, in squeeze order.
    pub queries: Vec<V>,
    /// As [`QuerySet::log_domain`].
    pub log_domain: u8,
    /// As [`QuerySet::grind`].
    pub grind: u8,
    /// As [`QuerySet::rows`].
    pub rows: u32,
    /// As [`QuerySet::salted`].
    pub salted: bool,
    /// The fold point, LSB-first.
    pub point: Vec<V>,
    /// As [`QuerySet::fold_grind`].
    pub fold_grind: u8,
    /// The `PowNonce`: the last element read before the first query.
    pub nonce: V,
    /// Each point challenge's `FoldNonce`, in round order (the point
    /// reversed); none when the fold does not grind.
    pub fold_nonces: Vec<V>,
    /// Each point challenge's successor, the challenge its grind is on, in
    /// round order; none when the fold does not grind.
    pub fold_grinds: Vec<V>,
    /// The code `E` ([`Target::Code`]).
    pub code: &'a dyn Code,
    /// The message `E` is applied to.
    pub message: Vec<V>,
}

impl<'a, V> Opening<'a, V> {
    /// The same set over values `f` maps.
    ///
    /// # Errors
    ///
    /// `f`'s first refusal.
    pub fn values<W, E>(self, mut f: impl FnMut(V) -> Result<W, E>) -> Result<Opening<'a, W>, E> {
        let mut all = |v: Vec<V>| v.into_iter().map(&mut f).collect::<Result<Vec<W>, E>>();
        let nonce = all(vec![self.nonce])?.pop().expect("one value");
        Ok(Opening {
            root: all(self.root)?,
            queries: all(self.queries)?,
            point: all(self.point)?,
            fold_nonces: all(self.fold_nonces)?,
            fold_grinds: all(self.fold_grinds)?,
            message: all(self.message)?,
            nonce,
            log_domain: self.log_domain,
            grind: self.grind,
            rows: self.rows,
            salted: self.salted,
            fold_grind: self.fold_grind,
            code: self.code,
        })
    }
}

/// **A set's shape** (§3.1 step 1): a query at least, `log_domain ≤ 40`, a
/// power of two of cap entries at most `2^log_domain`, a row at least and a
/// point of `⌈log₂ rows⌉` challenges, grinds `≤ 64`. Returns `L`.
///
/// # Errors
///
/// The first that fails, as `shape: …`.
pub fn shape(queries: usize, log_domain: u8, root: usize, rows: u32, point: usize, grinds: [u8; 2]) -> Result<usize, String> {
    let cap = root / 2;
    let fits = queries > 0
        && log_domain <= MAX_LOG_DOMAIN
        && root.is_multiple_of(2)
        && cap.is_power_of_two()
        && cap.trailing_zeros() <= u32::from(log_domain)
        && rows > 0
        && point == crate::mle::log2_ceil(rows as usize)
        && grinds.iter().all(|&g| g <= 64);
    if !fits {
        return Err(format!(
            "shape: {queries} queries at {log_domain} bits, a cap of {root} elements, {rows} rows folded at {point} challenges, grinds {grinds:?}"
        ));
    }
    Ok(log_domain as usize - cap.trailing_zeros() as usize)
}

/// A digest's two elements as its bytes, each element little-endian
/// (`morps_core::channel::Cap::digest`).
fn digest(e: &[F128]) -> Digest {
    let mut d = [0u8; 32];
    d[..16].copy_from_slice(&e[0].to_le_bytes());
    d[16..].copy_from_slice(&e[1].to_le_bytes());
    d
}

/// **The query-set check** (`docs/query-sets.md` §3.1), the one every
/// reader runs: the shape, the nonces' and the grinds' zero bits, the
/// columns, salts and siblings read from `advice` at the positions, each
/// leaf hashed and walked up its path into `hashes`, its top against the
/// cap entry its position names (`pcs merkle`), and each column's fold at
/// the point against the code at its position (`pcs query`, index the
/// query). Into a sink that does not decide ([`HashSink::DECIDES`]) only
/// the shape is checked and the hashes made.
///
/// # Errors
///
/// A refusal under the labels above (`pcs nonce`, `pcs fold nonce`, `pcs
/// grind` at `0` and `1 + i`), the advice's, or the code's.
pub fn check<H: HashSink + ?Sized>(o: &Opening<'_, F128>, advice: &mut Advice<'_>, hashes: &mut H) -> Result<(), VerifyError> {
    let levels = shape(o.queries.len(), o.log_domain, o.root.len(), o.rows, o.point.len(), [o.grind, o.fold_grind])?;
    let ground = if o.fold_grind > 0 { o.point.len() } else { 0 };
    if o.fold_nonces.len() != ground || o.fold_grinds.len() != ground {
        return Err("shape: a fold nonce and a grind challenge a point challenge, when the fold grinds".into());
    }
    let zero = |x: &F128, bits: u8, at: &'static str, index: usize| {
        let high = (x.to_u128() >> 64) & ((1u128 << bits) - 1);
        if high == 0 { Ok(()) } else { Err(VerifyError::Reject { at, index }) }
    };
    if H::DECIDES {
        zero(&o.nonce, 64, "pcs nonce", 0)?;
        for (i, n) in o.fold_nonces.iter().enumerate() {
            zero(n, 64, "pcs fold nonce", i)?;
        }
        zero(&o.queries[0], o.grind, "pcs grind", 0)?;
        for (i, c) in o.fold_grinds.iter().enumerate() {
            zero(c, o.fold_grind, "pcs grind", 1 + i)?;
        }
    }
    let (q, rows) = (o.queries.len(), o.rows as usize);
    let at: Vec<usize> = o.queries.iter().map(|c| (c.to_u128() & ((1u128 << o.log_domain) - 1)) as usize).collect();
    let cells = advice.open(&at, o.salted)?;
    let (n_cols, n_salts) = (q.saturating_mul(rows), if o.salted { q } else { 0 });
    if Some(cells.len()) != n_cols.checked_add(n_salts).and_then(|n| n.checked_add(2 * levels * q)) {
        return Err("shape: the advice answered other than the set's columns, salts and siblings".into());
    }
    let (cols, rest) = cells.split_at(n_cols);
    let (salts, sibs) = rest.split_at(n_salts);
    let mut tops = Vec::with_capacity(q);
    for (j, col) in cols.chunks_exact(rows).enumerate() {
        let salt = salts.get(j).map(|s| s.to_le_bytes());
        let payload: Vec<u8> = col.iter().flat_map(|x| x.to_le_bytes()).collect();
        tops.push(hashes.hash(MERKLE_LEAF, salt.as_ref(), &payload));
    }
    if levels > 0 {
        for (j, (top, path)) in tops.iter_mut().zip_eq(sibs.chunks_exact(2 * levels)).enumerate() {
            for (d, sib) in path.as_chunks::<2>().0.iter().enumerate() {
                let sib = digest(sib);
                let (l, r) = if at[j] >> d & 1 == 0 { (*top, sib) } else { (sib, *top) };
                *top = hashes.hash(MERKLE_NODE, None, &[l, r].concat());
            }
        }
    }
    if !H::DECIDES {
        return Ok(());
    }
    let eq = morps_field::eq_table(&o.point);
    let folds: Vec<F128> = cols.chunks_exact(rows).map(|col| morps_field::dot(&eq[..rows], col)).collect();
    let coded = o.code.at(&o.message, &at.iter().map(|&p| p as u64).collect::<Vec<_>>())?;
    if tops.iter().zip_eq(&at).any(|(top, &p)| *top != digest(&o.root[2 * (p >> levels)..])) {
        return Err(VerifyError::Reject { at: "pcs merkle", index: 0 });
    }
    if coded.len() != q {
        return Err("shape: the code answered other than one symbol a query".into());
    }
    match folds.iter().zip_eq(&coded).position(|(f, t)| f != t) {
        Some(index) => Err(VerifyError::Reject { at: "pcs query", index }),
        None => Ok(()),
    }
}

/// [`check`] over a deciding domain's raw values, each public
/// ([`crate::sym::Arith::public`]): the deciding domains' hook.
pub(crate) fn decide<R: crate::sym::Arith>(o: Opening<'_, R>, advice: &mut Advice<'_>, hashes: &mut impl HashSink) -> Result<(), VerifyError> {
    let o = o.values(|r| r.public().ok_or_else(|| VerifyError::Setup("query set: a value that is not public".into())))?;
    check(&o, advice, hashes)
}

/// **A tape's set as a run resolves it** ([`crate::interp`]): its atoms'
/// values off the run's read elements `msgs` and challenges `chs`, its
/// nonces derived from `before` ([`QuerySet::nonces`]), its code `code`.
///
/// # Errors
///
/// An atom past the run's.
pub(crate) fn resolve<'a>(set: &QuerySet, before: &[u32], msgs: &[F128], chs: &[F128], code: &'a dyn Code) -> Result<Opening<'a, F128>, VerifyError> {
    let span =
        |src: &[F128], r: &Range<u32>| src.get(r.start as usize..r.end as usize).map(<[F128]>::to_vec).ok_or("interp: a query set reads atoms past the run's");
    let each = |src: &[F128], ix: &mut dyn Iterator<Item = u32>| {
        ix.map(|i| src.get(i as usize).copied().ok_or("interp: a query set reads atoms past the run's")).collect::<Result<Vec<_>, _>>()
    };
    let (pow, folds) = set.nonces(before)?;
    let grinds = if set.fold_grind > 0 { each(chs, &mut set.point.iter().rev().map(|&c| c + 1))? } else { Vec::new() };
    Ok(Opening {
        root: span(msgs, &set.root)?,
        queries: span(chs, &set.queries)?,
        log_domain: set.log_domain,
        grind: set.grind,
        rows: set.rows,
        salted: set.salted,
        point: each(chs, &mut set.point.iter().copied())?,
        fold_grind: set.fold_grind,
        nonce: each(msgs, &mut std::iter::once(pow))?[0],
        fold_nonces: each(msgs, &mut folds.into_iter())?,
        fold_grinds: grinds,
        code,
        message: span(msgs, set.message())?,
    })
}

/// **The query-set rules** (`docs/query-sets.md` §6), read off a tape's
/// schedule and nodes, nothing run; its atoms the decoder's, already
/// bounded. Each set has a shape ([`shape`]) and derivable nonces; **Q1** no
/// read lies between its first and last query squeeze; **Q2** its root and
/// message are read before its first query squeeze, its point squeezed
/// before it and after the root; **Q3** no node is one of its query
/// challenges; **D** no point challenge's grind successor is a query or a
/// point challenge.
///
/// # Errors
///
/// The rule that fails and the set.
pub(crate) fn admit(tape: &Tape) -> Result<(), String> {
    if tape.query_sets.is_empty() {
        return Ok(());
    }
    let before = before(tape.schedule());
    let dag = &tape.dag;
    // The challenges a node, a call or a root reads as a field value.
    let mut named = vec![false; dag.len()];
    dag.iter().flat_map(|(_, n)| dag.operands(n)).chain(tape.named()).for_each(|c| named[c.index()] = true);
    let used: std::collections::BTreeSet<u32> = dag
        .iter()
        .filter_map(|(id, n)| match n {
            Node::Challenge(c) if named[id.index()] => Some(c),
            _ => None,
        })
        .collect();
    for (k, s) in tape.query_sets.iter().enumerate() {
        let fail = |rule: &str, what: String| Err(format!("artifact: {rule}: query set {k}: {what}"));
        if let Err(e) = shape(s.queries.len(), s.log_domain, s.root.len(), s.rows, s.point.len(), [s.grind, s.fold_grind]) {
            return fail("query set", e);
        }
        if let Err(e) = s.nonces(&before) {
            return fail("query set", e);
        }
        let at = |c: u32| before[c as usize];
        let first = at(s.queries.start);
        if at(s.queries.end - 1) != first {
            return fail("Q1 one message", "a read lies between its squeezes".into());
        }
        if s.root.end > first || s.message().end > first {
            return fail("Q2 messages first", "its root or its message is read after its first query squeeze".into());
        }
        if let Some(&c) = s.point.iter().find(|&&c| c >= s.queries.start || at(c) < s.root.end) {
            return fail("Q2 messages first", format!("point challenge {c} is squeezed after its first query or before its root is read"));
        }
        if let Some(c) = used.range(s.queries.clone()).next() {
            return fail("Q3 no field use", format!("challenge {c} is a node"));
        }
        if s.fold_grind > 0 && s.point.iter().any(|&c| c + 1 >= s.queries.start || s.point.contains(&(c + 1))) {
            return fail("D distinct", "a point challenge's grind successor is a query or a point challenge".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
