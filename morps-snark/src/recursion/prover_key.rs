//! **The prover key** (`docs/setup-phase.md` §3.6): the objects a prover's
//! setup decodes and does not build (`docs/setup-phase.md` §3.6) — what
//! the children's side derives from `S`'s files, not the children's
//! verifier, which a setup's pass makes from `S`, nor the level's
//! shape, which a setup builds from `S` — of
//! `(hash(S), label)`, written by keygen beside `S` and its CART files and
//! required by a prover's setup, under the [`name`] it is stored by. A cache: the verifier and the decider never
//! read it, and a file refused is a [`KeyRefusal`].
//!
//! The codec is one trait over [`morps_core::bytes`], implemented field by
//! field for each type the objects hold, most through one macro; a
//! type with private fields states its own beside its definition.

use morps_core::F128;
use morps_core::bytes::{Reader, Writer};
use morps_core::claim::DeferredCall;
use morps_field::ZipEq;
use morps_field::hex::encode as hex;

use super::cache::{Files, LoadError};

/// A prover key's extension.
pub const EXT: &str = "morpsk";

/// The magic a prover key opens with: its format and version.
const MAGIC: &[u8; 8] = b"MORPSK18";

/// **Why a prover key is refused** (`docs/setup-phase.md` §3.6): never a
/// panic, and never a fall-back to deriving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyRefusal {
    /// Another magic or format version, or a header cut short.
    Format,
    /// A `hash(S)` that is not the artifact's.
    Artifact,
    /// A label that is not the setup's.
    Label,
    /// A payload whose checksum is not the header's.
    Digest,
    /// A payload that is truncated, malformed or has trailing bytes.
    Payload,
    /// A CART file missing, or not of the length and checksum the key
    /// records (`HeldCart`).
    Cart,
}

impl std::fmt::Display for KeyRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Format => "not a MORPSK18 prover key",
            Self::Artifact => "its hash(S) is not the artifact's",
            Self::Label => "its label is not the setup's",
            Self::Digest => "its payload's checksum is not its header's",
            Self::Payload => "its payload does not decode to its end",
            Self::Cart => "a CART file is not the one it records",
        })
    }
}

/// **A prover key's integrity check** over its payload: the Fx word hash
/// ([`morps_core::fxhash::FxHasher`]) in four lanes, word `i` of each
/// 32-byte block into lane `i`, the lanes' hashes then the tail into one,
/// little-endian. Integrity, not authenticity: it catches a corrupted file,
/// which is all a prover key needs (`docs/setup-phase.md` §3.6);
/// four lanes run four multiplies at once.
pub fn checksum(payload: &[u8]) -> [u8; 8] {
    use std::hash::Hasher;
    let (blocks, tail) = payload.as_chunks::<32>();
    let mut lanes = [morps_core::fxhash::FxHasher::default(); 4];
    for b in blocks {
        for (lane, w) in lanes.iter_mut().zip_eq(b.as_chunks::<8>().0) {
            lane.write_u64(u64::from_le_bytes(*w));
        }
    }
    let mut h = morps_core::fxhash::FxHasher::default();
    lanes.iter().for_each(|l| h.write_u64(l.finish()));
    h.write(tail);
    h.finish().to_le_bytes()
}

/// The name of the prover key of `(hash, label)`: `{hash(S)}.{SHA3-256(label)}.morpsk`.
pub fn name(hash: &[u8; 32], label: &[u8]) -> String {
    format!("{}.{}.{EXT}", hex(hash), hex(&morps_hash::sha3_256(label)))
}

/// **The prover key of `(hash, label)`** (`docs/setup-phase.md` §3.6): the
/// children's `verifier` and the `level` shape ([`objects`]), in the order
/// [`Payload`] decodes them.
pub(crate) fn encode(hash: &[u8; 32], label: &[u8], p: Writer) -> Vec<u8> {
    let p = p.into_vec();
    let mut w = Writer::with_capacity(p.len() + 52 + label.len());
    w.bytes(MAGIC);
    w.bytes(hash);
    label.len().put(&mut w);
    w.bytes(label);
    w.bytes(&checksum(&p));
    w.bytes(&p);
    w.into_vec()
}

/// **A CART file as a prover key records it**: its name (its SHA3-256, as
/// the key directory names it), length and [`checksum`], and its matrices'
/// content hashes, which a key's setup takes as given
/// (`super::cache::held_store`).
pub(crate) struct HeldCart {
    pub name: String,
    pub len: usize,
    pub sum: [u8; 8],
    pub hashes: Vec<[u8; 32]>,
}

codec!(HeldCart { name, len, sum, hashes });

/// **A prover key's derived objects**, the head of its payload ([`encode`]):
/// the CART files it vouches for (`carts`), the children's `verifier`,
/// the `aux` cells before `D` and the children's deferred vectors,
/// configuration (`files`') and `schedule` ([`super::cache::Held`]).
pub(crate) fn objects(carts: &[HeldCart], aux: usize, files: &super::honest::ChildFiles, schedule: &[u8]) -> Writer {
    let mut p = Writer::default();
    put_list(carts, &mut p);
    aux.put(&mut p);
    put_list(&files.file, &mut p);
    files.cfg.put(&mut p);
    put_list(schedule, &mut p);
    p
}

/// **The prover key of `label` in `carts`, and the `hash(S)` it names**, as
/// a trusting setup reads it (`docs/setup-phase.md` §3.2): the one file
/// [`name`]d by some `hash(S)` and `label`, its header read, its checksum
/// not computed, its payload not decoded ([`Payload`],
/// `docs/setup-phase.md` §3.9). `hash(S)` is taken from the key, not
/// computed.
///
/// # Errors
///
/// [`LoadError::Missing`] without one, and [`LoadError::ProverKey`] for a
/// header of another format or name.
pub(crate) fn read<'a>(carts: &'a Files, label: &[u8]) -> Result<([u8; 32], Payload<'a>), LoadError> {
    let tail = format!(".{}.{EXT}", hex(&morps_hash::sha3_256(label)));
    let (name, file) = carts.0.iter().find(|(n, _)| n.ends_with(&tail)).ok_or_else(|| LoadError::Missing(format!("the prover key of label {}", hex(label))))?;
    let hash: [u8; 32] =
        name.strip_suffix(&tail).and_then(morps_field::hex::decode).and_then(|h| h.try_into().ok()).ok_or(LoadError::ProverKey(KeyRefusal::Format))?;
    payload(file, &hash, label).map(|(p, _)| (hash, Payload(Reader::new(p)))).map_err(LoadError::ProverKey)
}

/// **The prover key of `hash(S)` under `label`**, which `carts` must hold,
/// as a validating setup reads it (`docs/setup-phase.md` §3.1): [`read`]'s
/// header, and its payload's checksum checked against the header's.
///
/// # Errors
///
/// [`LoadError::Missing`] without one, and [`LoadError::ProverKey`] for
/// each [`KeyRefusal`] but [`KeyRefusal::Payload`], which decoding the
/// payload finds.
pub(crate) fn read_checked<'a>(carts: &'a Files, hash: &[u8; 32], label: &[u8]) -> Result<Payload<'a>, LoadError> {
    let (payload, digest) = named(carts, hash, label)?;
    if checksum(payload) != digest {
        return Err(LoadError::ProverKey(KeyRefusal::Digest));
    }
    Ok(Payload(Reader::new(payload)))
}

/// **The prover key of `hash(S)` under `label`**, which `carts` must hold,
/// as a trusting setup of a role of a family reads it
/// (`docs/family-setup.md` §5.1): [`read_checked`]'s, its checksum not
/// computed.
///
/// # Errors
///
/// As [`read_checked`], but [`KeyRefusal::Digest`].
pub(crate) fn read_at<'a>(carts: &'a Files, hash: &[u8; 32], label: &[u8]) -> Result<Payload<'a>, LoadError> {
    named(carts, hash, label).map(|(p, _)| Payload(Reader::new(p)))
}

/// The key [`name`]d by `hash` and `label` in `carts`: [`payload`]'s.
fn named<'a>(carts: &'a Files, hash: &[u8; 32], label: &[u8]) -> Result<(&'a [u8], [u8; 8]), LoadError> {
    let name = name(hash, label);
    let file = carts.0.get(&name).ok_or(LoadError::Missing(name))?;
    payload(file, hash, label).map_err(LoadError::ProverKey)
}

/// [`read`]'s header, over one file's bytes: the payload and the checksum
/// the header states.
fn payload<'a>(file: &'a [u8], hash: &[u8; 32], label: &[u8]) -> Result<(&'a [u8], [u8; 8]), KeyRefusal> {
    let mut r = Reader::new(file);
    if r.take(8) != Some(MAGIC) {
        return Err(KeyRefusal::Format);
    }
    if r.array::<32>().ok_or(KeyRefusal::Format)? != *hash {
        return Err(KeyRefusal::Artifact);
    }
    let len = r.u32().ok_or(KeyRefusal::Format)?;
    if r.take(len as usize).ok_or(KeyRefusal::Format)? != label {
        return Err(KeyRefusal::Label);
    }
    let digest = r.array::<8>().ok_or(KeyRefusal::Format)?;
    let payload = r.take(r.left()).ok_or(KeyRefusal::Format)?;
    Ok((payload, digest))
}

/// **A prover key's payload** ([`read`], [`read_checked`]), decoded in
/// [`encode`]'s order.
#[derive(Clone)]
pub(crate) struct Payload<'a>(Reader<'a>);

impl<'a> Payload<'a> {
    /// The next object, in [`encode`]'s order.
    ///
    /// # Errors
    ///
    /// [`KeyRefusal::Payload`].
    pub(crate) fn next<T: Codec>(&mut self) -> Result<T, LoadError> {
        T::get(&mut self.0).ok_or(LoadError::ProverKey(KeyRefusal::Payload))
    }

    /// The payload's end: nothing follows its objects.
    ///
    /// # Errors
    ///
    /// [`KeyRefusal::Payload`].
    pub(crate) fn end(self) -> Result<(), LoadError> {
        if self.0.left() == 0 { Ok(()) } else { Err(LoadError::ProverKey(KeyRefusal::Payload)) }
    }
}

// ------------------------------------------------------------- the codec

/// **A value a prover key holds**, in the payload's form
/// (`docs/setup-phase.md` §3.6). A read past the end, or of a value no
/// writer writes, is `None`.
pub(crate) trait Codec: Sized {
    /// Append `self`.
    fn put(&self, w: &mut Writer);
    /// The next value.
    fn get(r: &mut Reader<'_>) -> Option<Self>;
    /// The next `n` values: [`Self::get`] `n` times, or one copy for a
    /// fixed-width word.
    fn get_n(r: &mut Reader<'_>, n: usize) -> Option<Vec<Self>> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(Self::get(r)?);
        }
        Some(v)
    }
}

/// **[`Codec`] field by field**: a struct's named fields in the order given,
/// any after `skip` left out and read back as their default, then made by
/// the function after `then`, if any; or an enum's variants, each its tag
/// byte then its fields.
macro_rules! codec {
    ($t:ty { $($f:tt),* $(,)? } $(skip { $($d:ident),* })? $(then $post:path)?) => {
        impl $crate::recursion::prover_key::Codec for $t {
            fn put(&self, w: &mut morps_core::bytes::Writer) {
                $( $crate::recursion::prover_key::Codec::put(&self.$f, w); )*
            }
            fn get(r: &mut morps_core::bytes::Reader<'_>) -> Option<Self> {
                let read = Self { $( $f: $crate::recursion::prover_key::Codec::get(r)?, )* $($( $d: Default::default(), )*)? };
                $( let read = $post(read); )?
                Some(read)
            }
        }
    };
    (enum $t:ty { $($tag:literal $v:ident $(( $($a:ident),* ))? $({ $($n:ident),* })?),* $(,)? }) => {
        impl $crate::recursion::prover_key::Codec for $t {
            fn put(&self, w: &mut morps_core::bytes::Writer) {
                match self {
                    $( Self::$v $(( $($a),* ))? $({ $($n),* })? => {
                        w.u8($tag);
                        $($( $crate::recursion::prover_key::Codec::put($a, w); )*)?
                        $($( $crate::recursion::prover_key::Codec::put($n, w); )*)?
                    } )*
                }
            }
            fn get(r: &mut morps_core::bytes::Reader<'_>) -> Option<Self> {
                Some(match r.u8()? {
                    $( $tag => Self::$v $(( $( { let _ = stringify!($a); $crate::recursion::prover_key::Codec::get(r)? } ),* ))?
                        $({ $( $n: $crate::recursion::prover_key::Codec::get(r)? ),* })?, )*
                    _ => return None,
                })
            }
        }
    };
}
pub(crate) use codec;

/// A byte, a `u32` and an `F128` as the writer writes them: little-endian
/// words of `$n` bytes, a list of them read in one pass.
macro_rules! word {
    ($($t:ty: $f:ident, $n:literal, $of:expr),*) => {$(
        impl Codec for $t {
            fn put(&self, w: &mut Writer) {
                w.$f(*self);
            }
            fn get(r: &mut Reader<'_>) -> Option<Self> {
                r.$f()
            }
            fn get_n(r: &mut Reader<'_>, n: usize) -> Option<Vec<Self>> {
                Some(r.take(n.checked_mul($n)?)?.as_chunks::<$n>().0.iter().map($of).collect())
            }
        }
    )*};
}
word!(u8: u8, 1, |b: &[u8; 1]| b[0], u32: u32, 4, |b: &[u8; 4]| u32::from_le_bytes(*b), F128: f128, 16, |b: &[u8; 16]| F128::from_le_bytes(*b));

impl Codec for u64 {
    fn put(&self, w: &mut Writer) {
        w.bytes(&self.to_le_bytes());
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        r.array::<8>().map(u64::from_le_bytes)
    }
    fn get_n(r: &mut Reader<'_>, n: usize) -> Option<Vec<Self>> {
        Some(r.take(n.checked_mul(8)?)?.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect())
    }
}

/// Its words and length, a word count or a bit past the length refused.
impl Codec for morps_core::bits::Bits {
    fn put(&self, w: &mut Writer) {
        self.words().to_vec().put(w);
        self.len().put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let (words, len): (Vec<u64>, usize) = (Vec::get(r)?, usize::get(r)?);
        let tail = words.last().is_none_or(|&w| len % 64 == 0 || w >> (len % 64) == 0);
        (words.len() == len.div_ceil(64) && tail).then(|| Self::from_words(words, len))
    }
}

/// A deferred vector's parts: its column and rows are built on first read.
impl Codec for morps_iop::keccak::region::fixed::FixedVector {
    fn put(&self, w: &mut Writer) {
        self.name.put(w);
        self.lg.put(w);
        self.shape.put(w);
        self.digest.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        Some(Self::of_parts(String::get(r)?, usize::get(r)?, Codec::get(r)?, Codec::get(r)?))
    }
}

impl Codec for bool {
    fn put(&self, w: &mut Writer) {
        w.u8(u8::from(*self));
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        r.u8().filter(|&b| b < 2).map(|b| b == 1)
    }
}

/// As a `u32`.
impl Codec for usize {
    fn put(&self, w: &mut Writer) {
        w.u32(u32::try_from(*self).expect("a prover key's counts and indices fit a u32"));
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        r.u32().map(|v| v as usize)
    }
}

impl<T: Codec, const N: usize> Codec for [T; N] {
    fn put(&self, w: &mut Writer) {
        self.iter().for_each(|x| x.put(w));
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        (0..N).map(|_| T::get(r)).collect::<Option<Vec<T>>>()?.try_into().ok()
    }
}

impl<A: Codec, B: Codec> Codec for (A, B) {
    fn put(&self, w: &mut Writer) {
        self.0.put(w);
        self.1.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        Some((A::get(r)?, B::get(r)?))
    }
}

impl<T: Codec> Codec for Option<T> {
    fn put(&self, w: &mut Writer) {
        self.is_some().put(w);
        if let Some(x) = self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        if bool::get(r)? { T::get(r).map(Some) } else { Some(None) }
    }
}

/// A list: its length, then its items.
fn put_list<T: Codec>(items: &[T], w: &mut Writer) {
    items.len().put(w);
    items.iter().for_each(|x| x.put(w));
}

/// A list ([`put_list`]). Every item is at least a byte, so a length past
/// the bytes left is refused before anything is allocated.
impl<T: Codec> Codec for Vec<T> {
    fn put(&self, w: &mut Writer) {
        put_list(self, w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let n = usize::get(r).filter(|&n| n <= r.left())?;
        T::get_n(r, n)
    }
}

impl<T: Codec> Codec for Box<[T]> {
    fn put(&self, w: &mut Writer) {
        put_list(self, w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        Vec::get(r).map(Vec::into_boxed_slice)
    }
}

/// As a list.
impl<T: Codec> Codec for std::sync::Arc<[T]> {
    fn put(&self, w: &mut Writer) {
        put_list(self, w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        Vec::get(r).map(Self::from)
    }
}

impl Codec for String {
    fn put(&self, w: &mut Writer) {
        put_list(self.as_bytes(), w);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        String::from_utf8(Vec::get(r)?).ok()
    }
}

codec!(DeferredCall { id, param, digest });
codec!(morps_iop::keccak::region::fixed::VectorShape { window, instances, rows });
codec!(morps_core::claim::ProofConfig { digests, dims, placed, children });
codec!(enum morps_core::claim::Placed { 0 Master, 1 Own(r, c) });
