//! **A family** (`docs/family-key.md` §2, §3): a fixed list of artifacts by
//! role ([`RoleId`], an index), its manifest ([`Manifest`], `MORPSF01`) and
//! the family key every proof of every role is keyed with
//! ([`Manifest::key`]). A group of a level names its children's artifact by
//! role, never by hash, so mutual recursion has no hash cycle. Pure data:
//! reading a directory is the loader's.
//!
//! ```text
//! magic   8      "MORPSF01"
//! n       u32    the roles, at least 1
//! hashes  32·n   H(A_r) for r = 0 … n−1, in role order
//! ```

use morps_core::bytes::{Reader, Writer};

/// The manifest's first eight bytes.
pub const MAGIC: [u8; 8] = *b"MORPSF01";

/// A manifest's extension: stored as [`manifest_file_name`].
pub const EXT: &str = "morpsf";

/// The name a manifest is stored under: its key in lowercase hex, then
/// `.morpsf` (`docs/family-key.md` §7.2, F3).
pub fn manifest_file_name(key: &[u8; 32]) -> String {
    format!("{}.{EXT}", morps_field::hex::encode(key))
}

/// **A role**: an index into a family's manifest. [`RoleId::NONE`] is a
/// stand-in group's, whose children are no artifact's proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RoleId(pub u32);

impl RoleId {
    /// A stand-in group's role (`docs/family-key.md` §4.1).
    pub const NONE: Self = Self(u32::MAX);
}

/// **Why a manifest is refused**, by the rule of `docs/family-key.md` §2.2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FamilyError {
    /// F1: another magic, no role, or bytes that are not `32·n` after the
    /// count.
    Bytes(String),
    /// F2: one artifact at two roles.
    Twice {
        /// The first role.
        first: RoleId,
        /// The second.
        second: RoleId,
    },
}

impl FamilyError {
    /// The rule's name, as `python/morpsa/family.py` reports it.
    pub fn rule(&self) -> &'static str {
        match self {
            Self::Bytes(_) => "F1",
            Self::Twice { .. } => "F2",
        }
    }
}

impl std::fmt::Display for FamilyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(what) => write!(f, "manifest, F1: {what}"),
            Self::Twice { first, second } => write!(f, "manifest, F2: roles {} and {} are one artifact", first.0, second.0),
        }
    }
}

impl std::error::Error for FamilyError {}

/// **A family's manifest**: each role's artifact hash, in role order, at
/// least one and none twice (F1, F2).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Manifest {
    hashes: Vec<[u8; 32]>,
}

impl Manifest {
    /// The manifest of `hashes`, role `r` at position `r`.
    ///
    /// # Errors
    ///
    /// F1 for no role, F2 for a hash twice.
    pub fn new(hashes: Vec<[u8; 32]>) -> Result<Self, FamilyError> {
        if hashes.is_empty() {
            return Err(FamilyError::Bytes("no role".into()));
        }
        for (j, h) in hashes.iter().enumerate() {
            if let Some(i) = hashes[..j].iter().position(|g| g == h) {
                return Err(FamilyError::Twice { first: RoleId(i as u32), second: RoleId(j as u32) });
            }
        }
        Ok(Self { hashes })
    }

    /// The family of one role, the artifact of hash `hash`.
    pub fn one(hash: [u8; 32]) -> Self {
        Self { hashes: vec![hash] }
    }

    /// The roles' artifact hashes, in role order.
    pub fn hashes(&self) -> &[[u8; 32]] {
        &self.hashes
    }

    /// The role whose artifact hashes to `hash`, if any.
    pub fn role_of(&self, hash: &[u8; 32]) -> Option<RoleId> {
        self.hashes.iter().position(|h| h == hash).map(|r| RoleId(r as u32))
    }

    /// Role `role`'s artifact hash, if the family has it.
    pub fn artifact(&self, role: RoleId) -> Option<&[u8; 32]> {
        self.hashes.get(role.0 as usize)
    }

    /// The manifest's bytes (`MORPSF01`).
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(&MAGIC);
        w.u32(u32::try_from(self.hashes.len()).expect("a role count that fits a u32"));
        self.hashes.iter().for_each(|h| w.bytes(h));
        w.into_vec()
    }

    /// Decode a manifest.
    ///
    /// # Errors
    ///
    /// F1 for another magic, a cut, no role or bytes after the last hash;
    /// F2 for a hash twice.
    pub fn decode(bytes: &[u8]) -> Result<Self, FamilyError> {
        let mut r = Reader::new(bytes);
        if r.array::<8>() != Some(MAGIC) {
            return Err(FamilyError::Bytes("not a MORPSF01 manifest".into()));
        }
        let n = r.u32().ok_or_else(|| FamilyError::Bytes("cut inside the count".into()))? as usize;
        if r.left() != n.saturating_mul(32) {
            return Err(FamilyError::Bytes(format!("{} bytes after a count of {n}, not {}", r.left(), n.saturating_mul(32))));
        }
        Self::new((0..n).map(|_| r.array::<32>().expect("the length was checked")).collect())
    }

    /// **The family key** (`docs/family-key.md` §3.1): the fresh-sponge hash
    /// of the manifest's bytes under [`morps_hash::domain::FAMILY`], a family
    /// of one role's included.
    pub fn key(&self) -> [u8; 32] {
        let mut h = morps_hash::Framed::new(morps_hash::domain::FAMILY);
        h.absorb(&self.encode());
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use expect_test::expect;

    fn h(b: u8) -> [u8; 32] {
        [b; 32]
    }

    /// A manifest's bytes decode to it, and its key is pinned: the
    /// cross-language KAT `python/morpsa/test_kats.py`'s
    /// `test_manifest_kat` checks the same bytes and key.
    #[test]
    fn a_manifest_round_trips_and_its_key_is_pinned() {
        let m = Manifest::new(vec![h(1), h(2), h(3)]).unwrap();
        let bytes = m.encode();
        assert_eq!(bytes.len(), 12 + 3 * 32);
        assert_eq!(Manifest::decode(&bytes).unwrap(), m);
        assert_eq!((m.role_of(&h(2)), m.role_of(&h(9)), m.artifact(RoleId(2))), (Some(RoleId(1)), None, Some(&h(3))));
        expect!["449a4c2d3ad697ebaa7b1bbe9ef455b62f8f13b9ae8b7c4cb95d20ee40cffff2"].assert_eq(&morps_field::hex::encode(&m.key()));
        assert_ne!(Manifest::new(vec![h(2), h(1), h(3)]).unwrap().key(), m.key(), "the order is the family's");
    }

    /// A family of one role is keyed by its manifest, as any family is: its
    /// key is not its artifact's hash.
    #[test]
    fn a_family_of_one_is_keyed_by_its_manifest() {
        assert_ne!(Manifest::one(h(7)).key(), h(7));
        assert_eq!(Manifest::decode(&Manifest::one(h(7)).encode()).unwrap(), Manifest::one(h(7)));
    }

    /// Each refusal, by its rule.
    #[test]
    fn a_manifest_off_its_rules_is_refused() {
        let good = Manifest::new(vec![h(1), h(2)]).unwrap().encode();
        let rule = |b: &[u8]| Manifest::decode(b).unwrap_err().rule();
        let mut magic = good.clone();
        magic[7] ^= 1;
        assert_eq!(rule(&magic), "F1", "another magic");
        assert_eq!(rule(&good[..10]), "F1", "cut inside the count");
        assert_eq!(rule(&good[..good.len() - 1]), "F1", "cut inside a hash");
        assert_eq!(rule(&[&good[..], &[0]].concat()), "F1", "a byte after");
        assert_eq!(rule(&[&MAGIC[..], &0u32.to_le_bytes()].concat()), "F1", "no role");
        let mut huge = good.clone();
        huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(rule(&huge), "F1", "a count past the bytes");
        let twice = Manifest { hashes: vec![h(1), h(2), h(1)] }.encode();
        assert_eq!(Manifest::decode(&twice).unwrap_err(), FamilyError::Twice { first: RoleId(0), second: RoleId(2) });
        assert_eq!(Manifest::new(vec![]).unwrap_err().rule(), "F1");
    }
}
