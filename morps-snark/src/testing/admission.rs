//! **Admission's negative cases** (`docs/verifier-artifact-format.md` §3.1,
//! §11): a level's artifact edited so its query set is not the opening's,
//! or orders its squeezes before what they bind, or an expanded call reads a
//! matrix the key does not fix or counts other than its param's, each edit
//! well formed and refused by one named rule. One list, which Rust's tests run and the
//! fixtures hand to Python (`python/morpsa/run_fixtures.py`), so both
//! readers refuse the same bytes by the same name. The family cases
//! ([`family_cases`], `docs/family-key.md` §7.2) are a manifest and the
//! artifacts handed in beside it, refused by family admission.

use morps_core::channel::Tag;
use morps_core::query::Target;
use morps_core::trace::{Event, Node, Tape};

use morps_artifact::artifact::{Artifact, Rule};
use morps_artifact::mode::PadMode;

/// One edited artifact and the rule that refuses it: `L10`, `L11` or `L16`, or a
/// query-set rule of the tape part (`Q2 messages first`, `Q3 no field
/// use`, `query set`), which Rust reports as [`Rule::Tape`] naming it.
#[derive(Clone, Debug)]
pub struct Case {
    /// What the edit does.
    pub name: &'static str,
    /// The artifact's bytes.
    pub bytes: Vec<u8>,
    /// The rule's name.
    pub rule: &'static str,
}

/// Whether Rust's reader refuses `case` by its rule.
///
/// # Errors
///
/// The verdict, when it is not that refusal.
pub fn refused_by_name<M: PadMode>(case: &Case) -> Result<(), String> {
    match Artifact::<M>::decode(&case.bytes) {
        Ok(_) => Err(format!("{}: admitted, want {}", case.name, case.rule)),
        Err(e) if format!("{:?}", e.rule) == case.rule || (e.rule == Rule::Tape && e.msg.contains(&format!("{}:", case.rule))) => Ok(()),
        Err(e) => Err(format!("{}: refused as {e}, want {}", case.name, case.rule)),
    }
}

/// The tape with its `PowNonce` read moved after its last squeeze.
fn nonce_last(t: &mut Tape) {
    let mut ev = t.schedule();
    let i = ev.iter().rposition(|e| e.read().is_some_and(|(tag, _)| tag == Tag::PowNonce as u8)).unwrap();
    let e = ev.remove(i);
    let last = ev.iter().rposition(|e| *e == Event::Squeeze).unwrap();
    ev.insert(last + 1, e);
    *t = std::mem::take(t).scheduled(&ev);
}

/// **The cases**, each an edit of the honest artifact `bytes` (a level's, at
/// mode `M`).
///
/// # Panics
///
/// If `bytes` is not an admitted level artifact of the opening's shape.
pub fn cases<M: PadMode>(bytes: &[u8]) -> Vec<Case> {
    let honest = Artifact::<M>::decode(bytes).expect("the honest artifact");
    let (first, nonce) = (honest.query.queries.start, honest.tape.msgs - 1);
    let edit = |name: &'static str, rule: &'static str, f: &dyn Fn(&mut Tape)| {
        let mut art = Artifact::<M>::decode(bytes).expect("the honest artifact");
        f(&mut art.tape);
        Case { name, bytes: art.encode(), rule }
    };
    fn set(t: &mut Tape) -> &mut morps_core::query::QuerySet {
        &mut t.query_sets[0]
    }
    let mut out = vec![
        edit("the nonce after the queries", "L10", &nonce_last),
        edit("the row read after the queries", "Q2 messages first", &|t| {
            nonce_last(t);
            let Target::Code { message, .. } = &mut set(t).target;
            *message = nonce..nonce + 1;
        }),
        edit("a query challenge as a field value", "Q3 no field use", &|t| {
            let c = t.dag.push(Node::Challenge(first));
            t.outputs.push(c);
        }),
        edit("no query", "query set", &|t| set(t).queries.end = first),
        edit("a second set", "L10", &|t| {
            let s = set(t).clone();
            t.query_sets.push(s);
        }),
        edit("no set", "L10", &|t| t.query_sets.clear()),
        edit("the root off the cap", "L10", &|t| {
            let r = &mut set(t).root;
            *r = r.start + 2..r.end + 2;
        }),
        edit("the leaves salted otherwise", "L10", &|t| set(t).salted ^= true),
        edit("the fold at another challenge", "L10", &|t| set(t).point[0] += 1),
        // Dropped, the fold nonces go unchecked; added where the rounds do
        // not grind, the reads before the point challenges are no
        // `FoldNonce` reads.
        edit("the fold's grind toggled", "L10", &|t| {
            let s = set(t);
            s.fold_grind = if s.fold_grind > 0 { 0 } else { 1 };
        }),
    ];
    // L11, where both relations name pads: the second's first slot moved
    // onto the first's last.
    if let [r0, r1] = &honest.tape.relations[..]
        && let (Some(&(last, _)), Some(&(first, _))) = (r0.terms.last(), r1.terms.first())
        && r1.terms.get(1).is_none_or(|&(next, _)| last < next)
        && last != first
    {
        out.push(edit("a slot named by two relations", "L11", &|t| t.relations[1].terms[0].0 = last));
    }
    // L16, on group 0's four words after the group count: its role, arity,
    // mode and capacity.
    if let [first, ..] = &honest.groups[..] {
        let (_, _, end) = morps_core::artifact::decode_tape_as(bytes, M::MAGIC).expect("the honest tape part");
        let word = |name: &'static str, k: usize, v: u32| {
            let mut b = bytes.to_vec();
            b[end + 4 + 4 * k..end + 8 + 4 * k].copy_from_slice(&v.to_le_bytes());
            Case { name, bytes: b, rule: "L16" }
        };
        let stand_in = first.role == morps_artifact::family::RoleId::NONE;
        out.push(word("a group of no child", 1, 0));
        out.push(word("a group's mode no mode", 2, 2));
        out.push(if stand_in { word("a stand-in group with a capacity", 3, 1) } else { word("a group's role at no capacity", 3, 0) });
        out.push(if stand_in { word("a group of a role at no capacity", 0, 0) } else { word("a stand-in group with a capacity", 0, u32::MAX) });
    }
    out
}

/// **One family handed to admission and the rule that refuses it**
/// (`docs/family-key.md` §7.2): a manifest's bytes, the artifacts handed in
/// beside it, and the rule's name — `F1` or `F2` for the manifest,
/// `MissingRole` or `NotInFamily` for F4 — as
/// `morps_decider::Error::family_rule` and `python/morpsa/interp.py` name it.
#[derive(Clone, Debug)]
pub struct FamilyCase {
    /// What the edit does.
    pub name: &'static str,
    /// The manifest's bytes.
    pub manifest: Vec<u8>,
    /// The artifacts handed in.
    pub artifacts: Vec<Vec<u8>>,
    /// The rule's name.
    pub rule: &'static str,
}

/// **The family cases** over the honest artifact `bytes`, whose family of one
/// admits: its manifest cut, extended, under another magic, of no role or
/// naming the artifact twice; a role whose artifact is not handed in; an
/// artifact handed in that is no role.
pub fn family_cases(bytes: &[u8]) -> Vec<FamilyCase> {
    use morps_artifact::family::{MAGIC, Manifest};
    let hash = morps_core::artifact::hash(bytes);
    let one = Manifest::one(hash).encode();
    let raw = |hashes: &[[u8; 32]]| [&MAGIC[..], &(hashes.len() as u32).to_le_bytes(), &hashes.concat()].concat();
    let case = |name, manifest, rule| FamilyCase { name, manifest, artifacts: vec![bytes.to_vec()], rule };
    let mut magic = one.clone();
    magic[7] ^= 1;
    vec![
        case("the manifest cut short", one[..one.len() - 1].to_vec(), "F1"),
        case("a byte after the manifest", [&one[..], &[0]].concat(), "F1"),
        case("another magic", magic, "F1"),
        case("no role", raw(&[]), "F1"),
        case("one artifact at two roles", raw(&[hash, hash]), "F2"),
        case("a role whose artifact is not handed in", raw(&[hash, [7; 32]]), "MissingRole"),
        case("an artifact that is no role", raw(&[[7; 32]]), "NotInFamily"),
    ]
}

/// **The family's group cases** (`docs/family-key.md` §7.2, F5, F6, F8) of
/// an honest family `family`, each role's artifact's bytes in role order, its
/// level at role `level` (padded, of a group naming another role): the
/// level's group 0 naming a role past the family (F5) or the other mode
/// (F6), and the family's roles reversed, so the group names the level
/// itself, whose declared table does not name its own system (F8; F6 first
/// when the group's mode is not the level's).
///
/// # Panics
///
/// If `family[level]` is not a padded level with a group.
pub fn family_group_cases(family: &[Vec<u8>], level: usize) -> Vec<FamilyCase> {
    use morps_artifact::family::MAGIC;
    use morps_artifact::mode::Pads;
    let bytes = &family[level];
    let (_, _, end) = morps_core::artifact::decode_tape_as(bytes, Pads::MAGIC).expect("a padded level");
    let raw = |arts: &[Vec<u8>]| {
        let hashes: Vec<[u8; 32]> = arts.iter().map(|a| morps_core::artifact::hash(a)).collect();
        [&MAGIC[..], &(hashes.len() as u32).to_le_bytes(), &hashes.concat()].concat()
    };
    let with = |name, k: usize, v: u32, rule| {
        let mut level_bytes = bytes.clone();
        level_bytes[end + 4 + 4 * k..end + 8 + 4 * k].copy_from_slice(&v.to_le_bytes());
        let mut arts = family.to_vec();
        arts[level] = level_bytes;
        FamilyCase { name, manifest: raw(&arts), artifacts: arts, rule }
    };
    let mut reversed = family.to_vec();
    reversed.reverse();
    // Reversed, group 0 names the level itself: F8 when it is of the
    // group's mode, else F6 first.
    let own = u32::from_le_bytes(bytes[end + 12..end + 16].try_into().expect("group 0's mode")) == morps_artifact::mode::ModeTag::Pads.word();
    vec![
        with("a group naming a role past the family", 0, family.len() as u32, "F5"),
        with("a group of the other mode", 2, 1 - u32::from_le_bytes(bytes[end + 12..end + 16].try_into().expect("group 0's mode")), "F6"),
        FamilyCase { name: "the roles reversed", manifest: raw(&reversed), artifacts: reversed, rule: if own { "F8" } else { "F6" } },
    ]
}
