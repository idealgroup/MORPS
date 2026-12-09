//! **The opening's path tiles, and the one matrix file left beside them.**
//!
//! The steering zerocheck runs on packed elements, and its claims are
//! packed-point claims on the hash tables' tiles
//! (`steering_claims_the_path_tiles_at_its_own_point` below): `Aᴴ`, `Bᴴ`
//! are `Path.Preimages.Left/Right`, and `H` splits into the
//! `Path.Children` tile and the leaf digests at level 0, the leaf-end
//! weld. An opening emits no path file; `keccak.m` is the file this
//! test pins, as the interface a tape names by content hash.

use crate::scratch::Scratch;
use morps_cart::{AlignedBytes, Artifact};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::cs::Pcs as _;
use morps_core::cs::lift_batch;
use morps_core::cs::{Constraint, LinearClaim};
use morps_core::mle::eval_mle;
use morps_core::sym::{Native, Plain};
use morps_field::hex::encode as hex;
use morps_field::testing::SplitMix;
use morps_hash::SALT_BYTES;
use morps_hash::domain;
use morps_hash::hash_node;
use morps_iop::keccak::cart::{KECCAK_M, KECCAK_M_HASH, MerkleDims, keccak_m_artifact};
use morps_iop::keccak::classes::{LEAVES, NODE_ABSORBED, PATH_NODES, TRANSCRIPT};
use morps_iop::keccak::region::bind;
use morps_iop::keccak::region::fixtures::{DUPLEX_OPENING, duplex, duplex_layout_of};
use morps_iop::keccak::region::layout::{HashLayout, Side, TileId, piece_eval, piece_table};
use morps_iop::keccak::region::opening::OpeningCommitment;
use morps_iop::keccak::region::select::{prove_select, run_select};
use morps_iop::keccak::region::tables::{ClaimSet, HashTables};
use morps_iop::keccak::sponge::{Absorbed, HashClass, Salt, witness_states};
use morps_iop::lookup_encode::steering::{self, SteeringTables};
use morps_pcs::{ZkPcs, ZkShape};

/// Every matrix in a file, by name, in file order.
fn contents(bytes: &[u8]) -> Vec<(String, String)> {
    let aligned = AlignedBytes::from_slice(bytes);
    let a = Artifact::parse(&aligned).expect("the emitted file must parse");
    (0..a.matrices.len() as u32)
        .map(|id| {
            let m = a.matrix(id).expect("validated");
            (m.name().unwrap_or("(unnamed)").to_string(), hex(&m.content_hash()))
        })
        .collect()
}

// -------------------------------------------- the tiles are the steering's

/// Levels, queries and padded widths of the honest witness below: three
/// real levels in a four-level cube, so the level shift has a genuine
/// middle, a leaf end and a padded level; three queries in four.
const LEVELS: usize = 3;
const QUERIES: usize = 3;
const LG_L: usize = 2;
const LG_Q: usize = 2;
const W: usize = 256;

/// A layout whose `PATH_NODES` class holds `LEVELS · QUERIES` nodes,
/// placed densely (`path_levels·q + d`), beside the small fixture's
/// other classes and the duplex fixture's transcript.
fn path_layout() -> HashLayout {
    let classes = [
        HashClass { hashes: LEVELS * QUERIES, payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: QUERIES, payload_len: 17 * 16, tag: domain::MERKLE_LEAF, salt: Salt::Unsalted },
    ];
    let dims = MerkleDims { log_bits: 8, log_levels: LG_L as u32, log_queries: LG_Q as u32, cap_depth: 0, path_levels: LEVELS as u32, queries: QUERIES as u32 };
    // The hand-written leaf is seventeen 16-byte symbols.
    duplex_layout_of(&OpeningCommitment { classes, dims }, &DUPLEX_OPENING)
}

fn bits_of(d: &[u8; 32]) -> Vec<F128> {
    (0..W).map(|t| if (d[t / 8] >> (t % 8)) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect()
}

/// A tile's local bit vector as a dense `F128` table.
fn tile(t: &HashTables, region: TileId) -> Vec<F128> {
    let local = t.layout.local_bits(region).expect("a Path tile is expressible");
    let bits = t.bits(region).expect("bits");
    (0..1usize << local).map(|i| if bits.get(i) { F128::ONE } else { F128::ZERO }).collect()
}

/// The packed steering's element axis: two 128-bit elements per digest.
const LG_E: usize = 1;

/// Whether a prover's run over `st` fails to convince the verifier; the
/// prover runs in a dishonest scope (its zerocheck sum is not zero).
fn steering_rejects(st: &SteeringTables) -> bool {
    let mut p = Prover::new(b"path-bad", Plain);
    let _ = morps_core::honesty::dishonest(|| steering::prove(&mut p, st, LG_E, LG_L, LG_Q));
    steering::run_steering(&mut Verifier::new(b"path-bad", Native, morps_core::wire::ProofReader::new(p.log())), LG_E, LG_L, LG_Q).err()
        == Some(morps_core::VerifyError::Reject { at: "steering", index: 0 })
}

/// **The steering claims the Path tiles at its own terminal point.**
///
/// An honest Merkle witness — per query a leaf digest and a path index;
/// node `(d, q)` hashes the child (the leaf at `d = 0`, node
/// `(d − 1, q)`'s digest above) into the half the index bit selects,
/// beside a random sibling — is laid into the hash tables at the dense
/// placement. Then:
///
/// * the four Path tiles are local `(bit: 8, level: 2, query: 2)`, the
///   steering's order, and as bit tables `Aᴴ`, `Bᴴ` **are** the
///   `Path.Preimages` tiles and `H` **is** `Path.Children` plus the leaf
///   rows on level 0 (not `Path.Hashes`, which is the same digests one
///   level early);
/// * the steering's packed tables are the tiles' packed values
///   (`HashTables::packed`), two elements per digest, and the leaf
///   table is the leaf digests, packed the same way;
/// * the packed steering runs `1 + 2 + 2` rounds, verifies natively,
///   and every packed-point claim it emits is the tile's own
///   claim at that point, value for value — the leaf claim included,
///   against the leaf digests' bit table (the leaf-end weld; its tile
///   is not in this layout);
/// * the `Path.Children` claim goes through the selector like any other
///   tile's: bound, batched, and landed on a claim the tables satisfy;
/// * a moved leaf digest and a flipped selector bit are rejected by the
///   steering; a changed sibling passes the steering (it is in no
///   constraint) and is caught by its `Path.Preimages` claim.
///
/// Three real queries of four and three real levels of four: padding on
/// both axes, with no correction.
#[test]
fn steering_claims_the_path_tiles_at_its_own_point() {
    let h = path_layout();
    let (lv_pad, q_pad) = (1usize << LG_L, 1usize << LG_Q);
    let pos = |b: usize, d: usize, q: usize| b + W * (d + lv_pad * q);
    let mut rng = SplitMix(0x9A7_C4A7);
    let mut digest = || {
        let mut x = [0u8; 32];
        x.iter_mut().for_each(|v| *v = rng.word() as u8);
        x
    };

    // The honest witness, node (d, q) at hash `LEVELS·q + d`. The path
    // indices take both halves at every level across the queries.
    let leaves: Vec<[u8; 32]> = (0..QUERIES).map(|_| digest()).collect();
    let index = [0b101usize, 0b010, 0b110];
    let mut nodes = vec![([0u8; 32], [0u8; 32]); LEVELS * QUERIES];
    let mut outs = vec![[0u8; 32]; LEVELS * QUERIES];
    for q in 0..QUERIES {
        for d in 0..LEVELS {
            let child = if d == 0 { leaves[q] } else { outs[LEVELS * q + d - 1] };
            let sib = digest();
            let pair = if (index[q] >> d) & 1 == 0 { (child, sib) } else { (sib, child) };
            nodes[LEVELS * q + d] = pair;
            outs[LEVELS * q + d] = hash_node(&pair.0, &pair.1);
        }
    }
    let absorbed: Vec<Vec<Absorbed>> = h
        .lay
        .classes
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            (0..c.real)
                .map(|i| {
                    let body =
                        if ci == PATH_NODES { [nodes[i].0, nodes[i].1].concat() } else { (0..c.payload_len).map(|k| (i * 131 + k * 7 + ci) as u8).collect() };
                    Absorbed::payload(c.tag, body)
                })
                .collect()
        })
        .collect();
    let d = duplex();
    let mut absorbed = absorbed;
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    let (states, _) = witness_states(&h.lay, &absorbed);
    let t = HashTables::new(h.into(), morps_iop::keccak::witness::Permuted::new(&states));

    // The steering's tables as bits, its own layout, from the same
    // witness: `(left, right, child)` per (bit, level, query), the leaf
    // rows on level 0, and the leaf digests per (bit, query).
    let n = W * lv_pad * q_pad;
    let mut sel = vec![F128::ZERO; lv_pad * q_pad];
    let (mut left_bits, mut right_bits, mut child_bits) = (vec![F128::ZERO; n], vec![F128::ZERO; n], vec![F128::ZERO; n]);
    let mut leaf_rows = vec![F128::ZERO; n];
    let mut leaf_bits = vec![F128::ZERO; W * q_pad];
    for q in 0..QUERIES {
        leaf_bits[W * q..W * (q + 1)].copy_from_slice(&bits_of(&leaves[q]));
        for d in 0..LEVELS {
            sel[d + lv_pad * q] = F128::from_u128(((index[q] >> d) & 1) as u128);
            let (l, r) = nodes[LEVELS * q + d];
            let child = if d == 0 { leaves[q] } else { outs[LEVELS * q + d - 1] };
            let (l, r, c) = (bits_of(&l), bits_of(&r), bits_of(&child));
            for b in 0..W {
                left_bits[pos(b, d, q)] = l[b];
                right_bits[pos(b, d, q)] = r[b];
                child_bits[pos(b, d, q)] = c[b];
                if d == 0 {
                    leaf_rows[pos(b, d, q)] = c[b];
                }
            }
        }
    }
    for i in 0..n {
        let s = sel[i / W];
        let (a, b) = (left_bits[i], right_bits[i]);
        assert_eq!(a + s * (a + b) + child_bits[i], F128::ZERO, "the witness is honest at {i}");
    }

    // The tiles' local coordinates are the steering's.
    for region in
        [t.layout.groups[0].reads.node_digest, t.layout.groups[0].reads.node_child, t.layout.groups[0].reads.node_left, t.layout.groups[0].reads.node_right]
    {
        assert_eq!(t.layout.local_bits(region).unwrap(), 8 + LG_L + LG_Q, "{}", t.layout.spec(region).name);
    }
    let (left, right, hashes, children) = (
        tile(&t, t.layout.groups[0].reads.node_left),
        tile(&t, t.layout.groups[0].reads.node_right),
        tile(&t, t.layout.groups[0].reads.node_digest),
        tile(&t, t.layout.groups[0].reads.node_child),
    );
    assert_eq!(left, left_bits, "Aᴴ is Path.Preimages.Left");
    assert_eq!(right, right_bits, "Bᴴ is Path.Preimages.Right");
    for q in 0..QUERIES {
        for d in 0..LEVELS {
            let want = bits_of(&outs[LEVELS * q + d]);
            let got = &hashes[pos(0, d, q)..pos(0, d, q) + W];
            assert_eq!(got, &want[..], "Path.Hashes is node ({d}, {q})'s digest");
        }
    }

    // `H` is Path.Children plus the leaf on level 0, as tables.
    let sum: Vec<F128> = children.iter().zip(&leaf_rows).map(|(x, y)| *x + *y).collect();
    assert_eq!(sum, child_bits, "H = Path.Children + the leaf on level 0");
    assert_ne!(hashes, child_bits, "H is not Path.Hashes itself");
    for q in 0..QUERIES {
        let row = &children[pos(0, 0, q)..pos(0, 0, q) + W];
        assert!(row.iter().all(|v| *v == F128::ZERO), "level 0 is outside Path.Children");
    }

    // The packed tables: the tiles' own packed values, two elements per
    // digest, and the leaf digests packed the same way. The padded query
    // and the padded level read zero in all of them.
    let st = SteeringTables {
        sel,
        parent_left: steering::pack_bits(&left_bits),
        parent_right: steering::pack_bits(&right_bits),
        leaf: steering::pack_bits(&leaf_bits),
        children: steering::pack_bits(&children),
    };
    // `HashTables::packed` lists a tile's real cells only, element
    // fastest, then level, then query.
    let e = 1usize << LG_E;
    let real = |tab: &[F128], levels: std::ops::Range<usize>| -> Vec<F128> {
        (0..QUERIES).flat_map(|q| levels.clone().map(move |dl| (dl, q))).flat_map(|(dl, q)| tab[e * (dl + lv_pad * q)..][..e].to_vec()).collect()
    };
    assert_eq!(real(&st.parent_left, 0..LEVELS), t.packed(t.layout.groups[0].reads.node_left).unwrap());
    assert_eq!(real(&st.parent_right, 0..LEVELS), t.packed(t.layout.groups[0].reads.node_right).unwrap());
    assert_eq!(real(&st.children, 1..LEVELS), t.packed(t.layout.groups[0].reads.node_child).unwrap());
    assert_eq!(st.child(), steering::pack_bits(&child_bits), "the packed H is Children + the leaf on level 0");
    for q in 0..q_pad {
        for dl in 0..lv_pad {
            if q < QUERIES && dl < LEVELS {
                continue;
            }
            let at = e * (dl + lv_pad * q);
            for tab in [&st.parent_left, &st.parent_right, &st.children] {
                assert!(tab[at..at + e].iter().all(|v| v.is_zero()), "padding reads zero at ({dl}, {q})");
            }
        }
    }
    assert!(st.leaf[e * QUERIES..].iter().all(|v| v.is_zero()), "the padded query's leaf reads zero");

    // At the steering's own terminal point: prove, verify, and read
    // every claim off the tiles as it stands.
    let mut pch = Prover::new(b"path-tiles", Plain);
    let (claims, sent) = morps_core::testing::tamper::record(|| steering::prove(&mut pch, &st, LG_E, LG_L, LG_Q));
    let tail = <morps_core::channel::RoundPair as morps_core::channel::Message>::TAG;
    assert_eq!(sent.locator().count(tail), LG_E + LG_L + LG_Q, "one round per packed variable");
    let mut vch = Verifier::new(b"path-tiles", Native, morps_core::wire::ProofReader::new(pch.log()));
    let verified = steering::run_steering(&mut vch, LG_E, LG_L, LG_Q).expect("honest proof verifies");
    assert_eq!(verified.parent_left.point, claims.parent_left.point);
    assert_eq!(verified.children.eval, claims.children.eval, "the verifier lands on the same claims");
    assert_eq!(verified.leaf.eval, claims.leaf.eval);

    let pt = &claims.parent_left.point;
    assert_eq!(pt.len(), 8 + LG_L + LG_Q, "a Path tile's local point");
    assert_eq!(pt, &claims.parent_right.point);
    assert_eq!(pt, &claims.children.point);
    let at = |region| t.claim(region, pt).expect("claim").value;
    assert_eq!(at(t.layout.groups[0].reads.node_left), claims.parent_left.eval, "Aᴴ claimed on its tile");
    assert_eq!(at(t.layout.groups[0].reads.node_right), claims.parent_right.eval, "Bᴴ claimed on its tile");
    assert_eq!(at(t.layout.groups[0].reads.node_child), claims.children.eval, "Children claimed on its tile");
    assert_eq!(&claims.sel.point[..], &pt[8..], "the selector at the (level, query) coordinates");
    assert_eq!(claims.sel.eval, eval_mle(&st.sel, &claims.sel.point));

    // The leaf claim is the leaf digests' bit MLE at `β ‖ r_e ‖ r_q` —
    // the claim a leaf-digest tile over (bit: 8, query) will take.
    assert_eq!(claims.leaf.point.len(), 8 + LG_Q);
    assert_eq!(&claims.leaf.point[..8], &pt[..8]);
    assert_eq!(&claims.leaf.point[8..], &pt[8 + LG_L..]);
    assert_eq!(eval_mle(&leaf_bits, &claims.leaf.point), claims.leaf.eval, "the leaf claim");
    // And the two parts are H: the bit table of `H` at the point is
    // Children's claim plus eq(0, r_d) times the leaf's.
    let z = pt[8..8 + LG_L].iter().fold(F128::ONE, |a, r| a * (F128::ONE + *r));
    assert_eq!(eval_mle(&child_bits, pt), claims.children.eval + z * claims.leaf.eval, "H = Children + eq(0, r_d)·Leaf");
    assert_eq!(eval_mle(&leaf_rows, pt), z * claims.leaf.eval, "the leaf rows are the leaf on level 0");

    // Tampering: a leaf digest moved to another query, and a selector
    // bit flipped, are the steering's to reject.
    let mut bad = st.clone();
    bad.leaf.swap(0, e);
    bad.leaf.swap(1, e + 1);
    assert!(steering_rejects(&bad), "a moved leaf digest");
    let mut bad = st.clone();
    bad.sel[1 + lv_pad * 2] += F128::ONE;
    assert!(steering_rejects(&bad), "a flipped selector bit");
    // A changed sibling half is in no constraint: the steering accepts,
    // and the Path.Preimages claim it emits is false of the tile.
    let mut bad = st.clone();
    let (dl, q) = (1usize, 0usize);
    let sib = if (index[q] >> dl) & 1 == 0 { &mut bad.parent_right } else { &mut bad.parent_left };
    sib[e * (dl + lv_pad * q)] += F128::ONE;
    assert!(!steering_rejects(&bad), "the steering does not read the sibling");
    let bclaims = steering::prove(&mut Prover::new(b"path-sib", Plain), &bad, LG_E, LG_L, LG_Q);
    let region = if (index[q] >> dl) & 1 == 0 { t.layout.groups[0].reads.node_right } else { t.layout.groups[0].reads.node_left };
    let claimed = if region == t.layout.groups[0].reads.node_right { &bclaims.parent_right } else { &bclaims.parent_left };
    assert_ne!(t.claim(region, &claimed.point).unwrap().value, claimed.eval, "the tile claim catches the sibling");

    // The tile's claim is its weight on the flat `Hashes` table — the
    // lifted piece's pair, which `piece_eval` extends.
    let lift = t.layout.lift(t.layout.groups[0].reads.node_child).unwrap();
    assert_eq!(lift, 1 << 8, "one level of the local packing");
    let pieces = t.layout.pieces(t.layout.groups[0].reads.node_child).unwrap();
    let mut weight = vec![F128::ZERO; 1usize << t.layout.bits];
    for p in &pieces {
        for (o, v) in weight.iter_mut().zip(piece_table(p, lift, pt)) {
            *o += v;
        }
    }
    let hashes_flat = t.side_dense(Side::Hashes);
    let on_table = weight.iter().enumerate().fold(F128::ZERO, |a, (i, w)| if (hashes_flat[i >> 6] >> (i & 63)) & 1 == 1 { a + *w } else { a });
    assert_eq!(on_table, claims.children.eval, "the tile's weight carries the Children claim");
    let r = SplitMix(0x5E1F).point(t.layout.bits);
    let closed = pieces.iter().fold(F128::ZERO, |a, p| a + piece_eval(p, lift, pt, &r));
    assert_eq!(closed, eval_mle(&weight, &r), "piece_eval is the weight's extension");

    // And the selector discharges it: the steering's Children claim,
    // bound and batched on the `Hashes` side, lands on a claim the
    // tables satisfy.
    let mut set = ClaimSet::new(Side::Hashes);
    let mut claim = t.claim(t.layout.groups[0].reads.node_child, pt).expect("claim");
    claim.value = claims.children.eval;
    set.push(&t.layout, claim).expect("the steering's point is the tile's");
    let mut p = Prover::new(b"path-children", Plain);
    bind::bind_set(&mut p, &set);
    let red = prove_select(&mut p, &t, &set, &[]);
    let mut v = Verifier::new(b"path-children", Native, morps_core::wire::ProofReader::new(p.log()));
    let read = bind::read_values(&mut v, 1).expect("the claim replays");
    let vset = bind::read_set(&v, &set, &read);
    let redv = run_select(&mut v, &t.layout, &vset, &[]).expect("select verifies").read_out();
    assert_eq!(red, redv, "both sides land on one claim");
    redv.check(&t).expect("the steering's Children claim is true of the tables");
}

// ------------------------------------------------- a hiding child's tree

/// **A hiding child's tree is sized off its own shape.** The path
/// dimensions read a hiding shape as they read a plain one — the salt
/// rides a leaf's side channel, so it adds no level and no node — and
/// they are the tree a live hiding commitment opens: the backend's cap
/// rule, a path of `path_levels` siblings per distinct queried column,
/// and a cap of `2^cap_depth` digests. The layout built from the shape
/// sizes the Path tiles from the same numbers and records the salt.
#[test]
fn the_path_dimensions_read_a_hiding_shape() {
    // Big enough that the path has levels above the leaf's.
    const M: usize = 20;
    let shape = ZkShape::ligero(M, 5, 4, 4, 100.0).expect("a hiding shape");
    let pcs = ZkPcs::build(&shape.pcs_shape()).expect("the shape builds");
    let layout = pcs.layout();
    assert_eq!(layout.salt_bytes, SALT_BYTES, "the shape is hiding");

    let d = morps_snark::recursion::case::opening_commitment(&pcs).dims;
    assert_eq!(d.queries as usize, pcs.n_queries(), "the soundness schedule's queries");
    assert_eq!(d.cap_depth as usize, layout.cap_depth(pcs.n_queries()), "the backend's cap rule");
    assert_eq!((d.cap_depth + d.path_levels) as usize, layout.log_domain, "a tree over the codeword");
    assert!(d.path_levels >= 2, "a node above another");
    assert_eq!(1u32 << d.log_levels, (d.path_levels as usize).next_power_of_two() as u32);
    assert_eq!(1u32 << d.log_queries, (d.queries as usize).next_power_of_two() as u32);

    // A live hiding opening: its Merkle bytes are one path of
    // `path_levels` siblings per distinct column. The cap is the
    // commitment, which a level sends on its transcript.
    let mut rng = SplitMix(0x5A17);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let point: Vec<F128> = (0..M - 7).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| rng.f128()).collect();
    let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
    let value = morps_core::cs::evaluate(&pcs.grid(), &packed, &[Constraint::linear(&probe, &pcs.grid()).expect("shape")]).expect("shape")[0];
    let claim = LinearClaim { point, weights, value };
    let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(0x5A18));
    let (mut p, sampled) = morps_pcs::testing::opening_prover(&pcs, b"hiding-tree", &commitment, &pd, &batch);
    let start = p.log().len();
    let opened = pcs.open(&pd, &sampled, &batch, &[], &mut p);
    let proof = pcs.proof_of(&p.log()[start..], &opened).expect("the opening decodes");
    let (mut v, cap) = morps_pcs::testing::opening_verifier(&pcs, b"hiding-tree", Native, p.log(), &batch).expect("the cap");
    pcs.verify(&cap, &lift_batch(&batch, &v), &opened, &mut v).expect("the hiding opening verifies");
    let b = proof.breakdown();
    let distinct = b.columns / (16 + layout.leaf_symbol_bytes());
    assert!(distinct > 0 && distinct <= d.queries as usize);
    assert_eq!(commitment.len(), 1usize << d.cap_depth, "the commitment is the dimensions' cap");
    assert_eq!(b.merkle, 32 * distinct * d.path_levels as usize, "the opened tree has the dimensions' path length");

    // The layout of that child's opening: the Path tiles at the dimensions' widths,
    // the leaf class the committed rows' symbols alone, and salted.
    let h = duplex_layout_of(&morps_snark::recursion::case::opening_commitment(&pcs), &pcs.opening_dims());
    assert_eq!(h.groups[0].dims(), d);
    assert_eq!(h.lay.classes[LEAVES].salt, Salt::Salted, "the leaf class is salted");
    let (nodes, leaves) = (&h.lay.classes[PATH_NODES], &h.lay.classes[LEAVES]);
    assert_eq!(nodes.real, (d.queries * d.path_levels) as usize);
    assert_eq!(leaves.real, d.queries as usize);
    assert_eq!(leaves.payload_len, layout.leaf_symbol_bytes(), "no salt in the leaf's payload");
    for region in [h.groups[0].reads.node_digest, h.groups[0].reads.node_child, h.groups[0].reads.node_left, h.groups[0].reads.node_right] {
        assert_eq!(h.local_bits(region).unwrap(), (d.log_bits + d.log_levels + d.log_queries) as usize, "{}", h.spec(region).name);
    }
}

/// The round map the emitter writes is the one the chain's accumulation
/// names, so a store built by that example answers the chain's calls.
#[test]
fn the_emitted_round_map_is_the_one_the_chain_names() {
    assert_eq!(
        morps_cart::content_hash_of(&keccak_m_artifact().expect("emit"), KECCAK_M).expect("keccak.m is in the file"),
        KECCAK_M_HASH,
        "the emitted file's hash is the constant the chain binds"
    );
}

/// Through the filesystem, not just through memory: a decider picks
/// the file up as one written by another process.
#[test]
fn the_file_survives_the_disk_round_trip() {
    let dir = Scratch::new("merkle-matrices");
    let bytes = keccak_m_artifact().expect("emit");
    dir.put("keccak-m.cart", &bytes);
    let read = std::fs::read(dir.path("keccak-m.cart")).expect("read");
    assert_eq!(read, bytes, "the bytes are the bytes");
    assert_eq!(contents(&read), contents(&bytes), "and so are the hashes");
}
