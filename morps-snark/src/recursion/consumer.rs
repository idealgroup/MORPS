//! The consumers: who claims each tile, where, and with which value
//! (`docs/selector-level.md` §2).
//!
//! A consumer is the sumcheck that uses a tile. It states its claims at its
//! own point and binds their values inside its own phase, before the
//! selector pipeline runs; the pipeline binds nothing (`region::bind`'s
//! chained case). The level runs its consumers in list order
//! ([`prove_consumers`], [`check_consumers`]), gathering their claims into
//! one [`Claims`] (a [`ClaimSet`] per side) in consumer order, the order the
//! selectors batch them in. [`Consumer`] is a closed enum: [`Query`] (S6–S9),
//! [`Path`] (S10), [`ScConsumer`] (the child verifier) and [`StandIn`].
//! Real consumers may share a tile; the stand-in shares none ([`claimed`]).

use crate::recursion::sc::{self as sc_check, Joins, RowMap, ScChildren, ScClaims, ScPoint, ScShape, ScTables};
use crate::wiring::padded::{AppBlocks, AppRows, Block, Col, Plan, RestShape, Views, ViewsBits, Widths};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MatClaim;
use morps_core::error::{VerifyError, at};
use morps_core::sym::{Arith, Claim, Constants, Domain, Sinks};
use morps_field::ZipEq;
use morps_iop::lookup_encode::query::{self, QueryClaims, QueryDims, QueryInstance};
use morps_iop::lookup_encode::steering::{self, PathShape, SteeringClaims, SteeringTables};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::{Rider, RiderIn};
use morps_sumcheck::linrows::RowClaim;

use morps_core::mle::{packing_point, packing_scale};
use morps_iop::keccak::region::bind;
use morps_iop::keccak::region::layout::{GroupApp, HashLayout, Reads, Side, TileId, Walk};
use morps_iop::keccak::region::pipeline::Sets;
use morps_iop::keccak::region::tables::{ClaimSet, HashTables, RegionClaim};

// A packed-point claim pins the low `LOG_PACKING` local coordinates: the bit
// index inside one 128-bit field element (`docs/recursion.md` §1.1,
// `docs/selector-level.md` §2.1). Every packed tile's local index is cut on
// its bit axis first, with a cut extent that is a multiple of 128
// (`HashTables::packed`'s condition), so the packing point is the same seven
// coordinates on all of them; `PCS.Sel` is not packed
// (`TileSpec::bit_granular`). Such a claim reads `packing_scale(7)` times one
// entry of `HashTables::packed`.
use morps_field::LOG_PACKING;

// ------------------------------------------------------------ the type

/// One consumer of the tiles, one variant per protocol: a variant owns the
/// tiles it claims and knows where its points come from, how its values
/// reach the transcript, and what its wire holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Consumer {
    /// The stand-in: squeezed points, the table's values ([`StandIn`]).
    StandIn(StandIn),
    /// The path steering, S10, rule 1 of the plan (`crate::recursion::lower`): one
    /// `merkle.path`, five tiles at its own point ([`Path`]), at its
    /// dimensions.
    Path(PathDims),
    /// The child opening's query set, S6–S9, rules 2–4 of the plan: its
    /// lookups, its fold and the checks on them, five tiles ([`Query`]).
    Query(SetStep),
    /// The child verifiers' own consumer, one over every group: their
    /// gates, the rest shares and `ũ(ξ)`, over each group's tiles, with
    /// claims on `V`, each group's `level.system` and `R` ([`ScStep`]).
    /// Boxed: it carries the children's shapes.
    Sc(Box<ScStep>),
}

/// The stand-in consumer: it claims its tiles at points squeezed from the
/// transcript ([`StandIn::points`], in [`StandIn::tiles`]' order), then
/// sends their values as one phase of
/// [`ClaimedSum`](morps_core::channel::ClaimedSum) messages
/// ([`bind::bind_values`]). It proves only that these are the tiles'
/// evaluations at fresh random points (a tile that differs from the
/// witness is caught except with probability `(local_bits − 7)/|F|`), no
/// relation a real consumer would. The deployed proof runs none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandIn {
    /// The tiles it claims, in the order it squeezes their points and sends
    /// their values; either side, in any order.
    pub tiles: Vec<TileId>,
}

/// The path consumer: S10, the steering zerocheck
/// (`morps_iop::lookup_encode::steering`, whose header states the gate
/// `A + s·(A + B) + H = 0`), over the level's own tiles. Its tables are the
/// level's tiles packed two `F128` per digest ([`Path::tables`]), and it
/// ends in five claims ([`Path::claims`]), in this order:
///
/// | tile | point | value |
/// | --- | --- | --- |
/// | `Path.Preimages.Left` | `β ‖ r_e ‖ r_d ‖ r_q` | `D · Ã(r)` |
/// | `Path.Preimages.Right` | `β ‖ r_e ‖ r_d ‖ r_q` | `D · B̃(r)` |
/// | `Path.Children` | `β ‖ r_e ‖ r_d ‖ r_q` | `D · Children~(r)` |
/// | `Leaf.Hashes` | `β ‖ r_e ‖ r_q` | `D · Leaf~(r_e, r_q)` |
/// | `PCS.Sel` | `r_d ‖ 0 … 0 ‖ r_q` | `s̃(r_d, r_q)` |
///
/// `β` is the packing point on the seven low bit coordinates and `D` its
/// scale ([`LOG_PACKING`]). The verifier forms `H~ = eq(0, r_d)·Leaf~ +
/// Children~` itself, so `H` is never claimed.
///
/// `PCS.Sel` is bit-granular over `(bit, query)`, its bit axis
/// `⌈log₂ log₂ n⌉` coordinates; bit `d` steers tree level `d`. The claim
/// puts `r_d` on the low bit coordinates and zeros above them, picking the
/// rows `d < 2^log_levels`. Rows past the real levels hold cap-selection
/// bits or padding, and every Path tile reads zero there, so the gate is
/// `0 + s·0 + 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Path;

/// **The steering's dimensions**, read off the child's records by the
/// plan (`crate::recursion::lower::of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathDims {
    /// The steering tables' layout: `2^log_bits` (one) elements a digest,
    /// the padded tree levels a path climbs, and the padded queries.
    pub path: PathShape,
    /// The width of `PCS.Sel`'s bit axis: at least `path.log_levels`.
    pub sel_bits: usize,
}

/// The query consumer: the child opening's query half, S6–S9, over the
/// level's own tiles (`morps_iop::lookup_encode::query`).
///
/// It checks every query in squeeze order, repeats included: positions
/// from `PCS.Sel`, one per squeeze, columns from `PCS.Cols`, one leaf per
/// squeeze. Per query, the column folded by the row-round challenges `α`
/// must be `Enc(ū)` at the position, the code's row there evaluated from the
/// position's bits, and the query's top path digest must
/// be the cap entry the position's high bits select; both batched over the
/// queries at a squeezed `α_q`. It sends no round challenge: `α` is read
/// off the SC consumer's committed block, each child's cell point `α‖ξ`
/// ([`ScConsumer`]).
///
/// Its claims, in order:
///
/// | tile | point | value |
/// | --- | --- | --- |
/// | `PCS.Row` | `β ‖ c_r` | `D · ũ(c_r)` |
/// | `PCS.Cols` | `β ‖ r ‖ α_q` | `D · C̃ols(r, α_q)` |
/// | `PCS.Caps` | `β ‖ τ_e ‖ c_r'` | `D · C̃ap(τ_e, c_r')` |
/// | `Path.Hashes` | `β ‖ τ_e ‖ bits(L − 1) ‖ α_q` | `D · T` |
/// | `PCS.Sel` | `β_s ‖ ρ` | the position bits there |
///
/// with `β`, `D` the packing point and scale ([`LOG_PACKING`]), `L` the path's
/// levels, `c_r'` the first `cap_depth` coordinates of `c_r`, `ρ` the
/// query-axis sumcheck's point and `β_s` the point squeezed over a
/// position's bits. The code is the child's (`2^n_e` positions, a message of
/// `2^n_r`, on the standard coset); no claim on its matrix leaves.
///
/// Over several children (`docs/recursion.md` §10.4) one run
/// checks them all, every tile's child axis its top coordinates: the
/// points gain the child's coordinates and `PCS.Cols` is claimed once per
/// child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query;

/// **The query set's step**: its engine's dimensions and the fold's point,
/// read off the child's records by the plan (`crate::recursion::lower::of`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetStep {
    /// The engine's dimensions, each a record's shape.
    pub dims: QueryDims,
    /// The fold's point, LSB-first: the child's challenges of
    /// `QuerySet::point`, read at the
    /// SC block's point cells that copy them ([`ScShape::challenges_of`]).
    pub alphas: Vec<usize>,
}

/// The query check's tables, read off the tiles ([`Query::tables`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryTables {
    /// `PCS.Row`: `ū`, zero past `K`, `2^n_r` entries.
    pub row: Vec<F128>,
    /// `PCS.Sel`: the positions over the whole query axis, zero past the
    /// squeezes.
    pub positions: Vec<usize>,
    /// `PCS.Cols`, packed: `x + 2^ν·q`.
    pub cols: Vec<F128>,
    /// `PCS.Caps`, packed: `e + E·j`.
    pub cap: Vec<F128>,
    /// `Path.Hashes` at the top level, packed: `e + E·q`.
    pub top: Vec<F128>,
}

/// What one consumer's run leaves: its tile claims and the SC consumer's
/// claims on the level's matrices; each possibly empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Made<V = F128> {
    /// The tile claims, in the consumer's own order.
    pub tiles: Vec<RegionClaim<V>>,
    /// The SC consumer's claims beyond its tiles ([`ScMade`]).
    pub sc: Vec<ScMade<V>>,
}

impl<V> Made<V> {
    /// Tile claims alone.
    fn tiles(tiles: Vec<RegionClaim<V>>) -> Self {
        Self { tiles, sc: Vec::new() }
    }
}

/// What the SC consumer leaves beyond its tile claims, in the level's
/// numbering (`docs/recursion.md` §3.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScMade<V = F128> {
    /// The claim row on the views' bit form, at `r ‖ v*`: the lincheck's.
    pub views: RowClaim<V>,
    /// The values of the claims on the views that rode its rows, at `r ‖ v*`,
    /// in their order — the incoming, then the owed ones that joined them
    /// (`crate::recursion::sc::Joins`); their column halves continue
    /// in the lincheck.
    pub riders: Vec<V>,
    /// The claim on `R`'s bit form the run leaves, at `row ‖ col`, all the
    /// level's own challenges: the level's outgoing claim on `R`.
    pub rest: Claim<V>,
    /// Owed: one committed-point claim per `Z` cell, in `Z` order (point off
    /// the point cells, value the `Z` cell, as sent), on the object the
    /// child's call reads ([`ScShape`]'s `owed`). The level folds them
    /// ([`super::selector::RegionStatement::owed`], `docs/recursion.md`
    /// §4.2).
    pub owed: Vec<Claim<V>>,
    /// The claim on the committed block at the short sumcheck's landing, which
    /// the level's opening proves as one tensor
    /// (`docs/recursion.md` §3.6).
    pub block: Vec<Claim<V>>,
}

/// Every claim the consumers made: one [`ClaimSet`] per side in the order
/// the selectors batch them, and the SC consumer's claims. The values are
/// bound.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the consumers' claims: discharge them or hand them on"]
pub struct Claims<V = F128> {
    /// The claims on `Preimages`.
    pub preimages: ClaimSet<V>,
    /// The claims on `Hashes`.
    pub hashes: ClaimSet<V>,
    /// The SC consumer's claims; empty without one.
    pub sc: Vec<ScMade<V>>,
}

impl<V> morps_core::claim::MapVal for ScMade<V> {
    type V = V;
    type Out<W> = ScMade<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<ScMade<W>, E> {
        Ok(ScMade {
            views: self.views.try_map(f)?,
            riders: self.riders.iter().map(&mut *f).collect::<Result<_, E>>()?,
            rest: self.rest.try_map(f)?,
            owed: self.owed.try_map(f)?,
            block: self.block.try_map(f)?,
        })
    }
}

impl<V> morps_core::claim::MapVal for Claims<V> {
    type V = V;
    type Out<W> = Claims<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<Claims<W>, E> {
        Ok(Claims { preimages: self.preimages.try_map(f)?, hashes: self.hashes.try_map(f)?, sc: self.sc.try_map(f)? })
    }
}

impl<V> Claims<V> {
    /// No claims yet on either side.
    fn new() -> Self {
        Self { preimages: ClaimSet::new(Side::Preimages), hashes: ClaimSet::new(Side::Hashes), sc: Vec::new() }
    }

    /// Add one consumer's claims, each tile claim to its own side.
    fn extend(&mut self, layout: &HashLayout, made: Made<V>) -> Result<(), String> {
        for c in made.tiles {
            match layout.spec(c.region).side {
                Side::Preimages => self.preimages.push(layout, c)?,
                Side::Hashes => self.hashes.push(layout, c)?,
            }
        }
        self.sc.extend(made.sc);
        Ok(())
    }

    /// The two sets as the pipeline takes them.
    pub fn sets(&self) -> Sets<'_, V> {
        Sets { preimages: &self.preimages, hashes: &self.hashes }
    }
}

// ------------------------------------------------------ one consumer

impl StandIn {
    /// The stand-in's points: one per tile, squeezed through `challenges`
    /// ([`Prover::challenges`] or [`Verifier::challenges`] at the same
    /// transcript position on both sides).
    ///
    /// A tile's point is the [`LOG_PACKING`] packing coordinates as public
    /// constants, then `local_bits − LOG_PACKING` squeezed ones; the claim is the
    /// packed tile's evaluation scaled by `packing_scale(LOG_PACKING)`
    /// (`docs/selector-level.md` §2.1). A
    /// bit-granular tile (`PCS.Sel`) has every
    /// coordinate squeezed.
    ///
    /// # Errors
    ///
    /// If a tile has no accessor decomposition on this layout, or a packed
    /// tile's local index is narrower than the packing point.
    pub fn points<R: Arith>(&self, layout: &HashLayout, k: Constants<R>, mut challenges: impl FnMut(usize) -> Vec<R>) -> Result<Vec<Vec<R>>, String> {
        let beta = packing_point(LOG_PACKING);
        self.tiles
            .iter()
            .map(|&region| {
                let local = layout.local_bits(region)?;
                if layout.spec(region).bit_granular {
                    return Ok(challenges(local));
                }
                let rest = local.checked_sub(LOG_PACKING).ok_or_else(|| {
                    format!(
                        "{}: a local index of {local} coordinates is narrower than the \
                         packing point's {LOG_PACKING}",
                        layout.spec(region).name
                    )
                })?;
                let mut point: Vec<R> = beta.iter().map(|&b| k.constant(b)).collect();
                point.extend(challenges(rest));
                Ok(point)
            })
            .collect()
    }
}

impl Path {
    /// The tiles the steering claims, in the order it claims them.
    pub fn tiles(r: &Reads) -> [TileId; 5] {
        [r.node_left, r.node_right, r.node_child, r.digest, r.positions]
    }

    /// The steering's tables, read off the level's tiles: the three Path tiles
    /// and `Leaf.Hashes` packed two `F128` per digest (in the steering's order
    /// `e + E·(d + L·q)`), and the first `2^log_levels` bit rows of
    /// `PCS.Sel`. Level 0 of `Path.Children` reads zero.
    ///
    /// # Errors
    ///
    /// If a tile is not expressible on the tables' layout.
    pub fn tables(tables: &HashTables, r: &Reads, dims: &PathDims) -> Result<SteeringTables, String> {
        let packed = |region: TileId| -> Result<Vec<F128>, String> { Ok(F128::from_words(tables.bits(region)?.words()).collect()) };
        let sel_bits = tables.bits(r.positions)?;
        // Node `(d, q)` of the steering's selector is bit `d` of query `q`.
        let sel = (0..dims.path.queries())
            .flat_map(|q| (0..1usize << dims.path.log_levels).map(move |d| d | (q << dims.sel_bits)))
            .map(|at| F128::from_u128(u128::from(sel_bits.get(at))))
            .collect();
        Ok(SteeringTables {
            sel,
            parent_left: packed(r.node_left)?,
            parent_right: packed(r.node_right)?,
            leaf: packed(r.digest)?,
            children: packed(r.node_child)?,
        })
    }

    /// The steering's five claims as tile claims, in [`Path::tiles`]' order;
    /// the selector claim takes zeros on `PCS.Sel`'s bit coordinates above
    /// the levels.
    #[must_use = "the tile claims: hand them on"]
    pub fn claims<V: Arith>(r: &Reads, dims: &PathDims, c: SteeringClaims<V>) -> Vec<RegionClaim<V>> {
        let (r_d, r_q) = c.sel.point.split_at(dims.path.log_levels);
        let sel_point: Vec<V> =
            r_d.iter().cloned().chain(std::iter::repeat_with(V::zero).take(dims.sel_bits - dims.path.log_levels)).chain(r_q.iter().cloned()).collect();
        let at = |region, claim: morps_core::sym::Claim<V>| RegionClaim { region, point: claim.point, value: claim.eval };
        vec![
            at(r.node_left, c.parent_left),
            at(r.node_right, c.parent_right),
            at(r.node_child, c.children),
            at(r.digest, c.leaf),
            RegionClaim { region: r.positions, point: sel_point, value: c.sel.eval },
        ]
    }

    /// The steering's run on the prover's side over the tiles `r` names:
    /// its tables from the tiles, its phase on `p`, and its claims as tile
    /// claims.
    ///
    /// # Errors
    ///
    /// [`Path::tables`]' refusals.
    pub fn prove<S: Sinks>(p: &mut Prover<S>, tables: &HashTables, r: &Reads, dims: &PathDims) -> Result<Vec<RegionClaim>, String> {
        let st = Self::tables(tables, r, dims)?;
        let claims = steering::prove(p, &st, dims.path.log_bits, dims.path.log_levels, dims.path.log_queries);
        Ok(Self::claims(r, dims, claims))
    }
}

impl Query {
    /// The tiles the query check claims, in the order it claims them.
    /// `PCS.Sel` is shared with [`Path`].
    pub fn tiles(r: &Reads) -> [TileId; 5] {
        [r.u, r.payload, r.cap, r.node_digest, r.positions]
    }

    /// The query check's tables, read off the tiles of the group `w` walked:
    /// the packed tiles two words per element, in their local order, and the
    /// positions off `PCS.Sel`'s bits.
    ///
    /// # Errors
    ///
    /// If a tile is not expressible on the tables' layout.
    pub fn tables(tables: &HashTables, w: &Walk, d: &QueryDims) -> Result<QueryTables, String> {
        let (layout, r) = (&tables.layout, &w.reads);
        let packed = |region: TileId| -> Result<Vec<F128>, String> { Ok(F128::from_words(tables.bits(region)?.words()).collect()) };
        // The top digests: level `L − 1` of `Path.Hashes` (the steering's
        // layout), `q` over every child's queries.
        let hashes = packed(r.node_digest)?;
        let queries = d.log_queries + d.lg_k;
        let path = PathShape { log_bits: d.log_elems, log_levels: w.dims().log_levels as usize, log_queries: queries };
        let top = (0..path.queries()).flat_map(|q| &hashes[path.digest(d.path_levels - 1, q)]).copied().collect();
        // The positions: bit `b` of query `q` at `b + 2^s·q`.
        let sel = tables.bits(r.positions)?;
        let shift = layout.local_bits(r.positions)? - queries;
        let positions = (0..1usize << queries).map(|q| (0..d.log_encode_len).filter(|&b| sel.get(b | (q << shift))).fold(0, |p, b| p | (1 << b))).collect();
        Ok(QueryTables { row: packed(r.u)?, positions, cols: packed(r.payload)?, cap: packed(r.cap)?, top })
    }

    /// The check's claims as tile claims, in [`Query::tiles`]' order. A
    /// packed tile's claim is at the packing point and scaled
    /// (`docs/selector-level.md` §2.1); `PCS.Sel`'s is the check's own.
    pub fn claims<V: Arith>(w: &Walk, k: Constants<V>, dims: &QueryDims, c: QueryClaims<V>) -> Result<Vec<RegionClaim<V>>, String> {
        let beta: Vec<V> = packing_point(LOG_PACKING).into_iter().map(|x| k.constant(x)).collect();
        let scale = k.constant(packing_scale(LOG_PACKING));
        let r = &w.reads;
        let packed =
            |region: TileId, rest: Vec<V>, value: &V| RegionClaim { region, point: beta.iter().cloned().chain(rest).collect(), value: scale.mul(value) };
        let mut out = vec![packed(r.u, c.row.point, &c.row.eval)];
        // One claim on `PCS.Cols` a child: each child's column fold its own.
        for cl in c.cols {
            out.push(packed(r.payload, cl.point, &cl.eval));
        }
        out.push(packed(r.cap, c.cap.point, &c.cap.eval));
        let (tau_e, alpha_q) = c.top.point.split_at(dims.log_elems);
        let top_point = tau_e
            .iter()
            .cloned()
            .chain(morps_core::mle::index_point(dims.path_levels - 1, w.dims().log_levels as usize))
            .chain(alpha_q.iter().cloned())
            .collect();
        out.push(packed(r.node_digest, top_point, &c.top.eval));
        out.push(RegionClaim { region: r.positions, point: c.sel.point, value: c.sel.eval });
        Ok(out)
    }

    /// The query check on the prover's side, over the tables of the tiles
    /// of the group `w` walked and each child's fold `α`, LSB-first
    /// ([`ScShape::challenges_of`]).
    ///
    /// # Errors
    ///
    /// [`Query::tables`]' and [`Query::prove_on`]'s refusals.
    pub fn prove<S: Sinks>(p: &mut Prover<S>, tables: &HashTables, w: &Walk, dims: &QueryDims, alphas: &[&[F128]]) -> Result<Made, String> {
        Self::prove_on(p, w, dims, &Self::tables(tables, w, dims)?, alphas)
    }

    /// The query check over tables the caller supplies (a test edits them to
    /// make the prover lie).
    ///
    /// # Errors
    ///
    /// If the dimensions are no opening's ([`QueryDims::check`]), or the
    /// `α` are not one a child of `ν` each.
    pub fn prove_on<S: Sinks>(p: &mut Prover<S>, w: &Walk, dims: &QueryDims, t: &QueryTables, alphas: &[&[F128]]) -> Result<Made, String> {
        dims.check()?;
        if alphas.len() != dims.children() || alphas.iter().any(|a| a.len() != dims.nu) {
            return Err(format!("the query check: {} children's α for {} of {} row rounds", alphas.len(), dims.children(), dims.nu));
        }
        // The child's code is on the standard coset.
        let domain = morps_cart::NttDomain::StandardCoset.code();
        let ntt = morps_cart::AdditiveNtt::new(dims.log_row_len as u32, dims.log_encode_len as u32, domain).map_err(|e| e.to_string())?;
        let inst = QueryInstance {
            ntt: &ntt,
            log_encode_len: dims.log_encode_len,
            alphas,
            row: &t.row,
            positions: &t.positions,
            live_queries: dims.live_queries,
            cols: &t.cols,
            cap: &t.cap,
            top: &t.top,
            log_elems: dims.log_elems,
            path_levels: dims.path_levels,
        };
        let c = query::prove(p, &inst);
        Ok(Made::tiles(Self::claims(w, Constants::ring(), dims, c)?))
    }
}

/// The SC consumer (`docs/recursion.md` §3): the child verifier's gate
/// zerocheck on one point, and the short sumcheck onto the transcript's
/// tiles, which proves `ũ(ξ)` beside the rest shares (`crate::recursion::sc`), over the
/// child's system, decided and placed on its transcript. What it proves is
/// §3.1; its claims on `SC.Challenges` and `SC.Messages` are at the short
/// sumcheck's landing `s_u ‖ s_e`, the tiles' values sent.
///
/// The row has no claim of its own (`ū`'s elements are `SC.Messages`',
/// [`Self::row_map`]; §3.5), nor do the child's challenges this consumer
/// reads (point cells of its committed block, §3.2), nor does the key: the
/// child's first two `P` cells are public cells filled with the parent's
/// own key ([`morps_core::channel::Verifier::key`]), and its next two the
/// child's state, committed; both are tied by the child's zero rows (§7.2,
/// `crate::wiring::padded::Placement`). Nothing crosses the wire.
///
/// What it leaves ([`ScClaims`]) is §3.7's table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sc {
    /// The child's cubes: its views, `R` and its row map.
    pub shape: ScShape,
    /// The tiles it claims.
    pub tiles: ScTiles,
}

/// **The SC consumer's tiles**, claimed in [`Self::iter`]'s order, then the
/// application's ([`ScStep::app_tiles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScTiles {
    /// `SC.Challenges`.
    pub ch: TileId,
    /// `SC.Messages`.
    pub msg: TileId,
    /// `SC.Accs`.
    pub accs: TileId,
    /// `SC.Digests`.
    pub digests: TileId,
    /// With an application, the group's tiles of it (`docs/business-logic.md`
    /// §5.3, [`GroupApp`]).
    pub app: GroupApp,
}

impl ScTiles {
    /// The group's own tiles in the order the consumer claims them:
    /// `SC.Challenges`, `SC.Messages`, `SC.Accs`, `SC.Digests`.
    pub fn iter(&self) -> impl Iterator<Item = TileId> {
        [self.ch, self.msg, self.accs, self.digests].into_iter()
    }
}

impl Sc {
    /// The consumer of a padded child, whose opening's contraction its
    /// system writes out ([`ScShape::of`], `docs/zk-pads.md` §12.2): `plan`
    /// the child's ([`crate::wiring::padded::plan`]), its transcript placed
    /// where `layout` cuts group `g`'s tiles from; its row map `row`
    /// ([`Self::row_map`]); `app` the proof's application, whose tiles
    /// `layout` holds (`AppRows::default()` without one), group 0's alone
    /// (`docs/business-logic.md` §5.4, G8).
    ///
    /// # Errors
    ///
    /// If a tile is not expressible, an application's tiles are not on
    /// `layout`, or the child's system is not over its tiles
    /// ([`ScShape::of`]) or does not read its key and state.
    pub fn of(layout: &HashLayout, g: usize, app: &std::sync::Arc<AppRows>, plan: &std::sync::Arc<Plan>, row: RowMap) -> Result<Self, String> {
        let w = &layout.groups[g];
        // Every group of a level with an application has its own
        // `App.ChildState`, group 0 the application's tiles.
        let states = layout.groups.iter().map(|w| w.reads.app.child_state());
        let app_tiles = match (app.shape.is_none(), w.reads.app) {
            (true, _) => GroupApp::None,
            (false, a) if a.host().is_some() == (g == 0) && states.clone().all(|t| t.is_some()) => a,
            (false, _) => return Err("the SC consumer: an application whose tiles the layout does not hold".into()),
        };
        let app = if g == 0 || app.shape.is_none() { app.clone() } else { std::sync::Arc::new(AppRows::default()) };
        // A tile of `K` children's transcripts carries the child as its top
        // coordinates (`morps_iop::keccak::region::layout`'s header): `R`'s blocks are
        // one child's.
        let lg_k = w.lg_k();
        let elems = |r: TileId| -> Result<usize, String> {
            layout.local_bits(r)?.checked_sub(LOG_PACKING + lg_k).ok_or_else(|| format!("{}: narrower than a packed element", layout.spec(r).name))
        };
        // The committed block — the child's `Z` and its committed `P`
        // cells — and the public block (`docs/recursion.md` §3.2).
        let lg = morps_core::mle::log2_ceil;
        // An application's tiles: a block of `R`'s columns each, not per
        // child but for `App.ChildState`, whose child axis is in its block.
        let block = |r: TileId| -> Result<usize, String> {
            layout.local_bits(r)?.checked_sub(LOG_PACKING).ok_or_else(|| format!("{}: narrower than an element", layout.spec(r).name))
        };
        // The child-state block: the groups' tiles in slot order, each of
        // one group's children (`docs/business-logic.md` §5.4).
        let child_block = || -> Result<usize, String> {
            let mut widths = states.clone().flatten().map(block);
            let lg = widths.next().expect("group 0's App.ChildState")?;
            if widths.any(|b| b != Ok(lg)) {
                return Err("the SC consumer: the groups' App.ChildState tiles are of unequal width".into());
            }
            Ok(lg + morps_core::mle::log2_ceil(layout.groups.len()))
        };
        let blocks = app_tiles
            .host()
            .map(|a| -> Result<AppBlocks, String> { Ok(AppBlocks { lg_pre: block(a.preimages)?, lg_dig: block(a.digests)?, lg_child: child_block()? }) })
            .transpose()?;
        let rest = RestShape {
            app: blocks,
            lg_msg: elems(w.reads.duplex_msgs)?,
            lg_ch: elems(w.reads.duplex_challenges)?,
            lg_f: lg(plan.widths.n_committed() as usize),
            lg_g: lg(plan.widths.n_public() as usize),
            lg_tie: lg(plan.rows.ties as usize),
            params: plan.widths.p.params(),
        };
        let r = &w.reads;
        // The accumulator pair is on `SC.Messages`' block axis, its 256
        // bits the slot pair 0–1 ([`sc_check::ScClaims::link`]).
        for t in [r.duplex_accs, r.duplex_digests] {
            if elems(t)? + 2 != rest.lg_msg {
                return Err(format!("{}: not on SC.Messages' block axis", layout.spec(t).name));
            }
        }
        let tiles = ScTiles { ch: r.duplex_challenges, msg: r.duplex_msgs, accs: r.duplex_accs, digests: r.duplex_digests, app: app_tiles };
        Ok(Self { shape: ScShape::of(plan, rest, row, w.arity, app)?, tiles })
    }

    /// The child's row on its column cube and on its transcript: `ν_c` and
    /// the live columns' map onto the row as pieces, its `pcs.row_mle`
    /// call's param in `plan` ([`morps_artifact::leaf::row_pieces`]), and where the
    /// row starts on `SC.Messages`' element axis (`PCS.Row`'s
    /// [`Run`](morps_iop::keccak::region::layout::Run)).
    ///
    /// # Errors
    ///
    /// If `plan` makes no `pcs.row_mle` claim, its param is refused, or
    /// `PCS.Row` is not expressible on `layout`, group `g`'s.
    pub fn row_map(plan: &Plan, layout: &HashLayout, g: usize) -> Result<RowMap, String> {
        let w = &layout.groups[g];
        let call = plan.calls.iter().find(|c| c.id == morps_artifact::leaf::ROW_MLE).ok_or("the child makes no pcs.row_mle claim")?;
        let u = layout.spec(w.reads.u).run.ok_or("PCS.Row is not a transcript run")?;
        let (nu_c, pieces) = morps_artifact::leaf::row_pieces(&call.param, u.items)?;
        layout.local_bits(w.reads.u)?;
        let at = (morps_hash::SLOTS * u.first) as u64;
        Ok(RowMap { nu_c, at, pieces })
    }

    /// The owed claims the committed blocks make, off the children's
    /// points ([`Self::point`]), child by child
    /// ([`sc_check::owed_claims`]), known before the prover commits
    /// (`docs/recursion.md` §4.3).
    #[must_use = "the owed claims: hand them on"]
    pub fn owed(&self, points: &[ScPoint<F128>]) -> Vec<Claim<F128>> {
        points.iter().flat_map(|q| sc_check::owed_claims(Constants::ring(), &self.shape, q)).collect()
    }

    /// The committed block, off the child's witness `z` of layout `w`
    /// (`docs/recursion.md` §3.2, [`ScShape::block_len`]): its
    /// deferred outputs, its two parent scalars and its point cells (the owed
    /// claims' points and the challenges this consumer reads,
    /// [`crate::wiring::padded::Plan::points`]).
    /// Each is a function of the child's proof alone. The level commits them
    /// first in its `z` region; nothing sends them.
    pub fn block(&self, w: &Widths, z: &[F128]) -> Vec<F128> {
        // The child's committed columns in `R`'s order: `Z`, then the
        // committed `P` cells ([`Widths::field_cell`]).
        (0..w.z).map(|i| Col::new(Block::Z, i)).chain((w.p.public()..w.p.width()).map(|i| Col::new(Block::P, i))).map(|c| z[w.at(c) as usize]).collect()
    }

    /// What the run reads of the child, off its witness: the committed block
    /// ([`Self::block`]), `α‖ξ` among its point cells, and the parent's own
    /// public input `public` (its key, parameters and state).
    ///
    /// # Errors
    ///
    /// As [`ScPoint::of_block`].
    pub fn point(&self, w: &Widths, z: &[F128], public: &[F128]) -> Result<ScPoint<F128>, String> {
        ScPoint::of_block(&self.shape, &self.block(w, z), public)
    }

    /// **The tile claims** of a run (the type's table), group `g`'s: its
    /// own tiles, then `app`, the application's on the group that holds it
    /// ([`ScStep::app_tiles`]).
    pub fn claims<V: Arith>(&self, c: &ScClaims<V>, g: usize, app: impl Iterator<Item = TileId>) -> Vec<RegionClaim<V>> {
        // The cell point has no claim of its own: its coordinates are point cells of
        // the committed block, which the child's zero rows tie to its `Ch`
        // block, and so to `SC.Challenges` through the one claim below
        // (`docs/recursion.md` §3.2). Nor has the key: the
        // child's zero rows tie it to its inputs, which are the parent's
        // (§7.2). The application's claims are the group's that holds it.
        let app_claims = if self.tiles.app.host().is_some() { &c.app[..] } else { &[] };
        let claims = [&c.ch[g], &c.msg[g], &c.link[g], &c.link[g]].into_iter().chain(app_claims);
        self.tiles.iter().chain(app).zip_eq_lazy(claims).map(|(region, cl)| RegionClaim { region, point: cl.point.clone(), value: cl.eval.clone() }).collect()
    }
}

/// The SC consumer as a level runs it (`docs/recursion.md`
/// §3.7): the consumer, the level's indices for the three matrices it
/// claims on, and those matrices (shared, built once).
///
/// | index | matrix | its claims |
/// | --- | --- | --- |
/// | `index.views` | `V·(I⊗Φ)`, the views' bit form | one claim row, hosted: rows on this consumer's rounds, columns on the lincheck |
/// | `index.middle` | the child's `level.system` ([`crate::system::Stack`]) | the child's owed claims on it, joined into the level's fold of it |
/// | `index.rest` | `R·(I⊗Φ)`, the rest's bit form | the children's claims ride its rows and the short sumcheck to its own claim's point |
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScConsumer {
    /// The consumer.
    pub sc: Sc,
    /// The level's indices for the views' bit form, the child's
    /// `level.system` and `R`'s bit form.
    pub index: ScTriple<usize>,
    /// The three matrices and their digests.
    pub mats: std::sync::Arc<ScMatrices>,
}

/// **One value for each of the SC consumer's three matrices**: the views'
/// bit form `V·(I⊗Φ)`, the middle matrix (the child's `level.system`) and
/// `R·(I⊗Φ)`. The level's lists carry them in this order
/// ([`crate::recursion::lower::Matrices`]): `From<[T; 3]>` and [`Self::into_array`] are that
/// boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScTriple<T> {
    /// The views' bit form's.
    pub views: T,
    /// The middle matrix's.
    pub middle: T,
    /// `R`'s bit form's.
    pub rest: T,
}

impl<T> From<[T; 3]> for ScTriple<T> {
    fn from([views, middle, rest]: [T; 3]) -> Self {
        Self { views, middle, rest }
    }
}

impl<T> ScTriple<T> {
    /// In the level's order.
    pub fn into_array(self) -> [T; 3] {
        [self.views, self.middle, self.rest]
    }
}

/// **The SC consumer's matrices**, in field form where they have one, and
/// the digests a level declares for them (`crate::recursion::cart::sc_digests`).
#[derive(PartialEq, Eq)]
pub struct ScMatrices {
    /// `V`: the views' `Aux` block ([`crate::wiring::padded::views`]),
    /// shared where a setup holds it twice (`cache::objects`).
    pub views: std::sync::Arc<Views>,
    /// The middle matrix: the child's compiled system `level.system`, at its
    /// own cube (`docs/zk-pads.md` §12.4), on which the child owes claims the
    /// level joins into its fold of it.
    pub middle: std::sync::Arc<crate::system::Stack>,
    /// `R`: the views' other blocks ([`crate::wiring::padded::views`]).
    pub rest: GroupRest,
    /// The three matrices' digests: `V`'s and `R`'s bit forms' in the SC
    /// file they are read or written as, and `level.system`'s. Past one
    /// group a setup reads them from the stacked file, whose digests these
    /// are ([`Self::in_stack`]); the level declares no group's own
    /// ([`ScStep::digests`]).
    pub digests: ScTriple<[u8; 32]>,
}

impl ScMatrices {
    /// **The matrices of the parsed SC file `a`**, of content hashes `hashes`, at the dimensions `dims`
    /// ([`crate::recursion::cart::views_in`]), over the child's `level.system` `middle` and its content hash: a
    /// setup's, so its copy is the file's (keygen's are the rows it writes
    /// the file from, `case::sc_matrices`). The bit forms are not checked
    /// ([`crate::recursion::cart::bit_forms_in`]).
    ///
    /// # Errors
    ///
    /// As [`crate::recursion::cart::views_in`].
    pub fn read(
        a: &morps_cart::Artifact<'_>,
        hashes: &[[u8; 32]],
        dims: (usize, usize, usize),
        middle: std::sync::Arc<crate::system::Stack>,
        system_hash: [u8; 32],
    ) -> Result<Self, crate::system::SystemFileError> {
        let [(views, bits_v), (rest, bits_r)] = crate::recursion::cart::views_in(a, hashes, dims)?;
        let (views, rest) = (std::sync::Arc::new(views.warmed()), GroupRest::own(rest));
        Ok(Self { views, middle, rest, digests: ScTriple { views: bits_v, middle: system_hash, rest: bits_r } })
    }

    /// **Group `g`'s matrices read from the stacked SC file** `stacked` was
    /// read from ([`crate::recursion::cart::split_in`]): its `V`, its `R`
    /// at `dims` (its row and element bits) cut from the stacked `R` when
    /// first read ([`GroupRest`]), its children's `level.system` `middle` of
    /// content hash `system_hash`, and the stacked file's digests. No file
    /// is written or hashed.
    pub fn in_stack(
        views: std::sync::Arc<Views>,
        (g, dims): (usize, (usize, usize)),
        (middle, system_hash): (std::sync::Arc<crate::system::Stack>, [u8; 32]),
        stacked: &std::sync::Arc<StackedMats>,
    ) -> Self {
        let [v, r] = stacked.digests;
        let rest = GroupRest { cut: Some((stacked.clone(), g, dims)), own: std::sync::OnceLock::new() };
        Self { views, middle, rest, digests: ScTriple { views: v, middle: system_hash, rest: r } }
    }
}

/// **A group's `R`**: its own, or past one group its columns of the
/// stacked `R`, cut when first read ([`StackedMats::group_rest`]). No
/// proving step reads a group's `R` past one group (the level folds the
/// stacked one), so a prover's setup does not make it; the key's checks,
/// a debug build's row check (`ScConsumer::holds`) and `cache::store_files`
/// do.
#[derive(Clone)]
pub struct GroupRest {
    cut: Option<(std::sync::Arc<StackedMats>, usize, (usize, usize))>,
    own: std::sync::OnceLock<Views>,
}

impl GroupRest {
    /// `R` held as made.
    pub fn own(rest: Views) -> Self {
        Self { cut: None, own: std::sync::OnceLock::from(rest.warmed()) }
    }
}

impl std::ops::Deref for GroupRest {
    type Target = Views;
    fn deref(&self) -> &Views {
        self.own.get_or_init(|| {
            let (stacked, g, dims) = self.cut.as_ref().expect("a group's R is its own or its stacked R's");
            stacked.group_rest(*g, *dims).expect("split_in checked the group's rows").warmed()
        })
    }
}

impl PartialEq for GroupRest {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for GroupRest {}

/// The digests and sizes only.
impl std::fmt::Debug for ScMatrices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let middle: usize = self.middle.nonzeros().iter().sum();
        f.debug_struct("ScMatrices")
            .field("views_nnz", &self.views.nnz())
            .field("middle_entries", &middle)
            .field("rest_nnz", &self.rest.nnz())
            .field("digests", &self.digests)
            .finish()
    }
}

impl ScConsumer {
    /// **Whether a child's witness `z`, of layout `w`, satisfies the rows
    /// this consumer proves**: its constrained rows and ties as `V`
    /// and `R` hold them ([`crate::wiring::padded::holds`]), the
    /// application's rows past them not checked. A debug build's check of a
    /// child before it is proved over ([`super::honest::filled`]).
    ///
    /// # Errors
    ///
    /// As [`crate::wiring::padded::holds`].
    pub fn holds(&self, w: &Widths, z: &[F128]) -> Result<(), String> {
        let s = &self.sc.shape;
        crate::wiring::padded::holds(&self.mats.views, &self.mats.rest, &s.rest, w, (s.n_c as usize, s.app_base as usize), z)
    }

    /// The children's `level.system`'s own cubes.
    pub fn middle_dims(&self) -> (usize, usize) {
        use morps_sumcheck::matrix::FoldMatrixProver;
        let m = self.mats.middle.matrix();
        (m.nu_rows(), m.nu_cols())
    }
}

/// **The System step** (`docs/stacked-groups.md` §5): one run over every
/// group's children ([`sc_check::Stack`]), the groups' consumers in group
/// order, each with its shape, tiles, own matrices and its numbering's
/// `level.system`; past one group the stacked `V` and `R` the level
/// declares ([`StackedMats`]), at one group the group's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScStep {
    /// Each group's consumer, at the level's numbering
    /// ([`crate::recursion::lower::Matrices::system`]).
    pub groups: Vec<ScConsumer>,
    /// The stacked `V` and `R`, past one group.
    pub stacked: Option<std::sync::Arc<StackedMats>>,
}

/// **`V` and `R` over groups** (`docs/stacked-groups.md` §3–§4), one
/// object each: `V` block-diagonal over the groups' views, group `g`'s at
/// the widest group's row bits ([`Self::views`]) with a group coordinate
/// above its rows and columns; `R` over the groups' columns, group `g`'s
/// elements from `g·2^{n_e}` ([`sc_check::Stack`]); and their bit forms'
/// digests in the one SC file that holds them
/// ([`crate::recursion::cart::stacked_artifact`]).
#[derive(PartialEq, Eq)]
pub struct StackedMats {
    /// Each group's `V`, its rows re-indexed to the widest group's row
    /// bits: the stacked `V`'s blocks, a group's own `V` where it is at
    /// those bits.
    pub views: Vec<std::sync::Arc<Views>>,
    /// `R` over every group's columns.
    pub rest: Views,
    /// The stacked `V`'s and `R`'s bit forms' digests.
    pub digests: [[u8; 32]; 2],
}

/// The sizes and digests only.
impl std::fmt::Debug for StackedMats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let views: Vec<usize> = self.views.iter().map(|v| v.nnz()).collect();
        f.debug_struct("StackedMats").field("views_nnz", &views).field("rest_nnz", &self.rest.nnz()).field("digests", &self.digests).finish()
    }
}

impl StackedMats {
    /// **The groups' matrices `mats` stacked**: each group's `V` and `R`
    /// rows at the widest group's row bits (zero rows between a group's
    /// and the two view bits), `R`'s columns group by group at the widest
    /// group's elements; the SC file they write and its digests.
    ///
    /// # Errors
    ///
    /// An application's rows on a group but the first
    /// (`docs/business-logic.md` §5.4), or a matrix that does not
    /// build.
    pub fn of(mats: &[&ScMatrices]) -> Result<Self, String> {
        let nu = mats.iter().map(|m| m.views.nu_view).max().ok_or("no group")?;
        let n_e = mats.iter().map(|m| m.rest.nu_cells).max().expect("a group");
        let gamma = morps_core::mle::log2_ceil(mats.len());
        if mats[1..].iter().any(|m| !m.rest.raw().is_empty()) {
            return Err("an application's rows on a group other than the first".into());
        }
        // Row `v·2^{ν_g} + j` of a group's views at `v·2^ν + j`.
        let row = |v: &Views, r: usize| ((r >> v.nu_view) << nu | (r & ((1 << v.nu_view) - 1))) as u64;
        let views = mats
            .iter()
            .map(|m| match m.views.nu_view == nu {
                true => Ok(m.views.clone()),
                false => Views::from_entries(nu, m.views.nu_cells, m.views.entries().map(|(r, c, x)| (row(&m.views, r), c as u64, x)))
                    .map(|v| std::sync::Arc::new(v.warmed())),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut entries: Vec<(u64, u64, F128)> =
            mats.iter().enumerate().flat_map(|(g, m)| m.rest.entries().map(move |(r, c, x)| (row(&m.rest, r), ((g << n_e) << 7 | c) as u64, x))).collect();
        entries.sort_by_key(|e| e.0);
        // Group 0's application rows, in bit form, at its own columns.
        let raw = mats[0].rest.raw().iter().map(|&(r, c, x)| (row(&mats[0].rest, r as usize) as u32, c, x)).collect();
        let rest = Views::from_entries(nu, n_e + gamma, entries)?.with_raw(raw)?;
        let bytes = morps_cart::AlignedBytes::from_slice(&crate::recursion::cart::stacked_artifact(&views.iter().map(|v| &**v).collect::<Vec<_>>(), &rest)?);
        let file = morps_cart::Artifact::parse(&bytes).map_err(|e| e.to_string())?;
        let hashes = morps_cart::canon::content_hashes(&file).map_err(|e| e.to_string())?;
        let digest = |bits: &str| file.matrix_named(bits).map(|m| hashes[m.id() as usize]).map_err(|e| e.to_string());
        let digests = [digest(crate::recursion::cart::SC_VIEWS_BITS)?, digest(crate::recursion::cart::SC_REST_BITS)?];
        Ok(Self { views, rest: rest.warmed(), digests })
    }

    /// **Group `g`'s columns of `R`**, its rows back at its own row bits
    /// and its columns at its own elements, `dims`, and at group 0 the
    /// application's rows (`docs/business-logic.md` §5.4): the `R` the
    /// group's own SC file holds.
    ///
    /// # Errors
    ///
    /// An entry past the group's rows.
    pub fn group_rest(&self, g: usize, (nu_g, elems_g): (usize, usize)) -> Result<Views, String> {
        let (nu, gamma) = (self.rest.nu_view, morps_core::mle::log2_ceil(self.views.len()));
        let elems = self.rest.nu_cells - gamma;
        let back = |row: usize| ((row >> nu) << nu_g | (row & ((1 << nu) - 1))) as u64;
        let rg = self.rest.entries().filter(|e| e.1 >> (7 + elems) == g).map(|(row, c, x)| (back(row), (c & ((128 << elems) - 1)) as u64, x));
        let rg = Views::from_entries(nu_g, elems_g, rg)?;
        match g {
            0 => rg.with_raw(self.rest.raw().iter().map(|&(r, c, x)| (back(r as usize) as u32, c, x)).collect()),
            _ => Ok(rg),
        }
    }

    /// The SC file that holds them.
    ///
    /// # Errors
    ///
    /// If a matrix does not build.
    pub fn file(&self) -> Result<Vec<u8>, String> {
        crate::recursion::cart::stacked_artifact(&self.views.iter().map(|v| &**v).collect::<Vec<_>>(), &self.rest)
    }
}

impl ScStep {
    /// The step over `groups`, each at the level's numbering: past one
    /// group with their `V` and `R` stacked ([`StackedMats::of`]).
    ///
    /// # Errors
    ///
    /// As [`StackedMats::of`] and [`sc_check::Stack::of`].
    pub fn of(groups: Vec<ScConsumer>) -> Result<Self, String> {
        let stacked = match groups.len() {
            1 => None,
            _ => Some(std::sync::Arc::new(StackedMats::of(&groups.iter().map(|c| &*c.mats).collect::<Vec<_>>())?)),
        };
        Self::with(groups, stacked)
    }

    /// The step over `groups` and, past one group, their stacked `V` and `R`
    /// `stacked`, as an SC file holds them ([`crate::recursion::cart::split_in`]).
    ///
    /// # Errors
    ///
    /// Groups that do not stack.
    pub fn with(groups: Vec<ScConsumer>, stacked: Option<std::sync::Arc<StackedMats>>) -> Result<Self, String> {
        sc_check::Stack::of(groups.iter().map(|c| &c.sc.shape))?;
        Ok(Self { groups, stacked })
    }

    /// The run's groups ([`sc_check::Stack`]).
    pub fn stack(&self) -> sc_check::Stack<'_> {
        sc_check::Stack::of(self.groups.iter().map(|c| &c.sc.shape)).expect("the step's groups stack")
    }

    /// `R` over every group's columns.
    pub fn rest(&self) -> &Views {
        match &self.stacked {
            Some(s) => &s.rest,
            None => &self.groups[0].mats.rest,
        }
    }

    /// `V`'s and `R`'s bit forms' digests, the level's.
    pub fn digests(&self) -> [[u8; 32]; 2] {
        let own = &self.groups[0].mats.digests;
        self.stacked.as_ref().map_or([own.views, own.rest], |s| s.digests)
    }

    /// The level's indices of `V` and `R` (every group's numbering's).
    pub fn index(&self) -> [usize; 2] {
        [self.groups[0].index.views, self.groups[0].index.rest]
    }

    /// `R`'s bit form's own cubes.
    pub fn rest_dims(&self) -> (usize, usize) {
        let s = self.stack();
        (2 + s.nu, s.nu_cols())
    }

    /// The order its rounds bind the views' rows in, as a host
    /// (`crate::StatementHost::orders`): the shared rounds the gate index
    /// top bit first, then the two view rounds the view bits.
    pub fn host_order(&self) -> Vec<usize> {
        sc_check::host_order(self.stack().nu)
    }

    /// **`V`'s claim rows as the level hosts them**
    /// (`crate::StatementHost::orders`): [`Self::host_order`], then past one
    /// group the group's rows (`docs/stacked-groups.md` §3), which the run
    /// binds in its group rounds and no rider rides: a claim on `V` joins
    /// its rounds with them zero (`sc::check`).
    pub fn claim_order(&self) -> Vec<usize> {
        let (stack, mut order) = (self.stack(), self.host_order());
        let rows = order.len();
        order.extend((rows..rows + stack.gamma).rev());
        order
    }

    /// Every group's tiles, group by group.
    pub fn tiles(&self) -> Vec<TileId> {
        (0..self.groups.len()).flat_map(|g| self.groups[g].sc.tiles.iter().chain(self.app_tiles(g))).collect()
    }

    /// The application's tiles on group `g`, none but on the group that
    /// holds it: `App.Preimages`, `App.Digests`, then each group's
    /// `App.ChildState` in group order (`docs/business-logic.md` §5.4).
    pub fn app_tiles(&self, g: usize) -> impl Iterator<Item = TileId> + Clone + '_ {
        let states = self.groups.iter().filter_map(|c| c.sc.tiles.app.child_state());
        self.groups[g].sc.tiles.app.host().into_iter().flat_map(move |a| [a.preimages, a.digests].into_iter().chain(states.clone()))
    }

    /// The prover's run over every group's children (`sc.witness`, group by
    /// group) and the level's tiles ([`sc_check::prove`]).
    fn prove<S: Sinks>(&self, p: &mut Prover<S>, tables: &HashTables, sc: &mut ScProving<'_>) -> Result<Made, String> {
        let stack = self.stack();
        if sc.witness.len() != stack.n_children() {
            return Err(format!("the SC consumer: {} child witnesses for {} children", sc.witness.len(), stack.n_children()));
        }
        let z: Vec<&[F128]> = sc.witness.iter().map(|w| w.z).collect();
        let k = self.groups[0].sc.shape.arity;
        let children: Vec<ScChildren<'_>> = self
            .groups
            .iter()
            .enumerate()
            .map(|(g, c)| ScChildren { widths: sc.witness[g * k].widths, z: &z[g * k..(g + 1) * k], views: &c.mats.views })
            .collect();
        let bits = |t: TileId| tables.bits(t);
        let mut held = Vec::with_capacity(self.groups.len());
        for (g, c) in self.groups.iter().enumerate() {
            let t = &c.sc.tiles;
            let app = self.app_tiles(g).map(bits).collect::<Result<Vec<_>, _>>()?;
            held.push(([bits(t.msg)?, bits(t.ch)?, bits(t.accs)?, bits(t.digests)?], app));
        }
        // `R`'s child-state block: the groups' tiles in slot order, on the
        // group that holds the application.
        let child: Vec<u64> = held.iter().flat_map(|(_, app)| app.iter().skip(2)).flat_map(|b| b.words().iter().copied()).collect();
        let t: Vec<ScTables<'_>> = held
            .iter()
            .map(|([msg, ch, accs, digests], app)| ScTables {
                msg: msg.words(),
                ch: ch.words(),
                link: [accs.words(), digests.words()],
                app: match &app[..] {
                    [a, b, ..] => [a.words(), b.words(), &child[..]],
                    _ => [&[][..]; 3],
                },
            })
            .collect();
        let claims = sc_check::prove(p, &stack, &children, self.rest(), &t, sc)?;
        Ok(Made { tiles: self.claims(&claims), sc: vec![self.made(&claims)] })
    }

    /// The verifier's run, in any domain, over what `sc` holds for it
    /// ([`sc_check::check`]).
    fn check<D: Domain>(&self, v: &mut Verifier<D>, sc: &ScChecking<'_, D::Val>) -> Result<Made<D::Val>, VerifyError> {
        let rb = ViewsBits::new(self.rest());
        let leaf = MatrixMleLeaf { matrix: &rb, digest: self.digests()[1] };
        let claims = sc_check::check(v, &self.stack(), sc, &leaf)?;
        Ok(Made { tiles: self.claims(&claims), sc: vec![self.made(&claims)] })
    }

    /// **The tile claims** of a run, group by group ([`Sc::claims`]).
    pub fn claims<V: Arith>(&self, c: &ScClaims<V>) -> Vec<RegionClaim<V>> {
        self.groups.iter().enumerate().flat_map(|(g, sc)| sc.sc.claims(c, g, self.app_tiles(g))).collect()
    }

    /// The claims beyond the tiles, in the level's numbering.
    fn made<V: Arith>(&self, c: &ScClaims<V>) -> ScMade<V> {
        ScMade {
            views: RowClaim::new(self.index()[0], c.views.point.clone(), c.views.eval.clone()),
            riders: c.riders.clone(),
            rest: c.rest.clone(),
            owed: c.owed.clone(),
            block: c.block.clone(),
        }
    }
}

testing_pub! {
    /// **The child as only the SC consumer's prover holds it**: the layout
    /// of its witness and its witness `z`.
    #[derive(Clone, Copy)]
    struct ScWitness<'a> {
        /// The layout of its `z` ([`crate::wiring::padded::Plan::widths`]).
        pub widths: &'a Widths,
        /// Its witness.
        pub z: &'a [F128],
    }
}

/// What the consumers' prover run hands the SC consumer: the children's
/// witnesses and points (none without an SC consumer), the claims on the
/// views riding its rows in its host's order, and the claims on `R`.
pub struct ScProving<'a> {
    /// The child, when the list has an SC consumer: public as
    /// [`ScWitness`] is.
    #[cfg(any(test, feature = "testing"))]
    pub witness: &'a [ScWitness<'a>],
    #[cfg(not(any(test, feature = "testing")))]
    pub(crate) witness: &'a [ScWitness<'a>],
    /// Each child's point off the block it commits ([`Sc::point`]),
    /// computed once by the caller, which the SC consumer's run reads. Empty
    /// without an SC consumer.
    pub points: &'a [ScPoint<F128>],
    /// Each child's fold `α`, LSB-first, off the block it commits at the
    /// query step's challenges ([`ScShape::challenges_of`]): what the query
    /// consumer's column folds read. Empty without an SC consumer.
    pub alphas: &'a [Vec<F128>],
    /// The claims on the views riding its rows.
    pub riders: &'a mut [Rider],
    /// The claims on `R`'s bit form, at its own cubes.
    pub rest: &'a [MatClaim],
    /// The owed claims among them that the child's block makes
    /// ([`ScChecking::joins`]).
    pub joins: &'a Joins,
}

/// What the consumers' check reads beyond their wires: the SC consumer's
/// committed block, the level's public input, the child's cell point, the
/// claims on the views riding the SC consumer's rows, the claims on `R`,
/// and the owed claims that join them.
pub struct ScChecking<'a, V> {
    /// The committed block's cells, as the level's domain reads them
    /// (`docs/recursion.md` §3.2); empty without an SC
    /// consumer.
    pub block: &'a [V],
    /// The proof's public input, its key's elements then its state's
    /// (`docs/recursion.md` §7.2): the child's inputs.
    pub public: &'a [V],
    /// Each child's fold `α`, LSB-first, off its block at the query
    /// step's challenges ([`ScShape::challenges_of`]). Empty without an SC
    /// consumer.
    pub alphas: &'a [Vec<V>],
    /// The claims on the views riding its rows.
    pub riders: &'a [RiderIn<V>],
    /// The claims on `R`'s bit form, at its own cubes, joint points
    /// `col ‖ row`.
    pub rest: &'a [MatClaim<V>],
    /// The owed claims its committed block makes that ride its rounds
    /// beside those ([`Joins`], `docs/recursion.md` §4.3).
    pub joins: &'a Joins,
}

impl ScProving<'static> {
    /// A list with no SC consumer.
    pub fn none() -> Self {
        Self { witness: &[], points: &[], alphas: &[], riders: &mut [], rest: &[], joins: &NO_JOINS }
    }
}

/// The owed claims nothing joins: a list with no SC consumer's.
static NO_JOINS: Joins = Joins { views: Vec::new(), rest: Vec::new() };

impl<V> ScChecking<'static, V> {
    /// A list with no SC consumer.
    pub fn none() -> Self {
        Self { block: &[], public: &[], alphas: &[], riders: &[], rest: &[], joins: &NO_JOINS }
    }
}

/// **What the SC consumer's check leaves**: the core's claims and the tile
/// claims ([`ScMade`], read out).
#[must_use = "the SC consumer's claims and tile claims: the level must discharge them"]
pub struct ScChecked<V> {
    /// The core's claims ([`ScClaims`]).
    pub claims: ScClaims<V>,
    /// The tile claims ([`Sc::claims`]).
    pub tiles: Vec<RegionClaim<V>>,
}

/// The folds' `α`, one slice a child.
///
/// # Errors
///
/// If there are none (a query check needs an SC consumer's committed `α`).
fn alphas_in<V>(alphas: &[Vec<V>]) -> Result<Vec<&[V]>, String> {
    if alphas.is_empty() {
        return Err("the query consumer reads α off the SC consumer's committed block, and there is none".into());
    }
    Ok(alphas.iter().map(Vec::as_slice).collect())
}

impl Consumer {
    /// The SC consumer this is, if it is one.
    pub fn system(&self) -> Option<&ScStep> {
        if let Consumer::Sc(sc) = self { Some(sc) } else { None }
    }

    /// The tiles this consumer claims, in its own order.
    pub fn tiles(&self, r: &Reads) -> Vec<TileId> {
        match self {
            Consumer::StandIn(s) => s.tiles.clone(),
            Consumer::Path(_) => Path::tiles(r).to_vec(),
            Consumer::Query(_) => Query::tiles(r).to_vec(),
            Consumer::Sc(c) => c.tiles(),
        }
    }

    /// The prover's run over the tiles of the group `w` walked: this
    /// consumer's phase on `p` (through the handle's sinks), and its claims
    /// with their values. `sc` is what only the group's SC consumer's prover
    /// holds.
    ///
    /// # Errors
    ///
    /// If a tile has no accessor decomposition on the tables' layout, or the
    /// SC consumer has no witness.
    pub fn prove<S: Sinks>(&self, p: &mut Prover<S>, tables: &HashTables, w: &Walk, sc: &mut ScProving<'_>) -> Result<Made, String> {
        match self {
            Consumer::StandIn(s) => {
                let points = s.points(&tables.layout, Constants::ring(), |n| p.challenges(n))?;
                let claims = s.tiles.iter().zip_eq(points).map(|(&region, point)| tables.claim(region, &point)).collect::<Result<Vec<_>, String>>()?;
                let values: Vec<F128> = claims.iter().map(|c| c.value).collect();
                bind::bind_values(p, &values);
                Ok(Made::tiles(claims))
            }
            Consumer::Path(d) => Ok(Made::tiles(Path::prove(p, tables, &w.reads, d)?)),
            Consumer::Query(s) => Query::prove(p, tables, w, &s.dims, &alphas_in(sc.alphas)?),
            Consumer::Sc(c) => c.prove(p, tables, sc),
        }
    }

    /// The verifier's run, in any domain: the same phase at the same
    /// transcript position, reading the consumer's messages off the stream,
    /// and the claims it leaves, on the tiles of the group `w` walked. `ctx`
    /// is what the group's query and SC consumers read beyond their messages
    /// ([`ScChecking`]).
    ///
    /// # Errors
    ///
    /// If the stream does not hold the consumer's messages, if the steering's
    /// relation fails, if a tile has no accessor decomposition on `layout`, or
    /// if the query check has no cell point to read `α` off.
    pub fn check<D: Domain>(&self, v: &mut Verifier<D>, layout: &HashLayout, w: &Walk, ctx: &ScChecking<'_, D::Val>) -> Result<Made<D::Val>, VerifyError> {
        match self {
            Consumer::StandIn(s) => {
                let k = v.constants();
                let points = s.points(layout, k, |n| v.challenges(n))?;
                let values = bind::read_values(v, s.tiles.len()).map_err(at("the stand-in consumer"))?;
                Ok(Made::tiles(s.tiles.iter().zip_eq(points).zip_eq(values).map(|((&region, point), value)| RegionClaim { region, point, value }).collect()))
            }
            Consumer::Path(dims) => {
                let claims = steering::run_steering(v, dims.path.log_bits, dims.path.log_levels, dims.path.log_queries)?;
                Ok(Made::tiles(Path::claims(&w.reads, dims, claims)))
            }
            Consumer::Query(s) => {
                let claims = query::run_query(v, &s.dims, &alphas_in(ctx.alphas)?)?;
                Ok(Made::tiles(Query::claims(w, v.constants(), &s.dims, claims)?))
            }
            Consumer::Sc(c) => c.check(v, ctx),
        }
    }
}

// ------------------------------------------------------ the whole list

/// **Each step's group** (`docs/lowering.md` §5.5, S3): a list holds one
/// step of each kind a group, the groups in group order, so a query-set,
/// path or System step is its kind's rank in the list. A stand-in names its
/// tiles itself and is group 0's.
pub fn groups_of(consumers: &[Consumer]) -> Vec<usize> {
    let kind = |c: &Consumer| std::mem::discriminant(c);
    consumers
        .iter()
        .enumerate()
        .map(|(k, c)| match c {
            Consumer::StandIn(_) => 0,
            _ => consumers[..k].iter().filter(|o| kind(o) == kind(c)).count(),
        })
        .collect()
}

/// The consumer list's refusal: who may claim a tile, and which tiles may
/// be claimed.
///
/// 1. No group has two steps of one kind: a group's System step hosts its
///    views ([`groups_of`]).
/// 2. No consumer lists a tile twice (how many claims it makes on one is
///    its protocol's).
/// 3. Real consumers may share a tile: each claim is discharged
///    (`PCS.Sel` is claimed by the steering and the query check).
/// 4. The stand-in shares no tile.
///
/// Every claimed tile must be expressible on `layout`.
///
/// # Errors
///
/// Naming the step past its groups, the first tile claimed twice, or the
/// first tile `layout` cannot express, with the layout's reason.
pub fn claimed(layout: &HashLayout, consumers: &[Consumer]) -> Result<(), String> {
    let stand_in = |c: &Consumer| matches!(c, Consumer::StandIn(_));
    let groups = groups_of(consumers);
    if let Some(k) = (0..consumers.len()).find(|&k| groups[k] >= layout.groups.len()) {
        return Err(format!("consumer {k} is a second step of its kind in a group: one a group, over {} groups", layout.groups.len()));
    }
    let tiles_of = |k: usize| consumers[k].tiles(&layout.groups[groups[k]].reads);
    for (k, c) in consumers.iter().enumerate() {
        let tiles = tiles_of(k);
        for (i, &region) in tiles.iter().enumerate() {
            let name = layout.spec(region).name;
            if tiles[..i].contains(&region) {
                return Err(format!("{name} is claimed twice (listed twice by consumer {k})"));
            }
            if !layout.expressible(region) {
                return Err(layout.local_bits(region).err().unwrap_or_else(|| format!("{name} is not expressible")));
            }
            let shared = (0..k).find(|&j| tiles_of(j).contains(&region) && (stand_in(&consumers[j]) || stand_in(c)));
            if let Some(j) = shared {
                return Err(format!("{name} is claimed twice (by consumers {j} and {k}): a stand-in shares no tile"));
            }
        }
    }
    Ok(())
}

/// **Every consumer's prover run, in list order**: the gathered, valued
/// claims, each step on its group's tiles with its group's `sc`.
///
/// # Errors
///
/// [`claimed`]'s refusal, a group without its `sc`, then any consumer's own.
pub fn prove_consumers<S: Sinks>(p: &mut Prover<S>, tables: &HashTables, consumers: &[Consumer], sc: &mut [ScProving<'_>]) -> Result<Claims, String> {
    claimed(&tables.layout, consumers)?;
    let mut claims = Claims::new();
    for (c, g) in consumers.iter().zip_eq(groups_of(consumers)) {
        morps_core::probe::mark(match c {
            Consumer::StandIn(_) => "stmt.cons.standin",
            Consumer::Path(_) => "stmt.cons.path",
            Consumer::Query(_) => "stmt.cons.query",
            Consumer::Sc(_) => "stmt.cons.sc",
        });
        let ctx = sc.get_mut(g).ok_or_else(|| format!("the consumers: no prover context for group {g}"))?;
        let made = c.prove(p, tables, &tables.layout.groups[g], ctx)?;
        claims.extend(&tables.layout, made)?;
    }
    Ok(claims)
}

/// Every consumer's verifier run, in list order, each reading its own
/// messages off the stream on its group's tiles, and the gathered claims.
/// `sc[g]` is what group `g`'s query and SC consumers read beyond their
/// messages ([`ScChecking`]).
///
/// # Errors
///
/// [`claimed`]'s refusal, a group without its `sc`, then any consumer's own.
pub fn check_consumers<D: Domain>(
    v: &mut Verifier<D>,
    layout: &HashLayout,
    consumers: &[Consumer],
    sc: &[ScChecking<'_, D::Val>],
) -> Result<Claims<D::Val>, VerifyError> {
    claimed(layout, consumers)?;
    let mut claims = Claims::new();
    for (c, g) in consumers.iter().zip_eq(groups_of(consumers)) {
        // A phase mark a consumer (`morps_core::probe`): names only.
        morps_core::probe::mark(match c {
            Consumer::StandIn(_) => "v.consumer.stand_in",
            Consumer::Query(_) => "v.consumer.query",
            Consumer::Path(_) => "v.consumer.path",
            Consumer::Sc(_) => "v.consumer.sc",
        });
        let ctx = sc.get(g).ok_or_else(|| VerifyError::Setup(format!("the consumers: no context for group {g}")))?;
        let made = c.check(v, layout, &layout.groups[g], ctx)?;
        claims.extend(layout, made)?;
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::sym::{Native, Plain};
    use morps_iop::keccak::region::fixtures::{duplex_layout, duplex_workload, expressible_on};

    fn stand_in(tiles: &[TileId]) -> Consumer {
        Consumer::StandIn(StandIn { tiles: tiles.to_vec() })
    }

    /// **Who may claim a tile.** One consumer listing a tile twice, a
    /// stand-in beside another consumer on one tile (either order, and
    /// two stand-ins), and `Path.Children` on a one-level path are each
    /// refused, by name; a stand-in split from the others is not, and
    /// the steering and the query check may share `PCS.Sel`.
    /// **A step's group is its rank among its kind** (`docs/lowering.md`
    /// §5.5): over two groups, each group's query and path steps claim its
    /// own tiles, and a third step of a kind is refused.
    #[test]
    fn each_group_has_one_step_of_a_kind() {
        let h = morps_iop::keccak::region::fixtures::two_groups_workload(&[F128::ONE, F128::ONE]).tables.layout;
        // Who may claim a tile reads no dimension of the query check.
        let dims = QueryDims { nu: 2, log_row_len: 2, log_encode_len: 3, log_queries: 0, live_queries: 1, log_elems: 1, path_levels: 1, lg_k: 0 };
        let step =
            |g: usize| (Consumer::Query(SetStep { dims, alphas: Vec::new() }), Consumer::Path(crate::recursion::lower::path(&h, g).expect("a path step")));
        let ((q0, p0), (q1, p1)) = (step(0), step(1));
        let list = [q0.clone(), q1, p0.clone(), p1];
        assert_eq!(groups_of(&list), [0, 1, 0, 1]);
        claimed(&h, &list).expect("one step of a kind a group");
        assert_eq!(list[1].tiles(&h.groups[1].reads), Query::tiles(&h.groups[1].reads).to_vec(), "group 1's own tiles");
        let err = claimed(&h, &[list.to_vec(), vec![p0]].concat()).unwrap_err();
        assert!(err.contains("a second step of its kind"), "{err}");
    }

    #[test]
    fn who_may_claim_a_tile() {
        let layout = duplex_layout();
        let all = expressible_on(&layout);
        claimed(&layout, &[stand_in(&all)]).expect("every expressible tile, once");
        claimed(&layout, &[stand_in(&all[..2]), stand_in(&all[2..])]).expect("split between two");

        let err = claimed(&layout, &[stand_in(&all), stand_in(&all[..1])]).unwrap_err();
        assert!(err.contains("claimed twice") && err.contains(layout.spec(all[0]).name), "{err}");
        let err = claimed(&layout, &[stand_in(&[all[1], all[1]])]).unwrap_err();
        assert!(err.contains("claimed twice") && err.contains(layout.spec(all[1]).name), "{err}");

        let short = morps_iop::keccak::region::fixtures::one_level_layout();
        let err = claimed(&short, &[stand_in(&[short.groups[0].reads.node_child])]).unwrap_err();
        assert!(err.starts_with("Path.Children"), "{err}");

        // A layout on which every tile of both real consumers is
        // expressible: four 128-bit rows fold with the opening's two
        // rounds.
        let hiding = morps_iop::keccak::region::fixtures::small_hiding_layout(64);
        let path = Consumer::Path(crate::recursion::lower::path(&hiding, 0).expect("the path's dims"));
        // Who may claim a tile reads no dimension.
        let dims = QueryDims { nu: 2, log_row_len: 2, log_encode_len: 3, log_queries: 0, live_queries: 1, log_elems: 1, path_levels: 1, lg_k: 0 };
        let query = Consumer::Query(SetStep { dims, alphas: Vec::new() });
        claimed(&hiding, &[query.clone(), path.clone()]).expect("the two real consumers share PCS.Sel");
        claimed(&hiding, &[path.clone(), query.clone()]).expect("in either order");
        for real in [&path, &query] {
            for region in real.tiles(&hiding.groups[0].reads) {
                for list in [[real.clone(), stand_in(&[region])], [stand_in(&[region]), real.clone()]] {
                    let err = claimed(&hiding, &list).unwrap_err();
                    assert!(err.contains("claimed twice") && err.contains(hiding.spec(region).name), "{err}");
                }
            }
        }
    }

    /// The stand-in's claims are the table's, and they arrive valued: the
    /// prover's claims are true of the tables, the verifier lands on the same
    /// claims in each side's order, and a stream from another list is refused.
    #[test]
    fn the_stand_ins_claims_arrive_valued_on_both_sides() {
        let w = duplex_workload();
        let layout = &w.tables.layout;
        // Mixed sides, to check the gathering keeps each side's order.
        let tiles: Vec<TileId> = expressible_on(layout).into_iter().rev().collect();
        let consumers = [stand_in(&tiles)];

        let mut p = Prover::new(b"consumer-stand-in", Plain);
        let mut none = ScProving::none();
        let claims = prove_consumers(&mut p, &w.tables, &consumers, std::slice::from_mut(&mut none)).expect("proves");
        claims.preimages.verify_against(&w.tables).expect("the Preimages claims are true");
        claims.hashes.verify_against(&w.tables).expect("the Hashes claims are true");
        assert_eq!(claims.preimages.claims.len() + claims.hashes.claims.len(), tiles.len());
        let order = |set: &ClaimSet, side: Side| {
            let want: Vec<TileId> = tiles.iter().copied().filter(|&r| layout.spec(r).side == side).collect();
            assert_eq!(set.claims.iter().map(|c| c.region).collect::<Vec<_>>(), want);
        };
        order(&claims.preimages, Side::Preimages);
        order(&claims.hashes, Side::Hashes);

        let mut v = Verifier::new(b"consumer-stand-in", Native, morps_core::wire::ProofReader::new(p.log()));
        let got = check_consumers(&mut v, layout, &consumers, &[ScChecking::none()]).expect("checks");
        v.finish().expect("the stream ends where the check does");
        assert_eq!(morps_core::claim::MapVal::read_out(&got), claims, "both sides hold one set of valued claims");

        let mut v = Verifier::new(b"consumer-stand-in", Native, morps_core::wire::ProofReader::new(p.log()));
        let err = check_consumers(&mut v, layout, &[stand_in(&tiles[1..])], &[ScChecking::none()]).and_then(|_| v.finish()).unwrap_err();
        assert_eq!(err, morps_core::StreamError::Trailing.into());
    }
}
