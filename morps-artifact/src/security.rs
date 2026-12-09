//! What an opening is worth: the soundness formula (`docs/pcs-interface.md`
//! §9) and the numbers it is priced on, read off a PCS ([`OpeningDims`])
//! or off a tape ([`OpeningDims::of_set`]).

use morps_core::channel::Tag;
use morps_core::query::QuerySet;
use morps_core::trace::{Event, Tape};

// ------------------------------------------------------- soundness formula
//
// `docs/pcs-interface.md` §9 is the normative statement; the numbers are
// [DKT26] Thm 5.12's line mutual correlated agreement up to Johnson (any
// characteristic, any evaluation set), made row-count-free by [Jo26a] Thm
// 4.4, and used round by round as in the proof of [DKT26] Cor 7.8.

/// Bits of one challenge: every opening challenge is an `F_{2^128}` element.
pub const CHALLENGE_BITS: f64 = 128.0;

/// Out-of-domain samples a fold round, `m` (`docs/beep-opening.md` §6.2).
pub const SAMPLES: usize = 2;

/// The query phase's default grind budget (`docs/pcs-interface.md` §9): the
/// requested grind that picks the query count. The schedule grinds only what
/// the chosen count leaves to reach the target (`Shape::query_grind`).
pub const DEFAULT_QUERY_GRIND: u32 = 16;

/// Slack on a bit count before it is rounded up to a grind, and on a class's
/// worth against the target: `⌈target − bits⌉` of a difference that is an
/// integer up to floating-point noise must not round up a whole bit
/// ([`grind_to`]), and the class it leaves exactly at the target must still
/// pass (`Shape::challenge_classes`).
pub const BITS_TOLERANCE: f64 = 1e-9;

/// The Johnson slack `η`: the proximity radius is `1 − √ρ₋ − η`, `ρ₋ =
/// (K−1)/n`. A parameter of the search (`SearchOpts::eta`); the default is
/// [`DEFAULT_ETA`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Eta {
    /// `η = √ρ₋ / d`: the slack scales with the rate. At `d = 6`, `m = 3` and
    /// `t = 3.5`, the clamp of \[DKT26\] Thm 5.12, so a larger slack buys no
    /// fold bits and only costs queries.
    RootRhoOver(f64),
    /// A fixed `η`.
    Fixed(f64),
}

impl Eta {
    /// `η` at `ρ₋`.
    pub fn at(&self, rho_minus: f64) -> f64 {
        match *self {
            Eta::RootRhoOver(d) => rho_minus.sqrt() / d,
            Eta::Fixed(e) => e,
        }
    }
}

/// The default slack, `η = √ρ₋/6` (`docs/pcs-interface.md` §9).
pub const DEFAULT_ETA: Eta = Eta::RootRhoOver(6.0);

/// **A deployed security target**: what every challenge class of a deployed
/// proof's opening reaches at [`DEFAULT_ETA`] (`docs/soundness-plan.md` §3).
/// It selects a shape and a floor, never a protocol: a proof at either is
/// the same opening at other numbers. The default is the shape search's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    /// 100 bits: the row rounds do not grind.
    Bits100,
    /// 120 bits.
    #[default]
    Bits120,
}

impl Target {
    /// Every deployed target, the lowest first.
    pub const ALL: [Self; 2] = [Self::Bits100, Self::Bits120];

    /// Its bits.
    pub fn bits(self) -> f64 {
        match self {
            Self::Bits100 => 100.0,
            Self::Bits120 => 120.0,
        }
    }
}

/// The proximity parameters of one code `RS[n, K]` at slack `η`, and the
/// bounds of \[DKT26\] Thm 5.12 read off them (`docs/pcs-interface.md` §9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proximity {
    /// `n`, the codeword length.
    pub n: usize,
    /// `K`, the message length.
    pub k: usize,
    /// `ρ₋ = (K − 1)/n`.
    pub rho_minus: f64,
    /// `η`.
    pub eta: f64,
    /// `m = max(⌈√ρ₋/(2η)⌉, 3)`.
    pub m: u32,
    /// `A = ⌈(√ρ₋ + η)·n⌉`, the agreement threshold.
    pub agreement: usize,
}

impl Proximity {
    /// The parameters at `(n, K, η)`, or `None` when the radius
    /// `1 − √ρ₋ − η` is not positive (or `K < 2`).
    pub fn new(n: usize, k: usize, eta: Eta) -> Option<Self> {
        if k < 2 || k >= n {
            return None;
        }
        let rho_minus = (k - 1) as f64 / n as f64;
        let eta = eta.at(rho_minus);
        let root = rho_minus.sqrt();
        if eta.is_nan() || eta <= 0.0 || root + eta >= 1.0 {
            return None;
        }
        // The ratio is exactly 3 at the default slack; the tolerance keeps
        // a rounding error from making it 4.
        let m = ((root / (2.0 * eta) - 1e-9).ceil() as u32).max(3);
        let agreement = ((root + eta) * n as f64).ceil() as usize;
        Some(Self { n, k, rho_minus, eta, m, agreement })
    }

    /// `t = m + ½`.
    pub fn t(&self) -> f64 {
        self.m as f64 + 0.5
    }

    /// `log₂ |E|`, \[DKT26\] Thm 5.12's closed form `|E| < (8/3)·n·t³/ρ₋`: the
    /// exceptional challenges of one line, and by \[Jo26a\] Thm 4.4 of the
    /// interleaved code at any row count. (The theorem's exact count, its
    /// eq. (88), is about one bit smaller; the closed form is a strict upper
    /// bound whatever the rounding.)
    pub fn log_exceptional(&self) -> f64 {
        (8.0 / 3.0 * self.n as f64 * self.t().powi(3) / self.rho_minus).log2()
    }

    /// `B_jet = ⌈t/√ρ₋⌉ − 1`, the theorem's list bound at `A`.
    pub fn b_jet(&self) -> usize {
        ((self.t() / self.rho_minus.sqrt()).ceil() as usize).saturating_sub(1)
    }

    /// The list size at `A`: the smaller of [`Self::b_jet`] and the Johnson
    /// form `n(A − K + 1)/(A² − n(K − 1))`.
    pub fn list_size(&self) -> usize {
        let (n, a, k) = (self.n as f64, self.agreement as f64, self.k as f64);
        let den = a * a - n * (k - 1.0);
        let johnson = if den > 0.0 { (n * (a - k + 1.0) / den).floor() as usize } else { usize::MAX };
        self.b_jet().min(johnson).max(1)
    }

    /// `δn = n − A`, the relaxation's distance in symbols.
    fn delta_n(&self) -> f64 {
        (self.n - self.agreement) as f64
    }

    /// One row-sumcheck round's bits before grinding, BEEP's second
    /// error: `128 − log₂(δn + 1 + 2L)` (`docs/beep-opening.md` §4.3).
    pub fn fold_round_bits(&self) -> f64 {
        CHALLENGE_BITS - (self.delta_n() + 1.0 + 2.0 * self.list_size() as f64).log2()
    }

    /// One fold round's samples' bits, the worst round's (`docs/beep-opening.md`
    /// §6.2, §4.1): `−log₂(κ₁ + ε_uniq)`, `κ₁ = (M·L)³·ε_ev^m/(δn + 1)²` and
    /// `ε_uniq = L²/2·ε_ev²`, `ε_ev = (2^{n_1} − 1)/|F|`, `M` the exceptional
    /// count ([`Self::log_exceptional`]), `n_1 = ν − 1 + ν_c` round 1's
    /// evader degree bound.
    pub fn sample_bits(&self, n_1: usize) -> f64 {
        let log_ev = (2f64.powi(n_1 as i32) - 1.0).log2() - CHALLENGE_BITS;
        let log_l = (self.list_size() as f64).log2();
        let kappa = 3.0 * (self.log_exceptional() + log_l) + SAMPLES as f64 * log_ev - 2.0 * (self.delta_n() + 1.0).log2();
        let uniq = 2.0 * log_l - 1.0 + 2.0 * log_ev;
        let (hi, lo) = (kappa.max(uniq), kappa.min(uniq));
        -(hi + (1.0 + 2f64.powf(lo - hi)).log2())
    }

    /// One query's bits: `−log₂(A/n)`.
    pub fn per_query_bits(&self) -> f64 {
        -(self.agreement as f64 / self.n as f64).log2()
    }
}

/// Grind bits that lift a challenge worth `bits` to `target`:
/// `max(0, ⌈target − bits⌉)`, the difference taken [`BITS_TOLERANCE`] low
/// so an integer one does not round up through floating-point noise.
pub fn grind_to(target: f64, bits: f64) -> u32 {
    (target - bits - BITS_TOLERANCE).ceil().max(0.0) as u32
}

/// One class of the opening's challenges, priced
/// (`Shape::challenge_classes`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChallengeClass {
    /// Which challenges.
    pub name: &'static str,
    /// How many of them: rounds, or the query squeezes (one class: the
    /// queries are priced together).
    pub count: usize,
    /// `log₂` of the bad-event count one challenge of the class meets
    /// (for the queries, `log₂` of the acceptance probability's inverse
    /// times `2^128`: `128 − t·per_query`).
    pub exceptional_bits: f64,
    /// The grind each challenge of the class carries.
    pub grind: u32,
    /// `128 − exceptional_bits + grind`: what one challenge is worth.
    pub total: f64,
}

impl ChallengeClass {
    fn of(name: &'static str, count: usize, exceptional_bits: f64, grind: u32) -> Self {
        Self { name, count, exceptional_bits, grind, total: CHALLENGE_BITS - exceptional_bits + grind as f64 }
    }
}

/// **Why a PCS does not reach a security target**
/// (`Pcs::reaches`).
#[derive(Clone, Copy, Debug)]
pub enum Insecure {
    /// A class of the opening's challenges is worth less than the target.
    Short {
        /// The class ([`ChallengeClass::name`]).
        class: &'static str,
        /// Its challenges.
        count: usize,
        /// What one of them is worth ([`ChallengeClass::total`]).
        bits: f64,
        /// The target.
        target: f64,
    },
    /// The rate leaves no positive proximity radius.
    NoRadius {
        /// The domain's `log₂`.
        log_domain: usize,
        /// The message length.
        msg_len: usize,
    },
}

impl PartialEq for Insecure {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Short { class: a, count: n, bits: b, target: t }, Self::Short { class: a2, count: n2, bits: b2, target: t2 }) => {
                a == a2 && n == n2 && b.to_bits() == b2.to_bits() && t.to_bits() == t2.to_bits()
            }
            (Self::NoRadius { log_domain: d, msg_len: k }, Self::NoRadius { log_domain: d2, msg_len: k2 }) => d == d2 && k == k2,
            _ => false,
        }
    }
}

impl Eq for Insecure {}

impl std::fmt::Display for Insecure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short { class, count, bits, target } => write!(f, "{class} × {count} is worth {bits:.2} bits, short of {target}"),
            Self::NoRadius { log_domain, msg_len } => write!(f, "a domain of 2^{log_domain} leaves no positive radius at a message of {msg_len}"),
        }
    }
}

impl std::error::Error for Insecure {}

/// **What an opening's challenges are worth**: every class
/// ([`challenge_classes_at`]) and the weakest of them. A report, not a
/// verdict: the decider and the setups' callers show it beside a verdict
/// (`docs/pcs-interface.md` §9); [`Self::reaches`] compares it with a target.
#[derive(Clone, Debug, PartialEq)]
pub struct Security {
    /// Every class, in transcript order: never empty, which [`Self::at`],
    /// its one constructor, ensures.
    classes: Vec<ChallengeClass>,
}

impl Security {
    /// The report at an opening's numbers ([`challenge_classes_at`]'s
    /// arguments): a PCS's own (`Pcs::security`) or a tape's
    /// ([`OpeningDims::of_set`]).
    ///
    /// # Errors
    ///
    /// [`Insecure::NoRadius`] if the rate leaves no positive radius.
    pub fn at(d: &OpeningDims, eta: Eta) -> Result<Self, Insecure> {
        let classes = challenge_classes_at(d, eta);
        if classes.is_empty() {
            return Err(Insecure::NoRadius { log_domain: d.log_domain, msg_len: d.row });
        }
        Ok(Self { classes })
    }

    /// Every class, in transcript order (never empty).
    pub fn classes(&self) -> &[ChallengeClass] {
        &self.classes
    }

    /// The class worth least: the opening's round-by-round security.
    pub fn weakest(&self) -> &ChallengeClass {
        self.classes.iter().min_by(|a, b| a.total.total_cmp(&b.total)).expect("a report has a class")
    }

    /// The bits the weakest class reaches.
    pub fn bits(&self) -> f64 {
        self.weakest().total
    }

    /// **The report compared with `target`**: the weakest class worth
    /// `target` at least, up to [`BITS_TOLERANCE`].
    ///
    /// # Errors
    ///
    /// [`Insecure::Short`] naming the weakest class if it falls short (with
    /// several short, the weakest, not the first in transcript order).
    pub fn reaches(&self, target: f64) -> Result<(), Insecure> {
        let c = self.weakest();
        if c.total + BITS_TOLERANCE < target {
            return Err(Insecure::Short { class: c.name, count: c.count, bits: c.total, target });
        }
        Ok(())
    }
}

impl std::fmt::Display for Security {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.2} bits, weakest class {}", self.bits(), self.weakest().name)
    }
}

/// **The opening's challenge classes at its numbers `d`**
/// (`Shape::challenge_classes`, which is this at its own): the row of
/// `d.row` coefficients, a domain of `2^d.log_domain`, `ν` row rounds and
/// `ν_c` column rounds, `d.n_queries` queries, the grinds and the Johnson
/// slack `eta`. Empty when the rate leaves no positive radius.
pub fn challenge_classes_at(d: &OpeningDims, eta: Eta) -> Vec<ChallengeClass> {
    let Some(p) = Proximity::new(1usize << d.log_domain, d.row, eta) else { return Vec::new() };
    let (nu, nu_c) = (d.row_rounds, d.rounds - d.row_rounds);
    // The samples, priced at round 1's evader, the widest
    // (`docs/beep-opening.md` §4.3).
    let sample = CHALLENGE_BITS - p.sample_bits(nu.saturating_sub(1) + nu_c);
    let fold = CHALLENGE_BITS - p.fold_round_bits();
    // A batch is drawn after the next round's samples fixed the folded
    // word's list to one element (§4.2): `1/|F|`.
    let batch = 0.0;
    // A column round follows `ū`: a degree-2 round on sent data, no list.
    let column = 2f64.log2();
    let queries = CHALLENGE_BITS - d.n_queries as f64 * p.per_query_bits();
    vec![
        ChallengeClass::of("sample", nu, sample, 0),
        ChallengeClass::of("fold round", nu, fold, d.fold_grind_bits),
        ChallengeClass::of("batch", nu, batch, 0),
        ChallengeClass::of("column round", nu_c, column, 0),
        ChallengeClass::of("queries", d.n_queries, queries, d.grind_bits),
    ]
}

// ------------------------------------------------ the opening's schedule

/// An opening's proof-of-work: the query phase's grind and every row
/// round's (`docs/pcs-interface.md` §9, `docs/hash-function.md` §5.1). Each
/// is at most 64 bits, a challenge's lane 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grind {
    /// Bits of the query phase's grind, on the first query challenge.
    pub query: u32,
    /// Bits of every row-sumcheck round's grind, on the challenge after
    /// `α_i`. `0` sends no `FoldNonce`.
    pub fold: u32,
}

impl From<u32> for Grind {
    /// A query grind alone ([`Grind::query`]).
    fn from(bits: u32) -> Self {
        Self::query(bits)
    }
}

impl Grind {
    /// A query grind of `bits` and no fold grind.
    pub const fn query(bits: u32) -> Self {
        Self { query: bits, fold: 0 }
    }
    /// A query grind of `query` bits and a fold grind of `fold` a round.
    pub const fn new(query: u32, fold: u32) -> Self {
        Self { query, fold }
    }
}

/// The numbers an opening's transcript depends on, and nothing else does
/// (`Pcs::opening_dims`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpeningDims {
    /// The orbit message's width `w`: `w / 8` ring-switch chunks
    /// (`shat_msgs`) and `log₂ w` `r''` challenges. 128 for every opening
    /// the PCS makes (`Layout::opening_dims`); a hand-written schedule may state a
    /// smaller one to keep its transcript short (a fixture's).
    pub width: usize,
    /// `ν + ν_c`, the opening's sumcheck rounds, one
    /// [`RoundPair`](morps_core::channel::RoundPair) and one challenge each.
    pub rounds: usize,
    /// `ν`, the first [`Self::rounds`]: the row rounds, each followed by a
    /// `FoldNonce` when [`Self::fold_grind_bits`] is positive.
    pub row_rounds: usize,
    /// `K`, the row `ū`'s length, a multiple of eight.
    pub row: usize,
    /// `log₂` of the codeword length: the bits of a challenge a position reads.
    pub log_domain: usize,
    /// `t`, the query squeezes (at least one: the first carries the grind bits).
    pub n_queries: usize,
    /// `g`, the grind bits (the low `g` bits of lane 1 of the first query
    /// challenge must be zero, `docs/hash-function.md` §5.1); `≤ 64`. No event
    /// depends on it.
    pub grind_bits: u32,
    /// `g_fold`, every row round's grind bits (the low `g_fold` bits of lane
    /// 1 of the challenge after `α_i`); `≤ 64`. Positive, it adds a
    /// `FoldNonce` and a squeeze to each row round.
    pub fold_grind_bits: u32,
}

impl OpeningDims {
    /// **The opening's numbers, read off its query set** (`docs/proof-format.md`
    /// §3.4; §11 L10): the queries and their position bits, the row (the
    /// set's message), the row rounds (its point), the column rounds (the
    /// clear `RoundPair` reads past them) and its grinds, the fold's none
    /// when it has no round.
    pub fn of_set(q: &QuerySet, tape: &Tape) -> Self {
        let pair = Tag::RoundPair as u8;
        let rounds = tape.reads().filter(|e| matches!(e, Event::ReadClear { tag, .. } if *tag == pair)).count();
        Self {
            width: morps_field::PACKING,
            rounds,
            row_rounds: q.point.len(),
            row: q.message().len(),
            log_domain: q.log_domain as usize,
            n_queries: q.queries.len(),
            grind_bits: u32::from(q.grind),
            fold_grind_bits: if q.point.is_empty() { 0 } else { u32::from(q.fold_grind) },
        }
    }

    /// The opening's [`Grind`].
    pub fn grind(&self) -> Grind {
        Grind::new(self.grind_bits, self.fold_grind_bits)
    }

    /// **The opening's stream, stated once**: its reads and draws in the
    /// order `ligero::protocol`'s two verifier halves drive them
    /// (`docs/pcs-interface.md` §3.3): `λ`, the `SHatHead` and `w/8 − 1`
    /// `SHat`, the `log₂ w` of `r''`, each round's `RoundPair` (a row
    /// round's `FoldNonce` after it when the fold grinds) and its challenge
    /// (and the grind's), with the `K/8` of `ū` after the row rounds and
    /// before the column rounds, then the `PowNonce` and the `t` queries.
    /// After each row round but the last come two samples, their
    /// `SampleAnswers` and two batches; after `ū`, two batches
    /// (`docs/beep-opening.md` §3.2; round 1's samples are the
    /// commitment's, not the opening's). A hand-written schedule and a proof
    /// decoder walk it; the verifier's phases are pinned to it by the
    /// schedule tests.
    pub fn events(self) -> impl Iterator<Item = OpeningEvent> {
        use OpeningEvent::{Draw, Read};
        use std::iter::{once, repeat_n};
        let pair = |d| [Draw(d), Draw(d)];
        let round = move |i| {
            let (row, g) = (i < self.row_rounds, i < self.row_rounds && self.fold_grind_bits > 0);
            let draw = Draw(if row { OpeningDraw::Alpha } else { OpeningDraw::Column });
            let sampled = i + 1 < self.row_rounds;
            let samples = sampled.then(|| pair(OpeningDraw::Sample).into_iter().chain(once(Read(Tag::SampleAnswers))).chain(pair(OpeningDraw::Batch)));
            [Some(Read(Tag::RoundPair)), g.then_some(Read(Tag::FoldNonce)), Some(draw), g.then_some(Draw(OpeningDraw::FoldGrind))]
                .into_iter()
                .flatten()
                .chain(samples.into_iter().flatten())
        };
        once(Draw(OpeningDraw::Lambda))
            .chain(once(Read(Tag::SHatHead)))
            .chain(repeat_n(Read(Tag::SHat), self.width / Tag::SHat.arity() - 1))
            .chain(repeat_n(Draw(OpeningDraw::Switch), self.width.trailing_zeros() as usize))
            .chain((0..self.row_rounds).flat_map(round))
            .chain(repeat_n(Read(Tag::UBar), self.row.div_ceil(Tag::UBar.arity())))
            .chain(pair(OpeningDraw::Batch).into_iter().filter(move |_| self.row_rounds > 0))
            .chain((self.row_rounds..self.rounds).flat_map(round))
            .chain(once(Read(Tag::PowNonce)))
            .chain(repeat_n(Draw(OpeningDraw::Query), self.n_queries))
    }
}

/// One step of an opening's stream ([`OpeningDims::events`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningEvent {
    /// A clear message of this kind is read.
    Read(Tag),
    /// A challenge is drawn.
    Draw(OpeningDraw),
}

/// What an opening's challenge is ([`OpeningEvent::Draw`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningDraw {
    /// The batch's `λ`.
    Lambda,
    /// One of `r''`'s `log₂ w`.
    Switch,
    /// A row round's `α_i`.
    Alpha,
    /// A column round's.
    Column,
    /// A ground row round's second, whose lane 1 carries its grind bits.
    FoldGrind,
    /// One of a row round's two out-of-domain samples `z_j`
    /// (`docs/beep-opening.md` §3.2).
    Sample,
    /// One of a row round's two batches `γ_j`.
    Batch,
    /// A query.
    Query,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A fold of no round grinds nothing**: a set of one row, no point,
    /// states no fold grind bits whatever its `fold_grind`.
    #[test]
    fn a_fold_of_no_round_reports_no_grind() {
        let target = morps_core::query::Target::Code { matrix: 0, message: 0..1 };
        let q = QuerySet { root: 0..2, queries: 0..1, log_domain: 1, grind: 0, rows: 1, salted: false, point: vec![], fold_grind: 64, target };
        assert_eq!(OpeningDims::of_set(&q, &Tape::default()).fold_grind_bits, 0);
        let q = QuerySet { rows: 2, point: vec![0], ..q };
        assert_eq!(OpeningDims::of_set(&q, &Tape::default()).fold_grind_bits, 64);
    }

    /// **An integer shortfall does not round up**: `⌈target − bits⌉` of a
    /// difference that is a whole number up to floating-point noise is that
    /// number, and the class it leaves at the target passes.
    #[test]
    fn an_integer_shortfall_grinds_exactly() {
        let per_q = 0.1f64;
        let bits = (0..810).map(|_| per_q).sum::<f64>(); // 81 bits, summed with noise
        assert_ne!(bits, 81.0, "the sum carries rounding noise");
        assert_eq!(grind_to(100.0, bits), 19);
        assert_eq!(grind_to(100.0, 81.0), 19);
        assert_eq!(grind_to(100.0, 81.0 - 1e-12), 19);
        assert_eq!(grind_to(100.0, 80.999), 20);
        assert_eq!(grind_to(100.0, 120.0), 0);
        assert!(128.0 - (128.0 - bits) + 19.0 >= 100.0 - BITS_TOLERANCE);
    }
}
