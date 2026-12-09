//! The honest deployed workload: a real child's opening, read back from
//! the child's own proof.
//!
//! The deployed proof re-runs every hash of its children's openings (one
//! child at `S`, two at `S₂`, `docs/recursion.md` §10): each
//! child's Fiat–Shamir duplex, one leaf hash per query and the Merkle path
//! above each leaf. This module fills those classes with what each child
//! computed, each child's in its own copy of the instance axis. Not
//! protocol code: [`super::case::workload_in`] calls [`hashes`], and the
//! fixed-point chain fills its children's witnesses here ([`plan`],
//! [`reloaded`], [`filled`]).
//!
//! All three come from the child's own run over its proof file's stream and
//! trailer (`docs/proof-format.md` §5), the one that fills its witness
//! ([`Child::run`], [`child_run`]): its atoms, and every permutation its
//! sponge and its tables ran, recorded (`morps_hash::Record`,
//! [`morps_core::query::RecordStates`]). The parent permutes nothing of the
//! child's a second time (`docs/setup-phase.md` §3.2).
//!
//! * **The transcript** is the run's sponge, recorded.
//! * **The leaves** are the child's opened columns, one per query in
//!   squeeze order, repeats included, salted as the child's commitment
//!   salted them: the run's `hash` record's instances.
//! * **The path nodes** are each query's Merkle path up to the cap level,
//!   node `(level d, query q)` at hash `path_levels·q + d`: the run's
//!   `merkle.path` record's instances. The run refuses a path that does not
//!   reach the cap entry its position selects (`pcs merkle`).
//! * **The cap** has no class: it is the first thing the child's
//!   transcript absorbs ([`morps_core::cs::read_commitment`]).

use crate::wiring::padded::{self, Block, Plan};
use morps_artifact::artifact::Content;
use morps_artifact::calls::Answers;
use morps_artifact::family::RoleId;
use morps_artifact::file::ProofFile;
use morps_core::absorb;
use morps_core::claim::DeferredCall;
use morps_core::code::OpeningCode;
use morps_core::interp::{self, Atoms};
use morps_core::leaf::LINEAR_MAP;
use morps_core::query::RecordStates;
use morps_core::sym::Leaf;
use morps_core::trace::{LeafCall, Tape};
use morps_core::transcript::{Keyed, Transcript};
use morps_core::{F128, VerifyError};
use morps_field::ELEM_BYTES;
use morps_field::ZipEq;
use morps_hash::Record;
use morps_sumcheck::accumulate::MatrixMleLeaf;
use std::sync::Arc;

use morps_iop::keccak::classes::{CLASS_COUNT, TRANSCRIPT};
use morps_iop::keccak::dense::DenseBox;
use morps_iop::keccak::sponge::Absorbed;

use super::consumer::ScMatrices;
use super::owed::OwedObject;
use morps_iop::keccak::region::fixed::{FixedLeaf, FixedVector};
use morps_iop::keccak::region::layout::HashLayout;
#[cfg(any(test, feature = "fixtures"))]
use morps_iop::keccak::region::opening::Duplex;

/// **A child level, proved and checked**: what the honest workload is
/// read from. Its shape's fields read through it (`Deref`). Only this
/// crate builds or edits one, so a caller holds a child its own run
/// filled ([`filled`]), or a filler (`docs/setup-phase.md` §3.3).
#[derive(Clone)]
pub struct Child {
    /// Its shape, shared by the children of one key.
    pub(crate) shape: Arc<ChildShape>,
    /// The child's proof as its file carries it (`docs/proof-format.md` §5.4):
    /// the stream its verifier reads (cap first, nonce last) and the trailer
    /// (opened columns and siblings).
    pub(crate) proof: ProofFile,
    /// Its witness `z`, filled from the child's proof ([`fill`]); the
    /// parent commits its `Aux` block ([`Child::aux`]).
    pub(crate) z: Vec<F128>,
    /// The run `z` was filled from ([`ChildRun`]), which [`hashes`] reads.
    pub(crate) run: ChildRun,
}

/// **What a child's own run over its proof leaves its parent**
/// ([`child_run`]): the run's atoms (every element read, cap first; every
/// challenge) and every permutation it ran, its sponge's and its tables'
/// (the leaves and the path nodes), recorded. Empty for a filler, which no
/// parent replays.
#[derive(Clone, Debug, Default)]
pub struct ChildRun {
    /// The compiled tape's atoms over the proof.
    pub atoms: Atoms<F128>,
    /// Its transcript's permutations, in order.
    pub transcript: Arc<Record>,
    /// Its tables' hashes' permutations, hash after hash.
    pub hashes: Arc<Record>,
    /// Each class's hashes (by tag), in the order made: `hashes`' range of each.
    pub classes: std::collections::BTreeMap<u8, Vec<std::ops::Range<u32>>>,
    /// The challenge its sponge squeezes next, after the whole level and its
    /// opening.
    #[cfg(any(test, feature = "testing"))]
    pub after: F128,
}

impl std::ops::Deref for Child {
    type Target = ChildShape;
    fn deref(&self) -> &ChildShape {
        &self.shape
    }
}

impl Child {
    /// The `Aux` block of the child's verifier's witness: one cell per gate,
    /// in gate order ([`Block::Aux`]).
    pub fn aux(&self) -> &[F128] {
        let w = &self.plan.widths;
        let at = w.offset(Block::Aux) as usize;
        &self.z[at..at + w.aux as usize]
    }

    /// Its proof, as its file carries it.
    pub fn proof(&self) -> &ProofFile {
        &self.proof
    }

    /// The challenge its native verifier squeezes after its whole level.
    #[cfg(any(test, feature = "testing"))]
    pub fn after(&self) -> F128 {
        self.run.after
    }

    /// Its witness `z`, filled from its proof.
    pub fn z(&self) -> &[F128] {
        &self.z
    }

    /// The run its witness was filled from.
    pub fn run(&self) -> &ChildRun {
        &self.run
    }

    /// Its witness, to move a cell of: a test's tampered child.
    #[cfg(any(test, feature = "testing"))]
    pub fn z_mut(&mut self) -> &mut [F128] {
        &mut self.z
    }
}

/// A child level's shape: a [`Child`] less its proof, its witness and its
/// sponge's last challenge — everything a parent's shape is a function of
/// (`docs/recursion.md` §9.1).
#[derive(Clone)]
pub struct ChildShape {
    /// The child's schedule and table section, encoded ([`schedule`]; a
    /// tape's nodes are not shared across threads, a shape is): its level's
    /// tape (`crate::trace`) less its leaf calls, all of
    /// the tape a workload reads — its layout ([`HashLayout::of`]) and its
    /// transcript's placement (`transcript`). [`Self::tape`] decodes it.
    pub schedule: Arc<[u8]>,
    /// The child's artifact, decoded, its mode dropped (`docs/mixed-modes.md`
    /// §3): what its plan is of, and what keygen writes its `V` and `R`
    /// from ([`views`]).
    pub artifact: Arc<Content>,
    /// **The child's verifier as its parent reads it** ([`plan`]):
    /// the layout of its `z`, its calls and point cells, its rows' counts.
    pub plan: Arc<Plan>,
    /// The matrix its parent folds for its opening: the child's own
    /// `level.system` (`docs/zk-pads.md` §12.4), the one its files hold.
    pub middle: Arc<crate::system::Stack>,
    /// What its deferred calls read ([`ChildFiles`]): the objects its owed
    /// claims are on (`docs/recursion.md` §4.1), handed on to a
    /// parent's files ([`Below::Groups`]).
    pub files: Arc<ChildFiles>,
    /// The public item its transcript absorbed after its label: its key, and
    /// its state when its walk reads one (`docs/recursion.md` §7.1); its
    /// content is the run's, its length the shape's.
    pub public: Vec<u8>,
}

impl ChildShape {
    /// The child's schedule and table section ([`Self::schedule`]).
    ///
    /// # Panics
    ///
    /// If the bytes are not [`schedule`]'s, which encoded them.
    pub fn tape(&self) -> Tape {
        morps_core::artifact::decode_tape(&self.schedule).expect("a schedule decodes").0
    }

    /// The `Aux` cells its verifier's witness has: [`Child::aux`]'s length.
    pub fn aux_len(&self) -> usize {
        self.plan.widths.aux as usize
    }

    /// **Whether `z` meets its verifier's gates** ([`gates`]): a test's.
    ///
    /// # Errors
    ///
    /// As [`gates`].
    #[cfg(any(test, feature = "fixtures"))]
    pub fn gates(&self, z: &[F128]) -> Result<(), String> {
        gates(&self.artifact, &self.plan, z)
    }

    /// **Its own `V` and `R`** ([`own_views`]): a test's.
    ///
    /// # Panics
    ///
    /// If the pass refuses, which it did not for its plan.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn own_views(&self) -> (padded::RestShape, [padded::Views; 2]) {
        own_views(&self.artifact, &self.plan).unwrap_or_else(|e| panic!("the child's V and R: {e}"))
    }
}

/// **A level's unpack matrix**: its CART file
/// ([`morps_iop::keccak::dense::dense_gather_artifact_in`]) and the geometry its
/// fold object is built over — the dense layout it scatters and the grid
/// its box is cut from — with the file's nodes
/// ([`morps_cart::Matrix::affine_mle`]), read once and shared by every
/// fold of the matrix, and its content hash, computed or read once.
#[derive(Clone)]
pub struct UnpackMatrix {
    /// The CART file, validated once and shared.
    pub file: Arc<morps_cart::CartFile>,
    /// The dense layout it scatters, shared by the files that hold the
    /// matrix.
    pub dense: Arc<morps_iop::keccak::dense::DenseLayout>,
    /// The grid its box is cut from.
    pub grid: morps_core::cs::Grid,
    /// The matrix's content hash: the configuration's first digest.
    pub hash: [u8; 32],
    mle: Arc<morps_cart::AffineMle>,
}

impl UnpackMatrix {
    /// The unpack matrix of `dense` (a layout of `lay`) in `grid`, its file
    /// emitted.
    ///
    /// # Errors
    ///
    /// If `dense` is not `lay`'s or does not fit the grid's box.
    pub fn build(lay: &morps_iop::keccak::sponge::Layout, dense: &morps_iop::keccak::dense::DenseLayout, grid: &morps_core::cs::Grid) -> Result<Self, String> {
        Self::emitted(&morps_iop::keccak::dense::dense_gather_artifact_in(lay, dense, DenseBox::new(grid))?, dense.clone(), *grid)
    }

    /// [`Self::from_file`] of the bytes `file` the CART builder emitted,
    /// which checked every node as it placed it: framed, not validated again
    /// ([`morps_cart::CartFile::held`]).
    fn emitted(file: &[u8], dense: morps_iop::keccak::dense::DenseLayout, grid: morps_core::cs::Grid) -> Result<Self, String> {
        let file = morps_cart::CartFile::held(morps_cart::AlignedBytes::from_slice(file)).map_err(|e| e.to_string())?;
        let hash = file.artifact().matrix_named(morps_iop::keccak::cart::X_GATHER).map_err(|e| e.to_string())?.content_hash();
        Self::from_file(&file, dense, grid, hash)
    }

    /// The unpack matrix of the validated file `file`, its bytes copied,
    /// read as `dense` in `grid`, of content hash `hash`, its holder's.
    ///
    /// # Errors
    ///
    /// If the file holds no unpack matrix, or its body is not all `Affine`.
    pub fn from_file(
        file: &morps_cart::CartFile,
        dense: morps_iop::keccak::dense::DenseLayout,
        grid: morps_core::cs::Grid,
        hash: [u8; 32],
    ) -> Result<Self, String> {
        let mx = file.artifact().matrix_named(morps_iop::keccak::cart::X_GATHER).map_err(|e| e.to_string())?.affine_mle();
        let mle = Arc::new(mx.ok_or("the unpack matrix's body is not all Affine")?);
        Ok(Self { file: Arc::new(file.clone()), dense: Arc::new(dense), grid, hash, mle })
    }

    /// **The unpack matrix of `dense` (a layout of `lay`) in `grid`**: this
    /// one when it is of that geometry, whose function its bytes are, else
    /// emitted ([`Self::sharing`]); errors as [`Self::build`]. A store's is
    /// held to its geometry's where it is admitted (`docs/setup-phase.md` §3.1).
    pub fn at(
        &self,
        lay: &morps_iop::keccak::sponge::Layout,
        dense: morps_iop::keccak::dense::DenseLayout,
        grid: morps_core::cs::Grid,
    ) -> Result<Self, String> {
        if *self.dense == dense && self.grid == grid {
            return Ok(self.relaid(dense, grid));
        }
        self.sharing(&morps_iop::keccak::dense::dense_gather_artifact_in(lay, &dense, DenseBox::new(&grid))?, dense, grid)
    }

    /// The unpack matrix of the emitted bytes `file`, sharing this matrix's
    /// file, nodes and hash when `file` has its bytes: a case's unpack matrix
    /// is its children's at the fixed point (`docs/setup-phase.md` §3.9).
    ///
    /// # Errors
    ///
    /// If the file does not frame, or as [`Self::from_file`].
    pub fn sharing(&self, file: &[u8], dense: morps_iop::keccak::dense::DenseLayout, grid: morps_core::cs::Grid) -> Result<Self, String> {
        if self.file.bytes() == file {
            return Ok(self.relaid(dense, grid));
        }
        Self::emitted(file, dense, grid)
    }

    /// This matrix, its file and nodes shared, over `dense` in `grid`,
    /// whose unpack matrix the caller knows is this file.
    pub fn relaid(&self, dense: morps_iop::keccak::dense::DenseLayout, grid: morps_core::cs::Grid) -> Self {
        Self { dense: Arc::new(dense), grid, ..self.clone() }
    }

    /// Its file's records, not validated again: what [`Self::fold`] reads.
    pub fn artifact(&self) -> morps_cart::Artifact<'_> {
        self.file.artifact()
    }

    /// Its fold object, the matrix read off `a` ([`Self::artifact`]): a caller
    /// holds it for as long as it folds, since a matrix lowers its body to
    /// runs once, on first use.
    ///
    /// # Errors
    ///
    /// If the file holds no unpack matrix, or it is not of this geometry.
    pub fn fold<'a>(&'a self, a: &'a morps_cart::Artifact<'a>) -> Result<morps_iop::keccak::dense::DenseFold<'a>, String> {
        let mx = a.matrix_named(morps_iop::keccak::cart::X_GATHER).map_err(|e| e.to_string())?;
        morps_iop::keccak::dense::DenseFold::with_mle(mx, self.mle.clone(), &self.dense, DenseBox::new(&self.grid))
    }
}

/// What a child's deferred calls read, owned: its unpack matrix, its
/// configuration, its deferred vectors and its own opening's code, and, for a
/// child that verifies a child, its SC consumer's matrices and that child's
/// files ([`Below`]). What a parent needs to fold the claims the child owes
/// (`docs/recursion.md` §4, [`Self::with`]) and to answer
/// its calls ([`Self::with_answers`]).
pub struct ChildFiles {
    /// The unpack matrix.
    pub unpack: UnpackMatrix,
    /// The child's configuration: its matrices' digests and dims, shared
    /// by the files of one level.
    pub cfg: Arc<morps_core::claim::ProofConfig>,
    /// Its deferred vectors ([`morps_iop::keccak::region::fixed::vectors`]).
    pub file: Arc<[FixedVector]>,
    /// Its own opening's code, which its query set names (`pcs.encode`).
    pub code: morps_iop::lookup_encode::OpeningStatement,
    /// The level's own compiled system, `level.system`, and its content
    /// hash: what its tape's phase-two terminal call reads, owed by its parent
    /// (`docs/zk-pads.md` §12.2 item 7).
    pub system: Option<(Arc<crate::system::Stack>, [u8; 32])>,
    /// What it verifies below it.
    pub below: Below,
    /// Its contractions' tables, made by the first statement over it
    /// ([`super::owed::Tables`]).
    pub tables: super::owed::Tables,
}

/// What a level verifies below it, as its files see it
/// (`docs/recursion.md` §9).
pub enum Below {
    /// Nothing: the base of a recursion (stand-in consumers, two matrices).
    Base,
    /// Its groups of children, through their System step, in group order
    /// (`docs/lowering.md` §5.8), and past one group the step's `V` and `R`
    /// stacked, the objects the level declares (`docs/stacked-groups.md` §3).
    Groups(Vec<BelowGroup>, Option<Arc<crate::recursion::consumer::StackedMats>>),
}

/// **One group a level verifies, as its files see it**: its System step's
/// three matrices (declared after the level's two at `2 + 3g`,
/// [`crate::recursion::lower::Matrices`]) and its children's files, whose
/// objects the level's owed folds end in.
pub struct BelowGroup {
    /// The group's family role, its level part's (`docs/family-key.md` §4.3).
    pub role: RoleId,
    /// The System step's views, the children's `level.system` and rest, in
    /// field form.
    pub sc: Arc<ScMatrices>,
    /// The verified children's files.
    pub files: Arc<ChildFiles>,
}

impl ChildFiles {
    /// These files with nothing below them ([`Below::Base`]): for a level whose
    /// calls read no object below it, such as keygen's relabelled step
    /// (`docs/recursion.md` §9).
    pub fn bare(&self) -> Self {
        Self {
            unpack: self.unpack.clone(),
            cfg: self.cfg.clone(),
            file: self.file.clone(),
            code: self.code,
            system: self.system.clone(),
            below: Below::Base,
            tables: Default::default(),
        }
    }

    /// These files with their groups' files bare ([`Self::bare`]): its own
    /// objects and its System step's, for a parent whose calls move onto
    /// this level's objects but none below them (`docs/family-setup.md` §3.4).
    pub fn shallow(&self) -> Self {
        let below = match &self.below {
            Below::Base => Below::Base,
            Below::Groups(groups, stacked) => {
                Below::Groups(groups.iter().map(|b| BelowGroup { role: b.role, sc: b.sc.clone(), files: Arc::new(b.files.bare()) }).collect(), stacked.clone())
            }
        };
        Self { below, ..self.bare() }
    }

    /// The child's objects `calls` read, as a parent's level folds them
    /// ([`super::owed::Objects`]), handed to `body`, answered from
    /// [`Self::with_answers`].
    ///
    /// # Errors
    ///
    /// As [`Self::with_answers`], and if a call names an object no level down
    /// the chain holds.
    pub fn with<T>(&self, calls: &[DeferredCall], body: impl FnOnce(&[OwedObject<'_>]) -> T) -> Result<T, String> {
        Self::with_all(&[self], calls, body)
    }

    /// [`Self::with`] over the files of several groups' children `roots`
    /// (`docs/lowering.md` §5.8): every object of any of them, the
    /// contractions' tables made in the first's ([`super::owed::Tables`],
    /// keyed by call).
    ///
    /// # Errors
    ///
    /// As [`Self::with`]; and for no root.
    pub fn with_all<T>(roots: &[&ChildFiles], calls: &[DeferredCall], body: impl FnOnce(&[OwedObject<'_>]) -> T) -> Result<T, String> {
        let tables = &roots.first().ok_or("objects of no files")?.tables;
        // The faces' levels are unread here: any role tags them.
        Self::faces_of(RoleId::NONE, roots, |leaves, _, vectors| {
            let vectors: Vec<&FixedVector> = vectors.iter().map(|&(_, v)| v).collect();
            Ok(body(&super::owed::Objects::new(&Deferred { matrices: leaves, file: &vectors }, calls, tables)?.objects()))
        })?
    }

    /// Every object the child's calls can read, handed to `body`: for the
    /// child and each of its descendants, the unpack matrix and the round map at
    /// the level's dims and the map at its own cube
    /// ([`Deferred`]); at a level that verifies a child, the SC consumer's
    /// three bit forms at the level's dims, at their own cubes and the views
    /// at their claim dims; and every one's deferred vectors.
    ///
    /// # Errors
    ///
    /// If a file does not parse into its layout's unpack matrix.
    pub fn with_answers<T>(&self, body: impl FnOnce(&Deferred<'_>) -> T) -> Result<T, String> {
        self.with_faces(|leaves, _, vectors| {
            let vectors: Vec<&FixedVector> = vectors.iter().map(|&(_, v)| v).collect();
            body(&Deferred { matrices: leaves, file: &vectors })
        })
    }

    /// Every matrix face [`Self::with_answers`] holds, as a call tagged with
    /// its level ([`Level`]: generation 0 these files, of role `role`, 1 a
    /// group's children, of the group's role, and so on), its group there
    /// (0 for a face of the whole level) and its kind (the unpack
    /// matrix and the map at the level's dims, the map at its own cube, then
    /// with an SC consumer its views, `level.system` and `R` at
    /// their own cubes, at the level's, and the views at their claim dims —
    /// kinds `0..10` in that order), and every deferred vector with its
    /// level. The same kind at the same face in two generations has one kind
    /// (`docs/recursion.md` §9).
    ///
    /// # Errors
    ///
    /// As [`Self::with_answers`].
    pub fn faces(&self, role: RoleId) -> Result<Faces, String> {
        // Each level's groups' roles, and each vector's index in its level's
        // file, in [`Self::faces_of`]' order.
        let (mut groups, mut index, mut todo) = (Vec::new(), Vec::new(), vec![(Level { generation: 0, role }, self)]);
        while let Some((level, l)) = todo.pop() {
            index.extend(0..l.file.len());
            if let Below::Groups(gs, _) = &l.below {
                groups.extend(gs.iter().enumerate().map(|(g, b)| (level, g, b.role)));
                todo.extend(gs.iter().rev().map(|b| (Level { generation: level.generation + 1, role: b.role }, &*b.files)));
            }
        }
        Self::faces_of(role, &[self], |leaves, tags, vectors| Faces {
            groups,
            matrices: leaves
                .iter()
                .zip_eq(tags)
                .map(|(l, &(level, group, kind))| (level, group, kind, DeferredCall::of(l).expect("a matrix leaf declares its matrix")))
                .collect(),
            vectors: vectors.iter().zip_eq(index).map(|(&(level, v), k)| (level, v.name.clone(), k, v.digest)).collect(),
        })
    }

    /// [`Self::with_answers`] with each leaf's `(level, group, kind)` and each
    /// vector's level beside it ([`Self::faces`]).
    fn with_faces<T>(&self, body: impl FnOnce(&[MatrixMleLeaf<'_>], &[FaceTag], &[(Level, &FixedVector)]) -> T) -> Result<T, String> {
        Self::faces_of(RoleId::NONE, &[self], body)
    }

    /// The faces of the files `roots`, of role `role`, and of every level
    /// below them, a level's groups depth first, each level tagged with its
    /// depth and role ([`Self::faces`]).
    fn faces_of<T>(
        role: RoleId,
        roots: &[&ChildFiles],
        body: impl FnOnce(&[MatrixMleLeaf<'_>], &[FaceTag], &[(Level, &FixedVector)]) -> T,
    ) -> Result<T, String> {
        use crate::wiring::padded::ViewsBits;
        use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted};
        // Every level, depth first, with its depth and role.
        let mut generations: Vec<(Level, &ChildFiles)> = Vec::new();
        let mut todo: Vec<(Level, &ChildFiles)> = roots.iter().rev().map(|&r| (Level { generation: 0, role }, r)).collect();
        while let Some((level, l)) = todo.pop() {
            generations.push((level, l));
            if let Below::Groups(groups, _) = &l.below {
                todo.extend(groups.iter().rev().map(|b| (Level { generation: level.generation + 1, role: b.role }, &*b.files)));
            }
        }
        let arts = generations.iter().map(|(_, l)| l.unpack.artifact()).collect::<Vec<_>>();
        let folds = arts.iter().zip_eq(&generations).map(|(a, (_, l))| l.unpack.fold(a)).collect::<Result<Vec<_>, String>>()?;
        let kmaps: Vec<OffsetLifted<'_>> =
            generations.iter().map(|(_, l)| OffsetLifted::new(&morps_iop::keccak::map::KeccakMap, l.cfg.dims.0, l.cfg.dims.1, 0)).collect();
        // The System step's three bit forms where a level has them, of a
        // level of one group: its level, its group and its matrices; a
        // level of several groups has its stacked ones (below).
        let scs: Vec<(usize, usize, &ScMatrices)> = generations
            .iter()
            .enumerate()
            .flat_map(|(i, (_, l))| match &l.below {
                Below::Groups(groups, None) => groups.iter().enumerate().map(|(g, b)| (i, g, b.sc.as_ref())).collect(),
                Below::Groups(_, Some(_)) | Below::Base => Vec::new(),
            })
            .collect();
        let bits: Vec<(ViewsBits<'_>, &morps_sumcheck::matrix::WeightedRows, ViewsBits<'_>)> =
            scs.iter().map(|(_, _, m)| (ViewsBits::new(&m.views), m.middle.matrix(), ViewsBits::new(&m.rest))).collect();
        // Each at the dims its level carries it at (`ProofConfig::matrix_dims`:
        // the views at the low corner, the middle matrix and `R` at their
        // own), and the views at their claim dims too: the host's rows, the
        // level's columns.
        let lifts: Vec<[OffsetLifted<'_>; 4]> = scs
            .iter()
            .zip_eq(&bits)
            .map(|((i, g, m), (v, w, r))| {
                let cfg = &generations[*i].1.cfg;
                let sc = crate::recursion::lower::Matrices::system(*g, 1);
                let [(vr, vc), (wr, wc), (rr, rc)] = sc.into_array().map(|k| cfg.matrix_dims(k));
                [
                    OffsetLifted::new(v, vr, vc, 0),
                    OffsetLifted::new(*w, wr, wc, 0),
                    OffsetLifted::new(r, rr, rc, 0),
                    OffsetLifted::new(v, 2 + m.views.nu_view, cfg.dims.1, 0),
                ]
            })
            .collect();
        // A level of several groups: its stacked `V` and `R`
        // (`docs/stacked-groups.md` §3) and each group's `level.system`, at
        // the dims its configuration carries them at, `V`'s at its own
        // cubes, the level's and its claim dims, the digests the
        // numbering's (`crate::recursion::lower::Matrices`).
        let stacks: Vec<(usize, &[BelowGroup], &crate::recursion::consumer::StackedMats)> = generations
            .iter()
            .enumerate()
            .filter_map(|(i, (_, l))| match &l.below {
                Below::Groups(groups, Some(st)) => Some((i, &groups[..], &**st)),
                Below::Groups(_, None) | Below::Base => None,
            })
            .collect();
        let stack_bits: Vec<(Vec<ViewsBits<'_>>, ViewsBits<'_>)> =
            stacks.iter().map(|(_, _, st)| (st.views.iter().map(|v| ViewsBits::new(v)).collect(), ViewsBits::new(&st.rest))).collect();
        type Lifted<'m> = Box<dyn FoldMatrixProver + 'm>;
        // A stacked face: its matrix, digest, group and kind.
        type StackFace<'m> = (Lifted<'m>, [u8; 32], usize, usize);
        let stack_faces: Vec<Vec<StackFace<'_>>> = stacks
            .iter()
            .zip_eq(&stack_bits)
            .map(|((i, groups, _), (vs, rb))| {
                let cfg = &generations[*i].1.cfg;
                let (n, d) = (groups.len(), &cfg.digests);
                let at = crate::recursion::lower::Matrices::system(0, n);
                let (row_at, col_at) = (vs[0].nu_rows(), vs.iter().map(FoldMatrixProver::nu_cols).max().expect("a group"));
                let gamma = morps_core::mle::log2_ceil(n);
                let views = |(r, c): (usize, usize)| -> Result<Lifted<'_>, String> {
                    Ok(Box::new(morps_sumcheck::matrix::Stacked::of_blocks(vs.iter().map(|v| OffsetLifted::new(v, r, c, 0)).collect(), row_at, col_at)?))
                };
                let mut out = vec![
                    (views((row_at + gamma, col_at + gamma))?, d[at.views], 0, 3),
                    (views(cfg.matrix_dims(at.views))?, d[at.views], 0, 6),
                    (views((row_at + gamma, cfg.dims.1))?, d[at.views], 0, 9),
                    (Box::new(OffsetLifted::new(rb, rb.nu_rows(), rb.nu_cols(), 0)) as Lifted<'_>, d[at.rest], 0, 5),
                    (Box::new(OffsetLifted::new(rb, cfg.matrix_dims(at.rest).0, cfg.matrix_dims(at.rest).1, 0)), d[at.rest], 0, 8),
                ];
                for (g, b) in groups.iter().enumerate() {
                    let ix = crate::recursion::lower::Matrices::system(g, n).middle;
                    let (wr, wc) = cfg.matrix_dims(ix);
                    out.push((Box::new(OffsetLifted::new(b.sc.middle.matrix(), wr, wc, 0)), d[ix], g, 7));
                }
                Ok(out)
            })
            .collect::<Result<_, String>>()?;
        let mut leaves: Vec<MatrixMleLeaf<'_>> = Vec::new();
        let mut tags: Vec<FaceTag> = Vec::new();
        for ((i, groups, _), faces) in stacks.iter().zip_eq(&stack_faces) {
            for (g, b) in groups.iter().enumerate() {
                let ix = crate::recursion::lower::Matrices::system(g, groups.len()).middle;
                leaves.push(MatrixMleLeaf { matrix: b.sc.middle.matrix(), digest: generations[*i].1.cfg.digests[ix] });
                tags.push((generations[*i].0, g, 4));
            }
            for (m, digest, g, kind) in faces {
                leaves.push(MatrixMleLeaf { matrix: &**m, digest: *digest });
                tags.push((generations[*i].0, *g, *kind));
            }
        }
        for (i, (level, l)) in generations.iter().enumerate() {
            let faces: [(&dyn FoldMatrixProver, [u8; 32]); 3] =
                [(&folds[i], l.cfg.digests[0]), (&kmaps[i], l.cfg.digests[1]), (&morps_iop::keccak::map::KeccakMap, l.cfg.digests[1])];
            leaves.extend(faces.into_iter().map(|(matrix, digest)| MatrixMleLeaf { matrix, digest }));
            tags.extend((0..3).map(|kind| (*level, 0, kind)));
        }
        for (((i, g, _), (v, w, r)), lift) in scs.iter().zip_eq(&bits).zip_eq(&lifts) {
            let d = &generations[*i].1.cfg.digests;
            let sc = crate::recursion::lower::Matrices::system(*g, 1).into_array();
            if d.len() <= sc[2] {
                return Err(format!("a level declares {} matrices, and its group {g}'s System step reads {}", d.len(), sc[2] + 1));
            }
            let [dv, dw, dr] = sc.map(|k| d[k]);
            let faces: [(&dyn FoldMatrixProver, [u8; 32]); 7] = [(v, dv), (*w, dw), (r, dr), (&lift[0], dv), (&lift[1], dw), (&lift[2], dr), (&lift[3], dv)];
            leaves.extend(faces.into_iter().map(|(matrix, digest)| MatrixMleLeaf { matrix, digest }));
            tags.extend((3..10).map(|kind| (generations[*i].0, *g, kind)));
        }
        // A level's own `level.system`, at its own cube: kind 10.
        for (level, l) in &generations {
            if let Some((stack, digest)) = &l.system {
                leaves.push(MatrixMleLeaf { matrix: stack.matrix(), digest: *digest });
                tags.push((*level, 0, 10));
            }
        }
        let vectors: Vec<(Level, &FixedVector)> = generations.iter().flat_map(|(level, l)| l.file.iter().map(move |v| (*level, v))).collect();
        Ok(body(&leaves, &tags, &vectors))
    }
}

/// The faces a child's files answer ([`ChildFiles::faces`]): matrix faces
/// as `(level, group, kind, call)`, deferred vectors as `(level, name,
/// index in its level's file, digest)`.
pub struct Faces {
    /// Each level's groups' roles: `(level, group, role)`.
    pub groups: Vec<(Level, usize, RoleId)>,
    /// The matrix faces.
    pub matrices: Vec<(Level, usize, usize, DeferredCall)>,
    /// The deferred vectors.
    pub vectors: Vec<(Level, String, usize, [u8; 32])>,
}

/// **A level of a child's files** ([`ChildFiles::faces`]): its generation
/// below the files' own level, and its family role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    /// 0 the files' own level, 1 a group's children, and so on.
    pub generation: usize,
    /// Its role: the files' own, or its group's ([`BelowGroup::role`]).
    pub role: RoleId,
}

/// A matrix face's level, group and kind ([`ChildFiles::faces`]).
type FaceTag = (Level, usize, usize);

/// What a child's deferred calls are answered from: its level's matrices
/// with their content hashes, and its deferred vectors.
pub struct Deferred<'a> {
    /// The level's matrices at every dims a call takes them at; a call is
    /// answered by the one whose digest and dims it names.
    pub matrices: &'a [MatrixMleLeaf<'a>],
    /// The deferred vectors: the layout's ([`morps_iop::keccak::region::fixed::vectors`]) and any
    /// a call on a child's object reads.
    pub file: &'a [&'a FixedVector],
}

impl<'a> Deferred<'a> {
    /// **The object `call` reads**: for `level.matrix_mle` the matrix of its
    /// digest at its dims, for `keccak.fixed_contract` the contraction of
    /// the vector of its digest by its param.
    ///
    /// # Errors
    ///
    /// If neither holds the object, or the call is of another leaf.
    pub fn answer(&self, call: &DeferredCall) -> Result<super::owed::Answer<'a>, String> {
        use super::owed::Answer;
        match call.id.as_str() {
            morps_core::leaf::MATRIX_MLE => {
                let m = self
                    .matrices
                    .iter()
                    .find(|m| m.digest == call.digest && m.param() == call.param)
                    .ok_or("level.matrix_mle: no matrix has its digest at its dims")?;
                Ok(Answer::Matrix(MatrixMleLeaf { matrix: m.matrix, digest: m.digest }))
            }
            morps_iop::keccak::leaf::FIXED_CONTRACT => {
                let v = self.file.iter().find(|v| v.digest == call.digest).ok_or_else(|| format!("{}: no deferred vector has its digest", call.id))?;
                Ok(Answer::Contract(FixedLeaf::of_call(v, &call.param)?))
            }
            id => Err(format!("{id}: no object of the child's is read by this leaf")),
        }
    }
}

/// **How a child's witness is filled** from its plan, its tape, its run's
/// values and atoms, its transcript's key and its flag: as a prover takes
/// it ([`filled`]), checked against its gates in every build, or, for a
/// forged child, not ([`witness_of`]).
pub type Fill<'f> = &'f dyn Fn(&Plan, &Tape, &[F128], &Atoms<F128>, Keyed<'_>, F128) -> Result<Vec<F128>, VerifyError>;

/// **A child proof's witness and its run from its artifact and proof
/// alone** (`docs/proof-format.md` §8): [`child_run`], and `plan` (the
/// plan of `art`) filled from its values with validity flag `live` as a
/// prover takes it ([`filled`], against `sc`).
///
/// # Errors
///
/// As [`child_run`] and [`filled`].
pub fn reloaded(
    (art, code): (&Content, &OpeningCode),
    (plan, sc): (&Plan, &super::consumer::ScConsumer),
    file: &ProofFile,
    deferred: &Deferred<'_>,
    keyed: Keyed<'_>,
    live: F128,
    calls: Calls<'_>,
) -> Result<(Vec<F128>, ChildRun), VerifyError> {
    let (run, vals) = child_run((art, code), file, deferred, keyed, calls)?;
    let z = filled(plan, sc, &art.tape, &vals, &run.atoms, keyed, live)?;
    Ok((z, run))
}

/// **A child proof's run** (`docs/setup-phase.md` §3.2,
/// `docs/proof-format.md` §8): one run of `art`'s compiled tape over `file`
/// (`morps_artifact::calls::run`) at `code`, the code its PCS built at setup
/// (`pcs.encode`), its calls answered from `deferred`, its
/// params, the proof and, for `calls.given`, the file's deferred outputs,
/// every other call made; its node values kept for the gather
/// ([`Plan::gathered`]); its sponge and its tables' hashes recorded
/// (`docs/setup-phase.md` §3.2). The child is taken as valid;
/// a debug build decides its query set, evaluates every call against
/// the file and checks the records (`check_records`).
///
/// # Errors
///
/// A call nothing answers, deferred outputs of another count, a run that
/// refuses the bytes; with debug assertions, any of the checks above.
pub fn child_run(
    (art, code): (&Content, &OpeningCode),
    file: &ProofFile,
    deferred: &Deferred<'_>,
    keyed: Keyed<'_>,
    calls: Calls<'_>,
) -> Result<(ChildRun, Vec<F128>), VerifyError> {
    morps_core::probe::mark("h.reload");
    let tape = &art.tape;
    let answers = Answers::of(tape, &file.stream)?;
    let answered = Answered::of(tape, tape.calls.iter().enumerate(), deferred, |i, id| answers.leaf(i, id))?;
    let given = answered.leaves();
    let stored = calls.stored(tape, &file.deferred)?;
    let fixed: Vec<Option<Given<'_>>> =
        given.iter().zip_eq(&stored).map(|(&leaf, s)| s.filter(|_| !cfg!(debug_assertions)).map(|outs| Given { leaf, outs })).collect();
    let leaves: Vec<&dyn Leaf> = given.iter().zip_eq(&fixed).map(|(&l, f)| f.as_ref().map_or(l, |f| f as &dyn Leaf)).collect();
    let mut sponge = Transcript::keyed_in(keyed, Record::default());
    let (vals, atoms, hashes) = if cfg!(debug_assertions) {
        let (vals, atoms, Both(hashes, kept)) =
            morps_artifact::calls::values(art, code, &leaves, file, &mut sponge, Both(RecordStates::default(), morps_core::query::RecordHash::default()))?;
        check_records(tape, keyed, &atoms, sponge.sink_mut(), &hashes, &kept)?;
        (vals, atoms, hashes)
    } else {
        let (vals, atoms, hashes) =
            morps_artifact::calls::values(art, code, &leaves, file, &mut sponge, morps_core::query::Undecided(RecordStates::default()))?;
        (vals, atoms, hashes.0)
    };
    // The row half's relations are not decided here: a parent's system gates
    // them by its validity flag (`docs/recursion.md` §8), as a filler, whose
    // statement is false, needs.
    let transcript = std::mem::take(sponge.sink_mut());
    if cfg!(debug_assertions)
        && let Some(k) = stored.iter().zip_eq(&atoms.leaves).position(|(s, made)| s.is_some_and(|s| s != &made[..]))
    {
        return Err(format!("the child's deferred outputs: call {k} ({}) is not its evaluation", tape.calls[k].id).into());
    }
    let run = ChildRun {
        #[cfg(any(test, feature = "testing"))]
        after: sponge.challenge(),
        atoms,
        transcript: Arc::new(transcript),
        hashes: Arc::new(hashes.record),
        classes: hashes.classes,
    };
    Ok((run, vals))
}

/// Two hash sinks, each told every hash (a debug build's [`check_records`]).
struct Both<A, B>(A, B);

impl<A: morps_core::query::HashSink, B: morps_core::query::HashSink> morps_core::query::HashSink for Both<A, B> {
    fn hash(&mut self, tag: u8, salt: Option<&[u8; morps_hash::SALT_BYTES]>, payload: &[u8]) -> morps_hash::Digest {
        let d = self.0.hash(tag, salt, payload);
        debug_assert_eq!(d, self.1.hash(tag, salt, payload));
        d
    }
}

/// **A run's records against their first derivation** (a debug build's):
/// the transcript's against [`absorb::chain`] over the placement, each
/// recorded hash against its payload's chain and digest, every output its
/// input permuted (`docs/setup-phase.md` §3.2).
///
/// # Errors
///
/// The first record that differs, named.
fn check_records(
    tape: &Tape,
    keyed: Keyed<'_>,
    atoms: &Atoms<F128>,
    transcript: &Record,
    states: &RecordStates,
    kept: &morps_core::query::RecordHash,
) -> Result<(), VerifyError> {
    let image = image_in(tape, keyed);
    if image.values.len() != atoms.msgs.len() * ELEM_BYTES {
        return Err(format!("the placement absorbs {} elements, the run read {}", image.values.len() / ELEM_BYTES, atoms.msgs.len()).into());
    }
    let chain = absorb::chain(&image, &atoms.msgs);
    if transcript.len() != chain.inputs.len() {
        return Err(format!("the run's sponge ran {} permutations, the placement's chain {}", transcript.len(), chain.inputs.len()).into());
    }
    if let Some(j) = transcript.inputs.iter().zip_eq(&chain.inputs).position(|(r, c)| r != morps_iop::keccak::State::from_le_bytes(c).lanes()) {
        return Err(format!("the run's sponge's permutation {j} is not the placement's chain's input").into());
    }
    let image_of = |x: &[u64; 25]| {
        let mut y = *x;
        morps_hash::permute_lanes(&mut y);
        y
    };
    if let Some(j) = transcript.inputs.iter().zip_eq(&transcript.outputs).position(|(x, y)| image_of(x) != *y) {
        return Err(format!("the run's sponge's output {j} is not its input permuted").into());
    }
    if states.classes.keys().ne(kept.classes.keys()) {
        return Err("the recorded classes are not the kept ones".into());
    }
    for (tag, ranges) in &states.classes {
        let instances = &kept.classes[tag];
        if ranges.len() != instances.len() {
            return Err(format!("class {tag:#04x}: {} recorded hashes, {} kept", ranges.len(), instances.len()).into());
        }
        for (h, (r, i)) in ranges.iter().zip_eq(instances).enumerate() {
            let (inputs, digest) = match i.salt {
                Some(salt) => Absorbed::salted(*tag, i.payload.clone(), salt),
                None => Absorbed::payload(*tag, i.payload.clone()),
            }
            .resolve();
            let got = &states.record.inputs[r.start as usize..r.end as usize];
            let last = states.record.outputs[r.end as usize - 1];
            if got.len() != inputs.len()
                || got.iter().zip_eq(&inputs).any(|(g, w)| g != w.lanes())
                || digest != i.digest
                || last[..4] != morps_iop::keccak::State::from_le_bytes(&digest).lanes()[..4]
            {
                return Err(format!("class {tag:#04x} hash {h}: the record is not its payload's hash").into());
            }
            if let Some(j) = (r.start..r.end).find(|&j| image_of(&states.record.inputs[j as usize]) != states.record.outputs[j as usize]) {
                return Err(format!("class {tag:#04x} hash {h}: output {j} is not its input permuted").into());
            }
        }
    }
    Ok(())
}

/// **Which calls a reload of a child's file does not evaluate**
/// ([`reloaded`]): those whose outputs its file's deferred outputs give
/// ([`deferred_calls`]). A function of the shape, a setup's.
#[derive(Clone, Copy)]
pub struct Calls<'a> {
    /// [`deferred_calls`]' calls.
    pub given: &'a [u32],
}

impl<'a> Calls<'a> {
    /// Each call of `tape`'s outputs as `deferred`, a file's deferred
    /// outputs, gives them (`docs/proof-format.md` §3.8): `given`'s, in
    /// order, and `None` for every other call.
    ///
    /// # Errors
    ///
    /// Deferred outputs that are not `given`'s outputs' count: a file
    /// that carries none among them.
    fn stored<'f>(&self, tape: &Tape, deferred: &'f [F128]) -> Result<Vec<Option<&'f [F128]>>, VerifyError> {
        let mut out = vec![None; tape.calls.len()];
        let want: usize = self.given.iter().map(|&k| tape.calls[k as usize].outs as usize).sum();
        if deferred.len() != want {
            return Err(format!("the child's file carries {} deferred outputs, its key's calls make {want}", deferred.len()).into());
        }
        let mut rest = deferred;
        for &k in self.given {
            let (now, next) = rest.split_at(tape.calls[k as usize].outs as usize);
            (out[k as usize], rest) = (Some(now), next);
        }
        Ok(out)
    }
}

/// **The calls of `tape` whose outputs a proof file carries as its
/// deferred outputs** (`docs/proof-format.md` §3.8), in increasing order:
/// every deferred call (a leaf of role [`Role::Deferred`](morps_core::leaf::Role::Deferred),
/// a matrix claim or a contraction, [`crate::recursion::leaf_table`]), whose
/// one output is a `Z` cell of every parent. A function of the shape.
pub fn deferred_calls(tape: &Tape) -> Vec<u32> {
    let table = super::leaf_table();
    let deferred = |c: &LeafCall| table.role(&c.id) == Ok(morps_core::leaf::Role::Deferred);
    let mut calls: Vec<u32> = (0..tape.calls.len() as u32).filter(|&k| deferred(&tape.calls[k as usize])).collect();
    // Held for a setup's life, at its length.
    calls.shrink_to_fit();
    calls
}

/// **Whether a child's witness may take its own public item as its
/// inputs** ([`reloaded`]): no leaf of `tape` but a vector MLE reads an
/// input (`interp::leaves_read_inputs_but`; a vector MLE's output is
/// refilled from its rows block). A validating setup's check of `S`
/// (`docs/setup-phase.md` §3.1).
///
/// # Errors
///
/// If another leaf reads an input.
pub fn own_inputs(tape: &Tape) -> Result<(), String> {
    if interp::leaves_read_inputs_but(tape, &[morps_core::leaf::COEFF_MLE, morps_core::leaf::SENT_MLE]) {
        return Err("the child's leaves read its inputs: its atoms are not one walk's".into());
    }
    Ok(())
}

/// A call [`reloaded`] does not evaluate, as it supplies it: its leaf's id
/// and params, and the outputs the file's deferred outputs give.
struct Given<'a> {
    leaf: &'a dyn Leaf,
    outs: &'a [F128],
}

impl Leaf for Given<'_> {
    fn id(&self) -> &'static str {
        self.leaf.id()
    }
    fn eval(&self, _: &[F128]) -> Vec<F128> {
        self.outs.to_vec()
    }
    fn param(&self) -> Vec<F128> {
        self.leaf.param()
    }
}

/// **A child's plan** (`docs/zk-pads.md` §12.2): `art`'s compiled
/// tape, its rows counted off its header ([`padded::plan`]), its transcript placed
/// on its tiles under `keyed`; its point cells the arguments of its owed
/// claims and the challenges its parent reads — the cell point `α‖ξ` (its
/// query consumer's and `ũ` stream's), the fold's `α` and its vector
/// MLEs' points (their stripped riders'). A function of the shape: what a
/// setup and a proof read of the child.
///
/// # Errors
///
/// If the scan or the placement refuses.
pub fn plan(art: &Content, keyed: Keyed<'_>) -> Result<Plan, String> {
    plan_in(art, &image(&art.tape, keyed))
}

/// [`plan`] over `image`, the tape's transcript placed under the child's
/// key ([`image`]): a setup places it once for this and the hash layout.
///
/// # Errors
///
/// As [`plan`].
pub fn plan_in(art: &Content, image: &absorb::Image) -> Result<Plan, String> {
    morps_core::probe::mark("h.sys.image");
    let place = padded::Placement::of(&art.tape, image)?;
    morps_core::probe::mark("h.sys.plan");
    padded::plan(&art.tape, art.kinds, &crate::recursion::leaf_table(), place, &art.query.point)
}

/// `tape`'s transcript placed under `keyed` (`morps_core::absorb::place`).
pub fn image(tape: &Tape, keyed: Keyed<'_>) -> absorb::Image {
    absorb::place(tape.transcript().map(|(_, e)| e), keyed)
}

/// **A child's `V` and `R`** (`docs/recursion.md` §3.5): `art`'s
/// compiled tape read in one pass under its marks ([`padded::views`]) on
/// its transcript's tiles and point cells, `plan`'s (the plan of `art`),
/// over `R`'s columns `rest` with `app`'s rows: what keygen writes the SC
/// file from, and what the key's check holds it to.
///
/// # Errors
///
/// If the pass or the placement refuses: marks that leave a node read over
/// `z` reading a product no cell holds, among others.
pub fn views(art: &Content, plan: &Plan, rest: &padded::RestShape, app: &padded::AppRows) -> Result<[padded::Views; 2], String> {
    let tape = &art.tape;
    padded::views(tape, &padded::linear_maps(tape), &crate::recursion::leaf_table(), plan, rest, app)
}

/// **A child's own `V` and `R`** ([`views`]), no application, over `R`'s
/// columns fitted to its blocks ([`padded::RestShape::fitted`]): a
/// harness's, and that shape.
///
/// # Errors
///
/// As [`views`].
pub fn own_views(art: &Content, plan: &Plan) -> Result<(padded::RestShape, [padded::Views; 2]), String> {
    let rest = padded::RestShape::fitted(plan);
    let vr = views(art, plan, &rest, &padded::AppRows::default())?;
    Ok((rest, vr))
}

/// **Whether `z` meets a child's gates**, its every constrained row and tie
/// ([`padded::holds`]) over its own `V` and `R` ([`own_views`]): a
/// harness's check of a child no parent reads yet.
///
/// # Errors
///
/// If the pass refuses, or a row or tie fails.
pub fn gates(art: &Content, plan: &Plan, z: &[F128]) -> Result<(), String> {
    let (rest, [v, r]) = own_views(art, plan)?;
    padded::holds(&v, &r, &rest, &plan.widths, (plan.rows.constrained_cube(), plan.vblock_bases().1 as usize), z)
}

/// **A child's witness as the prover takes it**: [`witness_of`],
/// and with debug assertions checked against every constrained row and tie
/// of `V` and `R`, the matrices of `sc`, the SC consumer its parent proves
/// it by ([`ScConsumer::holds`](super::consumer::ScConsumer::holds)). The
/// prover does not decide a child: whoever does not trust one runs the
/// decider on it first, and over a child whose gates fail a release prover
/// makes a proof no verifier accepts.
///
/// # Errors
///
/// As [`witness_of`]; with debug assertions, a failed gate (a rejection at
/// `"the child's gates"`): a dummy whose state is not zero fails here.
pub fn filled(
    plan: &Plan,
    sc: &super::consumer::ScConsumer,
    tape: &Tape,
    vals: &[F128],
    atoms: &Atoms<F128>,
    keyed: Keyed<'_>,
    live: F128,
) -> Result<Vec<F128>, VerifyError> {
    let z = witness_of(plan, tape, vals, atoms, keyed, live)?;
    if cfg!(debug_assertions) {
        sc.holds(&plan.widths, &z).map_err(|_| VerifyError::reject(0).at("the child's gates"))?;
    }
    Ok(z)
}

/// **A dummy child** (`docs/recursion.md` §8):
/// the child of `shape` whose transcript is zero. Its witness is `shape`'s
/// plan filled at validity flag zero from its tape's values at zero
/// elements and zero challenges ([`interp::values_at`]), every call made,
/// so its deferred outputs are its objects' true values at the origin and
/// the claims it owes hold, `calls.given`'s taken from `deferred`, an
/// earlier dummy's of the same shape (`Calls::stored`), and not made
/// again; its hashes are the counts of permutations of
/// group `g`'s classes of `lay` (`docs/lowering.md` §5.10), zero to zero, which a parent proves with the child's constants
/// scaled by its flag ([`morps_iop::keccak::live::Live`]). No sponge runs
/// and nothing is hashed. It is a witness, not a proof: its file is the
/// zero stream and no verifier accepts it.
///
/// # Errors
///
/// A call nothing answers; with debug assertions, a row of `sc` its
/// witness does not meet ([`filled`]).
pub fn dummy(
    shape: &ChildShape,
    sc: &super::consumer::ScConsumer,
    (lay, g): (&morps_iop::keccak::sponge::Layout, usize),
    keyed: Keyed<'_>,
    (calls, deferred): (Calls<'_>, &[F128]),
) -> Result<Child, VerifyError> {
    let classes_g = &lay.classes[lay.groups[g].first..lay.groups[g].first + CLASS_COUNT];
    let tape = &shape.artifact.tape;
    let stream = vec![0u8; ELEM_BYTES * tape.msgs as usize];
    let inputs = child_inputs(tape, keyed.public)?;
    let zeros = |n: u32| vec![F128::ZERO; n as usize];
    let (vals, atoms) = shape.files.with_answers(|faces| -> Result<_, VerifyError> {
        let answers = Answers::of(tape, &stream)?;
        let answered = Answered::of(tape, tape.calls.iter().enumerate(), faces, |i, id| answers.leaf(i, id))?;
        let given = answered.leaves();
        let fixed: Vec<Option<Given<'_>>> = given.iter().zip_eq(calls.stored(tape, deferred)?).map(|(&leaf, s)| s.map(|outs| Given { leaf, outs })).collect();
        let leaves: Vec<&dyn Leaf> = given.iter().zip_eq(&fixed).map(|(&l, f)| f.as_ref().map_or(l, |f| f as &dyn Leaf)).collect();
        interp::values_at(tape, &interp::Instance { leaves: &leaves, inputs: &inputs }, &zeros(tape.msgs), &zeros(tape.challenges))
    })??;
    let mut z = witness_of(&shape.plan, tape, &vals, &atoms, keyed, F128::ZERO)?;
    // Its transcript absorbed nothing: the slots a child's public item
    // fills are zero, the key's and the parameters' ties being gated by its
    // flag.
    let n = morps_core::channel::n_params(tape.inputs);
    for cell in padded::Placement::public_cells(&absorb::place(std::iter::empty(), keyed), n)? {
        z[shape.plan.widths.at(cell) as usize] = F128::ZERO;
    }
    if cfg!(debug_assertions) {
        sc.holds(&shape.plan.widths, &z).map_err(|_| VerifyError::reject(0).at("the dummy's rows"))?;
    }
    let record = |n: usize| Arc::new(Record { inputs: vec![[0u64; 25]; n], outputs: vec![[0u64; 25]; n] });
    let (mut classes, mut at) = (std::collections::BTreeMap::new(), 0u32);
    for c in classes_g.iter().enumerate().filter(|(ci, _)| *ci != TRANSCRIPT).map(|(_, c)| c) {
        let made: Vec<std::ops::Range<u32>> = (0..c.real as u32).map(|h| at + h * c.blocks as u32..at + (h + 1) * c.blocks as u32).collect();
        at += (c.real * c.blocks) as u32;
        classes.insert(c.tag, made);
    }
    let run = ChildRun {
        #[cfg(any(test, feature = "testing"))]
        after: F128::ZERO,
        atoms,
        transcript: record(classes_g[TRANSCRIPT].blocks),
        hashes: record(at as usize),
        classes,
    };
    let proof = ProofFile { stream, opened: morps_core::query::Opened::from_parts(Vec::new(), Vec::new()), deferred: Vec::new() };
    Ok(Child { shape: Arc::new(ChildShape { public: keyed.public.to_vec(), ..shape.clone() }), proof, z, run })
}

/// The child's inputs: the key, the parameters and the state its public
/// item holds (`docs/recursion.md` §7.2, `docs/network-parameters.md` §3.1).
pub(crate) fn child_inputs(tape: &Tape, public: &[u8]) -> Result<morps_core::channel::PublicElems, String> {
    let n = morps_core::channel::n_params(tape.inputs);
    if (tape.inputs as usize) < morps_core::channel::public_elems(0) {
        return Err(format!("the child's tape takes {} inputs, not its key and state", tape.inputs));
    }
    let refused = || format!("the child's public item is not a key, {n} parameters and a state");
    if public.len() != morps_core::transcript::public_bytes(n) {
        return Err(refused());
    }
    let (key, rest) = public.split_first_chunk::<32>().ok_or_else(refused)?;
    let (params, state) = rest.split_last_chunk::<32>().ok_or_else(refused)?;
    Ok(morps_core::channel::PublicElems::new(key, params, state))
}

/// **A child's witness, unchecked**: `plan`'s gather from the child's run
/// with validity flag `live` ([`Plan::gathered`]), over its public item
/// (`child_inputs`), which the child absorbed in its opening's slots
/// after the label.
///
/// # Errors
///
/// If the run is not the plan's, or the public item not a key and a state.
pub fn witness_of(plan: &Plan, tape: &Tape, vals: &[F128], atoms: &Atoms<F128>, keyed: Keyed<'_>, live: F128) -> Result<Vec<F128>, VerifyError> {
    let inputs = child_inputs(tape, keyed.public)?;
    morps_core::probe::mark("h.fill.eval");
    let mut z = plan.gathered(tape, vals, atoms, &inputs, live)?;
    morps_core::probe::mark("h.fill.image");
    // The public item the child absorbed sits in the slots after its
    // label's, opening bytes no message fills, which its system ties to its
    // inputs ([`padded::Placement`]): the opening's alone place it.
    let image = absorb::place(std::iter::empty(), keyed);
    let n = morps_core::channel::n_params(tape.inputs);
    for (cell, &value) in padded::Placement::public_cells(&image, n)?.zip_eq(inputs.iter()) {
        z[plan.widths.at(cell) as usize] = value;
    }
    morps_core::probe::mark("h.fill.end");
    Ok(z)
}

/// **A level's own calls' leaves, as a parent answers them**, handed to
/// `body` (`docs/zk-pads.md` §7.1): [`child_run`]'s, but `pcs.row_mle`,
/// which reads the opening's `ū`, by [`Unsent`].
///
/// # Errors
///
/// A call nothing in `files` answers, or a pure leaf's params refuse.
pub(crate) fn own_leaves<T>(tape: &Tape, files: &ChildFiles, body: impl FnOnce(&[&dyn Leaf]) -> T) -> Result<T, String> {
    let calls = morps_artifact::calls::calls(tape)?;
    files.with_answers(|deferred| {
        let answered = Answered::of(tape, tape.calls.iter().enumerate(), deferred, |i, id| {
            calls[i].pure().or_else(|| match id {
                LINEAR_MAP => Some(morps_artifact::leaf::untwisted_duals()),
                morps_artifact::leaf::ROW_MLE => Some(&Unsent),
                _ => None,
            })
        })?;
        Ok(body(&answered.leaves()))
    })?
}

/// `pcs.row_mle` for a run that never makes it: of no params, so refused.
struct Unsent;

impl Leaf for Unsent {
    fn id(&self) -> &'static str {
        morps_artifact::leaf::ROW_MLE
    }
    fn eval(&self, _: &[F128]) -> Vec<F128> {
        Vec::new()
    }
}

/// A child's leaves, call by call: its deferred calls answered from
/// [`Deferred`], every other call by id from `rows`, the opening's row
/// half's.
struct Answered<'a> {
    owned: Vec<super::owed::Answer<'a>>,
    at: Vec<Slot<'a>>,
}

/// Where a call's leaf is: an owned answer, or given.
enum Slot<'a> {
    Owned(usize),
    Given(&'a dyn Leaf),
}

impl<'a> Answered<'a> {
    /// The leaves of `calls`, calls of `tape` by index, in order: a deferred
    /// call's from `deferred`, any other
    /// `given`.
    fn of<'c>(
        tape: &Tape,
        calls: impl Iterator<Item = (usize, &'c LeafCall)>,
        deferred: &Deferred<'a>,
        given: impl Fn(usize, &str) -> Option<&'a dyn Leaf>,
    ) -> Result<Self, String> {
        let (mut owned, mut at) = (Vec::new(), Vec::new());
        for (i, c) in calls {
            let digest = tape.matrix_of(c).copied();
            match c.id.as_str() {
                morps_core::leaf::MATRIX_MLE | morps_iop::keccak::leaf::FIXED_CONTRACT => {
                    let digest = digest.ok_or_else(|| format!("{}: the call declares no matrix", c.id))?;
                    owned.push(deferred.answer(&DeferredCall { id: c.id.clone(), param: c.param.clone(), digest })?);
                    at.push(Slot::Owned(owned.len() - 1));
                }
                id => at.push(Slot::Given(given(i, id).ok_or_else(|| format!("the child's tape calls {id}, which nothing answers"))?)),
            }
        }
        Ok(Self { owned, at })
    }

    /// The leaves, in the calls' order.
    fn leaves(&self) -> Vec<&dyn Leaf> {
        self.at
            .iter()
            .map(|l| match l {
                Slot::Owned(k) => self.owned[*k].leaf(),
                Slot::Given(l) => *l,
            })
            .collect()
    }
}

/// **A child's schedule and table section**, as its parent reads them,
/// encoded ([`ChildShape::schedule`]): its level's `tape` less its leaf
/// calls (no sponge, no table), its nodes the transcript atoms alone.
pub fn schedule(tape: &Tape) -> Arc<[u8]> {
    let mut dag = morps_core::trace::Dag::default();
    let schedule = Tape {
        events: tape.events.iter().map(|&(n, e)| (dag.push(tape.dag.node(n)), e)).collect(),
        dag,
        query_sets: tape.query_sets.clone(),
        matrices: tape.matrices.clone(),
        msgs: tape.msgs,
        challenges: tape.challenges,
        inputs: tape.inputs,
        ..Default::default()
    };
    morps_core::artifact::encode_tape(&schedule).into()
}

/// The transcript `tape` drives placed under `keyed`, value cells
/// renumbered so element `k` of its run's stream is cell `k`.
fn image_in(tape: &Tape, keyed: Keyed<'_>) -> absorb::Image {
    let mut image = absorb::place(tape.transcript().map(|(_, e)| e), keyed);
    for (i, v) in image.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    image
}

/// The child's transcript, rebuilt from its run: its placement under
/// `keyed` and its stream.
///
/// # Errors
///
/// If the placement absorbs a different number of elements than the run
/// read.
#[cfg(any(test, feature = "fixtures"))]
pub fn transcript(child: &Child, keyed: Keyed<'_>) -> Result<Duplex, VerifyError> {
    let atoms = &child.run.atoms;
    let image = image_in(&child.tape(), keyed);
    if image.values.len() != atoms.msgs.len() * ELEM_BYTES {
        return Err(format!("the placement absorbs {} elements, the run read {}", image.values.len() / ELEM_BYTES, atoms.msgs.len()).into());
    }
    Ok(Duplex { image, z: atoms.msgs.clone() })
}

/// **The honest workload's hashes over `layout`** (`docs/lowering.md`
/// §3, the witness side), each child's classes in its own copy of its
/// group's axis, the children in slot order
/// ([`morps_iop::keccak::sponge::Layout::region`], `HashLayout::slots`): a fresh-sponge class is the run's hashes of its
/// tag in the order the run made them, the duplex class each child's
/// sponge, every one as its run recorded it ([`ChildRun`],
/// [`Absorbed::Recorded`]): nothing is permuted here.
///
/// # Errors
///
/// If the layout is not of `children.len()` children, or a class's count
/// disagrees with the layout ([`VerifyError::Setup`]).
pub fn hashes(layout: &HashLayout, children: &[Child]) -> Result<Vec<Vec<Absorbed>>, VerifyError> {
    let arity: usize = layout.groups.iter().map(|w| w.arity).sum();
    if children.len() != arity {
        return Err(format!("{} children for a layout of {arity}", children.len()).into());
    }
    let lay = &layout.lay;
    let mut absorbed: Vec<Vec<Absorbed>> = vec![Vec::new(); lay.classes.len()];
    let slots = (0..layout.groups.len()).flat_map(|g| layout.slots(g).enumerate().map(move |(c, slot)| (g, c, slot)));
    for (g, c, slot) in slots {
        let run = &children[slot].run;
        for ci in 0..CLASS_COUNT {
            let r = lay.region(g, ci, c);
            let out = &mut absorbed[r];
            if ci == TRANSCRIPT {
                out.push(Absorbed::Recorded { record: run.transcript.clone(), perms: 0..run.transcript.len() as u32 });
                continue;
            }
            let made = run.classes.get(&lay.classes[r].tag).map_or(&[][..], Vec::as_slice);
            out.extend(made.iter().map(|r| Absorbed::Recorded { record: run.hashes.clone(), perms: r.clone() }));
        }
    }
    // An application's hashes are its step's, not the children's.
    for (ci, (made, class)) in absorbed.iter().zip_eq(&lay.classes).enumerate().filter(|(_, (_, class))| class.per_child()) {
        if made.len() != class.real {
            return Err(format!("class {ci} holds {} hashes, the layout {}", made.len(), class.real).into());
        }
        if let Some(a) = made.iter().find(|a| a.blocks() != class.blocks) {
            return Err(format!("class {ci} holds a hash of {} permutations, the layout {}", a.blocks(), class.blocks).into());
        }
    }
    Ok(absorbed)
}
