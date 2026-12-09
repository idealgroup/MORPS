//! **Declaring a family, its keygen and its key directory**
//! (`docs/public-api.md` §2.3, §2.4): [`Family`] holds a label and its
//! roles, each declared at its arity and mode as types ([`Family::role`]);
//! [`Family::keygen`] searches the family's shape and builds it from shapes
//! alone ([`finder::find_family`], [`finder::keygen_family`]), and
//! [`Family::check`] is the validating load of a directory from elsewhere
//! ([`cache::entry_family`]). [`KeyDir`] is the directory in memory, one
//! string of bytes on the wire (`MORPSD01`, `docs/proof-format.md` §3.7).
//! No IO: keygen's cache is the caller's harness.

use morps_snark::recursion::cache::{self, Files};
use morps_snark::recursion::finder::{self, FamilySpec, GroupSpec, RoleSpec};

use crate::{Error, Mode, RoleId, Target, app};

/// **One group of a role**: `arity` children, each a proof of role `role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    /// The children's role.
    pub role: RoleId,
    /// Its children.
    pub arity: usize,
}

/// **A role's opening search**: the deployed one at a rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Search {
    /// The Ligero rate's log inverse.
    log_inv_rate: usize,
    /// The security target.
    target: Target,
}

impl Search {
    /// The deployed search, at rate `1/2^6` ([`finder::dense_search_opts`]).
    pub fn deployed() -> Self {
        Self::at_rate(finder::DEPLOYED_LOG_INV_RATE)
    }

    /// The deployed search at rate `1/2^log_inv_rate`.
    pub fn at_rate(log_inv_rate: usize) -> Self {
        Self { log_inv_rate, target: Target::default() }
    }

    /// This search at the security target `target`.
    pub fn target(self, target: Target) -> Self {
        Self { target, ..self }
    }
}

/// A role declared at its type: what adds it to a [`FamilySpec`].
trait Declared {
    /// `spec` with this role as its next.
    fn add<'a>(&'a mut self, spec: FamilySpec<'a>) -> FamilySpec<'a>;
}

impl<const K: usize, M: Mode> Declared for RoleSpec<K, M> {
    fn add<'a>(&'a mut self, spec: FamilySpec<'a>) -> FamilySpec<'a> {
        spec.with(self)
    }
}

/// **A family as declared**: its label, its count of network parameters and
/// its roles, role `r` the `r`-th added (`docs/family-setup.md` §3.2,
/// `docs/network-parameters.md` §4.3).
pub struct Family {
    /// The label every role's transcripts open with.
    label: Vec<u8>,
    /// The network parameter elements every role's walk reads (F9).
    params: usize,
    /// Each role at its type, with its walk's state.
    roles: Vec<Box<dyn Declared>>,
}

impl Family {
    /// The family of no role, its transcripts opening with `label`, of no
    /// network parameters.
    pub fn new(label: &[u8]) -> Self {
        Self { label: label.to_vec(), params: 0, roles: Vec::new() }
    }

    /// **This family with `n` network parameter elements**, every role's
    /// (`docs/network-parameters.md` §2.1, F9): a shape constant, so its
    /// keygen is another family's for every `n`, and one for every value.
    pub fn params(mut self, n: usize) -> Self {
        self.params = n;
        self
    }

    /// **This family with a next role** of arity `K` and mode `M` over
    /// `groups`, in slot order, proving `rows` (`None`: no application),
    /// its opening found under `search`.
    ///
    /// # Errors
    ///
    /// [`Error::Keygen`] naming the role if the groups' arities do not sum
    /// to `K`.
    pub fn role<const K: usize, M: Mode>(mut self, groups: &[Group], rows: Option<&app::Rows>, search: Search) -> Result<Self, Error> {
        let role = Some(RoleId(self.roles.len() as u32));
        if groups.iter().map(|g| g.arity).sum::<usize>() != K {
            return Err(Error::Keygen {
                role,
                why: format!("a role of arity {K} over groups of arities {:?}", groups.iter().map(|g| g.arity).collect::<Vec<_>>()),
            });
        }
        let mut opts = finder::search_at(search.target);
        opts.rate0 = Some(search.log_inv_rate);
        let groups = groups.iter().map(|g| GroupSpec { role: g.role, arity: g.arity }).collect();
        let rows = rows.map_or_else(Default::default, |r| r.0.clone());
        self.roles.push(Box::new(RoleSpec::<K, M>::new(groups, opts, rows, &self.label)));
        Ok(self)
    }

    /// Its label.
    pub fn label(&self) -> &[u8] {
        &self.label
    }

    /// Its roles as keygen walks them.
    ///
    /// # Errors
    ///
    /// [`Error::Keygen`] for more network parameters than a public item
    /// carries ([`morps_core::transcript::MAX_PARAMS`]).
    fn spec(&mut self) -> Result<FamilySpec<'_>, Error> {
        if self.params > morps_core::transcript::MAX_PARAMS {
            return Err(Error::Keygen {
                role: None,
                why: format!("{} network parameters, past a public item's {}", self.params, morps_core::transcript::MAX_PARAMS),
            });
        }
        Ok(self.roles.iter_mut().fold(FamilySpec::of_params(self.params), |spec, r| r.add(spec)))
    }

    /// **Family keygen** (`docs/family-setup.md` §5): the shape searched
    /// ([`finder::find_family`]) and the family built at it
    /// ([`finder::keygen_family`]), from shapes alone, as a key directory
    /// ([`cache::kept_family`]). Nothing is proved or drawn: one revision
    /// and one declaration give one directory.
    ///
    /// # Errors
    ///
    /// [`Error::Keygen`], naming the role at fault when one is: a search
    /// that does not close, a role that does not hold its shape, header
    /// rows not checked alone; more network parameters than a public item
    /// carries.
    pub fn keygen(&mut self) -> Result<KeyDir, Error> {
        let refused = |e: finder::KeygenError| Error::Keygen { role: e.role(), why: e.to_string() };
        let mut spec = self.spec()?;
        let declared = finder::find_family(&mut spec).map_err(refused)?;
        let key = finder::keygen_family(&mut spec, &declared).map_err(refused)?;
        Ok(KeyDir(cache::kept_family(&key)))
    }

    /// **Whether `keys` is this family's key directory**
    /// ([`cache::entry_family`]): every role validated at its type (its
    /// validating setup builds from `keys` under the label and its level
    /// records its artifact), and every role's key proving its rows.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] as the validating setups refuse: a directory of
    /// another family, label, shape or count of network parameters;
    /// [`Error::Keygen`] as
    /// [`Self::keygen`] for too many network parameters. `Ok(false)` for a
    /// directory of this family's shape proving other rows.
    pub fn check(&mut self, keys: &KeyDir) -> Result<bool, Error> {
        cache::entry_family(&keys.0, &self.spec()?).map(|(_, proves)| proves).map_err(Error::key)
    }
}

/// **A family's key directory, in memory**: its manifest, each role's
/// artifact, the CART files every role's tape names and each role's prover
/// key, each file's bytes held once (`docs/family-setup.md` §5.2). It
/// travels as one string of bytes ([`Self::encode`]); an application ships
/// it and never reads a name inside.
#[derive(Clone)]
pub struct KeyDir(pub(crate) Files);

impl KeyDir {
    /// **The directory of `bytes`** (`MORPSD01`). No file is checked here.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for bytes the encoding refuses.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        Files::decode(bytes).map(Self).map_err(Error::key)
    }

    /// **The directory of `files` handed in one at a time**, each its name
    /// and its bytes: each copied once into aligned storage and dropped, so
    /// a caller reading files one by one holds one beside the directory. No
    /// `MORPSD01` container, and no file is checked here.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for a name that is not a plain file name, or one
    /// twice.
    pub fn from_files(files: impl IntoIterator<Item = (String, Vec<u8>)>) -> Result<Self, Error> {
        let mut dir = Files::default();
        for (name, bytes) in files {
            dir.add(name, &bytes).map_err(Error::key)?;
        }
        Ok(Self(dir))
    }

    /// Its bytes.
    pub fn encode(&self) -> Vec<u8> {
        self.0.encode()
    }

    /// **The family key**: its manifest's ([`cache::family_view`]), the
    /// key every proof of the family runs under.
    ///
    /// # Errors
    ///
    /// [`Error::Key`]: no manifest, two, one under another name than its
    /// key, or a role's artifact missing.
    pub fn family_key(&self) -> Result<[u8; 32], Error> {
        cache::family_view(&self.0).map(|f| f.manifest.key()).map_err(Error::key)
    }

    /// **The directory a verifier needs**: this one without the prover keys.
    pub fn for_verifier(&self) -> KeyDir {
        let ext = format!(".{}", morps_snark::recursion::prover_key::EXT);
        Self(Files(self.0.0.iter().filter(|(n, _)| !n.ends_with(&ext)).map(|(n, b)| (n.clone(), b.clone())).collect()))
    }
}
