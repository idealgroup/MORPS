//! A setup's test-only builders: setups edited away from `S` (refused by
//! [`ProverSetup::records`]), a proof under another key, the filler and
//! forged proofs, made to be refused (`docs/setup-phase.md` §3.3).

use super::*;
use morps_iop::keccak::{Lane, State};

/// **What a forged step's slot holds** ([`ProverSetup::forged_slots`]).
pub enum Slot<'a> {
    /// A proof file, reloaded as a real child.
    File(&'a [u8]),
    /// The slot's group's dummy.
    Empty,
    /// A child as given: an unproved one ([`ProverSetup::forged_child`]).
    Child(&'a Child),
}

impl<const K: usize, M: LevelMode> ProverSetup<K, M> {
    /// **This setup with its level shape edited**: a test's setup whose shape
    /// is not the one `S` derives ([`Self::records`]).
    ///
    /// # Panics
    ///
    /// If its objects are shared.
    pub fn with_level(mut self, edit: impl FnOnce(&mut crate::LevelShape)) -> Self {
        edit(&mut Arc::get_mut(&mut self.kept).expect("a setup's own objects").shape);
        self
    }

    /// **This setup with its SC consumer's matrices edited**: a test's setup
    /// whose `V` or `R` is not the one `S`'s pass writes ([`Self::records`]).
    ///
    /// # Panics
    ///
    /// If its objects are shared.
    pub fn with_sc(mut self, edit: impl FnOnce(&crate::recursion::consumer::ScMatrices) -> crate::recursion::consumer::ScMatrices) -> Self {
        let steps = &mut Arc::make_mut(&mut Arc::get_mut(&mut self.kept).expect("a setup's own objects").case.lowered).steps;
        let Some(crate::recursion::consumer::Consumer::Sc(sc)) = steps.iter_mut().find(|c| c.system().is_some()) else {
            panic!("the level has an SC consumer")
        };
        let [group] = &mut sc.groups[..] else { panic!("a level of one group") };
        group.mats = Arc::new(edit(&group.mats));
        self
    }

    /// **This setup over another decoding of `S`**: a test's setup whose
    /// artifact, its marks edited, is not the `S` its plan and files are of
    /// ([`Self::records`]).
    ///
    /// # Panics
    ///
    /// If its objects are shared.
    pub fn with_artifact(mut self, art: Artifact<M>) -> Self {
        if let Some(g) = self.kept.own {
            self.groups[g].child.artifact = art.content();
        }
        Arc::get_mut(&mut self.kept).expect("a setup's own objects").artifact = Arc::new(art);
        self
    }

    /// **This setup proving under another key**: the same shape, its
    /// transcripts keyed with `key` in place of its family's. A
    /// verifier of `S`'s family refuses such proofs, and a parent keyed by it
    /// refuses them as children; it is how a foreign proof of `S`'s shape is
    /// made, to be refused.
    pub fn under(&self, key: [u8; 32]) -> Self {
        Self { key, ..self.clone() }
    }

    /// **The written filler** (`docs/setup-phase.md` §3.3), for a test
    /// that fills a slot by hand or hands it to a verifier (which refuses
    /// it): the key's zero proof as a dummy child at flag and state zero, and
    /// its proof file. Its transcript and opening are consistent; its
    /// statement is false.
    ///
    /// # Panics
    ///
    /// If the key's filler does not reload or write.
    pub fn filler(&self) -> Child {
        self.empty_slot(0).unwrap_or_else(|e| panic!("the dummy child: {e}"))
    }

    /// **A child that claims `state` with validity flag `live` and proves
    /// nothing**, for a test that a parent refuses it: a filler's run under
    /// that state, its witness filled without checking its gates. Its
    /// transcript and openings are consistent, so only the parent's
    /// constraints can catch it.
    ///
    /// # Panics
    ///
    /// If the prover fails other than by the statement being false.
    pub fn forged_child(&self, seed: ProverSeed, state: [u8; 32], live: F128) -> Child {
        let (w, case) = self.filler_parts(&seed, state);
        morps_core::honesty::dishonest(|| {
            proof_with(w, case, self.kept.clone(), &self.label, live, seed.child("filler.prover", 0), (&crate::recursion::honest::witness_of, self.calls()))
        })
        .child
    }

    /// **A proof made regardless of its statement**, for a test that the
    /// verifiers, not the prover's own check, refuse it: [`Self::prove`]
    /// with the proof's witness filled without checking its gates.
    ///
    /// # Panics
    ///
    /// If a child's openings do not read back.
    pub fn forged_step(&self, children: [Child; K], step: &crate::recursion::app::Step, seed: ProverSeed) -> ChainProof<K, M> {
        self.forged(children, step, seed).unwrap_or_else(|e| panic!("the children's openings read back: {e}"))
    }

    /// **[`Self::forged_step`] over slots** ([`Slot`]), refusing what does
    /// not place: a file as [`Self::prove_step_files`] reloads it, an empty
    /// slot its group's dummy, and a child taken as given if it is a proof
    /// of its slot's group's role's artifact.
    ///
    /// # Errors
    ///
    /// [`LoadError::Child`] naming a slot whose file is refused or whose
    /// child is of another role; a dummy's refusal; and children whose
    /// openings do not read back ([`LoadError::Proof`]).
    pub fn forged_slots(&self, slots: [Slot<'_>; K], step: &crate::recursion::app::Step, seed: ProverSeed) -> Result<ChainProof<K, M>, LoadError> {
        let groups = self.slot_groups();
        let mut children = Vec::with_capacity(K);
        for (c, slot) in slots.into_iter().enumerate() {
            children.push(match slot {
                Slot::File(bytes) => self.reloaded(c, groups[c], bytes)?,
                Slot::Empty => self.empty_slot(groups[c])?,
                Slot::Child(child) if child.artifact.hash == self.groups[groups[c]].child.artifact.hash => child.clone(),
                Slot::Child(_) => return Err(LoadError::Child { slot: c, err: Box::new("not a proof of its group's role".into()) }),
            });
        }
        let children = children.try_into().unwrap_or_else(|_| unreachable!("K children"));
        self.forged(children, step, seed).map_err(opened)
    }

    /// [`Self::forged_step`], refusing children whose openings do not read back.
    fn forged(&self, children: [Child; K], step: &crate::recursion::app::Step, seed: ProverSeed) -> Result<ChainProof<K, M>, VerifyError> {
        let (w, case) = self.case_of(children, step)?;
        Ok(morps_core::honesty::dishonest(|| {
            proof_with(w, case, self.kept.clone(), &self.label, F128::ONE, seed, (&crate::recursion::honest::witness_of, self.calls()))
        }))
    }

    /// A filler's workload and case, its public state `state`.
    fn filler_parts(&self, seed: &ProverSeed, state: [u8; 32]) -> (DeployedWorkload<K>, DeployedCase<M>) {
        let kept = &self.kept;
        let key = self.key();
        let mut values = seed.stream("filler.values");
        let mut word = move || values.next_u64();
        let f128 = |word: &mut dyn FnMut() -> u64| F128::new(word(), word());
        let public = morps_core::channel::public_item(&key, &self.params, &NULL_STATE);
        let shapes: Vec<Arc<ChildShape>> = self.groups.iter().map(|s| Arc::new(ChildShape { public: public.clone(), ..s.child.clone() })).collect();
        let slots = self.slot_groups();
        let children: [Child; K] = std::array::from_fn(|c| Child {
            shape: shapes[slots[c]].clone(),
            proof: ProofFile { stream: Vec::new(), opened: morps_core::query::Opened::from_parts(Vec::new(), Vec::new()), deferred: Vec::new() },
            z: (0..shapes[slots[c]].plan.widths.len()).map(|_| f128(&mut word)).collect(),
            run: Default::default(),
        });
        // The permutation inputs: arbitrary on every live lane, and on the
        // dropped ones the constant `c` the dense layout reads them back
        // with (`morps_iop::keccak::dense::pack`); each real instance in `D`'s
        // order and in its hash's chain, permuted where the tables are built.
        let dl = &kept.case.unpack.dense;
        let mut chains: Vec<Vec<Vec<State>>> = dl.classes.iter().map(|c| vec![Vec::with_capacity(c.blocks); c.real]).collect();
        let mut dense = Vec::with_capacity(dl.instances());
        for (c, chains) in morps_field::ZipEq::zip_eq(dl.classes.iter(), &mut chains) {
            for j in 0..c.blocks {
                for (h, chain) in chains.iter_mut().enumerate() {
                    let mut st = State::default();
                    for l in Lane::ALL {
                        st[l] = if l.index() < c.lanes(j) {
                            word()
                        } else if l.index() == morps_iop::keccak::SIDE_LANE {
                            c.side(j)
                        } else {
                            0
                        };
                    }
                    debug_assert_eq!(chain.len(), j, "hash {h}'s block {j}");
                    chain.push(st);
                    dense.push(st);
                }
            }
        }
        let inputs = chains.into_iter().map(|hs| hs.into_iter().map(morps_iop::keccak::sponge::Absorbed::States).collect()).collect();
        let aux = (0..kept.case.aux.len()).map(|_| f128(&mut word)).collect();
        let case = DeployedCase { case: kept.case.clone(), pcs: (*self.kept.pcs).clone(), inputs, dense, aux };
        // Nothing of the workload but its children's slots and public item
        // is read once its case is given: its hashes fill only a case
        // ([`crate::recursion::case::CaseShape::over`]), which this one is not.
        let w = DeployedWorkload {
            label: self.label.clone(),
            key,
            params: self.params.clone(),
            state,
            layout: kept.case.lowered.hashes.clone(),
            absorbed: Vec::new(),
            children,
        };
        (w, case)
    }

    /// `K` first proofs ([`Self::first`]), the `i`-th's randomness the
    /// pinned seed's `label` stream `i`: a test harness's first level.
    pub fn firsts(&self, label: &str) -> [ChainProof<K, M>; K] {
        std::array::from_fn(|i| self.first(&Default::default(), ProverSeed::pinned(0).child(label, i as u64)))
    }
}

impl<const K: usize, M: LevelMode> ChainProof<K, M> {
    /// The workload it proves over.
    pub fn workload(&self) -> &DeployedWorkload<K> {
        &self.w
    }

    /// Its outgoing accumulator, as its prover derived it.
    pub fn acc(&self) -> &Accumulator {
        &self.acc
    }
}

/// **The level of `pt` proved** at `shape` under `keyed`, its prover's
/// randomness drawn from `seed`, between the marks `fixed_point.prove` and
/// `fixed_point.proved`. The test chain's seeds are the public pinned
/// seed's ([`proof_seed`]), so its proofs hide nothing; a production
/// harness draws its own from the OS.
///
/// # Panics
///
/// If it does not prove.
pub(crate) fn prove<const K: usize, M: LevelMode>(pt: &ProofParts<'_, K, M>, shape: &CompiledShape, keyed: Keyed<'_>, seed: ProverSeed, k: u64) -> Proved {
    prove_by(pt, &shape.level, keyed, (seed, k), &crate::pads::Walked(shape))
}
