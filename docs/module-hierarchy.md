# The module hierarchy

**Status:** design: the crate graph as the manifests have it, what remains of
the reorganisation that produced it, and the table of functionality
implemented twice, as the code stands.

## 1. The crate map

Flat crates, hyphenated names, one or more a layer, so the compiler
enforces the direction. What each crate holds, the file to open first and what never goes in it:
[`code-map.md`](code-map.md) §1.

The edges between the workspace's own crates, read off the manifests:

```text
morps           ──> morps-snark, morps-decider, morps-artifact, morps-cart, morps-hash
morps-bench     ──> morps, morps-core (testing)
morps-bench/wasm ──> morps-bench, morps-core (testing); outside the workspace
morps-snark     ──> morps-pcs, morps-iop, morps-sumcheck, morps-artifact, morps-core, morps-cart, morps-hash, morps-field
morps-pcs       ──> morps-sumcheck, morps-artifact, morps-core, the utilities
morps-iop       ──> morps-sumcheck, morps-artifact, morps-core, the utilities
morps-decider   ──> morps-artifact, morps-core, morps-cart, morps-field
morps-sumcheck  ──> morps-core, morps-cart, morps-hash, morps-field
morps-artifact  ──> morps-core, morps-cart, morps-hash, morps-field
morps-core      ──> morps-cart, morps-hash, morps-field
morps-cart      ──> morps-ntt, morps-hash, morps-field
morps-ntt, morps-hash ──> morps-field
```

`morps-iop` and `morps-pcs` do not depend on each other; `morps-iop`
reads `morps-artifact` for the opening's dimensions
(`security::OpeningDims`, which the query engine's sizes are built from)
and the opening's mode markers (`mode::{Plain, Hiding}`).

What the map guarantees, by the manifests:

- **The decider proves nothing.** Its normal dependencies are field,
  core, cart and artifact (with ntt and hash through cart): no
  `morps-sumcheck`, `morps-pcs`, `morps-iop` or `morps-snark`. What
  "no prover code" leaves in its graph: core's `Prover` handle and
  `Padding` sink (the round walkers both handles share are written once,
  `AGENTS.md` §2), `morps-hash`'s grind and `morps-ntt`'s fast transform,
  which it links and does not call, and `rayon` from four crates.
- **The IOP crate names no PCS.** `morps-iop` has no `morps-pcs` edge;
  the witness placement (`cs::Witness`, `cs::Grid`) is core's.
- **The library is a leaf.** No workspace crate depends on `morps` but
  the benchmark harness, `morps-bench`. An application depends on it as on
  any crate, in a native or a wasm32 build.
- **Only the finder searches.** `morps_snark::recursion::finder` is the
  one entry point that outputs an artifact and its CART files
  (`finder::keygen`, reached through `cache::keygen`); every other
  component takes the artifact it is given.
- **Wire strings keep "level".** Leaf ids `level.*`, the PRG label
  `level.pads`, the CART name `level.system` and the test labels are
  frozen; the `Level*` type names were renamed in one step.

## 2. What remains of the reorganisation

| item | state |
| --- | --- |
| The handles out of the decider's crates | not done: it needs `channel`, `sym` and `trace` split mid-file and core's mint opened |
| Ligerito's two needs outside the trait: the queried generator rows as a positions built-in, `Row`'s contraction as a leaf at other points | not built ([`query-sets.md`](query-sets.md)) |
| The lowering's remainder: a second group, the class order, the row's table on the tape, the pieces still written by hand | not built ([`lowering.md`](lowering.md) §2, §9) |
| The `depth` public input | gone: a public state and a validity flag per child ([`business-logic.md`](business-logic.md)) |
| The hand-written opening schedule of the duplex and measured fixtures (`keccak::region::opening`) | stays: it feeds the base child of the keygen seed, so a recorded opening would move fixture bytes. `morps-snark`'s `opening_layout` checks it against a live opening's tape: its transcript events and its whole query half, `code` and `records` included, agree at a hiding, a plain and a fold-grinding opening; it states no `Call` or `Table` event |

## 3. Functionality implemented twice

Each entry: the functionality, where it was twice, where it stands. The
rule is one implementation per functionality (`AGENTS.md` §2);
an exception is raised again whenever it is found.

| # | the functionality, twice | sites | where it stands |
| --- | --- | --- | --- |
| C1 | the untwisted duals table `D` and the dual basis | `morps-cart/src/builtin.rs` and Ligero's twist | one: `morps_cart::builtin::{dual_basis, untwisted_duals}`, which Ligero and `morps_artifact::leaf` read |
| C2 | "answer every call of a compiled tape and run it" | the decider's `walk_in` and `honest::reloaded` | one: `morps_artifact::calls::{Answers, run}` |
| C3 | `ū` read off the stream | the artifact's reader and `Pcs::u_bar_of` | one: `morps_artifact::artifact::u_bar_of`, from the tape |
| C4 | the query phase's tables from a real opening | the query oracle and the tape-walked path | one: the oracle deleted |
| C5 | `MerkleDims` three ways | | one constructor, `MerkleDims::new` |
| C6 | the step's matrix list | `region_level_config_in` and the artifact's tape | one: `lower::Matrices`; the selector's routes, hosts, folded set and fold order iterate its roles (`Matrices::{roles, routed}`) |
| C7 | the eq tensor of a point | `point_eval_weights` | deleted, callers on `morps_field::eq_table` |
| C8 | two CART directory stores | the decider's `MatrixStore` and the key cache's `Store` | one: `morps_cart::store::MatrixStore`; the two directory readers (`Dir::read`, `cache::read`) list through one `morps_cart::list_dir`, which refuses an entry that fails to list; what each keeps of the listing differs: the decider reads every `*.cart` and `*.morpsa` path, a directory or dangling link among them (then `Io`), the cache skips what is not a file and refuses a non-UTF-8 name of any file |
| C9 | `p` and `x` computed twice by the prover | `Compiled::{p_values, sent}` and the compiled walk | one: `pads::trace::system_inputs`; `p_values`, `sent` are the differential tests' second evaluator (`AGENTS.md` §8), kept, `p_values` behind `testing` |
| C10 | a second post-order walk | `artifact::Flatten::classify` | on `trace::post_order`; every reader walks the tape's ids (`trace::Dag::cone`) and `post_order` is gone |
| C11 | the contraction param's framing | the decider, `FixedLeaf`, Python | one Rust codec, `morps_cart::affine::{contraction_param, read_contraction_param}`; Python keeps its one |
| C12 | the block framing | `Transcript` and `absorb::Cursor` | one: `transcript::Framing` over a `FrameSink`; the transcript tests' hand-built `Framing` stays, the layout written from `docs/hash-function.md` alone and hashed by a foreign SHA3 |
| C13 | hex encode and decode | seven sites in five crates; fifteen inline byte encoders and three field-element helpers found after | one: `morps_field::hex`, `hex::element` for an element, behind `testing` |
| C14 | the Frobenius chain `(x, x², x⁴, …)` | the PCS batch point, `mu`'s chain, the twist (the batching sites draw independent coordinates since) | one: `mle::frobenius_chain` |
| C15 | the eq table | `morps_cart::factored::eq_table`, `morps_ntt::basis::Matrix::mle_eval`'s inline copy and its tests', and `morps_core::mle::eq_table` | one native body: `morps_field::{eq_table, eq_table_scaled}` (parallel, NEON), every caller's one path; `mle::eq_table_in` stays the one value-domain form, its gates the traced verifier's, as `mle::eq_table_scaled_in` seeded with one; `pads::layout`'s sub-run weights are that function seeded with the run's coefficient |
| C16 | sumcheck round loops outside the shared walkers | Ligero's row rounds (`ligero/protocol/open.rs`, `verify.rs`), the column fold's children (`lookup_encode/cols.rs`), the fold schedule (`fold/schedule.rs`) | **not the same walk**: a round with its grind nonce and second squeeze in one phase; `k` children's eq-tail claims on one challenge; staggered folds sharing a challenge |
| C17 | the opening's stream layout | Ligero's verifier reading it (`ligero/protocol/verify.rs`), `ZkProof::decode` (`zk.rs`, behind `testing`), `OpeningDims::of_set` reading it off a tape (`morps-artifact/src/security.rs`) | **open**; the grind claims' placement (bits 64.. of the first query challenge and of the challenge after each `α`) is also stated by the verifier, by `of_set` and by admission's L10 (`check_query_half`) |
| C18 | the codec of the contraction leaf's box | morps-iop's `FixedLeaf`, the decider's `StridedBox` and `Cursor`, Python's `_Box` | one: `morps_cart::affine::AffineMap::{to_param, read_param}`; Python checks with `cart._affine_map_ok` |
| C19 | the output layer's weight | `Weight::Terms` and `Weight::Tensor` | one: the terms; the tensor route deleted with the `Weight` enum |
| C20 | the lincheck's round loop | `prove_rounds`/`run_rounds` without riders, `phased_sum_rounds` with | one: the phased walker always; the riderless pair, which only tests call, behind `testing` |
| C21 | Python's transcript | the hand-written duplex and `RehashTranscript` | one: `sponge.Transcript`, stock SHA3-256 |
| C22 | the parent's configuration, witness and step list | `region_level_config_in` + `with_sc`, `honest::{honest, honest_one}`, `DeployedTiles` | one each, off the walk: `Lowered::config`, `honest::hashes`, `lower::lower` |
| C23 | the transcript runs' placement | `TranscriptRuns`' named runs and the builders `pcs_row`, `pcs_caps`, `pcs_sel` | one: `Run::{sent, squeezed}`, `ZeroRun::boxes` |
| C24 | SplitMix64 and xorshift64 | `morps_field::testing::{SplitMix, Xorshift}`; copies in `morps-hash`'s grind and batch tests and `grind_bench`, `keccak::witness::random_states`, `keccak::inverse`'s self-check, `deployed`'s payload | one: `morps_field::testing`, behind `testing`; the self-check draws none |
| C25 | `⌈log₂ n⌉` | `mle::log2_ceil`; 23 inline `next_power_of_two().trailing_zeros()` and `keccak::dense::lg` | one: `mle::log2_ceil` above core; `morps-cart` keeps its own in the affine validation, below core |
| C27 | the packing's log width | `morps_field::LOG_PACKING`, read directly by `steering` and `consumer` | one |
| C29 | the leaves of a child's or a decided tape's calls, slot by slot | the decider's `walk_in`/`with_leaves` (`Answer`), `honest::Answered` (`Slot`) | **open**: the slot kinds differ by who answers a matrix call (the store, the owed claims and stacks, a pool) |
