# The proof file, `MORPSP01`

**Status:** normative spec. Last checked against code 2026-10-05.

This page defines one byte string per level proof. There is no `serde`,
no alternative encoding and no mode flag. It follows the two other
canonical formats, `docs/verifier-artifact-format.md` (MORPSA, cited
below as "MORPSA §n") and `docs/cart-format.md`. Where this page and the
code disagree, this page wins. The reference implementation is
`morps_core::wire` (the stream) and `morps_artifact::file` (the file); the
Python mirror is `python/morpsa/proof.py`.

**The idea.** A level's verifier reads every prover message through one
straight-line schedule: the schedule of its artifact's tape (its node order), then the
opening's query half. The schedule has no control flow, so the verifier
always knows the next message's tag and arity. So the proof is those
messages' field elements, in schedule order, with **no tags and no
lengths**. Only one part of a proof is never absorbed: the opened columns
and their Merkle siblings. It follows the elements as a **trailer**, in
the order the query phase reads it. The **verifier reads the bytes
directly**: its phases pull their messages from one cursor over the
stream, and only the trailer is decoded into structs (§5). A test, a
tool or a measurement finds a message in the stream by the schedule
(`morps_core::wire::Locator`, under `testing`): no typed form of the
stream exists beside it.

## 1. Model

A proof is always read **against its verifier**, and the verifier is its
artifact `A` (MORPSA20, or MORPSC20 for a clear level, `docs/zk-pads.md` §9,
whose tape is the compiled verifier and whose stream carries the system's
elements after the IOP's, read as any other — `FileShape::of_tape`), whose tape
runs through the opening's row half (`morps_snark::trace`, then
the compile) and whose query half states the
**opening record** `O` (§3.4). `A`
fixes the **schedule** `S(A)`, the sequence of `(tag, arity)` reads:

$$ S(A) = \big[\,(t, a) : \text{each event of } A \text{ of kind 0 or 6, in order}\,\big] \;\Vert\; \big[\,(\texttt{0x32}, 1)\,\big] $$

The last read is the query half's `PowNonce` (`morps_pcs::msg::OPENING_QUERY`).
After it the verifier squeezes the `n_queries` query challenges and makes
no further read (`ligero::protocol::verify_query_half`). A level's tape
records the query half (MORPSA §10.2), so the recursion places the same
schedule as `morps_core::absorb::place` over the tape's `Tape::transcript`, which the `honest`
module uses for a child's whole Fiat–Shamir run, and `S(A)` is the tape's reads and
then the nonce. `O` is read off the same tape's query half
(`morps_artifact::security::OpeningDims::of_set`), and `FileShape::of_tape` takes
the artifact's hash, its tape and that query half alone
(`Content::file_shape`).

A proof has three sections:

- a **header**: what the proof is for;
- the **stream**: every element of every message in `S(A)`, in order;
  `16·(msgs + 1)` bytes, with `msgs` the artifact's first counter;
- the **trailer**: the opened columns and their Merkle siblings.

**The premise is checked, not assumed.** `morps-snark/tests/proof_format/mod.rs`
walks `S(A)` over a real proof file's stream: for each read, one message
of the schedule's arity off a `ProofReader`, the stream exhausted at the
end. The decider runs the level from the stream and reproduces the native
rows and outputs, ending in lockstep
(`s_proof_file_from_disk_is_decided_and_section_10_is_refused`). The walk
checks the count, and the decider's run checks that the order is the
verifier's.

## 2. Inventory

Every message of a level, by the protocol that sends it, in stream
order. Class: **T** is a transcript message (tag, arity, count); **Q** is
query data, in the trailer; **D** is derived or redundant and is not
serialized; **S** is fixed by the shape and is not serialized (a variant,
a length). Counts are per proof. `ν` is the level's instance variables,
and "clear" marks a message sent without a pad (event kind 6).

**The tables are a map from bytes to meaning**: which protocol's part a
stream element is, and which trailer record a column is. The counts are
the level's artifact and its statement's (the schedule `S(A)`, §1); the
prover writes only the bytes (§5.4).

**Who reads T.** The native verifier, from the stream, through its
handle (§5). The interpreter and the decider, through the same cursor as
their `Replay`. A parent's prover, through `honest::fill`, over the
child's own verifying run of those bytes (`honest::Child::run`). Python, through `ListReplay`.

**Who reads Q.** The query half's advice tables (MORPSA §3.1), at the
native verifier and at an interpreter of the tape alike, through the one
translation of the trailer to squeeze order, `query::Opened::advice`. A parent's
prover reads Q too: the child's leaves and path nodes become its
committed workload (`honest::hashes`), which the query and path
consumers then check in the parent's circuit.

### 2.1 The level and its opening

| protocol | part | class | wire |
| --- | --- | --- | --- |
| the level (`morps_snark::prove`) | the commitment | T | `Cap` `0x33` × 2, `commitment_len` messages, clear, **the level's first messages** (`morps_core::cs::read_commitment`). Each message is one digest's two little-endian halves (`bytes_as_elements`), so the stream carries the digest's 32 bytes verbatim |
| | the commitment's sample | T | `SampleAnswers` `0x37` × 4, once, clear, after two squeezed points: the evader on the commitment's two halves at each point (`morps_core::cs::read_sample`, [`beep-opening.md`](beep-opening.md) §3.2) |
| | the statement | S + T | the level statement's messages (the region statement's, none for `NoStatement`), §2.2 |
| | the lincheck | T | below |
| | the level's fold | T | `FoldScalar` `0x0E` × 1, the count the level's fold fixes (none when nothing folds); terminals D, leaf outputs |
| | the system | T | below |
| | the opening | T + Q | below |
| the system (`morps_snark::system`) | phase one | T | `GateRound` `0x0B` × 3, `n_g` of them |
| | the landing | T | `SystemLanding` `0x38` × 3, once, clear: `q, a, b` |
| | phase two | T | `RoundPair` × 2, `n_y` of them |
| | `y_hid` | T | `Scalar` × 1, once |
| the lincheck (`morps_sumcheck::linrows`) | the rounds | T | `RoundPair` `0x0C` × 2, one per round |
| | the evaluation | T | `Scalar` `0x0D` × 1, once |
| | the riders | T | `FoldScalar` × 1, round-major: one per rider per round, a pair's one on a round that binds a coordinate it shares (`RiderPair`, [`matrix-folding.md`](matrix-folding.md) §13.14) |
| | the claim rows' values | D | leaf outputs (`level.matrix_mle`) |
| the opening (`morps_pcs::zk`, `ligero::protocol`) | the orbit | T | `SHatHead` `0x35` × 7 (`t_1 … t_7`), then `SHat` `0x30` × 8, 15 messages, clear: `16·127` bytes |
| | the rounds | T | `RoundPair` × 2, `ν + ν_c` messages, clear: the `ν` row rounds, then `ū`, then the `ν_c` column rounds |
| | the samples' answers | T | `SampleAnswers` `0x37` × 4, clear, one after each of the first `ν − 1` row rounds (after its fold nonce), two points squeezed before it and two batches after (`docs/pcs-interface.md` §3.3) |
| | the fold nonces | T | `FoldNonce` `0x34` × 1, clear, the `u64` widened (§3.3): one after each of the first `ν` `RoundPair`s — the row rounds — when the tape's `fold_grind_bits > 0` (MORPSA §10.2), none otherwise (`docs/pcs-interface.md` §9) |
| | `ū` | T | `UBar` `0x31` × 8, `K/8` messages, clear (`K` is a multiple of 8, `Layout::msg_len`) |
| | the query nonce | T | `PowNonce` `0x32` × 1, clear, the `u64` widened (§3.3) |
| | the opened columns and siblings (`query::Opened`) | Q | trailer (§3.5) |
| | the positions | D | squeezed (`query_positions`) |
| | the distinct-column count | D, written | derived from the positions, and written anyway (§3.5) |
| a column (`ColumnData`) | `salt` | Q | the tape's salt (`FileShape::salt_bytes`): 16 under a padded artifact, 0 under a clear one (§3.4) |
| | `symbols` | Q | the leaf payload, `Layout::leaf_payload` (§3.5) |

The trailer's codec lives in `morps_artifact::file`.

### 2.2 The statement

| protocol | part | class | wire |
| --- | --- | --- | --- |
| the region statement (`morps_snark::recursion::selector`) | the consumers | S + T | the count and each kind are `RegionStatement::consumers`' (shape) |
| | the pipeline | T | below |
| | the folds | T | `FoldScalar` × 1, round by round, within a round each live fold's in fold order, then one per live stream group (`Schedule::grouped`, [`recursion.md`](recursion.md) §5); `RegionStatement::fold_schedule` says which is whose. A grouped stream sends none of its own. A fold's round is one scalar per committed claim, then its clear claims' two (`PublicStream::Batched`) or, when its clear part is one tensor claim, that claim's one (`PublicStream::Stripped`) |
| the stand-in consumer (the stand-in base child only) | the values | T | `ClaimedSum` `0x0F` × 1, one per tile |
| the path consumer (`lookup_encode::steering`) | the rounds | T | `RoundPair` × 2, one per round |
| | the evaluations | T | `Evals` `0x0A` × 2, two messages |
| | the selector | T | `Scalar` × 1 |
| the query consumer (`lookup_encode::query`) | the top | T | `ClaimedSum` × 1 |
| | the sums | T | `ClaimedSum` × 1, one a child: its column fold's sum `σ_c` |
| | the outer rounds | T | `RoundPair` × 2 per round, `n_r + lg K` rounds |
| | the outer evaluations | T | `Evals` × 2, two messages: `(t̃, ũ)`, then `(C̃ap, L̃)` |
| | the axis | T | `AxisTail` `0x36` × 5, `⌈d/5⌉` a round over `log q + lg K` rounds, `d` the stripped degree `max(n_r, cap_depth)` (+1 over `K`), zero past `d` (`QueryDims::{axis_rounds, axis_degree, axis_messages}`) |
| | the landing | T | `Scalar` × 1, `QueryDims::landing_len` of them: each position bit's `s_b(ρ)`, then the two products' partial products |
| | the selector | T | `Scalar` × 1: the position bits' claim at `β ‖ ρ` |
| | the column fold (`lookup_encode::cols`) | T | `ColsEqTail` `0x07` × 1, `ν` a child |
| the SC consumer (`morps_snark::recursion::sc`) | in stream order | T | per shared round (`ν`): a `GateRound` `0x0B` × 3, the riders' `FoldScalar`s, on the first `ν_c` rounds one `FoldScalar` a child (`row_scalars`), then one `RoundPair` × 2 a vector rider (`vectors`); `log₂ K` child rounds, `GateRound` then the vector riders' `RoundPair`s; the landing, eight `ClaimedSum`s (`A, B, C`, `P = A·B`, then the shares of `A`, `B`, `C` and the ties' view); per view round (two) the riders' `FoldScalar`s, a pair of a rider of `V`'s and one of `R`'s sending one on these and the shared rounds; each pair's `R` half at the landing, one `FoldScalar` (`landed`); the short rounds, each a `RoundPair` and `R`'s claims' `FoldScalar`s (`short_riders`); the tiles, three `ClaimedSum`s |
| the pipeline (`keccak::region::pipeline`) | the preimages' selector (`region::select`) | T | `RoundPair` × 2, `ν` of them |
| | the split (`region::split`) | T | `σ_X`: `ClaimedSum`; the rounds: `RoundPair` × 2, 12 of them. `σ_Y` is D |
| | `x_value` | T | `ClaimedSum` × 1 |
| | the hashes' selector | T | `RoundPair` × 2, `ν` of them |
| | the chain | T | below |
| the chain (`keccak::chain`) | the layers | T | 24 layers, each: the `h` rounds `EqTail` `0x04` × 2 (`ν`), the dense rounds `DenseTail` `0x05` × 3 (9), the slices `Slices` `0x06` × 5 (1) |
| | the witness layer | T | the dense rounds `WitDenseTail` `0x08` × 2 (`ν + 12`); the leaf `WitnessLeaf` `0x09` × 1; the riders `FoldScalar` × 1 |
| | the chain's fold | T | `FoldScalar` × 1, two per round over 24 rounds plus one per committed claim; the terminal is D, a leaf output |

No proof field is absorbed raw, so the stream holds the whole transcript
part, and the schedule walk's exhaustion check covers all of it.

**Every length is the shape's.** The level's `lin` and `fold` counts are
its configuration's, the opening's are its `Layout`'s, and the
statement's are its `RegionStatement`'s (from its dimensions and the
counts of the inputs a walk at `Trace` hands it, not from a run of its
check), and the phase cursors read exactly the shape's
count. The only per-proof length is the trailer's distinct-column count.

## 3. Encoding

### 3.1 Layout

| section | contents |
| --- | --- |
| magic | 8 bytes, `MORPSP01` |
| artifact | 32 bytes: `H(A)`, the hash of the verifier artifact that reads this proof (MORPSA §8) |
| public | `u32` length, then the public item: the key (32 bytes), or the key, the role's `n_π` network parameters and the state (`64 + 16 n_π`, `morps_core::channel::public_item`, [`network-parameters.md`](network-parameters.md) §2.2), `n_π` the parameters the role's tape reads past its key's and state's four inputs (none, today); another length is `FileError::Public` |
| label | `u32` length, then the label's bytes |
| stream | `16·(msgs + 1)` bytes: the elements of `S(A)`'s messages, in order (§3.2) |
| column count | `u32` `n`, `1 ≤ n ≤ n_queries` |
| columns | `n` records, each the salt its tape states (16 bytes hiding, none plain), then the leaf payload (§3.5) |
| siblings | `n·L` digests of 32 bytes, column-major (§3.5) |
| deferred outputs | nothing, or `u32` `d ≥ 1` and `d` elements of 16 bytes (§3.8) |

All multi-byte integers are little-endian. There is no padding, no
alignment and nothing after the deferred outputs.

**The header names the run, and trusts nothing.** A run is given three
things besides the artifact and the proof (MORPSA §9): the label, the
public item that follows it into the sponge, and which artifact to run.
The header carries all three, so that a file can be verified, cached or
handed to Python on its own.

- The label and the public item are the transcript's first absorb, its
  opening (`Transcript::keyed`, [`hash-function.md`](hash-function.md)
  §4). A wrong one moves the sponge before the first
  squeeze, and the verifier rejects. A verifier that expects a particular
  label or public item compares them before it runs; a cache keys on
  them.
- The artifact hash **selects**. A reader holding an artifact refuses a
  proof whose header names another before it reads the stream, which is
  how a proof of another shape is caught (§4). The decider's outermost
  check (`Decider::decide`, key = `H(A)`) runs from the file.

The hash and the key are two fields because a proof's key is not always
its own artifact's hash. Every proof of a chain runs under one key, the
outermost artifact's hash (`recursion.md` §7.2), so a proof whose child
is under another artifact hands that child a key that is not the child's
own artifact's: the deployed proof's child, under the deployed proof's
key, is one. For a proof of `S` over proofs of `S` the two are both
`H(S)`.

### 3.2 The stream

For each `(t, a)` of `S(A)`, in order, write the message's `a` elements.
Each element takes 16 bytes: its `u128` little-endian, which is MORPSA
§1's two little-endian `u64`s with the low word first. There is no tag
and no length, as in the sponge, where the tag fixes the arity
(`docs/hash-function.md` §5). Every 16-byte string is an element of
$$ \mathbb{F}_{2^{128}} $$, so no stream element is non-canonical except
the nonces (§3.3).

The stream is **the proof input of any MORPSA run**: MORPSA §1's proof,
tag-framed messages read by the tape's kind-0 and kind-6 reads, counted by the
artifact and not held by it. Its first `16·msgs` bytes are therefore also
how a bare tape's proof is written.

**What each element is.** The value that went on the wire: `x = v + m`
for a padded element, `v` for a clear one. The format never distinguishes
the two; only the event kind does.

### 3.3 The nonces

A proof carries one nonce for the query phase's grind (`PowNonce`
`0x32`, the stream's last element) and, when the row rounds grind, one
after each row round's pair (`FoldNonce` `0x34`,
`docs/pcs-interface.md` §9). Each is a `u64`, and the transcript absorbs
it as the element `F128::from(nonce)`: the nonce in bytes 0–7, zero in
bytes 8–15. A reader MUST reject a nonce element with any of bytes 8–15
nonzero; `S(A)` says which elements are nonces (their tags). They are
the non-canonical elements of the format: accepting one would let two
files carry one proof's transcript up to a nonce the protocol cannot
represent. Since the verifier reads the stream in place (§5), it MUST
check the rule itself: `verify_query_half` checks the query nonce where
it reads it and the row rounds' nonces, which the row half read and
handed on, beside it, so the rule holds whether or not a reader
pre-parses the file. A parent that verifies the proof as its child
states the same rule: fixed-bytes claims pin bytes 8–15 of each nonce's
transcript slot at zero (the zero claims of the query set, `QuerySet::zeros`,
`morps_iop::keccak::region::fixed::Kind::Zero`), so the relation accepts no
child its native verifier refuses.

### 3.4 The opening record, from the artifact's tape

The numbers a reader needs to size the trailer, which the tape's query
half states (MORPSA §10.2; `OpeningDims::of_set`, `FileShape::of_tape`):

| field | meaning | read off the tape |
| --- | --- | --- |
| `n_rows` | committed rows, one symbol each in a column | the leaf hash's payload, `[n_queries, n_rows]` |
| `log_domain` | the codeword's `log₂` | the positions' bits |
| `n_queries` | the query squeezes | the positions' squeezes |

The record never comes from the proof: a verifier that read `n_queries`
off a prover's file would accept one query. The key commits to the tape,
so to it (MORPSA §10.4). The grinds are the tape's too, its query set's
(MORPSA §11 L10), and with the row's length and rounds they are
what the decider reports security at.

Everything else the trailer needs is derived:

- `cap_len` is the count of `0x33` reads in `A`, a power of two.
- The path length is
  $$ L = \mathrm{log\_domain} - \log_2 \mathrm{cap\_len} $$
  (`Layout::cap_depth`; the tape's query set derives that many levels,
  MORPSA §3.1).
- The leaf payload is
  $$ 16 \cdot n\_rows $$
  bytes (`Layout::leaf_symbol_bytes`).
- The salt is the artifact's tape's (`FileShape::salt_bytes`, read off
  `QuerySet::salted`, which L10 ties to the magic). It is 16 bytes
  when the magic is `MORPSA20`, a level opened over `Pcs<Hiding>`. There is none when the magic is
  `MORPSC20`, a clear level opened over
  `Pcs<Plain>` (MORPSA §2). The
  file's magic is `MORPSP01` in both modes. Its framing follows the
  artifact the header names, so a reader holding that artifact knows the
  column's length. `ProofFile::write` refuses a salt the shape has no
  room for, and `parse` zero-fills the salt it does not read.

### 3.5 The trailer

The trailer is the query half of the artifact's opening, zk-Ligero's:
its columns and sibling paths (MORPSA §10.2).

**Column count.** The number of distinct queried positions: the
squeezes' low `log_domain` bits, sorted and deduplicated
(`query_positions`). It varies per proof, since two squeezes can land on
one position. A reader MUST reject `n = 0` or `n > n_queries`. The
verifier's query phase refuses a count other than the derived one
(`query::Opened::advice`). The count is written so that a reader can
split the file without running the sponge.

**Columns.** In ascending position. Each record is the column's salt
(16 bytes hiding, none plain, §3.4), then its **leaf payload**: `Layout::leaf_payload(symbols)`
(`docs/packing-field.md` §4.3): each row's symbol, `P`-rows then
`L`-rows, its 16 bytes `lo ‖ hi` little-endian. So **the wire column is the Merkle leaf's preimage byte for byte**, and
the salt is the one the hash carries in its side channel
(`column_leaf_hash`, `docs/hash-function.md` §4.1). A clear column's
leaf is the unsalted message, with no side-channel salt; it is not a
salted leaf with a zero salt. Every 16-byte string is a symbol, so a
column has no non-canonical form.

**Siblings.** Column `i`'s `L` sibling digests, the leaf level first,
then column `i + 1`'s (`docs/hash-function.md` §4.2; the query set
folds them). The paths are fixed-shape and per-column, with no sharing between
columns.

**The trailer is the one part decoded into structs**: a
`morps_core::query::Opened { columns, siblings }`, which the query phase takes.

### 3.6 On disk

A level's proof on disk is three kinds of file in one directory:

| file | name | what finds it |
| --- | --- | --- |
| the proof | `<name>.morpsp`, any name | the caller |
| its verifier artifact | `<hex H(A)>.morpsa`: `H(A)` in lowercase hex (`morps_artifact::file::artifact_file_name`) | the proof's header |
| its family's manifest | `<hex K>.morpsf`: the family key in lowercase hex (`morps_artifact::family::manifest_file_name`, [`family-key.md`](family-key.md) §2) | the proof's public item |
| the matrix files its tape names | `*.cart`, any name, but a stem of 64 hex digits must be the file's SHA3-256, checked before the file is parsed (`emit_fixtures` names each so) | the store, by each matrix's content hash (`MatrixStore::from_files` over `Dir::read`) |

The artifact is **content-addressed**, as the store's matrices are. The
header's artifact hash names the file to load. The `K` children of a
`K`-ary parent, all of one shape, and every level of a chain at its
fixed point, all name one file. A file stored under another name than
its hash, a manifest under another name than its key, and an artifact no
manifest names are refused (`Decider::admit_dir`). Nothing in the proof's
name is read: the header says what it is.

**The reader takes bytes, not paths.** `Header::artifact_of(bytes)`
peeks the magic and the artifact hash (§4 steps 1–2). The caller then
takes that artifact's `Content::file_shape()` and parses
(`ProofFile::parse`). The decider does all three in
`Decider::decide(bytes, expect)`, over the artifact admitted at the mode
its magic names (`morps_decider::Admitted`), after refusing a header whose label or
state is not the caller's `Expected` (`morps_decider::State`: the key
alone, one state, or any). The header is the prover's to
write, so the caller says what it accepts
([`recursion.md`](recursion.md) §7.3). Only `morps_decider::Dir::read(dir)` opens a
directory, listing it as the key cache does (`morps_cart::list_dir`: an
entry that fails to list is refused): it hands the `.cart` files to `MatrixStore::from_files` and
the manifests and artifacts to `Decider::admit_dir`, neither of which reads the
disk.

**The directory says everything, the bit forms included.** The SC
consumer's two bit forms are `2^7` times their field forms, so no file
stores their entries: the SC file writes each as a `Frob` node over its
field form (`docs/cart-format.md` §5.5), whose hash is the digest the
level's tape names, so a directory answers every matrix a level's tape
names from its files alone.

### 3.7 A directory as bytes

A directory travels as one string of bytes where there is no disk, as a
key bundle does to an embedding application (`morps`): a key directory's
`S`, its CART files and its prover key (`.morpsk`,
[`setup-phase.md`](setup-phase.md) §3.6), which only a prover's setup
reads. The encoding is
`morps_snark::recursion::cache::Files::{encode, decode}`, all integers
little-endian.

| field | bytes |
| --- | --- |
| magic `MORPSD01` | 8 |
| file count `n` | 4 |
| per file, in strictly increasing name order: the name's length, the name (UTF-8), the file's length, the file | 4, the length, 8, the length |

A key bundle is the whole key directory (`cache::kept`): `S`, every CART
file it names, `S`'s SC file among them, and the prover key. No party
derives a file it lacks: the prover's setup refuses a bundle without its
prover key or its SC file, and the decider one without a matrix `S` names
(`LoadError::Missing`, `docs/setup-phase.md` §3.1).

A name is a plain file name: not empty, not `.` or `..`, no `/` or `\`.
The decoder refuses anything the encoder does not write: another magic,
a name out of order or not plain, a length past the end, a byte after the
last file (`LoadError::Directory`). It checks no file: a setup does that
(`cache::parts`, then `ProverSetup::new` or `VerifierSetup::new`).

### 3.8 The deferred outputs

A parent's prover reloads its child from the child's file
([`setup-phase.md`](setup-phase.md) §3.2): one run of the child's
compiled tape over the file, every leaf call evaluated or given. The
**deferred outputs** give it the outputs of the child's costliest calls,
which the child's prover computed in its own run, so that the parent
need not evaluate them again.

**What they are.** The outputs, in call order, of every call of the
child's compiled tape that is deferred (a leaf of role
`Role::Deferred`: `level.matrix_mle`, a matrix claim, and
`keccak.fixed_contract`, a contraction) and whose outputs the child's
witness reads, as every deferred call's is (a `Z` cell): the calls
`honest::deferred_calls` lists, a function of the artifact's tape. At every key of the chain (`S`,
`S₂`, and with the counter and merge applications) these are the six
`level.matrix_mle` calls (`R`, the map, `level.system`, the unpack
matrix, `V`, `level.system` at its second point) and the five
`keccak.fixed_contract` calls (three framing, two label), one output
each: eleven elements, 180 bytes with the count. Each element is its 16
bytes, as in the stream (§3.2).

**How they are framed.** After the siblings: nothing, for a file that
carries none, or the count `d` as a `u32`, `1 ≤ d`, then exactly `d`
elements. A count of zero, or bytes after the count that are not `d`
elements, is refused (§4 step 7). The count is the file's, so a reader
splits the file without the child's verifier; a parent's reload refuses
a count other than its key's calls' outputs, a file that carries none
among them. A verifier, a decider and any other reader take a file that
ends at the siblings as one that carries none: the magic is `MORPSP01`
either way.

**What reads them.** Only a parent's prover (`honest::reloaded`, through
`cache::reload`), which takes them as the outputs of their calls and
does not evaluate those calls: every proof a parent proves over carries
them. The deferred
outputs are **not part of the proof**: no verifier, decider or reader of
the proof reads their values, they are not in the stream, the sponge
never absorbs them, and the artifact, the transcript and the parent's
witness are the same whether a file carries them or not. They are not
authenticated: a moved output leaves the child's verdict as it was, and
a parent proved over it holds a false matrix claim, which no verifier of
the parent accepts. A production prover takes its children's files as
valid and does not check them; with debug assertions the reload
evaluates the calls too and refuses a file whose outputs are not their
evaluations, by name. They reveal nothing a verifier does not compute:
each is a leaf output over the child's public atoms.

**Who writes them.** The child's prover (`pads::prove_with`), from its
compiled tape's run over the stream it sent (or its compiled walk's atoms,
whose calls are the tape's; [`zk-pads.md`](zk-pads.md) §7.1), picking the calls its shape lists
(`CompiledShape::deferred_calls`, placed by the setup,
`ProverSetup::built`). A shape no setup placed lists none, and its files
carry no deferred outputs.

## 4. Reading, and the canonical rules

A reader is given `A` (decoded and validated per MORPSA, at its magic's mode) and the
bytes. It MUST:

1. match the magic;
2. check the header's artifact hash equals `H(A)` computed from the
   loaded bytes, and refuse otherwise. This happens **before** the
   stream is read;
3. read `public_len`, 32 or $$ 64 + 16\, n $$ for $$ n \le 3 $$
   (`transcript::is_public_len`; a decider holds it to the role's, §3.1),
   then `label_len`, checking each length
   against the bytes remaining before it allocates;
4. take exactly `16·(msgs + 1)` bytes as the stream, rejecting a
   nonzero high half in any nonce element — the query phase's and each
   row round's (§3.3);
5. read `n` and check `1 ≤ n ≤ n_queries`;
6. require the remaining length to be at least
   $$ n\,(16 + \mathrm{payload}) + 32\,n\,L $$
   and reject a shorter tail;
7. after the siblings, accept the end of the file, or read the deferred
   outputs' count `d` and require `d ≥ 1` and exactly `16·d` bytes
   after it (§3.8);
8. decode the trailer and the deferred outputs into their structs (§3.5, §3.8).

Each rule is one `morps_artifact::file::FileError` variant (`Magic`, `Artifact`,
`Public`, `Truncated` naming the section, `Nonce`, `Count`, `Tail`,
`Deferred`). The stream is not decoded: the verifier
reads it in place (§5).

**Canonical** means that one proof has one byte string. Every section
has exactly one encoding of its content: the header's lengths are
exact, the stream's elements are their 16 bytes, the nonce's high half
is zero, a column is its leaf preimage, every length but `n` and `d` is
the shape's, and no deferred outputs are written as nothing, never as a
count of zero. So `write(parse(b)) == b` for every `b` that parses.

**How a mismatch is detected, with no tags on the wire:**

| mismatch | caught by |
| --- | --- |
| a proof for another artifact | step 2, before the stream |
| truncated, or trailing bytes | the length checks of steps 3–7: every length is the shape's, except `n`, which is bounded, and `d`, which the bytes after it must match |
| a column count off the derived one | the trailer's translation to advice (`query::Opened::advice`) |
| messages exchanged or reordered, same total length | the sponge: the verifier absorbs each element under the tag *its* schedule names, so the challenges move and a check fails |

A reader never sees a "wrong tag". A tag is not prover data; it is the
verifier's own framing byte, and a prover who meant a different kind
there made a proof of a different schedule, which step 2 or the sponge
refuses.

## 5. The verifier reads the stream

The native verifier reads the byte stream directly as its replay source.
There is no typed decode on the verifier's path.

### 5.1 One forward pass

The verifier consumes the file in the order it runs:

1. The header. Start the transcript: the label, then the public item.
2. The stream. Walk the level: each phase pulls the next `16·arity`
   bytes for each message and absorbs them tag-framed, squeezes squeeze,
   and leaf calls run. Then the opening's row half (a row round's nonce
   read after its pair, when the row rounds grind), then the query half:
   the nonce, every nonce's high half, the `n_queries` squeezes and the
   grind checks — the query phase's, then each row round's. The stream
   must now be exhausted.
3. The trailer. The count is checked against the positions just
   squeezed. Each column is then hashed, walked up its path to the cap
   and folded against `Enc(ū)`, one column at a time.

The non-transcript data sits exactly where it is read: the query half's
advice tables are the last thing the verifier reads. The verifier keeps the message values
(nodes are evaluated at the end, MORPSA §9) and never needs more than one
column of the trailer at a time.

### 5.2 The reader and the handle

**The reader.** `morps_core::wire::ProofReader<'a>`: a cursor over the
stream's bytes. `next(arity)` returns the next `arity` elements, or
fails if the stream has fewer. It is `Clone` (a copy of the cursor).
It implements `Replay`, taking the next `16·len` bytes for any tag, so
the interpreter (`interp::run`, `atoms`) and the decider
(`Decider::decide`) read it directly.

**The handle owns it.** `Verifier<D>` holds the transcript, the domain
and the reader.

- `Verifier::{phase, run_phase}` read from the handle's reader, and
  `Domain::open` takes the reader.
- `PhaseReader::finalize` checks the phase cursor's completeness
  (`StreamError::Incomplete`). Trailing elements are checked once, at
  the end of the stream, after the nonce (`Verifier::finish`), since a
  phase's reads do not end where the stream does.
- A **shaping walk** reads `ProofReader::zeros()`, which serves zeros
  without end and counts what it served. A level's shaping walk
  (`morps_snark::hosting`) sizes its run this way: the phase cursor
  reads exactly the shape's count.

**The level's cap and the opening's row.** Both are read off the stream
and returned, since the query half needs them as values:

- the walk reads the `Cap` messages and returns the digests;
- the row half's result `RowHalf` carries `ū`, the values its `UBar`
  reads returned. `pcs.row_mle` is built from them (`ligero::protocol::row_mle`) and so
  is the query phase's `Enc(ū)`. A tape's interpreter, which holds no
  values, builds the leaf from the stream: `ū` is the `K` elements of the
  `UBar` reads, between the row and the column rounds
  (`morps_artifact::artifact::u_bar_of`, from the tape's schedule).

### 5.3 The verifier entry points

Every verifier-side function reads its messages from its handle; none
takes a typed wire. Those that check a whole proof take a `ProofFile`
(the stream's bytes and the decoded trailer; the header is checked by
the reader before, §5.4): `morps_snark::{verify, trace}`, `morps_snark::recursion::proof::{verify_proof, trace_proof}`,
and `morps_snark::recursion::honest::reloaded`, which takes a
child's `ProofFile`. The query half takes the cap and the `Opened`
trailer. The `Record` impls are how the prover fills its structs for
inspection; nothing on a verifier's path builds them.

### 5.4 The prover records to bytes

`Prover<S>` keeps a byte log. Each message's outgoing elements, after
the strategy's transform (`Sinks::outgoing`: the wire value `x = v + m`),
are appended in send order as they are absorbed, and the prover keeps
nothing else: a prover that must state what the stream carries reads it
where it sends it. The prover's level driver (`morps_snark::prove`) returns its
`ProofFile`: the handle's log from the level's first message (the cap),
and the trailer the opening returns, its columns and siblings. The typed
`Proof` is that file decoded (§2).

**The header is not in the `ProofFile`.** The level driver cannot write
it: it is handed a keyed handle, not the artifact its verifier will be
traced into, and for a child under another artifact `H(A)` is not the
key (§3.1), nor
does every handle carry a public item. So the header is a value of its
own, `morps_artifact::file::Header { artifact, public, label }`, the caller's, and
the file on disk is the two written together:
`ProofFile::write(&self, &Header, &FileShape)` and
`ProofFile::parse(bytes, &FileShape) -> (Header, ProofFile)`, with
`write(parse(b)) == b`. `FileShape` is what a reader holds before it
reads a byte: `H(A)`, `S(A)`, the cap's length and `O` (§4). A verifier
reads the `ProofFile` (its stream in place, its trailer decoded) after
the reader has checked the header against the run it was asked to
check. The trailer is the zk-Ligero opening's `Opened`.

The prover's mirror, which derives `p` and the batch its opening proves
from what it just sent, reads its own log and the challenges it drew: its
compiled tape's run in stages over them (`pads::OwnRun`), or, for a
prover without its compiled tape, the compiled verifier's IOP walk over
its own IOP stream for `p` and `x` (`pads::Walked`) and its system
half on that walk's handle over its own system stream for `K₁`, `K₂`
([`zk-pads.md`](zk-pads.md) §7.1).

### 5.5 Tampering by offset

A tamper test changes bytes, not structs. `morps_core::wire::Locator`
(feature `testing`) gives each read of `S(A)` its byte offset:

- `locate(tag, j)`: the `j`-th read of `tag`;
- `locate_in(mark, tag, j)`: the same inside the segment of the tape
  between two probe marks (`morps_core::probe`), so a test can name "the
  SC consumer's third `GateRound`";
- `add(bytes, at, element, by)` adds the field element `by` to element
  `element` of the message at `at`. In characteristic 2 that is XOR on
  its 16 bytes.

A tamper may also move a field of the decoded proof and encode it back.
Tampers that make a prover lie (a child's cell moved before proving) act
on the prover's inputs, not on the bytes.

## 6. Sizes

A file's length is

$$ 8 + 32 + 4 + |\mathrm{public}| + 4 + |\mathrm{label}| + 16\,(msgs + 1) + 4 + n\,(16 + \mathrm{payload}) + 32\,n\,L, $$

plus, for a file that carries deferred outputs, $$ 4 + 16\,d $$ (§3.8;
180 bytes at `d = 11`, which is not the proof's). So the framing beyond the elements and the trailer's data is the header
(112 bytes plus the label, with a 64-byte public item) plus 12 bytes: the
column count's 4 and the query nonce's widening 8. The standing
round-trip tests (§10) walk the schedule, count every section, and hold
the total to the file's length and the framing to the header plus 12
bytes. The internal count of the same proof without the format's framing
is `FileShape::proof_bytes`: the stream's elements at 16 bytes, a row
round's grind nonce an element like any message, the query nonce at 8;
the columns and the paths.

## 7. What the format takes from the artifact

The opening record (§3.4), the batch, the slot → cell map (the
contraction's nodes), the lane map (`pcs.row_mle`'s param) and the
accumulator's shape are the artifact's tape; the arity and the
commitment's geometry, which a setup reads, are its level part (MORPSA
§10). With them, a parent's reading of a child is a function of the
artifact and the proof's bytes, and needs no format of its own.

## 8. A child rebuilt from its files

A parent takes its child as a `morps_snark::recursion::honest::Child`: what
`fixtures::workload_over` takes. Every field comes from three things: the
proof file, its MORPSA20 artifact, and a directory of CART files in §3.6's
layout (`cache::reload` over the child's shape, which a prover's setup
holds; the key directory is [`recursion.md`](recursion.md) §9.2).

| `Child` field | from | how |
| --- | --- | --- |
| `proof`, `public` | the proof file | the `ProofFile` itself and its header |
| `schedule`, `pcs` | the artifact | its tape's schedule (`Tape::schedule`), and the PCS its geometry and tape build (`Pcs::of_artifact`, MORPSA §10.3) |
| `plan`, `artifact` | the artifact | `honest::plan` over the artifact's tape, and the artifact decoded |
| `z`, `after` | all three | one padded run of the compiled tape over the proof (`honest::reloaded`, `interp::run_proof`): the contraction the tape's nodes over the relations' coefficients, and reads the atoms off the same run, then walks the query half's schedule over the nonce for `after` |
| `files: ChildFiles` | the artifact's shape, checked against the store | `cache::child_files` (below) |

**Why the layout matters.** Without it, the child's files need the level's
`ProofContext`, which is built from its case, and its case from
its workload, which is its own child. Reloading one step would mean
rebuilding every proof below it.

**`files`, rebuilt from the artifact.** The typed objects of
`ChildFiles` — the unpack matrix over the `DenseLayout`, the fixed-bytes
vectors, the SC consumer's views and the level's `level.system` — are functions of the hash
layout of the level's workload, which is its child's opening, and no
artifact records its child's. A child of a proof of `S` is a proof of
`S`, so `child_files` lays out the artifact's own opening `K`
times (`HashLayout::of` over the artifact's tape) and rebuilds them; the one number no
artifact carries, the `Aux` cells before `D`, is read off the store's
unpack matrix (its lowest column is `D`'s first lane). Checked: the
rebuilt configuration declares exactly the artifact's table, every vector
a contraction call reads is rebuilt, and every matrix resolves in the
store. A child whose artifact is not its parent's fails these and is
refused. The walk
runs over the public item the child absorbed while the witness takes the
parent's inputs; that is sound because no leaf reads an input, which
`interp::leaves_read_inputs_but` checks.

## 9. The Python decider's reader

`python/morpsa/proof.py` reads and writes the format: `decode(data,
art)`, `encode(proof, art)`, `schedule(art)` (§1's `S(A)`) and
`verify_transcript(data, art, after)`, the opening record read off
the tape's tables as `art.level.opening` (`artifact.opening_of`) and the salt from `art.mode` (the artifact's magic,
`MORPSA20` or `MORPSC20`). Each rule of §4 is its own exception, a subclass of
`FileError`: `BadMagic`, `WrongArtifact`, `BadPublic`, `Truncated`,
`BadNonce`, `BadCount`, `BadTail`, `BadDeferred` and `BadShape`. It
reads the deferred outputs' framing (§3.8) and ignores their values, as
the Rust verifier does.

`verify_transcript` walks the whole schedule under the header's label
and public item and checks — each refusal an `interp.Reject` subclass —
the final challenge against `after` (`Lockstep`, first, since it stands
behind every absorbed byte), the grind (`Grind`), the positions (`Positions`),
and each leaf hash walked up its path to the cap (`Merkle`). That is
every hash in the proof checked by a second implementation, with stock
SHA3-256 (`hashlib`) and no permutation of its own. The decider
(`morpsa.interp.Decider`) runs a level's tape from its CART files and the
opening's query half (the folds against `Enc(ū)` by the `Ntt` builtin) on top of
this reader. Usage and fixtures are in `python/README.md`.

## 10. Testing

**The stream is what the prover sent.**

- The schedule walk (§1) reads the whole prover's log at `S`
  (`fixed_point.rs`, `s_proof_file_is_its_schedule_walk_and_round_trips`);
  a read the log cannot serve, or a log left unread, fails it.
- A file's stream is exactly the schedule's elements:
  `stream_bytes(S(A))` is the stream's length, on `S`'s file (the same
  test).
- `write(parse(b)) == b` on `S`'s file (the same test) and on a toy file
  (`morps-artifact`'s `a_file_round_trips`), and the round trips hold the
  size census of §6.
- Each file verifies natively from its bytes, and the verifier's sponge
  ends on the prover's challenge.

**The KATs.** The SHA3-256 of `S`'s depth-3 proof file
(`morps_cart::file_digest`) is pinned in `fixed_point.rs`
(`S_PROOF_FILE_KAT`, checked inside the decider's test,
`s_proof_file_from_disk_is_decided_and_section_10_is_refused`). It moves
when the wire moves; the stream pin (`s_proofs_are_pinned`) moves when
the stream does. A trailer-only change moves the first and not the
second. The deployed `w = 128` proof file at a fixed seed — the file
`emit_fixtures` writes as `deployed-w128.morpsp`, the deployed workload
keyed with its artifact's hash, label `morps-deployed`, prover seed
`ProverSeed::pinned(1)` (`docs/hash-function.md` §5.2) — is pinned by
`python/morpsa/run_fixtures.py` alone (`PROOF_FILE_KATS`).

**The clear KATs.** The decider's `a_clear_proof_is_decided_from_its_files`
decides the fold-only level of `morps_snark::testing::on_disk` at
both modes from its files. It pins the SHA3-256 of the clear level's
`MORPSC20` artifact and of its unsalted proof file (`CLEAR_ARTIFACT_KAT`,
`CLEAR_PROOF_FILE_KAT`). A clear proof draws nothing from its seed, so
both digests are functions of the statement and the witness.
`emit_fixtures` writes the same two files to `python/fixtures/clear/`,
and `python/morpsa/run_fixtures.py` pins the same digests (`ARTIFACT_KATS`,
`PROOF_FILE_KATS`). Each mode's file is refused under the other mode's
shape by its length (`a_plain_file_carries_no_salt`).

**Tamper tests by offset** (§5.5): a flip in each consumer's segment,
the pipeline's, the statement folds', the level's lincheck and fold, and
each part of the opening (the ring switch, a round, `ū`), each refused;
and one element of a named message in each, found by its tag in the
segment the verifier's phase mark opens (`wire::Locator`), moved
(`a_named_message_moved_is_refused`).

**Negative tests.** Each is refused, and by the rule named:

| mutation | refused by |
| --- | --- |
| truncated at each section boundary and mid-section: header, stream, count, a column, the siblings | §4 steps 3–6 |
| one extra byte | §4 step 7 |
| deferred outputs of count zero, cut, or a byte longer | §4 step 7 |
| a deferred output moved | nothing: the verdict is the honest one (§3.8); the tamper harness expects it (`Expect::Unchanged`, `morps_pcs::testing::tamper::Judge::Verifier`), and through a parent's prover the parent's decider refuses it (`Judge::Parent`) |
| the nonce element's byte 8 set, **the non-canonical element** | §4 step 4, and the verifier's nonce read |
| `n = 0`, `n = n_queries + 1` | §4 step 5 |
| `n` one below the derived count, with the file cut to match | the verifier ("shape") |
| the header naming another artifact | §4 step 2, before the stream |
| a public item of a key, a parameter and a state for a role that reads none | §4 step 3 at the decider (`FileError::Public`), before anything runs |
| **two adjacent messages of different kinds exchanged** (e.g. a `RoundPair` with two `FoldScalar`s): the same length, which parses | the verifier: the sponge |
| a byte of the label or the public item | the verifier: the sponge |
| a salt byte (hiding), a payload byte, a sibling byte | the verifier: the Merkle check |


The same table stands **on bytes read from disk, through the decider**
(`disk_negatives`): a decider holding only the
directory's files decides the written file, then refuses each mutation —
§4's rules as `Error::File` before anything runs, another artifact as
`Error::UnknownArtifact`, a key byte of the public item as `Error::Key`
(the outermost check), and the rest by the run (`Error::Verify`), through
the sponge, the Merkle check or the query phase's shape. Python runs the
parse-level negatives against its reader and the hash-level ones against
`verify_transcript` (`test_decider`), and its decider reaches Rust's verdict and kind
of refusal on the sampled wire sweep (two random tampers per element class).
