# Network parameters as a public input

**Status:** built. The public item carries `π` below the recursion
(`morps-core`, the decider, the Python decider); the recursion ties each
child's `π` to its parent's; rows read a parameter (`Atom::Param`,
`Cs::param`); and `morps::Params` binds each prover and the verifier. The
synthetic family declares `n_π = 1` (§3.2). The artifact and proof magics
are not bumped: no file of a family at `n_π = 0` changes meaning.
Figures marked *measured* are quoted from the tests or docs that measured
them; *traced* ones were read off the code; *modelled* ones are
arithmetic on those and are not run.

**The goal.** One family key serves every network of an application,
whatever the value of an application constant that differs between
networks (a window, a limit, a network's own number). A constant written
as a literal in a role's rows is in that role's artifact and in the
family key, so each value would be another key. A **network parameter**
is such a constant made a public input: every proof in a tree is checked
to use the same value; a parent refuses a child made under another
value; a verifier configured for one network refuses a proof made for
another. Putting the value in the application's own state was rejected:
each chain would assert its own value, which only moves the constant into
other constraints (§9).

**The design in one paragraph.** A family declares a count `n_π` of
**parameter elements**, a shape constant (zero for `S`, `S₂` and most
test families). The public item is `key ‖ π ‖ σ`: the key's two
elements, then the `n_π` parameter elements, then the state's two, in
the slots after the label in the transcript's opening, as the key and
state are absorbed. A proof's walk reads `π` as tape inputs after the
key. In a parent, the child's `π` cells are public cells holding the
**parent's own** `π`, tied to what the child absorbed by the same gated
rows that tie the child's key; so every real child in a tree runs under
the root's `π`, and no application row compares anything. An application
row reads a parameter through the atom `Atom::Param(i)`, an element of
the public block, tied by one row to free bits the transition then uses
in place of a literal. The decider takes `π` from its caller beside the
label and state, refuses a header under another `π` before running, and
a proof whose header lies diverges at the first squeeze. The key is the
hash of the artifacts, which do not depend on `π`, so no network moves
it. A family with `n_π = 0` has the public item `key ‖ σ`.

---

## 1. The precedent: the key and the state

The key is the exact precedent for `π`: a value that is the same at every
node of a tree, public at the root, public in each parent as the
parent's own, and tied to each child's absorbed copy.

- **The opening.** `Transcript::keyed` absorbs the label, then the
  public item from slot `⌈len/16⌉`, one variable-length item whose
  lane-16 byte 133 is the item's byte count
  (`morps-core/src/transcript.rs`; [`hash-function.md`](hash-function.md)
  §4). `channel::public_item` writes it (`morps-core/src/channel.rs`).
- **The walk's inputs.** `Verifier::key`, `Verifier::params` and
  `Verifier::state` read the absorbed item back as domain inputs. A
  deciding run takes the inputs from its sponge and nothing else
  (`morps-core/src/interp.rs`); the Python decider likewise
  (`python/morpsa/interp.py`).
- **The child's ties in the parent.** `Placement::of` finds the `Msg`
  cells of the child's absorbed item (`Image::public_item`,
  `morps-core/src/absorb.rs`; `Placement::public_cells`,
  `morps-snark/src/wiring/padded/placement.rs`) and ties each to its `P`
  cell: the key's and the parameters' rows `(Msg[slot_i] + P[i])·v_c`,
  gated by the child's flag (`Placement::keyed`, `key_rows`), the state's
  two ungated zero rows, and the dummy's nulled rows
  ([`recursion.md`](recursion.md) §7.2, §8).
- **Which cells are public.** `PBlock::public` is the key's and the
  parameters' cells (`morps-snark/src/wiring/padded/mod.rs`): the parent
  supplies them as its **own**, uncommitted (`ScPoint`,
  `morps-snark/src/recursion/sc.rs`). The state's cells are committed.
- **An application's read of its own state.** `Atom::Own(e)`
  (`morps-snark/src/wiring/padded/app.rs`) is element `e` of the proof's
  own state; `Transition::own_state_is` ties 256 bit forms to the two
  elements by two packed rows. `Atom::Param` is the same read at another
  atom (§2.4).
- **The shape does not see the public item.** The placement marks the
  public item's slots filled by its length, not its bytes, so a chain is
  recorded under a placeholder item and proved under the real one
  ([`recursion.md`](recursion.md) §7.4).

---

## 2. The mechanism

### 2.1 Parameters, generically

MORPS never names what a parameter means. A family declares `n_π`, its
count of **parameter elements**, each one 16-byte slot, `F₁₂₈`
little-endian as the key's and the state's are
(`channel::bytes_as_elements`). `n_π` is a shape constant: it fixes the
tape's input count `4 + n_π`, the public item's length
$$ 64 + 16\,n_\pi $$ and the opening's byte 133, all of which the
artifact and its framing vector record. It is the same at every role of
a family (§3.4), and at most `MAX_PARAMS = 3`
(`morps-core/src/transcript.rs`).

The values `π` are not shape: no artifact, CART file, manifest or prover
key holds them. A **network** is a choice of `π` under one key.

The public API types them as words:

```rust
/// A network's parameters: one 64-bit word an element, as many as the family declares.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Params(Vec<u64>);
```

Word `i` is element `i`, its low eight bytes the word and its high eight
zero. An element wider than a word would be two elements.

### 2.2 Where they live: the public item

$$ \mathit{public} = K \,\|\, \pi_0 \,\|\, \cdots \,\|\, \pi_{n_\pi - 1} \,\|\, \sigma , $$

absorbed by the transcript's constructor in the opening, in the slots
after the label's. Byte 133 is the item's byte count,
$$ \mathtt{0x40} + \mathtt{0x10}\, n_\pi $$; the opening's injectivity
argument ([`hash-function.md`](hash-function.md) §4) needs only that
this byte never equals another opening's, and `0x40 + 0x10·n` for
`n ≤ 11` is never `0x00`, `0x06` or `0x20`.

Tape inputs are the item's elements in order: the key's at 0–1, `π` at
`2 … 1 + n_π`, the state's two after. `Verifier::params()` reads `π`
between `key()` and `state()`, once a walk, as domain inputs; the prover
handle has the same accessor. Every proof's walk reads all three, so an
artifact names its parameters and never holds them.

**Why `π` before `σ`.** The parent's public `P` cells are then a prefix
of the child's inputs: `PBlock::public` is `KEY_ELEMS + n_π`, one
number, and the committed cells (the state, the scalars, the flag, the
points) follow. With `σ` before `π` the public cells would be inputs
`0, 1, 4…`, which `PBlock` would have to map index by index
(`AGENTS.md` §6, structured types). The cost is that the state sits
`n_π` slots later, so every reader of the state's position
(`State::admits`, `App.ChildState`'s slot, `Atom::Own`'s column) takes
`n_π` from the shape (§3, §4).

**The block.** With a label of at most 16 bytes (one slot) and
`n_π = 1`, the opening is slots 0 (label), 1–2 (key), 3 (`π_0`), 4–5
(state): one block. In general the item stays in block 0 while
$$ \lceil \mathit{len}/16 \rceil + 4 + n_\pi \le 8 $$; a longer label
runs into `0x7F` blocks. `App.ChildState` refuses a state that straddles
a block (`morps-iop/src/keccak/region/layout.rs`), so keygen refuses a
label and `n_π` that would put it there.

### 2.3 Against `AGENTS.md` §5

The rule reads: *"No statement-derived absorb. The key (the hash of the
verifier artifact) is absorbed first. Shape constants are not absorbed."*
Its reason ([`transcript.md`](transcript.md) §2, rule 2): once the
key is on the transcript every challenge depends on the whole shape, so
absorbing a shape value again adds nothing and costs the parent rate
bytes.

`π` is not statement-derived in that sense. It is not a function of the
artifact (the key does not bind it: that is the point), so absorbing it
is not a second absorb of anything; without it a proof under `π'` and
one under `π` would have the same challenges and the verifier's `π`
would be bound by nothing. It is the same kind of value as the state:
public input the constructor absorbs, which the verifier supplies, and
which no reduction absorbs. It is fixed per network, not per proof.
Nothing is absorbed anywhere but the opening and messages; no protocol
and no reduction has an absorb of `π`; the opening's call is one block
either way. The key is the hash of the verifier artifact and is absorbed
first (after the label). The constructor's public item is the key, then
the network parameters, then the state.

**Rule 1 ("nothing from a child is public at the parent").** The child's
`π` cells are public in the parent with the **parent's** value, not the
child's: the child's absorbed copy stays witness (the `Msg` cells of
`SC.Messages`), and a row ties it to the public value. This is how the
key is public; a prover choosing the parent's public `π` chooses the
parent's own public input, which its verifier checks against its own.

### 2.4 How rows read a parameter

A transition that would write a constant as literal bits
(`word(cs, c)`) reads it instead:

```rust
let x = cs.param(0, n);   // n free bits, tied to π_0
```

`Cs::param(i, n)` (`morps-snark/src/recursion/app/cs.rs`) returns
`n ≤ 128` bits:

- **`Shape`** (rows): `n` pool bits and one row, `Transition::param_is`
  (`morps-snark/src/recursion/app.rs`), anchored on the atom
  `Atom::Param(i)`:
  $$ \mathit{Param}_i + \sum_{u < n} \beta_u\, b_u = 0 . $$
  Since the $$ \beta_u $$ are an `F₂`-basis this holds exactly when bit
  `u` of $$ \pi_i $$ is $$ b_u $$ for `u < n` and zero above: the read
  bounds the parameter to $$ \pi_i < 2^n $$ for free. It is
  `own_state_is`'s row at another atom, a row of its own.
- **`Fill`** (payloads): `Fill::new(class, witness, children, params,
  index)` takes the parameters' words, and `param` writes the low `n`
  bits of `params[i]`, refusing (`Refused`) a wider word (`"a parameter
  wider than its read"`) or a missing one (`"a parameter the step does
  not hold"`).
- **The reference evaluator** (`app::rows_hold`, `morps::testing::holds`)
  resolves `Atom::Param(i)` from the step's parameters as it resolves
  `Own`; `app::transition_holds` takes the parameters' elements.
- **`R`'s columns.** `Atom::Param(i)` is column
  `public(1 + KEY_ELEMS + i)` (`RestShape::param`, which refuses
  `i ≥ n_π`, so keygen refuses rows reading a parameter their family has
  not); `Atom::Own(e)` is `public(1 + KEY_ELEMS + n_π + e)`
  (`RestShape::atom_col`, `atom_of`,
  `morps-snark/src/wiring/padded/placement.rs`). `Atom::Param` is tag 5
  in `rows_digest`.

Then every gadget is unchanged: `add(a, x)` adds two bit vectors whether
the second is literal or free.

**What the verifier evaluates.** `R` is a deferred matrix: the rows'
entries on the public column cost the verifier nothing; their claim is
accumulated like every other entry of `R`. The value `π_i` enters
the verifier once, in the public block's share of `ẑ(s)`
(`short_value`, `morps-snark/src/recursion/sc.rs`): one more term
`eq(s, i)·π_i`, one product a group (*modelled*). `public` is
`5 + n_π` values; while `5 + n_π ≤ 8` the public block's cube is
`lg_g = 3` (`n_π ≤ 3`), so the cost is exactly `n_π` products a group
(§7.1).

**Why not `sym::Fixed` through `constant(c)`.** `constant` is for shape
and program constants, which the key binds through the artifact hash
([`transcript.md`](transcript.md) §4.1 item 5). A per-network value
entered as a constant would either be recorded into the tape (the key
would move with the value) or be unbound. `π` reaches the verifier as
tape inputs, the public item's, which are `Fixed` by item 5 because the
constructor absorbed them.

**Why free bits and not the element's bits directly.** A row is linear
over `F₁₂₈` in its atoms; bit `u` of a field element is `F₂`-linear but
not `F₁₂₈`-linear (its trace form is 128 Frobenius powers), so no row
reads it ([`business-logic.md`](business-logic.md) §3.3). The packed tie
is the one way from a public element to bits, as for `σ`.

---

## 3. Equality across a family

### 3.1 The ties

The child's `π` is tied as its key is: `n_π` more gated rows

$$ (\mathit{Msg}[\mathit{slot}_{2+i}] + P[2+i]) \cdot v_c = 0, \qquad i < n_\pi , $$

with `slot_j = ⌈len/16⌉ + j` the child's opening slots, `P[2+i]` the
child's `π` input cells, public in the parent and set to the parent's
own `π_i`. The sites:

| site | what it does |
| --- | --- |
| `Placement::public_cells` (`placement.rs`) | `4 + n_π` `Msg` cells when the item is `64 + 16 n_π` bytes |
| `Placement::keyed` / `key_rows` (`placement.rs`) | the first `KEY_ELEMS + n_π` ties gated |
| `Placement::zeros` / `nulled` | the state's two zero rows and two nulled rows, at inputs `2 + n_π` |
| `PBlock::public` (`mod.rs`) | `KEY_ELEMS + n_π` |
| `ScPoint` (`sc.rs`) | `key`, `params` (public, the parent's), `state` at `KEY_ELEMS + n_π + i`, `own` |

`public_values` (`sc.rs`) is the one, the key, `π`, then the own state,
which is also the public block's order (`Widths::elements`, `mod.rs`).
A level reads its children's count (`Lowered::n_params`, one count at
every group, else `LowerError::Stack`), a stand-in its family's
(`finder::FamilySpec::of_params`, which `morps::Family::params` sets).
`ScShape::of` refuses a child whose tape does not read `4 + n_π` inputs
at the parent's own `n_π`, which is how the **count** is equal across a
parent and its children; the ties make the **values** equal.

No application row compares `π`. A role with no application row reading
`π` still absorbs it and still ties its children to it: the mechanism is
the SC consumer's, generic, and runs at every role.

**The dummy.** A dummy's transcript is zero, so it absorbed no `π`; its
ties are gated off by `v_c = 0` with the key's (§8 of
[`recursion.md`](recursion.md)). Its tape's `π` inputs are the parent's
public cells, read by no ungated row.

### 3.2 The tree, concretely

At the synthetic family `{A, P}` (`A` over `(A, 1)` then `(P, 1)`, `P`
over `(A, 1)`, `morps-snark/src/recursion/app/synthetic.rs`, `n_π = 1`),
a verifier decides a `P` proof `ρ` under its network's `π`:

1. **The root.** The decider keys `ρ`'s sponge with `K ‖ π ‖ σ_P` from
   its caller's `Expected` (§4.2) and runs `P`'s tape with inputs
   `(K₀, K₁, π₀, σ₀, σ₁)`. `P`'s public block is `(1, K₀, K₁, π₀, σ₀,
   σ₁)`; the verifier forms `ẑ(s)` with those values.
2. **`ρ`'s child**, an `A` proof `α`, sits in `ρ`'s group 0. `ρ`'s
   system ties `α`'s absorbed key slots and `π` slot to `ρ`'s public
   cells `K, π`, gated by `v_α`. So if `v_α = 1`, `α` absorbed `π`.
3. **`α`'s own rows.** Inside `ρ`, `α`'s verifier is `ρ`'s witness:
   `α`'s tape inputs are `ρ`'s `P` cells, so the `π` that `α`'s
   arithmetized verifier uses in **its** public block (where any of
   `α`'s rows reading `Atom::Param(0)` read it) is `ρ`'s `π`. `α`'s
   proof was accepted at that `π`.
4. **`α`'s children** (an `A` and a `P`) are tied by `α`'s system to
   `α`'s inputs, which are `π` by step 3. By induction on the tree
   ([`accumulation-soundness.md`](accumulation-soundness.md) §3.10, with
   one more public input carried exactly as the key is), every node with
   `v = 1` absorbed the root's `π` and its rows read it.

What is public at each level: the key and `π` (the parent's own, set in
its public cells), and the parent's own state. Nothing of the child's.

### 3.3 Setup and the fixed point do not see `π`

- **Keygen** records every role's tape under a placeholder public item
  (zeros, `channel::placeholder(key, n)`). The placement fills the item's
  slots by length, so a zero placeholder does not zero-fill `π`'s slot
  and the system does not move with `π` ([`recursion.md`](recursion.md)
  §7.4: the shape sees neither the key nor the parameters). The finder,
  the case, the fixed point `S = level(S)` and every `Declared` are
  functions of `n_π`, never of `π`.
- **The dummy** is the zero transcript and absorbs nothing.
- **The prover key** (`MORPSK18`) is keyed `(hash(S), label)` and holds
  no public item. **The family setup** holds every role's objects
  and no public item. One setup serves every network.
- **Rows** take no parameter value: `Cs::param` states a read, so
  `Rows::digest` is network-free.

So keygen's output for two networks is one key directory, byte for byte,
because keygen takes no network.

### 3.4 Admission

One family rule, beside F1–F8 ([`family-key.md`](family-key.md)
§7.2): **F9, one parameter count.** Every role's tape reads `4 + n_π`
inputs at one `n_π` (or, a role with no SC consumer, none). It is a
property of the artifacts already (each parent's system refuses a child
of another count when it is built), so F9 is the decider's early, named
refusal (`Error::ParamCount`, rule `F9`) of a manifest whose roles
disagree, mirrored in Python.

---

## 4. The verifier and the API

### 4.1 Core and the formats

| site | what it does |
| --- | --- |
| `channel::public_item(key, params, state)` (`morps-core/src/channel.rs`) | writes the item, `64 + 16 n_π` bytes; `public_elems(n_π)`; `channel::placeholder(key, n)` is keygen's item |
| `Transcript::keyed_in` (`morps-core/src/transcript.rs`) | admits a public item of 32 or `64 + 16n` bytes, `n ≤ MAX_PARAMS`; `Transcript::params()`, `state()` at its offset |
| `Image::public_item` (`morps-core/src/absorb.rs`) | the same lengths |
| `interp::public_inputs` (`morps-core/src/interp.rs`) | key, then `π`, then state, cut to the tape's count |
| `channel::Verifier::params`, `Prover::params` | between `key` and `state`; `n` elements, zero when none was absorbed |
| proof header (`MORPSP01`, [`proof-format.md`](proof-format.md) §3.1) | the public length is 32, or `64 + 16 n_π` of the role's artifact; else `FileError::Public` |
| artifact §9 ([`verifier-artifact-format.md`](verifier-artifact-format.md)) | a tape with more than `4 + n_π` inputs is rejected, with `n_π` the family's (F9) |
| [`hash-function.md`](hash-function.md) §4 | byte 133 is `0x20`, or `0x40 + 0x10 n_π` |

### 4.2 The decider

```rust
pub struct Expected<'a> {
    pub label: &'a [u8],
    /// The parameters' 16·n_π bytes the proof must have run under.
    pub params: &'a [u8],
    pub state: State,
    pub role: RoleId,
}
```

`decide_in` (`morps-decider/src/run.rs`) checks, before anything runs:
the role, the label, **the parameters** (`header.public[32..32 + 16 n_π]
== expect.params`, else `Error::Params { expected, found }`), then the
state, which `State::admits` reads at `public[32 + 16 n_π..]`. Then the
run keys the sponge with the header's item. `run_proof` takes the item;
its length is the artifact's.

The Python decider mirrors it: `python/morpsa/sponge.py` (the keyed
transcript's lengths), `python/morpsa/proof.py` (the header's public
length), `python/morpsa/interp.py` (`public_inputs`, and
`Decider.decide(data, label, role, state_kind, state_value, params=b"")`
with a `ParamsMismatch` refusal), so `run_fixtures` holds Python to
Rust's names.

### 4.3 `morps`

```rust
impl Family {
    /// This family with `n` parameter elements (default none).
    pub fn params(self, n: usize) -> Self;
}

impl Setup {
    pub fn new(keys: KeyDir, label: &[u8]) -> Result<Self, Error>;            // network-free
    pub fn prover<const K: usize, M: Mode>(&self, role: RoleId, params: &Params) -> Result<Prover<K, M>, Error>;
    pub fn verifier(&self, params: &Params) -> Result<Verifier, Error>;
}

impl Verifier {
    pub fn new(keys: &KeyDir, label: &[u8], params: &Params) -> Result<Self, Error>;
    pub fn params(&self) -> &Params;
    pub fn verify(&self, proof: &[u8], role: RoleId, state: &[u8; 32]) -> Result<(), Error>;
}
```

`Prover::new` and `Prover::checked` take `&Params` too. `Prover::check`
and `Prover::prove` use the prover's `π`: `check_step_files` refuses a
child whose header's `π` is not the prover's (`Error::Child { slot }`),
and the step's transition is checked at `π` (a payload filled under
another `π` fails its tie row: `Error::Step`). A `Params` of another
count than the family's is `Error::Key` at construction.
`morps_decider::Error::Params` maps to `Error::Header`
(`morps/src/lib.rs`), as `Label` and `State` do. `app::Fill::new` takes
`params: &[u64]`. Below `morps`, `ProverSetup::at_params` and
`VerifierSetup::at_params` bind a network (zero until then), and
`Setup::prover` always calls it.

The parameters are bound in the views, not in `Setup`, so one process
holds one setup and may prove or verify for several networks.

### 4.4 An application on a parameter

An application declares its family with `Family::params(n)` and reads
each parameter in the transitions that use it with `Cs::param(i, w)`, `w`
the bits its range needs. A client configured for a network holds that
network's `Params`, ships the one key directory, builds
`Setup::new(keys, label)`, and calls `setup.prover(role, &params)` and
`setup.verifier(&params)`. A native check the application makes on the
same value reads it from `verifier.params()`, so the native check and the
proof's decided `π` are one value by construction. A bound tighter than
a power of two (`1 ≤ π_0 ≤ c`) is the application's native check of its
network's configuration (§5).

### 4.5 Which check refuses what

| case | refused by | error |
| --- | --- | --- |
| a proof made for `π'`, decided by a verifier for `π`, header honest | `decide_in`'s parameter check, before the run | `morps_decider::Error::Params`; `morps::Error::Header` |
| the same proof with its header rewritten to `π` | the sponge: the opening differs, so every challenge differs and the first check that reads one fails | `Error::Verify(Reject { at, .. })`; `morps::Error::Rejected { at }` |
| a child under `π'` handed to a prover for `π` | `check_step_files`'s header check | `morps::Error::Child { slot }` |
| a parent for `π` proved over a child under `π'` by a prover that skips its check | the child's tie row $$ (\mathit{Msg} + P)\,v_c $$ fails, so the SC consumer's zerocheck has no honest landing; the parent's proof is refused by a verifier for `π`, and its header refuses it at a verifier for `π'` | `Rejected { at }` / `Header` |
| a step filled under `π'` proved by a prover for `π` | the tie row of `Atom::Param` | `morps::Error::Step` (`Prover::check`) |
| a key directory made at another count of parameters | `Family::check` (`cache::validate`), `Setup::prover`, `Verifier::new` | `morps::Error::Key` |

The `at` of a rejection is not settled on paper; the tests assert the
whole verdict (§10).

---

## 5. Range and soundness

**The range.** `cs.param(i, n)` bounds $$ \pi_i < 2^n $$ in rows. An
application that adds a parameter to a word bounded by rows of its own
(below $$ 2^{32} $$, say) with the 64-bit `add` cannot carry out, and
`add` refuses a carry anyway (`morps-snark/src/recursion/app/gadget.rs`).
The rows' bound is for overflow only. A tighter bound is native: the
verifier chooses its `π`, and a verifier that chose one outside the
application's range would only weaken its own guarantee.

**What an adversary choosing `π` could do.** Whatever a different value
of the constant allows: a looser limit, a wider window. The design gives
the adversary no choice: the root's `π` is the verifier's own
(`Expected.params`, absorbed in the opening), and every node of the tree
with `v = 1` is tied to it (§3.2). The prover chooses only among proofs
its verifier will refuse.

**The soundness obligation**, stated as the key's is
([`recursion.md`](recursion.md) §7.2): for a real child the statement
says *my child ran under my key and my parameters, at the state I
committed*. [`accumulation-soundness.md`](accumulation-soundness.md)
§3.10's induction carries one more public input by the same argument;
§1.5's acceptance event gains `π` beside `K`. Paper only.

---

## 6. Zero knowledge

Nothing in [`zk-pads.md`](zk-pads.md) or `AGENTS.md` §4 changes. `π` is
public and is not sent: it is in the opening, absorbed before the cap,
so the one witness commitment and every pad, mask and salt are still
drawn before the first challenge, and no message is added. In a parent,
`π`'s cells are public with the parent's value; the child's absorbed copy
stays in the hidden transcript tiles; the tie
$$ (\mathit{Msg} + P)\,v_c $$ is a product of two hidden values (`v_c`,
`Msg`) inside a checked relation, the key's case exactly. The
application's free bits for a parameter are payload bits of an
application hash like every other private bit
([`business-logic.md`](business-logic.md) §3.2); they equal a public
value, which reveals nothing. Every proof of a network has the same `π`,
so `π` says which network, as the key and label already do.

---

## 7. Costs

### 7.1 Per level (*modelled*)

| | at `n_π` parameters | why |
| --- | --- | --- |
| verifier multiplications | `+n_π` a level against `n_π = 0`, and `+1` touching no input | the groups' public terms are one product, shared (`short_value`); the children's `Aux` one cell longer (attributed, not traced) |
| parent gates to verify a child | `+2` a child at `n_π = 1` | each verifier multiplication is a gate (`AGENTS.md` §7) |
| `S`, `S₂`, every `n_π = 0` family | none | |
| FS blocks, permutations to verify | unchanged | the opening stays one block at a label of at most 48 bytes |
| own `Aux` as a child | `+1` (*measured*, synthetic) | one empty-slot zero row becomes a gated tie, a product, which takes an `Aux` cell |
| stream bytes | unchanged | `π` is absorbed, not sent |
| proof file header | `+16 n_π` B | the public item |
| an application's rows | `w` pool bits and one row a read | the literal bits become free bits; the gadgets that use them are the same |
| the parent's system per child | the same row count | slot 3 is an empty slot's zero row at `n_π = 0` and `π`'s gated tie at `n_π = 1` |
| setup, keygen, key directory | one directory for every network | keygen takes no `π` (§3.3) |

The only verifier cost is `n_π` products a group, while `5 + n_π ≤ 8`
keeps the public block's cube (`n_π ≤ 3`).

### 7.2 Formats, keys and pins

**No network moves the key.** Keygen takes no `π`, so the key directory
for `π_0 = 5` and for `π_0 = 7` is one directory, which
`one_key_serves_two_networks` (`morps/tests/params.rs`) asserts. A
change from a literal to a parameter in an application's rows moves its
rows digest, its artifacts and its family key once.

| format | what holds |
| --- | --- |
| `MORPSA20`, `MORPSC20` | the §9 input-count rule and F9; the tape's input count is a field and the framing vector a CART file, so the byte layout is the same at every `n_π` |
| `MORPSP01` | the public length's admitted set; the layout is a `u32` length and the item |
| `MORPSK18`, `MORPSD01`, the manifest, CART | no `π` |

---

## 8. What is not modelled

No machine-checked statement covers `π` in the public item or
`Atom::Param`.

---

## 9. Alternatives considered

**`π` folded into the key.** Absorb `H(K ‖ π)` in the key's slots, or
keep the value a literal. Every network is then another key, which is
what the goal rules out; and a hashed key gives rows no value to read
without a hash in every transition. The label is the same case: it is
pinned by the children's label vectors, CART files of the key
([`family-key.md`](family-key.md) §5), so a label per network is a key
per network.

**`π` in the application's state.** Each chain would carry its own value
and every transition would read it from the state. Nothing ties one
chain's value to another's: a transition that opens another chain's
statement meets a value that chain chose, so every transition that meets
a second chain would compare the two in rows (the constant moved, not
removed), and the verifier would still have to check the root's state
carries its value.

**`π` in an object the application authenticates.** A value committed in
an object every transition already opens (a ledger's first leaf, say) is
bound relative to that object's root, with no MORPS change. Against it:
each read costs a path of hashes in each transition that uses it; two
chains meet only through whatever proves their objects agree; and it
makes network separation the application's, where the key's equality is
MORPS's. The public input is cheaper and generic.

**`π` after the state** (`key ‖ σ ‖ π`). Keeps the state's slot and every
reader of it, but makes the parent's public cells non-contiguous (§2.2).

**`π` as a message after the opening.** A raw absorb on a handle is
forbidden ([`transcript.md`](transcript.md) §4, "No raw absorb"): it
would be missing from the tape and the parent's absorb image. The
opening is where public input goes.

---

## 10. Tests

- **Core and the Python decider:** the keyed-opening unit tests and the
  Python KATs at `n = 1` (a transcript KAT; Rust and Python agree on the
  opening's bytes, `python/morpsa/test_kats.py`), and the Python
  decider's `ParamsMismatch` (`python/morpsa/test_decider.py`). Every
  `n_π = 0` pin (`S`, `S₂`) stands.
- **The recursion** (`morps-snark/tests/synthetic_family.rs`, the
  synthetic family at `n_π = 1`, `π_0 = 10,000`):
  `a_child_under_another_network_is_refused` (a parent at `π` over a
  child forged at `π'`, an honest proof at `π'` placed by hand through
  `ProverSetup::forged_slots`, so only the tie refuses it, refused by
  both verifiers); `a_proof_at_another_network_is_refused`
  (`Error::Params`, and with its header rewritten, refused by the run);
  `a_family_of_two_parameter_counts_is_refused` (F9);
  `a_zero_placeholder_does_not_move_the_system`. The tamper harness runs
  over the whole verdict.
- **Rows and `morps`** (`morps/tests/params.rs`, through `morps` alone):
  a counter adding `π_0`, read at 16 bits, one key directory at
  `π_0 = 5` and `7` (`one_key_serves_two_networks`); each proof decided
  at its own verifier and refused at the other's (`Error::Header`; header
  rewritten, `Error::Rejected`); a step of the other network proved
  regardless (`Prover::forge`) rejected by its prover's verifier;
  `check` and the rows evaluator agree on the honest add, one of the
  other network, a moved bit of the read and a network past the read's
  width; a child of the other network refused by slot; `Fill` refuses a
  parameter wider than its read and a missing one; keygen refuses the
  rows at `n_π = 0`; the rows' digest pinned, a function of the
  transitions alone. The negative cases are also swept by the tamper
  harness, each mutation's verdict accepted when either network's is.

---

## 11. Not checked

- Whether the added rows move `R`'s element cube at a shape other than
  those tested.
- Which sub-protocol a run under a rewritten header rejects at.
- That `5 + n_π` public values never cross `lg_g` at a shape other than
  the deployed ones (it holds for `n_π ≤ 3` by count).
- Python's sites were read, not traced through.
- The soundness argument (§5) is on paper.
