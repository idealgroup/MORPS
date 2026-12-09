# The opening with BEEP samples

**Status:** built (step 3 of
[`soundness-plan.md`](soundness-plan.md)): `morps_pcs::ligero::protocol`
(`beep.rs`, the row rounds of `open.rs` and `verify.rs`), the
commitment's sample through `morps_core::cs::Pcs::sample`, the five
classes in `morps_artifact::security`. Figures are marked *measured*,
*modelled* (computed from the formulas shown) or *from the paper*; §11
has what the build measured. Lemma R (§4.4) is argued on paper at the
level of state functions, its extractor not redone (§10.1); §5's reduction and Lemma A are now
checked through the prover's code (§8). The evader is the powers-of-`z`
one (owner's decision, for fewer verifier gates).

**Where this sits.** The opening is [`zk-lincheck.md`](zk-lincheck.md)
(its layout §1, its rounds §3.3, its terminal §7.3, its simulator §4.5)
priced by [`pcs-interface.md`](pcs-interface.md) §9. The paper is BEEP
(Bloemen–Garreta, eprint 2026/2930): Theorem 3.4, Construction 4.1,
Theorem 4.3, and the code-switch out-of-domain error of Theorem 4.6.
Everything here lives in the opening (`morps_pcs::ligero`) and the level
mode that calls it, both generic layers (AGENTS §1); protocol code is
untouched (§5.5).

**Notation.** `ν = 6` row variables; `ν_c` column-cube variables (10 at
`S`, 11 at `S₂`); `K` the message length; `n` the block length; `A` the
agreement threshold of [`pcs-interface.md`](pcs-interface.md) §9 and
`δn = n − A` (an integer, as Theorem 4.3 asks); `L` the list size at `A`
(`Proximity::list_size`); `M = |E|`, [DKT26]'s exceptional count, the
paper's `ε_MCA·|F|`; `t` the query count, `q` the aligned padding core and
`q_len ≥ q` the padding block. `g_j` is the committed matrix after `j` row
folds (`g_0` the commitment), a word of the `2^{ν−j}`-interleaved code.

---

## 1. The statement

**After the change the opening guarantees**, at a hiding layout meeting
§3.4, with `m = 2` samples a round:

1. **Round-by-round knowledge soundness** with relaxation `δ` (the paper's
   Definition 4.2), at the per-challenge errors of §6.3. Every challenge
   after the commitment is priced without a list factor; the fold rounds
   are priced by Theorem 4.3's second error, not by [DKT26]'s count.
2. **Honest-verifier statistical zero knowledge**, the 24 answers
   included, at distance `ε_zk` of §5.4.
3. **The same messages in every mode**: `Plain` sends the answers too,
   unmasked.

| piece | source | status |
| --- | --- | --- |
| fold rounds: few DEEP-MCA-bad challenges for most samples | Theorem 3.4, `M` from [DKT26] Thm 5.12 and [Jo26a] Thm 4.4 | from the paper |
| one BEEP round as an IOR (sample, fold, batch) | Theorem 4.3 | from the paper |
| `ν` rounds composed | Theorem 4.6's folding part, Lemma 2.13 | from the paper |
| rounds interleaved with the level's IOP and the reordered batch (§3.2) | Lemma R, §4.4 | argued here; the extractor is the paper's, not redone (§10) |
| the list made unique by the samples | Theorem 4.6's out-of-domain error, §4 | the error is the paper's; its use across the reordering is Lemma R |
| the answers hidden | §5: a reduction to [`zk-lincheck.md`](zk-lincheck.md) §4.5 and Lemma A | argued here, reviewed, **not pinned in code** (§8) |

---

## 2. The mapping

The row fold already is the folding step of Construction 4.5: round `j`
binds the top remaining row bit `x_j` by `α_j`, and
`W′ = W_0 + α_j(W_0 + W_1)` is the paper's `θ = (1 − α, α)` fold in
characteristic 2 ([`pcs-interface.md`](pcs-interface.md) §9). MORPS then
sends the last folded word's message `ū` and checks it at the queries:
Remark 4.4's spot-check variant, not code switching.

**The words.** At round `j` the paper's pair is the two halves of
`g_{j−1}`:

$$ u_1 = g_{j-1}\big|_{x_j = 0}, \qquad u_2 = g_{j-1}\big|_{x_j = 1}, \qquad u_i \in \mathcal C^{\equiv 2^{\nu - j}}, $$

each a `2^{ν−j} × K` message matrix (ghost rows zero), and
`g_j = (1 − α_j)·u_1 + α_j·u_2`. Round 1 folds 64 rows into two halves of
32; round 6 folds two single rows into `ū`.

**The evader** is one scalar functional of the whole half (Construction
4.5 puts `φ^{(j)}` on `F^{k·ℓ/2^j}`), not one a row. Every message
coordinate of a row gets a position `π`:

- a live cube column `c` (witness or mask region) sits at `π = c`, its
  logical index;
- padding coefficient `p < q_len` sits at `π = cube_cols + p`;
- an idle column has no message coordinate and no position.

Row `y ∈ {0,1}^{ν−j}` of the half (MSB first) is offset by
`2^{ν_c}·idx(y)`, and

$$ \varphi_z(u) \;=\; \sum_{y} \sum_{c} u_y[c]\; z^{\,\pi(c) + 2^{\nu_c}\,\mathrm{idx}(y)} . $$

`π` is injective into `[0, 2^{ν_c})` (§3.4 item 2), so a nonzero half is
a nonzero polynomial in `z` of degree `< 2^{N_j}`, `N_j = (ν − j) + ν_c`,
and as in Lemma 2.5

$$ \varepsilon_{\mathrm{ev}} \;\le\; \frac{2^{N_j} - 1}{|F|}. $$

It reaches every coordinate — the mask region, the pad block, `ζ`, the
random row and the query padding — as it must: Theorem 3.4 applies it to a
difference of pretender codewords, which may differ anywhere.

**The answers.** For sample `s ∈ {1, 2}` the prover sends the two scalars

$$ b_{j,s,0} = \varphi_{z_{j,s}}(u_1), \qquad b_{j,s,1} = \varphi_{z_{j,s}}(u_2) \qquad \in F . $$

| round `j` | words | answers | elements |
| --- | --- | --- | --- |
| 1 (hoisted, §4) | halves of the commitment, 32 rows each | `b_{1,s,i}` | 4 |
| 2 … 6 | halves of `g_{j−1}`, `2^{6−j}` rows each | `b_{j,s,i}` | 4 each |
| all | | | **24 = 384 B** |

One sample a round would not do (§6.2).

---

## 3. The protocol

### 3.1 What each answer is checked against

No intermediate word is sent, so no answer is checked on its own. Each
pair is a claim on `g_{j−1}`'s halves; `α_j` reduces it to one claim on
`g_j` (Construction 4.1, (7)):

$$ \varphi_{z_{j,s}}(g_j) \;=\; b_{j,s,0} + \alpha_j\,(b_{j,s,0} + b_{j,s,1}), $$

and `γ_j = (γ_{j,1}, γ_{j,2})`, two independent elements, adds both
claims to the running row-sumcheck claim at coefficient 1:

$$ c_j \;=\; h_j(\alpha_j) + \sum_{s} \gamma_{j,s}\,\big(b_{j,s,0} + \alpha_j (b_{j,s,0} + b_{j,s,1})\big). $$

From round `j + 1` on the residual weight carries the term
`γ_{j,s}·z_{j,s}^{π(c) + 2^{ν_c} idx(x_{>j})}` on `g_j`'s cells. The row
rounds carry it down and the column rounds carry it to the terminal,
which becomes

$$
g_{\nu_c}(\xi_{\mathrm{last}}) \;=\; \big(\tilde\mu(\xi) + \tilde B(\xi)\big)\cdot \tilde u(\xi), \qquad
\tilde B(\xi) = \sum_{j,s} \gamma_{j,s}\, R_{j,s}\, C_{j,s},
$$

$$
R_{j,s} = \prod_{b=1}^{\nu-j} \Big(1 + \alpha_{j+b}\big(1 + z_{j,s}^{\,2^{\nu_c + \nu - j - b}}\big)\Big), \qquad
C_{j,s} = \prod_{b=0}^{\nu_c - 1} \Big(1 + \xi_b\big(1 + z_{j,s}^{\,2^{b}}\big)\Big),
$$

`ξ_b` the column point's coordinate for index bit `b`. `C_{j,s}` is one
tensor over the whole logical cube: where `ũ` is zero (idle columns,
positions past the padding) its value does not matter.

So every answer is checked against the sent row `ū`, through the sumcheck
chain: the paper's round 3 run `ν` times into one Ligero terminal.
`B̃(ξ)` is closed-form arithmetic in the verifier's domain (its formula's
nodes, AGENTS §5), a new species beside those of
[`zk-lincheck.md`](zk-lincheck.md) §7.3; every `z^{2^b}` is a square.

### 3.2 Transcript order

Changes against [`pcs-interface.md`](pcs-interface.md) §3.3 in **bold**.

| # | where | prover | verifier |
| --- | --- | --- | --- |
| 1 | the level, after the cap | | **squeeze `z_{1,1}, z_{1,2}` (the cap call's digest)** |
| 2 | | **`b_1`: four answers, one step** | |
| 3 | the level's IOP, then the opening's `λ`, ring switch, `r″` | unchanged | unchanged |
| 4 | row round `j = 1 … 6` | `RoundPair` `h_j`, then `FoldNonce` when the fold grinds | squeeze `α_j` (and the grind's challenge) |
| 5 | after round `j < 6` | | **squeeze `z_{j+1,1}, z_{j+1,2}` (an empty call)** |
| 6 | | **`b_{j+1}`: four answers, one step** | **squeeze `γ_{j,1}, γ_{j,2}` (that step's digest)** |
| 7 | after round 6 | `ū` (`UBar` run) | **squeeze `γ_{6,1}, γ_{6,2}` (`ū`'s call digest)** |
| 8 | column rounds | `ν_c` `RoundPair`s from `c_6` | a challenge after each |
| 9 | query phase | `PowNonce` | query squeezes |

Two orderings depart from Construction 4.1 on purpose:

- **`γ_j` is drawn after the next round's answers**, not straight after
  `α_j`. Those answers fix `g_j`'s list to one element before `γ_j`
  (§4.2), which takes the batch from `L/|F|` (123.6 bits) to `1/|F|`.
- **Round 1's sample is hoisted** to the first challenge after the
  commitment, where it also makes the commitment's list unique (§4.1).
  Between it and `α_1` run the level's IOP and the opening's first half.

`ū` before `γ_6` and the column rounds makes the last batch and the
column rounds claims about a public row. `ū`'s bytes and blocks do not
change.

**A message kind** carries the answers: `SampleAnswers`, tag `0x37`,
arity 4 (`morps_core::cs`), absorbed in every mode.

### 3.3 Costs per opening

| item | `S` | `S₂` | basis |
| --- | --- | --- | --- |
| answers on the wire | +384 B | +384 B | modelled: 24 elements |
| the padding condition (§3.4 item 1) at 31 queries | `q` 32 → 64, `K` 552 → 584: `ū` +512 B, and 32 queries at the 16-bit budget | `q` 32 → 64, `K` 1064 → 1096: `ū` +512 B, still 31 queries | modelled from §9's formulas |
| the padding condition at 36–52 queries | none (`q` is 64 already) | none | modelled |
| permutations | +11 (+4 for the longer `ū` at 31 queries) | same | modelled: the `b_1` step; per round `j = 2 … 6` one empty call and one step; `γ_6` free from `ū`'s digest |
| verifier multiplications | 324 | 348 | modelled, below |
| committed cells | none new | none | |
| prover | about `2^{19}` F₁₂₈ multiplications | about `2^{20}` | modelled: each answer a pass over `g_{j−1}`'s cells, each `γ` term a pass over the weight table |

**Multiplications** (AGENTS §7; squares, constants and additions free).
Per sample `(j, s)`: `R_{j,s}` costs `2(ν − j) − 1` (one product
`α·(1 + z^{2^e})` a factor, then the chain; none at `j = ν`), `C_{j,s}`
costs `2ν_c − 1`, then `R·C`, `γ` and the claim update, 4. Summed,

$$ \sum_{j=1}^{\nu} 2\,\big(2(\nu - j) + 2\nu_c + 2\big) \;=\; 60 + 12\,(2\nu_c + 2) \;=\; 324\ (S),\ 348\ (S_2). $$

### 3.4 Layout conditions

1. **`t + mν ≤ q`** (here `t + 12 ≤ q`), replacing D1's `t ≤ q`
   ([`zk-lincheck.md`](zk-lincheck.md) §5). `q = 64` serves every count
   from 21 to 52 queries. Lemma A itself needs less (§5.3): `t ≤ q` and
   `t + 12 ≤ q_len`. That weaker pair would let the padding grow by
   uniform coefficients after the core instead of doubling, `q_len` 34 →
   50 and `K` 552 → 568 (`S`), 1064 → 1080 (`S₂`): +256 B of `ū` and +2
   permutations instead of +512 B and +4, the same 32 / 31 queries. It is
   not taken here because `Layout::q_len`'s rule (`q_len < q + 8`, the
   core rounded up to fill a `UBar` message, asserted by
   `Layout::validate`) and [`zk-lincheck.md`](zk-lincheck.md) §4.3's
   statement of it would have to change; the owner may take it.
2. **The padding sits past the cube**: `cube_cols + q_len ≤ 2^{ν_c}`, so
   `π` is injective into the column cube and the column rounds keep `ν_c`
   variables. `ũ` holds padding coefficient `p` at logical column
   `cube_cols + p`: one more piece in `pcs.row_mle` (`col cube_cols, elem
   q_block_start, len q_len`). `μ` is zero there, so today's claims are
   unchanged. `S`: 518 + 66 = 584 ≤ 1024; `S₂`: 1030 + 66 = 1096 ≤ 2048
   (modelled); both hold up to `q = 256`. A layout that fails it is
   refused, as `ν = 2` is (D3).

---

## 4. The list loss

### 4.1 The commitment's list

Every challenge after the commitment loses `log₂ L` bits today
([`pcs-interface.md`](pcs-interface.md) §9, "what is not priced here"):
the state function unions over the `L` interleaved codewords within `δ`
of the commitment. What must be fixed is **the interleaved word as a
whole**: two list elements are distinct interleaved codewords, so their
difference is a nonzero message matrix, which one scalar evader on the
whole matrix separates. Nothing a row is needed.

**The hoisted sample does it at no wire cost.** Round 1's answers are
evaluations of the commitment's two halves, so per sample

$$ \Phi_z(g_0) = \big(\varphi_z(g_0|_{x_1=0}),\ \varphi_z(g_0|_{x_1=1})\big) $$

is an evader on the whole commitment: a nonzero matrix has a nonzero half,
whose polynomial vanishes at `z` with probability at most
`(2^{N_1} − 1)/|F|`. With `m = 2` independent samples, two of the `L`
list elements give the same answers with probability (Theorem 4.6's
out-of-domain error, `(L′)²·ε′/2`)

$$ \varepsilon_{\mathrm{uniq}} \;\le\; \frac{L^2}{2}\left(\frac{2^{N_1} - 1}{|F|}\right)^{2}: \quad 2^{-218.3}\ (S,\ N_1 = 15,\ L = 21),\quad 2^{-216.1}\ (S_2,\ N_1 = 16,\ L = 22), $$

modelled; under the bound machine-checked outside this repository (`L = 161`, `167`) `2^{−212.3}` and
`2^{−210.2}`. Outside that event at most one list element is consistent
with `b_1`, and every later challenge is priced on it alone. **One**
sample would not do: `L²/2·2^{−113} = 2^{−105.3}` at `S`.

**The answers are enforced**, which uniqueness needs: the pair on the
halves is reduced at `α_1` to the claim on `g_1` of §3.1, whose error,
`1/|F|` on the one element, sits inside the fold round's bad set.

### 4.2 The folded words' lists

Theorem 4.3's batch error is `κ₃ = L/|F|`, the union over `g_j`'s list:
123.6 bits at `S`, 123.5 at `S₂`, under the 124 target. Round `j + 1`'s
answers are the same evader on `g_j`'s halves, so drawing `γ_j` after them
(§3.2) makes `g_j`'s list unique except with
`L²/2·((2^{N_{j+1}} − 1)/|F|)²`, smaller than round 1's. `γ_6` follows
`ū`, after which the claim is on a public row. Each `γ_j` is then `1/|F|`
(two independent elements, the running claim at coefficient 1: an error
vector `(e_0, e_1, e_2)` passes with probability `1/|F|` if `e_1` or
`e_2` is nonzero, and never if only `e_0` is).

### 4.3 What replaces the constant in `security.rs`

`challenge_classes_at` (`morps-artifact/src/security.rs`) reports three
classes today, the column round at `CHALLENGE_BITS − 1`. After
the change it reports five:

| class | count | exceptional bits `e` | grind | worth |
| --- | --- | --- | --- | --- |
| sample (`z_j`) | `ν` | `128 + log₂(κ₁ + ε_uniq)` | 0 | 159.4 (`S`), 155.9 (`S₂`) |
| fold round (`α_j`) | `ν` | `log₂(δn + 1 + 2L)` | `g_fold` | 113.24 + `g_fold`, 112.23 + `g_fold` |
| batch (`γ_j`) | `ν` | 0 | 0 | 128 |
| column round | `ν_c` | 1 | 0 | 127 |
| queries | `t` | unchanged | `query_grind` | unchanged |

The column rounds run after `ū`, a sumcheck on public data, so no list
enters whatever §4.1 proves. `Proximity::list_size` stays for the sample class and for the
pricing of the IOP's challenges, whose `log₂ L` term
([`accumulation-soundness.md`](accumulation-soundness.md) §2) is 0 by
Lemma R (§4.4).

### 4.4 Lemma R: the claim may follow the sample

Theorem 4.3 takes the claim `(μ, v)` as an input fixed before the sample.
Here round 1's sample precedes the level's IOP, which chooses the claim,
and round `j + 1`'s sample precedes `γ_j`, which chooses round `j + 1`'s.
Both are one situation: between a sample and its fold challenge, a
sub-protocol with its own round-by-round errors picks the claim.

**Setting.** `u_1, u_2` are the two halves of the word (the commitment,
or `g_j`), `Λ` the list of pairs of codewords within `δ` of `(u_1, u_2)`,
`|Λ| ≤ L`. `A_z` is Theorem 3.4's set of DEEP-MCA-bad challenges at its
worst answers. Two facts carry the proof: `A_z` and `Λ` are functions of
`(u_1, u_2, z)` alone, not of the claim; and the sample is bad with
probability at most

$$ \Pr_z\big[\,|A_z| \ge \delta n + 2 \ \text{ or } \ \exists\, c \ne c' \in \Lambda:\ \Phi_z(c) = \Phi_z(c')\,\big] \;\le\; \kappa_1 + \varepsilon_{\mathrm{uniq}} $$

(Theorem 3.4 at `t = δn + 2`, and §4.1). Both events are decided before
the answers are sent.

**The state function.** Bad sample: state 1 from then on. Otherwise:

1. *After the answers `b`.* At most one `f^* ∈ Λ` has `Φ_z(f^*) = b`; it
   is fixed before the next challenge. State 1 iff `f^*` exists and the
   state before the sample held of it.
2. *Through the sub-protocol* (the level's IOP with the opening's `λ`,
   ring switch and `r″`, or the batch `γ_j`): its own state function on
   the one witness `f^*`, state 0 if there is none. A challenge flips it
   with the sub-protocol's own error, **no factor `L`**: for `γ_j`,
   `1/|F|` (§4.2).
3. *After the fold challenge `α`.* State 1 iff some codeword within `δ`
   of the folded word meets the round's two claims (7).

**The fold challenge.** Let the state be 0 before `α`: `|A_z| ≤ δn + 1`,
and `f^*` fails the claim `⟨f, v⟩ = μ` or does not exist. Let `c` be
within `δ` of the fold and meet (7), with `α ∉ A_z`. Then `c` is no
pretender consistent with `(z, b)`, so on its agreement set `(u_1, u_2)`
has correlated agreement: `c = θ_1(α)c_1 + θ_2(α)c_2` for some
`(c_1, c_2) ∈ Λ` (two codewords agreeing on `(1 − δ)n` positions are
equal, `δ < Δ`).

- `(c_1, c_2) ≠ f^*`: its answers differ from `b` in some coordinate, so
  the answer claim of (7) is a nonzero polynomial of degree 1 in `α`:
  one root for each, at most `L − 1` in all.
- `(c_1, c_2) = f^*`: the sent `h` is not `f^*`'s round polynomial (it
  sums to `μ`), and they agree at `α`: at most 2 roots.

$$ \Pr_\alpha[\,0 \to 1\,] \;\le\; \frac{(\delta n + 1) + (L - 1) + 2}{|F|} \;\le\; \frac{\delta n + 1 + 2L}{|F|} \;=\; \kappa_2 . $$

This is Theorem 4.3's second error under a weaker hypothesis than its
own: the paper assumes no element of `Λ` meets the claim, here only
`f^*` fails it.

**Chained.** Round 1's word is the commitment and its sub-protocol the
level's IOP; round `j + 1`'s word is `g_j`, whose state 1 after `α_j`
names a codeword meeting round `j`'s two claims, and its sub-protocol is
`γ_j`, which batches them into round `j + 1`'s claim. After `α_ν` the
word is the sent row `ū`, and `γ_ν`, the column rounds and the queries
are as before. The errors are §6.3's, a class each.

**Without the hoist** the sub-protocol's state is the union over `Λ`,
and the prover that uses it commits a word spliced from several
codewords, each on `(1 − δ)n` positions, and opens as whichever a
challenge favoured: `L` chances a challenge.

---

## 5. Zero knowledge

The answers are hidden by the query padding the layout already commits,
through a reduction to [`zk-lincheck.md`](zk-lincheck.md) §4.5. No pool is
added.

### 5.1 The row values

Every sample's weight on committed cell `(x, c)` is a row factor times
one column functional, the same for every row: for round `j`, sample `s`
and half `i`,

$$ \mathrm{eq}(\alpha_{<j}, x_{<j})\,[x_j = i]\; z_{j,s}^{\,2^{\nu_c}\mathrm{idx}(x_{>j})} \;\times\; z_{j,s}^{\,\pi(c)} . $$

So define, for every committed row `y` and each of the `mν = 12` sample
points,

$$ E_y(z) \;=\; \sum_{c} m_y[c]\, z^{\pi(c)}, $$

over the row's whole message (live cells, mask cells, padding). Ghost and
virtual rows are not committed and have `E = 0`.

1. **Each answer is a public combination of the `E`.**
   `b_{j,s,i} = Σ_{x: x_j = i} eq(α_{<j}, x_{<j})·z_{j,s}^{2^{ν_c}idx(x_{>j})}·E_x(z_{j,s})`,
   coefficients fixed by the challenges.
2. **The sample terms of every later round polynomial are a public
   function of the `E`.** In row round `r > j` the sample term is
   `Σ_{y_{>r}} Σ_c f̃(α_{<r}, X, y_{>r}, c)·z^{π(c)}` times the row factor,
   and by linearity
   `Σ_c f̃(α_{<r}, X, y_{>r}, c)·z^{π(c)} = Σ_x eq((α_{<r}, X, y_{>r}), x)·E_x(z)`.
   Write `h_r = h′_r + h^S_r`, `h^S_r` this public function of `E`;
   `h′_r` is today's round polynomial for the weight `μ` alone on the
   same committed matrix. The column rounds are public functions of `ū`.
3. **The chaining splits.** Write `c_r = c′_r + S_r`, `S_r` the sample
   part of the running claim, a public function of `E` (through §3.1's
   update and `h^S`). `h^S_r(0) + h^S_r(1) = S_{r−1}` holds identically
   in `E`: it is the fold identity, and at round `j` the answers are the
   half sums that define it. So the wire's `(c₀, c₂)`, `c₁` recovered from
   `c_{r−1}`, decompose into today's `(c₀′, c₂′)`, `c₁′` recovered from
   `c′_{r−1}`, plus `h^S_r`.
4. **The terminal splits, given 12 fold relations.** At the end of the row
   rounds `S_ν = Σ_{j,s} γ_{j,s}·R_{j,s}·Σ_x eq(α, x)·E_x(z_{j,s})`, while
   the terminal reads `Σ_c B(c)·ū_c = Σ_{j,s} γ_{j,s}·R_{j,s}·Σ_c ū_c z_{j,s}^{π(c)}`.
   So the new terminal holds iff today's holds on the primed rounds,
   **provided**
   $$ \sum_x \mathrm{eq}(\alpha, x)\, E_x(z) \;=\; \sum_c \bar u_c\, z^{\pi(c)} \quad \text{for each of the 12 points } z, $$
   which the honest prover meets because `ū` is the rows' fold. These are
   the `E` analogue of §4.5's query relation
   `Enc(ū)(ω) = Σ_x eq(α, x)·f̂_x(ω)`.

Hence the transcript `(t, b, U, ū, Q)` is a deterministic public function
of `(t, U′, ū, Q, E)`, and the verifier's relations on it are today's
relations on `(t, U′, ū, Q)` together with the 12 relations of item 4. It
suffices to show the honest `(t, U′, ū, Q, E)` uniform on the set `C′`
those relations cut out.

### 5.2 The three blocks, with `E` in the third

[`zk-lincheck.md`](zk-lincheck.md) §4.5's argument, with one coordinate
block grown. The randomness is today's `ρ = (π, Z₁, Z₂, R, P)`.

1. **`S₁ = t` by the pad** (§4.5 step 1, §4.1): unchanged.
2. **`S₂ = (U′, ū_live)` by `(Z, R)`** (§4.5 step 2 and the mask-block
   theorem): unchanged, because `U′` is today's `U` on today's matrix
   (§5.1 item 2) and the hyperplane is today's. The sample claims put
   weight on the mask cells, but that weight is in `h^S`, which the
   reduction removed: the mask block sees exactly its designed patterns.
3. **`S₃ = (ū_pad, Q, E)` by `P`.** `P` touches nothing earlier: it is out
   of the cube, `μ` is zero on it, and `U′` has no sample terms. Earlier
   pools touch `E`; they are solved first. Per row, the padding's effect
   on that row's queried symbols and on its 12 values is `A·P_y`, `A` a
   `(t + 12) × q_len` matrix the same for every row. After steps 1–2 the
   relative target is `(δū_pad, δv_y)` with
   `A·δū_pad = Σ_y eq(α, y)·δv_y` (the query relations and item 4's,
   their live parts already matched). If `A` has full row rank, give every
   row `y` the padding `A⁺δv_y` (`A⁺` a right inverse), then add to the
   random row's padding `φ_R^{−1}(δū_pad − Σ_y eq(α, y)·A⁺δv_y)`, which
   lies in `ker A` by the target's consistency: it moves `ū_pad` onto its
   target and no queried symbol and no `E`. This is §4.5 step 3 with `G`
   replaced by `A`, needs the same `φ_R ≠ 0`, and uses nothing of `A` but
   a right inverse.

The simulator is §4.5's, with `(Q, E)` sampled together in its last step
(every row's uniform but the random row's, solved from the `t + 12`
relations) and then `b` and `U = U′ + h^S` computed from `E`.

### 5.3 Lemma A: `A` has full row rank

`A`'s first `t` rows are the padding's contribution to the queried
symbols: rank `t` when `t ≤ q`, by [`zk-lincheck.md`](zk-lincheck.md)
§4.3 (its core block alone is a nonsingular `diag·Vandermonde`; the
`q_len − q` further columns cannot lower the rank). Sample `i`'s row is
its padding weights,

$$ r_i \;=\; z_i^{\,k_0}\,\big(1,\ z_i,\ z_i^2,\ \dots,\ z_i^{\,q_{\mathrm{len}} - 1}\big), \qquad k_0 = \mathrm{cube\_cols}. $$

Add the sample rows one at a time. Condition on the queries and the other
samples; in §4.5's fixed-challenge argument every challenge is uniform
and independent, so `z_i` is uniform given them. The rows so far span
`H`, of dimension `t + i − 1 < q_len`, so `H` has a nonzero annihilator
`ℓ`, fixed by what was conditioned on. `r_i ∈ H` forces
`⟨r_i, ℓ⟩ = z_i^{k_0}·ℓ(z_i) = 0`, `ℓ(z) = Σ_k ℓ_k z^k` nonzero of degree
`≤ q_len − 1`: so `z_i = 0` or `z_i` is one of at most `q_len − 1` roots.
At most `q_len` bad values a sample, whatever `k_0`:

$$ \varepsilon_A \;\le\; \frac{12\, q_{\mathrm{len}}}{|F|}, \qquad \text{given } t \le q \text{ and } t + 12 \le q_{\mathrm{len}} . $$

The samples need only that dimension, not the generalized Reed–Solomon
structure §4.3 gives the queries; §3.4 item 1 asks for more (`t + 12 ≤
q`) for the reason given there.

### 5.4 The distance

$$ \varepsilon_{\mathrm{zk}} \;\le\; \frac{2\nu^2 + 2 + 12\, q_{\mathrm{len}}}{|F|}: \qquad 2^{-118.2}\ \ (S \text{ and } S_2,\ q_{\mathrm{len}} = 66), $$

modelled, against today's `2^{−121.8}`.

### 5.5 The rules (AGENTS §3, §4)

- **Transparent protocol code.** The samples, answers and batches are the
  opening's and the level mode's; the level's IOP sends the same messages
  and names no pad. §3.2's row 2 sits on the level's transcript, written by
  the generic layer that wrote the cap.
- **One witness commitment; randomness first.** No new randomness; the
  padding is drawn with the commitment, as today.
- **No product of two hidden values**: the answers are linear in the
  cells.
- **Own randomness, counted.** The padding, `q_len·n` cells, now covers
  the queried symbols (`t·n`), the row values (`12·n`, of which the 24
  answers are functions) and `ū_pad` (`q_len`); Lemma A is the count made
  exact.
- **No mechanism on itself**: the padding is masked by nothing; the chain
  ends at the terminal and the query checks.
- **Mask-region isolation** ([`zk-lincheck.md`](zk-lincheck.md) §1)
  gains one sentence: the opening's own sample claims weigh every cell,
  the mask cells included, and §5.1's reduction removes them before the
  mask block is used. Application constraints stay on the witness region.

The evaluation of each row's codeword polynomial at `z` (the novel basis)
would make Lemma A §4.3's theorem verbatim, worst-case in the queries, but
costs about 430 more verifier multiplications an opening (its weight is
not one tensor on the logical index); it is not taken.

---

## 6. Parameters

### 6.1 The shapes

| | `S` | `S₂` | basis |
| --- | --- | --- | --- |
| `n` | `2^15` | `2^16` | measured ([`pcs-interface.md`](pcs-interface.md) §9) |
| `K` today (`q = 32`) / after (`q = 64`) | 552 / 584 | 1064 / 1096 | measured / modelled |
| `A`, `δn` (after) | 5100, 27668 | 9884, 55652 | modelled from §9's formulas |
| `log₂ M` (`|E|`, closed form) | 27.65 | 28.74 | modelled |
| `L` (code) / (machine-checked, outside this repository, at today's `K`) | 21 / 161 | 22 / 167 | modelled / [`pcs-interface.md`](pcs-interface.md) §9 |
| `ν_c`, `N_1` | 10, 15 | 11, 16 | modelled |
| per query | 2.684 bits | 2.729 bits | modelled |

The family roles `A` and `P` are not tabulated.

### 6.2 `m = 2` from Theorem 4.3

Theorem 4.3's first error, with §2's evader,

$$ \kappa_1 \;=\; \frac{(M L)^3\, \varepsilon_{\mathrm{ev}}^{\,m}}{(\delta n + 1)^2}, \qquad \varepsilon_{\mathrm{ev}} = \frac{2^{N_j} - 1}{|F|}, $$

is largest at round 1. In bits (`log₂`):

| | `S` | `S₂` |
| --- | --- | --- |
| `3·log₂(M L)` | `3·(27.65 + 4.39) = 96.12` | `3·(28.74 + 4.46) = 99.60` |
| `−2·log₂(δn + 1)` | `−29.51` | `−31.53` |
| `log₂ ε_ev`, per sample | `−113.00` | `−112.00` |
| `κ₁`, `m = 1` | `2^{−46.4}`: fails | `2^{−43.9}`: fails |
| `κ₁`, `m = 2` | `2^{−159.4}` | `2^{−155.9}` |
| `κ₁`, `m = 2`, machine-checked `L` | `2^{−150.6}` | `2^{−147.2}` |

So `m = 2` suffices with margin, and depends on [DKT26]: with `M = |F|`
(no MCA count) the same bound needs `m = 5`, 960 B an opening, and
`t + 30 ≤ q`.

### 6.3 Every error term after the change

All modelled at `q = 64`; bits are `−log₂` of the error.

| term | formula | `S` | `S₂` |
| --- | --- | --- | --- |
| sample, worst round (BEEP) | `κ₁`, round 1 | 159.4 | 155.9 |
| sample, worst round (uniqueness) | `L²/2·ε_ev²`, round 1 | 218.3 | 216.1 |
| fold round | `(δn + 1 + 2L)/|F|`, Theorem 4.3's `κ₂` | 113.24 | 112.23 |
| batch `γ_j` | `1/|F|` (§4.2) | 128 | 128 |
| column round | `2/|F|` | 127 | 127 |
| opening `λ` | `7/|F|`, no list | 125.19 | 125.19 |
| `r″` | `7/|F|`, no list | 125.19 | 125.19 |
| a query (one) | `A/n` | 2.684 | 2.729 |
| the IOP's challenges | their own, `log₂ L` no longer subtracted | per [`accumulation-soundness.md`](accumulation-soundness.md) §2 | same |
| zero knowledge (not soundness) | `(2ν² + 2 + 12·q_len)/|F|`, §5.4 | 118.2 | 118.2 |

### 6.4 The fold grind

`g_fold = ⌈target − (128 − log₂(δn + 1 + 2L))⌉`:

| target | `S` | `S₂` |
| --- | --- | --- |
| 112 | 0 | 0 |
| 120 | 7 | 8 |
| 124 | 11 | 12 |

The 120 row is deployed: `S` and the deployed proof grind 7 bits
a row round, `S₂` 8. `2L` moves the fold round by 0.003 bits, so the
grinds do not depend on uniqueness. The 124 row needs §4 (the batches and every IOP challenge
above 124); 112 and 120 do not.

---

## 7. Recursion

What a parent's compiled verifier of one child gains, from the child's
tape (AGENTS §2: compiled, not written):

| item | per child | basis |
| --- | --- | --- |
| challenges | 24 cells (`z`: 12, `γ`: 12), squeezed in the child's transcript inside the parent's hash chain | modelled |
| transcript permutations | +11 (+4 at 31 queries for the longer `ū`) | modelled |
| sent values | 24 cells in the committed block ([`recursion.md`](recursion.md) §3.2), hidden, read where the tape reads them | modelled |
| multiplications | 324 (`S`) / 348 (`S₂`): `B̃(ξ)` and the claim updates, the tape's nodes | modelled |
| leaf calls | none new; `pcs.row_mle` gains the padding piece at `cube_cols` (§3.4 item 2), so the parent's `ũ` term reads the child's padding entries | not checked against the `ũ` term's code |
| grind claims | one fixed-bits claim a round when `g_fold > 0`, as today | existing design |

**Nothing becomes public or statement-derived** (AGENTS §5). The answers
are the child's prover messages; in the parent they are committed cells
of the block, never sent or absorbed by the parent. The samples and
batches are the child's challenges, recomputed inside the parent's chain.
`m`, `q` and the padding's position are shape, fixed by the key's
artifact and not absorbed. `ũ(ξ)` is still the one leaf, neither sent nor
absorbed; `B̃(ξ)` is evaluated directly.

---

## 8. Checked, and not

Checked by the build:

- **Lemma A's rank** at the deployed `S` and `S₂` layouts, through the
  commitment's coset encoder and the samples' positions
  (`morps_pcs::testing::sample_padding_rank`,
  `opening_layout::lemma_a_holds_at_s_and_s2`): full row rank `t + 12`
  at random distinct positions and points; a repeated point loses a row,
  and `t + 12 > q_len` cannot be full.
- **The reduction** of §5.1 through the prover's tables
  (`the_rounds_are_the_unsampled_rounds_and_the_row_values`): each sent
  row round is the round of the same commitment without samples plus the
  sample terms; the sample terms from the whole weight on every
  coefficient equal those from the row values; the 12 fold relations of
  item 4 hold.
- The block count: `S` and `S₂` take 15 FS blocks more (11 for the
  samples, 4 for the longer `ū`), as modelled.
- `cube_cols + q_len` at `S` and `S₂`: 518 + 66 and 1030 + 66, read from
  the built layouts.
- The child's `ū` padding entries: `pcs.row_mle`'s padding piece is read
  by the parent's row map like any other piece (`RowMap`), and every
  fixed point closes.

Not checked:

- Lemma R's extractor (§10.1): §4.4 is the soundness argument only.
- Lemma A worst-case over the positions: the check samples them.
- The encoder's codeword as the novel-basis expansion on the coset is now
  read only by §4.3's existing argument for the queried rows of `A`, as
  today; neither the evader nor the sample rows depend on it.
- The list bound the code prices (21–22) is not the machine-checked one
  (161, 167, outside this repository).

## 9. What does not change

The ring switch, `t`, `V_field`, the mask columns and the mask-block
theorem, the query grind, the proof's trailer, and every committed region.

## 10. Open holes

1. **Lemma R's extractor.** §4.4 gives the state function and its flip
   probabilities. Round-by-round *knowledge* soundness also needs the
   extractor of Theorem 4.3 (Appendix A, erasure decoding under the
   MCA-like property) run at the reordered protocol: it should return
   `f^*`, but that is not written, and §4.4's fold step was not read
   line by line against Appendix A.
2. **§5 in code.** The reduction (§5.1) and Lemma A (§5.3) are checked
   through the prover's tables at fixed challenges (§8); the argument
   itself is on paper. Its weakest point is §5.1 item 4: the terminal's
   equivalence needs the 12 fold relations, which §5.2 step 3 must then
   solve; they are in `C′` by construction, but nowhere else in the
   opening.

## 11. As built: the cost table

`S`'s opening costs what an opening without samples costs, plus the samples:
their row values, their tables in the row rounds, `B(c)` in the column
rounds, and `B̃(ξ)` and the claim updates in the verifier
(`.claude/skills/sumcheck-protocol`, step 1). No matrix operand is
added: the samples fold no CART matrix, so there are no fold paths.

| # | what it proves | index space (`log₂`) | degree | kernel | tables held | verifier mults | nearest proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | the commitment's sample: `E_y(z)` at two points, then the halves' evader | one pass over the cells, `n_rows·K` (15.1 at `S`, 16.1 at `S₂`) | linear | `morps_field::dot` a row (`beep::row_values`) against `z`'s powers at the positions | `2^{ν_c}` powers, `2^ν` values a point | none (4 at `α_1`, below) | **new** |
| 2 | rounds 2 … ν's samples, the same at `α_{<j}` | the same, ten passes | linear | the same, then `fold_column` `j − 1` times | the same | none | **new** |
| 3 | the row rounds' sample terms | `ν − j` a sample | 2 | `pair_sums`, `fold_column` (`beep::SampleTables`) | at most 12 pairs of `2^{ν−1}` | `R·C`, `γ`, claim: §3.3 | **new**, beside the unchanged `μ` rounds |
| 4 | the column rounds | `ν_c` | 2 | unchanged (`clear_sum_rounds`), `μ` plus `B(c)`, `ū` with the padding at `cube_cols` | `B`: 12 geometric runs into the `2^{ν_c}` table it already holds | `C` and `B̃(ξ)`: §3.3 | same code, same size |

Flags: no allocation of `2^{20}` entries (F1); no wrapper (F2); no
per-entry map, sort, search or closure — `Layout::position` is integer
arithmetic a coefficient (F3); F4: the sample terms run their own round
sums beside the engine's, through its kernels (`pair_sums`,
`fold_column`) on at most 12 vectors of at most 32 entries — the spec's
model added `γ` terms into the weight table instead (§3.3, "a pass over
the weight table"); the split is §5.1's reduction, cheaper, and was not
raised beforehand; F5: `B̃(ξ)` and the claim updates are 324 and 348
products, pinned by `the_samples_verifier_products_are_the_model`.
