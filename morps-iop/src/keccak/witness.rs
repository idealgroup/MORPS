//! Witness generation for the layered statement (keccak-gkr.tex §5):
//! per-invocation round states A_i and the GKR layer tables
//! w_i = m(A_i), m = pi . rho . theta, packed into layout blocks.

#[cfg(any(test, feature = "testing"))]
use crate::keccak::Lane;
use crate::keccak::layout::PACKED_BLOCK_WORDS;
use crate::keccak::live::Live;
use crate::keccak::sponge::{Absorbed, Layout};
use crate::keccak::{State, keccak_f};
use morps_core::F128;
use morps_core::bits::Bits;
use morps_field::ZipEq;
#[cfg(any(test, feature = "testing"))]
use morps_hash::batch::RC;

/// The shared linear round part m = pi . rho . theta on a lane state.
pub fn m_state(a: &State) -> State {
    a.theta().rho_pi()
}

/// All 25 round states A_0..A_24 of one invocation (A_0 the input).
#[cfg(any(test, feature = "testing"))]
pub fn round_states(input: State) -> Vec<State> {
    let mut states = Vec::with_capacity(25);
    states.push(input);
    for rc in RC {
        states.push(states.last().unwrap().round(rc));
    }
    states
}

/// Layer table w_i = m(A_i) for `hcount` invocations as a flat block
/// array `[h][BLOCK_WORDS]` (ghosts written, pads zero). `states[h]`
/// is the per-invocation output of [`round_states`].
#[cfg(any(test, feature = "testing"))]
pub fn layer_bits(states: &[Vec<State>], i: usize) -> Vec<u64> {
    let mut bits = Vec::with_capacity(states.len() * PACKED_BLOCK_WORDS);
    for st in states {
        bits.extend_from_slice(m_state(&st[i]).lanes());
    }
    bits
}

/// **The permutation inputs `X` and their images `Y = Keccak-f(X)`** over a
/// padded power-of-two instance axis, each instance's 25 live lanes packed
/// ([`State::lanes`]' order, [`PACKED_BLOCK_WORDS`] words an
/// instance, instance order). Built once a run: the region side's tables
/// hold it ([`crate::keccak::region::tables::HashTables`]) and hand it to the chain
/// ([`crate::keccak::chain::Stepped`]), which steps from `Y` and takes `X` as its
/// witness table, so each input is permuted once and packed once.
///
/// A zero input (a pad) is not permuted: its image is the one constant
/// `Keccak-f(0)`, and the instance is marked ([`Self::zero_inputs`]). An
/// instance whose constants' scale is zero ([`Self::live`], a dummy
/// child's, `docs/recursion.md`) has input and image zero and is not
/// marked.
#[derive(Clone, Debug)]
pub struct Permuted {
    /// `X`, packed.
    x: Vec<u64>,
    /// `Y`, packed the same way.
    y: Vec<u64>,
    /// The instances whose input is zero and whose image is
    /// [`Self::image_of_zero`].
    zero_inputs: Bits,
    /// `Keccak-f(0)`, every such instance's image.
    image_of_zero: State,
    /// The scale of each instance's round constants.
    live: Live<F128>,
}

impl Permuted {
    /// `X` and `Y` of `states`, one entry per instance of the padded axis,
    /// each nonzero input permuted once, in parallel.
    ///
    /// # Panics
    ///
    /// If `states.len()` is not a power of two.
    #[cfg(any(test, feature = "testing"))]
    pub fn new(states: &[State]) -> Self {
        use rayon::prelude::*;
        assert!(states.len().is_power_of_two(), "Permuted: a whole power-of-two instance axis");
        let words = states.len() * PACKED_BLOCK_WORDS;
        let zero = State::default();
        let image_of_zero = keccak_f(zero);
        let zero_block = *image_of_zero.lanes();
        let (mut x, mut y) = (vec![0u64; words], vec![0u64; words]);
        x.par_chunks_mut(PACKED_BLOCK_WORDS).zip_eq(y.par_chunks_mut(PACKED_BLOCK_WORDS)).zip_eq(states.par_iter()).for_each(|((xd, yd), st)| {
            if *st == zero {
                yd.copy_from_slice(&zero_block);
            } else {
                xd.copy_from_slice(st.lanes());
                yd.copy_from_slice(keccak_f(*st).lanes());
            }
        });
        let zero_inputs = Bits::from_fn(states.len(), |i| states[i] == zero);
        Self { x, y, zero_inputs, image_of_zero, live: Live::ones(1, states.len().trailing_zeros() as usize) }
    }

    /// **`X` and `Y` of a layout's hashes**, a recorded hash's copied, any
    /// other's permuted once a block, a pad's image `Keccak-f(0)`
    /// (`docs/setup-phase.md` §3.2), or zero where `live` scales
    /// its constants by zero.
    ///
    /// # Panics
    ///
    /// If a class holds another count of hashes, or a hash another count of
    /// blocks, than `lay` places; if an instance `live` scales by zero has
    /// a nonzero input or image.
    pub fn from_records(lay: &Layout, absorbed: &[Vec<Absorbed>], live: Live<F128>) -> Self {
        let n = 1usize << lay.nu;
        let image_of_zero = keccak_f(State::default());
        let (mut x, mut y) = (vec![0u64; n * PACKED_BLOCK_WORDS], image_of_zero.lanes().repeat(n));
        if live.any_off() {
            for i in (0..n).filter(|&i| !live.on(i)) {
                y[i * PACKED_BLOCK_WORDS..(i + 1) * PACKED_BLOCK_WORDS].fill(0);
            }
        }
        // An instance scaled by zero keeps its zero image, whatever a hash
        // permuted here would give it.
        let mut put = |i: usize, a: &[u64; PACKED_BLOCK_WORDS], b: &[u64; PACKED_BLOCK_WORDS]| {
            x[i * PACKED_BLOCK_WORDS..(i + 1) * PACKED_BLOCK_WORDS].copy_from_slice(a);
            if live.on(i) {
                y[i * PACKED_BLOCK_WORDS..(i + 1) * PACKED_BLOCK_WORDS].copy_from_slice(b);
            }
        };
        for (ci, (r, hashes)) in lay.classes.iter().zip_eq(absorbed).enumerate() {
            assert_eq!(hashes.len(), r.real, "class {ci}: hash count");
            for (h, a) in hashes.iter().enumerate() {
                assert_eq!(a.blocks(), r.blocks, "class {ci} hash {h}: block count");
                match a {
                    Absorbed::Recorded { record, perms } => {
                        for (j, k) in (perms.start as usize..perms.end as usize).enumerate() {
                            put(r.instance(j, h), &record.inputs[k], &record.outputs[k]);
                        }
                    }
                    Absorbed::States(ins) => {
                        for (j, st) in ins.iter().enumerate() {
                            put(r.instance(j, h), st.lanes(), keccak_f(*st).lanes());
                        }
                    }
                    Absorbed::Payload { .. } | Absorbed::Salted { .. } => {
                        let mut st = State::default();
                        for (j, block) in a.rate_blocks().expect("a payload hash has rate blocks").iter().enumerate() {
                            st ^= State::from_le_bytes(block);
                            let image = keccak_f(st);
                            put(r.instance(j, h), st.lanes(), image.lanes());
                            st = image;
                        }
                    }
                }
            }
        }
        let zero = |t: &[u64], i: usize| t[i * PACKED_BLOCK_WORDS..(i + 1) * PACKED_BLOCK_WORDS].iter().all(|&w| w == 0);
        morps_core::honest_assert!(
            (0..n).all(|i| live.on(i) || (zero(&x, i) && zero(&y, i))),
            "an instance whose constants are scaled by zero hashes zero to zero"
        );
        let zero_inputs = Bits::from_fn(n, |i| live.on(i) && zero(&x, i));
        Self { x, y, zero_inputs, image_of_zero, live }
    }

    /// The scale of each instance's round constants.
    pub fn live(&self) -> &Live<F128> {
        &self.live
    }

    /// The instance axis's bits.
    pub fn nu(&self) -> usize {
        (self.x.len() / PACKED_BLOCK_WORDS).trailing_zeros() as usize
    }

    /// `X`, packed.
    pub fn inputs(&self) -> &[u64] {
        &self.x
    }

    /// `Y`, packed.
    pub fn images(&self) -> &[u64] {
        &self.y
    }

    /// Instance `h`'s input, packed.
    pub fn input(&self, h: usize) -> &[u64] {
        &self.x[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS]
    }

    /// Instance `h`'s image as a state.
    pub fn image(&self, h: usize) -> State {
        State::from_packed(&self.y[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS])
    }

    /// The instances whose input is zero, one bit an instance.
    pub fn zero_inputs(&self) -> &Bits {
        &self.zero_inputs
    }

    /// The zero-input marks, to edit: a test's other subset of the
    /// instances [`crate::keccak::region::tables::HashTables::at_image`] reports.
    #[cfg(test)]
    pub(crate) fn zero_inputs_mut(&mut self) -> &mut Bits {
        &mut self.zero_inputs
    }

    /// `Keccak-f(0)`, a zero input's image.
    pub fn image_of_zero(&self) -> &State {
        &self.image_of_zero
    }

    /// `X` alone, `Y` dropped: what the chain keeps once it has stepped
    /// from `Y`.
    pub fn into_inputs(self) -> Vec<u64> {
        self.x
    }
}

/// Deterministic pseudo-random test states.
#[cfg(any(test, feature = "testing"))]
pub fn random_states(hcount: usize, seed: u64) -> Vec<Vec<State>> {
    let mut s = morps_field::testing::Xorshift(seed | 1);
    (0..hcount)
        .map(|_| {
            // Drawn `x` outer, `y` inner: the stream the pins hold.
            let mut a = State::default();
            for x in 0..5 {
                for y in 0..5 {
                    a[Lane::xy(x, y)] = s.word();
                }
            }
            round_states(a)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Permuted`] against the uncached computation: each instance's `X`
    /// block is its input packed, its `Y` block the input permuted
    /// ([`crate::keccak::keccak_f`], the reference), the zero inputs are
    /// marked and imaged as `Keccak-f(0)`, and [`Permuted::image`]
    /// unpacks `Y`.
    #[test]
    fn permuted_is_each_input_and_its_image() {
        use crate::keccak::keccak_f;
        let mut s = morps_core::testing::Xorshift(0x9E37_79B9_7F4A_7C15);
        let mut word = || s.word();
        let inputs: Vec<State> = (0..64)
            .map(|h| {
                let mut a = State::default();
                if h % 3 != 0 {
                    a = State::from_lanes(std::array::from_fn(|_| word()));
                }
                a
            })
            .collect();
        let p = Permuted::new(&inputs);
        assert_eq!(p.nu(), 6);
        for (h, a) in inputs.iter().enumerate() {
            assert_eq!(p.input(h), a.lanes(), "X at {h}");
            assert_eq!(p.image(h), keccak_f(*a), "Y at {h}");
            assert_eq!(State::from_packed(p.input(h)), *a, "the unpacking at {h}");
            let zero = p.zero_inputs().get(h);
            assert_eq!(zero, *a == State::default(), "the zero mark at {h}");
        }
        assert_eq!(*p.image_of_zero(), keccak_f(State::default()));
        assert_eq!(p.into_inputs().len(), 64 * PACKED_BLOCK_WORDS);
    }

    /// The layer chain reproduces the permutation:
    /// w_i = m(A_i) and chi(w_{i-1}) + rc_{i-1} = A_i, so
    /// m(chi(w_{i-1}) + rc_{i-1}) = w_i.
    #[test]
    fn layer_chain_is_the_permutation() {
        let states = &random_states(1, 42)[0];
        for i in 1..=24 {
            let w_prev = m_state(&states[i - 1]);
            let mut a_i = w_prev.chi();
            a_i[Lane::xy(0, 0)] ^= RC[i - 1];
            assert_eq!(a_i, states[i], "round {i}");
        }
    }
}
