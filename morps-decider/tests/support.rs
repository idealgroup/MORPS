//! Helpers the test files share.

pub use crate::scratch::Scratch;

/// The kinds of the ids these tests' tapes call: the core's and the PCS's.
pub fn kinds() -> morps_core::leaf::LeafTable {
    morps_core::leaf::LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS])
}

/// A setup refusal's text ([`morps_core::VerifyError::Setup`] through
/// [`morps_decider::Error::Verify`]): what a test of the decider's inputs
/// reads.
///
/// # Panics
///
/// On any other error.
pub fn setup(e: &morps_decider::Error) -> &str {
    match e {
        morps_decider::Error::Verify(morps_core::VerifyError::Setup(s)) => s,
        e => panic!("not a setup refusal: {e:?}"),
    }
}

/// A hand-built tape's point of `n` elements, read from the proof one
/// `Scalar` at a time: the reads and the nodes naming them, in order. A
/// deciding run's inputs are the public item its sponge absorbed
/// (`morps_core::interp::public_inputs`), so a point the test chooses is
/// fixed by being read ([`stream_of`]).
pub fn read_point(nb: &morps_core::trace::Build, n: usize) -> (Vec<(morps_core::trace::NodeId, morps_core::trace::Event)>, Vec<morps_core::trace::NodeId>) {
    use morps_core::channel::Message;
    let tag = morps_sumcheck::linrows::Scalar::TAG;
    let nodes: Vec<_> = (0..n).map(|i| nb.msg(i as u32)).collect();
    let events = nodes.iter().map(|&x| (x, morps_core::trace::Event::ReadMsg { tag, arity: 1 })).collect();
    (events, nodes)
}

/// The proof stream [`read_point`]'s reads take `point` from.
pub fn stream_of(point: &[morps_core::F128]) -> Vec<u8> {
    point.iter().flat_map(|&v| v.to_le_bytes()).collect()
}
