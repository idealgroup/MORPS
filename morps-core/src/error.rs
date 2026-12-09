//! Why a verifier refuses. A function returns [`VerifyError`] iff it reads a
//! proof (it takes a [`crate::channel::Verifier`], a
//! [`crate::sym::Source`], a [`crate::sym::Domain`] or a tape run against a
//! proof's stream); builders, emitters and provers return `String`, which `?`
//! turns into [`VerifyError::Setup`] where the two meet.

use std::fmt;

/// **Why a verifier refuses.** The decision is accept or reject; the
/// variant says whose fault it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// The proof's bytes do not walk the protocol's shape.
    Stream(StreamError),
    /// A check on the proof fails: relation (or claim) `index` of the
    /// sub-protocol `at`. `at` is empty until the protocol names it
    /// ([`VerifyError::at`]).
    Reject {
        /// The sub-protocol, as it names itself.
        at: &'static str,
        /// The relation, claim or query number (0 for a single check).
        index: usize,
    },
    /// The verifier's own inputs disagree: artifact, configuration, supplied
    /// leaves, a shape the caller built. Never the proof's fault; the text
    /// is for a human.
    Setup(String),
}

/// **The proof's stream against the protocol's shape.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// The stream ran out inside a message of this kind.
    Exhausted {
        /// The kind's framing tag.
        tag: u8,
    },
    /// A phase closed before its shape was walked.
    Incomplete {
        /// The kind the shape expected next.
        expected: u8,
    },
    /// The stream holds messages the protocol never read.
    Trailing,
}

impl VerifyError {
    /// A rejection of relation `index`, unnamed until its protocol names it.
    pub const fn reject(index: usize) -> Self {
        Self::Reject { at: "", index }
    }

    /// Name the sub-protocol: a [`Self::Reject`] with no `at` takes it, a
    /// [`Self::Setup`] gets it as a prefix, a [`Self::Stream`] and an
    /// already named rejection are unchanged. A protocol's verifier entry
    /// point names its own refusals, and a check shared by several callers
    /// refuses under its caller's label, so a refusal says which instance
    /// refused.
    #[must_use]
    pub fn at(self, label: &'static str) -> Self {
        match self {
            Self::Reject { at: "", index } => Self::Reject { at: label, index },
            Self::Setup(s) => Self::Setup(format!("{label}: {s}")),
            e => e,
        }
    }
}

/// [`VerifyError::at`] as a `map_err` argument: `.map_err(at("output layer"))`.
pub fn at(label: &'static str) -> impl FnOnce(VerifyError) -> VerifyError {
    move |e| e.at(label)
}

impl From<StreamError> for VerifyError {
    fn from(e: StreamError) -> Self {
        Self::Stream(e)
    }
}

impl From<String> for VerifyError {
    fn from(s: String) -> Self {
        Self::Setup(s)
    }
}

impl From<&str> for VerifyError {
    fn from(s: &str) -> Self {
        Self::Setup(s.to_owned())
    }
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted { tag } => write!(f, "proof exhausted reading {tag:#04x}"),
            Self::Incomplete { expected } => write!(f, "protocol incomplete, still expecting {expected:#04x}"),
            Self::Trailing => write!(f, "proof has messages the protocol never read"),
        }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stream(e) => e.fmt(f),
            Self::Reject { at: "", index } => write!(f, "relation {index} does not hold"),
            Self::Reject { at, index } => write!(f, "{at}: relation {index} does not hold"),
            Self::Setup(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for StreamError {}
impl std::error::Error for VerifyError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texts a log reads are the ones the string errors printed.
    #[test]
    fn the_display_is_the_old_text() {
        assert_eq!(VerifyError::reject(3).to_string(), "relation 3 does not hold");
        assert_eq!(VerifyError::reject(0).at("output layer").to_string(), "output layer: relation 0 does not hold");
        assert_eq!(VerifyError::from(StreamError::Trailing).to_string(), "proof has messages the protocol never read");
        assert_eq!(VerifyError::from(StreamError::Exhausted { tag: 0x0C }).to_string(), "proof exhausted reading 0x0c");
        assert_eq!(VerifyError::from("no ρ").at("interp").to_string(), "interp: no ρ");
    }

    /// The first name sticks; a stream error takes none.
    #[test]
    fn at_names_once() {
        let e = VerifyError::reject(1).at("inner").at("outer");
        assert_eq!(e, VerifyError::Reject { at: "inner", index: 1 });
        let s: VerifyError = StreamError::Trailing.into();
        assert_eq!(s.clone().at("outer"), s);
    }
}
