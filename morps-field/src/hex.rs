//! **Bytes as hex**, the one codec every crate prints and parses digests,
//! keys and fixture bytes with: lowercase, two digits a byte, no prefix;
//! and a field element as its 32 digits (`element`).

/// `bytes` as lowercase hex, two digits a byte.
pub fn encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A field element as its `u128` bit pattern: 32 lowercase hex digits.
#[cfg(any(test, feature = "testing"))]
pub fn element(v: crate::F128) -> String {
    format!("{:032x}", v.to_u128())
}

/// The bytes `s` spells, two hex digits a byte, in either case; `None` for
/// an odd length or a character that is not a hex digit.
pub fn decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn hex_round_trips() {
        let b = [0x00, 0x0f, 0xa5, 0xff];
        assert_eq!(super::encode(&b), "000fa5ff");
        assert_eq!(super::decode("000FA5ff").as_deref(), Some(&b[..]));
        assert_eq!(super::decode("0"), None);
        assert_eq!(super::decode("+f"), None);
    }
}
