//! Unicode-aware strings: measuring, truncating, and `CString` conversion.
//!
//! - [`unicode`]: count text in runes, chars, or bytes ([`Length`]), split it
//!   into runes ([`dissect`]), and measure it ([`weigh`]).
//! - [`trunc`]: cap text at a [`Truncate`] budget with an [`Overflow`] mark,
//!   via [`Truncate::curtail_str`], [`Truncate::curtail`],
//!   [`Truncate::curtail_mut`], or [`Truncate::join_str`].
//! - [`ffi`]: fallible `CString` conversions ([`TryIntoCString`]).
//! - [`rope`]: zero-copy composition and sub-slicing over borrowed chunks
//!   ([`Rope`] / [`RopeVec`] for `&str`, [`ByteRope`] / [`ByteRopeVec`] for
//!   `&[u8]`).
//!
//! ```rust
//! use unicat::{Rope, Truncate, unicode::IntoLength};
//!
//! assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
//! assert_eq!(Truncate::at(4).curtail_str("hello"), "hel\u{2026}");
//!
//! let rope = Rope::from_slice(&["hello ", "world"]);
//! assert_eq!(rope.slice(3..8), "lo wo");
//! ```

use std::iter::once;

pub mod ffi;
pub mod rope;
pub mod trunc;
pub mod unicode;

pub use ffi::*;
pub use rope::*;
pub use trunc::*;
pub use unicode::*;

/// Interleaves `delimiter` between iterator items.
///
/// The building block behind [`Truncate::join_str`]: join pieces with
/// `values.delimit(delim)`, then feed them into a [`TruncateBuffer`].
///
/// ```rust
/// use unicat::Delimit;
/// let out: Vec<i32> = vec![1, 2, 3].delimit(0).collect();
/// assert_eq!(out, vec![1, 0, 2, 0, 3]);
/// ```
pub trait Delimit<T> {
    /// Yields each item, prefixed by `delimiter` except for the first.
    fn delimit(self, delimiter: T) -> impl Iterator<Item = T>;
}

impl<I, T> Delimit<T> for I
where
    I: IntoIterator<Item = T>,
    T: Copy,
{
    fn delimit(self, delimiter: T) -> impl Iterator<Item = T> {
        let mut first = true;
        self.into_iter().flat_map(move |item| {
            let prefix = if first {
                first = false;
                None
            } else {
                Some(delimiter)
            };
            prefix.into_iter().chain(once(item))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delimit_empty() {
        let items: Vec<i32> = vec![];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, Vec::<i32>::new());
    }

    #[test]
    fn test_delimit_single() {
        let items = vec![1];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, vec![1]);
    }

    #[test]
    fn test_delimit_multiple() {
        let items = vec![1, 2, 3];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, vec![1, 0, 2, 0, 3]);
    }
}
