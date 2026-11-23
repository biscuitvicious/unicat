//! Zero-copy string composition and sub-slicing over `&str` chunks.
//!
//! [`Rope`] represents text as a contiguous sequence of string slices
//! (`&[&str]`). It allows constructing, inspecting, and sub-slicing strings
//! composed from multiple disjoint slices without allocating an intermediate
//! [`String`] until explicitly requested.
//!
//! Under the hood, chunks are backed by [`Cow<'a, [&'a str]>`]. When
//! constructed from a borrowed slice of slices (`&[&str]`), no heap allocation
//! occurs. Operations like [`Rope::slice`] preserve borrowed sub-slices
//! whenever the range aligns with existing chunk boundaries.
//!
//! ```rust
//! use unicat::Rope;
//!
//! let rope = Rope::from_slice(&["hello ", "world!"]);
//! assert_eq!(rope.len(), 12);
//! assert_eq!(rope, "hello world!");
//!
//! // Sub-slicing across chunk boundaries
//! let sub = rope.slice(3..8);
//! assert_eq!(sub, "lo wo");
//!
//! // Display and formatting without intermediate allocation
//! assert_eq!(format!("{rope}"), "hello world!");
//! ```

use std::{
    borrow::Cow,
    cmp::Ordering,
    ffi::CString,
    fmt::{self, Debug, Display, Formatter},
    hash::{Hash, Hasher},
    ops::{Bound, RangeBounds},
};

use crate::{
    Delimit,
    ffi::{IntoCStringError, TryIntoCString, TryToCString},
    trunc::{EnsureTruncate, Truncate, TruncateSubject},
    unicode::{Byte, Length, Unit, Weight},
};

/// A string represented as a sequence of borrowed `&str` chunks.
///
/// `Rope` supports standard inspection, search, and iteration methods from
/// [`str`] and [`String`], while providing zero-copy or minimal-copy
/// sub-slicing.
#[derive(Clone, Default)]
pub struct Rope<'a> {
    chunks: Cow<'a, [&'a str]>,
}

impl<'a> Rope<'a> {
    /// Creates an empty `Rope`.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::new();
    /// assert!(rope.is_empty());
    /// assert_eq!(rope.len(), 0);
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self {
            chunks: Cow::Borrowed(&[]),
        }
    }

    /// Creates an empty `Rope` (synonym for [`Rope::new`]).
    #[inline]
    pub const fn empty() -> Self {
        Self::new()
    }

    /// Creates a `Rope` borrowing an existing slice of string slices.
    ///
    /// No heap allocations occur.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let parts = ["a", "b", "c"];
    /// let rope = Rope::from_slice(&parts);
    /// assert_eq!(rope, "abc");
    /// ```
    #[inline]
    pub const fn from_slice(chunks: &'a [&'a str]) -> Self {
        Self {
            chunks: Cow::Borrowed(chunks),
        }
    }

    /// Creates a `Rope` owning a vector of string slices.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_vec(vec!["hello", " ", "world"]);
    /// assert_eq!(rope, "hello world");
    /// ```
    #[inline]
    pub fn from_vec(chunks: Vec<&'a str>) -> Self {
        Self {
            chunks: Cow::Owned(chunks),
        }
    }

    /// Creates a `Rope` from a single string slice with arbitrary lifetime
    /// `'a`.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_chunk("single");
    /// assert_eq!(rope, "single");
    /// ```
    pub fn from_chunk(s: &'a str) -> Self {
        if s.is_empty() {
            Self::empty()
        } else {
            Self::from_vec(vec![s])
        }
    }
}

impl Rope<'static> {
    /// Creates a `Rope` from a static string slice.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_static("constant");
    /// assert_eq!(rope, "constant");
    /// ```
    pub fn from_static(s: &'static str) -> Self {
        Self::from_chunk(s)
    }
}

impl<'a> Rope<'a> {
    /// Composes an iterator of string slices with an interleaved delimiter
    /// into a `Rope`, without concatenating the text into an owned `String`.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let parts = ["usr", "local", "bin"];
    /// let path = Rope::join(parts, "/");
    /// assert_eq!(path, "usr/local/bin");
    /// assert_eq!(path.num_chunks(), 5);
    /// ```
    pub fn join<I>(items: I, delimiter: &'a str) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut chunks = Vec::new();
        for item in items.into_iter().delimit(delimiter) {
            if !item.is_empty() {
                chunks.push(item);
            }
        }
        Self::from_vec(chunks)
    }

    /// Total length of the rope in UTF-8 bytes.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["héllo", " ", "world"]);
    /// assert_eq!(rope.len(), 12); // "héllo" is 6 bytes
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.len()).sum()
    }

    /// Returns the length of the rope measured in the given [`Unit`]
    /// (e.g. [`crate::unicode::Rune`], [`crate::unicode::Char`], or
    /// [`crate::unicode::Byte`]).
    ///
    /// For [`crate::unicode::Byte`], this runs in $O(\text{chunks})$ time.
    /// For [`crate::unicode::Char`] and [`crate::unicode::Rune`], it measures
    /// across all chunks without concatenating or allocating intermediate
    /// strings.
    ///
    /// ```rust
    /// use unicat::{
    ///     Rope,
    ///     unicode::{Byte, Char, Rune},
    /// };
    ///
    /// let rope = Rope::from_slice(&["e\u{301}", "b"]);
    /// assert_eq!(*rope.len_in::<Rune>(), 2);
    /// assert_eq!(*rope.len_in::<Char>(), 3);
    /// assert_eq!(*rope.len_in::<Byte>(), 4);
    /// ```
    pub fn len_in<U: Unit>(&self) -> Length<U> {
        match U::tag() {
            crate::unicode::UnitTag::Byte => U::length_of(self.len()),
            crate::unicode::UnitTag::Char => U::length_of(self.chars().count()),
            crate::unicode::UnitTag::Rune => {
                let total: usize = self
                    .chunks
                    .iter()
                    .map(|c| crate::unicode::weigh::<U>(c).count())
                    .sum();
                U::length_of(total)
            }
        }
    }

    /// Returns the weight (count in `U` plus total byte length) of the rope.
    ///
    /// ```rust
    /// use unicat::{Rope, unicode::Rune};
    ///
    /// let rope = Rope::from_slice(&["hello ", "world"]);
    /// let weight = rope.weight_in::<Rune>();
    /// assert_eq!(*weight.bytes(), 11);
    /// assert_eq!(**weight, 11);
    /// ```
    pub fn weight_in<U: Unit>(&self) -> Weight<U> {
        Weight::new(self.len_in::<U>(), Byte::length_of(self.len()))
    }

    /// Returns `true` if the rope contains no bytes.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// assert!(Rope::empty().is_empty());
    /// assert!(Rope::from_slice(&["", ""]).is_empty());
    /// assert!(!Rope::from_slice(&["a"]).is_empty());
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chunks.iter().all(|c| c.is_empty())
    }

    /// Returns a slice of the underlying `&str` chunks.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["foo", "bar"]);
    /// assert_eq!(rope.chunks(), &["foo", "bar"]);
    /// ```
    #[inline]
    pub fn chunks(&self) -> &[&'a str] {
        &self.chunks
    }

    /// Returns the number of chunks composing the rope.
    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Unwraps the rope into its underlying `Vec<&'a str>` of chunks.
    pub fn into_chunks(self) -> Vec<&'a str> {
        self.chunks.into_owned()
    }

    /// If this rope can be represented as a single contiguous `&'a str` slice
    /// without copying, returns `Some(&'a str)`.
    ///
    /// This is `Some` when the rope is empty or composed of exactly one
    /// non-empty chunk.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let single = Rope::from_slice(&["single"]);
    /// assert_eq!(single.as_str(), Some("single"));
    ///
    /// let multi = Rope::from_slice(&["multi", "ple"]);
    /// assert_eq!(multi.as_str(), None);
    /// ```
    pub fn as_str(&self) -> Option<&'a str> {
        let mut non_empty = self.chunks.iter().copied().filter(|c| !c.is_empty());
        match (non_empty.next(), non_empty.next()) {
            (None, None) => Some(""),
            (Some(first), None) => Some(first),
            _ => None,
        }
    }

    /// Returns `true` if the given byte `index` lies on a UTF-8 code point
    /// boundary within the rope.
    ///
    /// The start (`0`) and end (`len()`) indices are always valid boundaries.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["héllo"]);
    /// assert!(rope.is_char_boundary(0));
    /// assert!(!rope.is_char_boundary(2)); // middle of 'é'
    /// assert!(rope.is_char_boundary(3)); // start of 'l'
    /// assert!(rope.is_char_boundary(6)); // end of string
    /// ```
    pub fn is_char_boundary(&self, index: usize) -> bool {
        let total_len = self.len();
        if index == 0 || index == total_len {
            return true;
        }
        if index > total_len {
            return false;
        }

        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let chunk_len = chunk.len();
            let next_offset = offset + chunk_len;
            if index < next_offset {
                return chunk.is_char_boundary(index - offset);
            } else if index == next_offset {
                return true;
            }
            offset = next_offset;
        }
        false
    }

    /// Returns the byte at the given index, if within bounds.
    #[inline]
    pub fn byte_at(&self, index: usize) -> Option<u8> {
        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let chunk_len = chunk.len();
            if index < offset + chunk_len {
                return Some(chunk.as_bytes()[index - offset]);
            }
            offset += chunk_len;
        }
        None
    }

    /// Returns a sub-rope over the given range, or `None` if the range is out
    /// of bounds or does not fall on UTF-8 code point boundaries.
    ///
    /// Whenever possible, if the range aligns with existing chunk boundaries
    /// of a borrowed rope, the returned `Rope` remains completely zero-copy
    /// (`Cow::Borrowed`).
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "beautiful ", "world!"]);
    /// assert_eq!(rope.get(6..15), Some(Rope::from_slice(&["beautiful"])));
    /// assert_eq!(rope.get(0..5), Some(Rope::from_slice(&["hello"])));
    /// assert_eq!(rope.get(100..200), None);
    /// ```
    pub fn get<R>(&self, range: R) -> Option<Rope<'a>>
    where
        R: RangeBounds<usize>,
    {
        let total_len = self.len();
        let (start, end) = resolve_range(range, total_len)?;

        if start == end {
            return Some(Self::empty());
        }

        if start == 0 && end == total_len {
            return Some(self.clone());
        }

        let mut offset = 0;
        let mut start_chunk = None;
        let mut end_chunk = None;

        for (i, chunk) in self.chunks.iter().enumerate() {
            let chunk_len = chunk.len();
            let next_offset = offset + chunk_len;

            if start_chunk.is_none() && start < next_offset {
                let start_rel = start - offset;
                if !chunk.is_char_boundary(start_rel) {
                    return None;
                }
                start_chunk = Some((i, start_rel));
            }

            if end_chunk.is_none() && end <= next_offset && end > offset {
                let end_rel = end - offset;
                if !chunk.is_char_boundary(end_rel) {
                    return None;
                }
                end_chunk = Some((i, end_rel));
            }

            if start_chunk.is_some() && end_chunk.is_some() {
                break;
            }

            offset = next_offset;
        }

        let (sc_idx, sc_rel) = start_chunk?;
        let (ec_idx, ec_rel) = end_chunk?;

        if sc_idx == ec_idx {
            let sub = &self.chunks[sc_idx][sc_rel..ec_rel];
            if sc_rel == 0
                && ec_rel == self.chunks[sc_idx].len()
                && let Cow::Borrowed(b) = self.chunks
            {
                return Some(Self {
                    chunks: Cow::Borrowed(&b[sc_idx..=sc_idx]),
                });
            }
            Some(Self {
                chunks: Cow::Owned(vec![sub]),
            })
        } else {
            // Check if boundary lines up exactly with whole chunk slices
            if sc_rel == 0
                && ec_rel == self.chunks[ec_idx].len()
                && let Cow::Borrowed(b) = self.chunks
            {
                return Some(Self {
                    chunks: Cow::Borrowed(&b[sc_idx..=ec_idx]),
                });
            }

            let mut out = Vec::with_capacity(ec_idx - sc_idx + 1);
            let first = &self.chunks[sc_idx][sc_rel..];
            if !first.is_empty() {
                out.push(first);
            }
            for k in (sc_idx + 1)..ec_idx {
                let mid = self.chunks[k];
                if !mid.is_empty() {
                    out.push(mid);
                }
            }
            let last = &self.chunks[ec_idx][..ec_rel];
            if !last.is_empty() {
                out.push(last);
            }
            Some(Self {
                chunks: Cow::Owned(out),
            })
        }
    }

    /// Returns a sub-rope over the given range.
    ///
    /// # Panics
    /// Panics if the range is out of bounds or does not begin or end on a UTF-8
    /// code point boundary.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["alpha", "bravo", "charlie"]);
    /// assert_eq!(rope.slice(5..10), "bravo");
    /// assert_eq!(rope.slice(..5), "alpha");
    /// assert_eq!(rope.slice(10..), "charlie");
    /// ```
    pub fn slice<R>(&self, range: R) -> Rope<'a>
    where
        R: RangeBounds<usize>,
    {
        self.get(range)
            .expect("byte index out of bounds or not a char boundary")
    }

    /// Divides one rope into two at an index.
    ///
    /// The first will contain all bytes from `[0, mid)` (excluding the index
    /// byte itself) and the second will contain all bytes from `[mid, len)`.
    ///
    /// # Panics
    /// Panics if `mid` is not on a UTF-8 code point boundary, or if it is
    /// beyond the end of the rope.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "world"]);
    /// let (left, right) = rope.split_at(6);
    /// assert_eq!(left, "hello ");
    /// assert_eq!(right, "world");
    /// ```
    pub fn split_at(&self, mid: usize) -> (Rope<'a>, Rope<'a>) {
        (self.slice(..mid), self.slice(mid..))
    }

    /// Appends a string slice to this rope.
    ///
    /// Transitions internal storage to an owned vector if currently borrowed.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let mut rope = Rope::from_slice(&["foo"]);
    /// rope.push_str("bar");
    /// assert_eq!(rope, "foobar");
    /// ```
    pub fn push_str(&mut self, s: &'a str) {
        if !s.is_empty() {
            self.chunks.to_mut().push(s);
        }
    }

    /// Appends another rope to this rope.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let mut a = Rope::from_slice(&["hello", " "]);
    /// let b = Rope::from_slice(&["world", "!"]);
    /// a.push_rope(b);
    /// assert_eq!(a, "hello world!");
    /// ```
    pub fn push_rope(&mut self, other: Rope<'a>) {
        for chunk in other.into_chunks() {
            self.push_str(chunk);
        }
    }

    /// Clears the rope, removing all chunks.
    pub fn clear(&mut self) {
        self.chunks.to_mut().clear();
    }

    /// Compresses the rope by removing empty chunks.
    pub fn compact(&mut self) {
        self.chunks.to_mut().retain(|c| !c.is_empty());
    }

    /// Returns an iterator over the bytes of the rope.
    ///
    /// Supports forward and reverse iteration.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["a", "bc"]);
    /// let bytes: Vec<u8> = rope.bytes().collect();
    /// assert_eq!(bytes, b"abc");
    ///
    /// let rev: Vec<u8> = rope.bytes().rev().collect();
    /// assert_eq!(rev, b"cba");
    /// ```
    pub fn bytes(&self) -> impl DoubleEndedIterator<Item = u8> + '_ {
        self.chunks.iter().flat_map(|c| c.bytes())
    }

    /// Returns an iterator over the characters of the rope.
    ///
    /// Because each chunk in the rope is valid UTF-8, characters never cross
    /// chunk boundaries.
    ///
    /// Supports forward and reverse iteration.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hél", "lo"]);
    /// let chars: Vec<char> = rope.chars().collect();
    /// assert_eq!(chars, vec!['h', 'é', 'l', 'l', 'o']);
    /// ```
    pub fn chars(&self) -> impl DoubleEndedIterator<Item = char> + '_ {
        self.chunks.iter().flat_map(|c| c.chars())
    }

    /// Returns an iterator over the characters of the rope and their byte
    /// offsets.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hél", "lo"]);
    /// let indices: Vec<(usize, char)> = rope.char_indices().collect();
    /// assert_eq!(
    ///     indices,
    ///     vec![(0, 'h'), (1, 'é'), (3, 'l'), (4, 'l'), (5, 'o')]
    /// );
    /// ```
    pub fn char_indices(&self) -> impl Iterator<Item = (usize, char)> + '_ {
        let mut offset = 0;
        self.chunks.iter().flat_map(move |c| {
            let base = offset;
            offset += c.len();
            c.char_indices().map(move |(idx, ch)| (base + idx, ch))
        })
    }

    /// Returns an iterator over the lines of the rope as sub-ropes.
    ///
    /// Lines are split on `\n` or `\r\n`. The newline terminators are stripped.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["first\nsec", "ond\r\nthird"]);
    /// let lines: Vec<Rope> = rope.lines().collect();
    /// assert_eq!(lines[0], "first");
    /// assert_eq!(lines[1], "second");
    /// assert_eq!(lines[2], "third");
    /// ```
    pub fn lines(&self) -> Lines<'a> {
        Lines {
            rope: self.clone(),
            offset: 0,
        }
    }

    /// Returns `true` if the rope starts with the given prefix.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "world"]);
    /// assert!(rope.starts_with("hello"));
    /// assert!(rope.starts_with("hello w"));
    /// assert!(!rope.starts_with("world"));
    /// ```
    pub fn starts_with(&self, pat: &str) -> bool {
        if pat.is_empty() {
            return true;
        }
        if self.len() < pat.len() {
            return false;
        }
        self.get(..pat.len()).is_some_and(|sub| sub == pat)
    }

    /// Returns `true` if the rope ends with the given suffix.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "world"]);
    /// assert!(rope.ends_with("world"));
    /// assert!(rope.ends_with("o world"));
    /// assert!(!rope.ends_with("hello"));
    /// ```
    pub fn ends_with(&self, pat: &str) -> bool {
        if pat.is_empty() {
            return true;
        }
        if self.len() < pat.len() {
            return false;
        }
        let start = self.len() - pat.len();
        self.get(start..).is_some_and(|sub| sub == pat)
    }

    /// Returns `true` if the given pattern matches a substring of the rope.
    ///
    /// Matches across chunk boundaries.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["strad", "dling"]);
    /// assert!(rope.contains("addl"));
    /// assert!(!rope.contains("missing"));
    /// ```
    pub fn contains(&self, pat: &str) -> bool {
        self.find(pat).is_some()
    }

    /// Returns the byte index of the first character of the given pattern,
    /// matching across chunk boundaries.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["foo ", "bar ", "baz"]);
    /// assert_eq!(rope.find("bar"), Some(4));
    /// assert_eq!(rope.find("o b"), Some(2)); // spans chunk boundary
    /// assert_eq!(rope.find("qux"), None);
    /// ```
    pub fn find(&self, pat: &str) -> Option<usize> {
        if pat.is_empty() {
            return Some(0);
        }
        if pat.len() > self.len() {
            return None;
        }
        if self.chunks.len() == 1 {
            return self.chunks[0].find(pat);
        }

        let first_byte = pat.as_bytes()[0];
        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let mut chunk_pos = 0;
            while let Some(pos) = chunk.as_bytes()[chunk_pos..]
                .iter()
                .position(|&b| b == first_byte)
            {
                let abs_idx = offset + chunk_pos + pos;
                if abs_idx + pat.len() > self.len() {
                    return None;
                }
                if self.is_char_boundary(abs_idx)
                    && self
                        .get(abs_idx..abs_idx + pat.len())
                        .is_some_and(|sub| sub == pat)
                {
                    return Some(abs_idx);
                }
                chunk_pos += pos + 1;
                if chunk_pos >= chunk.len() {
                    break;
                }
            }
            offset += chunk.len();
        }
        None
    }

    /// Returns the byte index for the first character of the last match of the
    /// pattern in this rope.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["abc", "abc", "abc"]);
    /// assert_eq!(rope.rfind("bc"), Some(7));
    /// assert_eq!(rope.rfind("cabc"), Some(5)); // spans chunk boundary
    /// ```
    pub fn rfind(&self, pat: &str) -> Option<usize> {
        if pat.is_empty() {
            return Some(self.len());
        }
        if pat.len() > self.len() {
            return None;
        }
        if self.chunks.len() == 1 {
            return self.chunks[0].rfind(pat);
        }

        let first_byte = pat.as_bytes()[0];
        let max_start = self.len() - pat.len();

        for i in (0..=max_start).rev() {
            if self.byte_at(i) == Some(first_byte)
                && self.is_char_boundary(i)
                && self.get(i..i + pat.len()).is_some_and(|sub| sub == pat)
            {
                return Some(i);
            }
        }
        None
    }

    /// Checks that two strings are an ASCII case-insensitive match.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["Hel", "lo"]);
    /// assert!(rope.eq_ignore_ascii_case("HELLO"));
    /// assert!(!rope.eq_ignore_ascii_case("WORLD"));
    /// ```
    pub fn eq_ignore_ascii_case(&self, other: &str) -> bool {
        self.len() == other.len()
            && self
                .chars()
                .zip(other.chars())
                .all(|(a, b)| a.eq_ignore_ascii_case(&b))
    }

    /// Returns a new rope with `self` repeated `n` times.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["a", "b"]);
    /// let repeated = rope.repeat(3);
    /// assert_eq!(repeated, "ababab");
    /// ```
    pub fn repeat(&self, n: usize) -> Rope<'a> {
        if n == 0 || self.is_empty() {
            return Self::empty();
        }
        if n == 1 {
            return self.clone();
        }
        let mut out = Vec::with_capacity(self.chunks.len() * n);
        for _ in 0..n {
            out.extend_from_slice(&self.chunks);
        }
        Self::from_vec(out)
    }

    /// Converts the rope into a [`Cow<'a, str>`].
    ///
    /// If the rope consists of a single chunk (or is empty), this borrows
    /// with zero allocations.
    ///
    /// ```rust
    /// use std::borrow::Cow;
    /// use unicat::Rope;
    ///
    /// let single = Rope::from_slice(&["hello"]);
    /// assert!(matches!(single.to_cow(), Cow::Borrowed("hello")));
    ///
    /// let multi = Rope::from_slice(&["hel", "lo"]);
    /// assert!(matches!(multi.to_cow(), Cow::Owned(_)));
    /// ```
    pub fn to_cow(&self) -> Cow<'a, str> {
        if let Some(s) = self.as_str() {
            Cow::Borrowed(s)
        } else {
            Cow::Owned(self.to_string())
        }
    }

    /// Allocates and returns a single contiguous [`String`] containing the
    /// entire rope content.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["foo", "bar"]);
    /// assert_eq!(rope.to_string(), "foobar");
    /// ```
    #[allow(clippy::inherent_to_string_shadow_display)]
    pub fn to_string(&self) -> String {
        let mut s = String::with_capacity(self.len());
        for chunk in self.chunks.iter() {
            s.push_str(chunk);
        }
        s
    }

    /// Consumes the rope and returns a [`String`].
    #[inline]
    pub fn into_string(self) -> String {
        self.to_string()
    }
}

// --- Lines iterator ---

/// An iterator over the lines of a [`Rope`] as sub-ropes.
pub struct Lines<'a> {
    rope: Rope<'a>,
    offset: usize,
}

impl<'a> Iterator for Lines<'a> {
    type Item = Rope<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.rope.len() {
            return None;
        }

        let rem = self.rope.len() - self.offset;
        let mut newline_idx = None;

        for i in 0..rem {
            if self.rope.byte_at(self.offset + i) == Some(b'\n') {
                newline_idx = Some(self.offset + i);
                break;
            }
        }

        match newline_idx {
            Some(nl) => {
                let end = if nl > self.offset && self.rope.byte_at(nl - 1) == Some(b'\r') {
                    nl - 1
                } else {
                    nl
                };
                let line = self.rope.slice(self.offset..end);
                self.offset = nl + 1;
                Some(line)
            }
            None => {
                let line = self.rope.slice(self.offset..self.rope.len());
                self.offset = self.rope.len();
                Some(line)
            }
        }
    }
}

// --- Range Resolution Helper ---

fn resolve_range<R: RangeBounds<usize>>(range: R, len: usize) -> Option<(usize, usize)> {
    let start = match range.start_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => n.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&n) => n.checked_add(1)?,
        Bound::Excluded(&n) => n,
        Bound::Unbounded => len,
    };
    if start <= end && end <= len {
        Some((start, end))
    } else {
        None
    }
}

// --- Standard Formatting & Display ---

impl Display for Rope<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for chunk in self.chunks.iter() {
            f.write_str(chunk)?;
        }
        Ok(())
    }
}

impl Debug for Rope<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "\"")?;
        for c in self.chars() {
            for esc in c.escape_debug() {
                write!(f, "{esc}")?;
            }
        }
        write!(f, "\"")
    }
}

// --- Equality & Comparisons ---

impl PartialEq for Rope<'_> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.chunks.len() == 1 && other.chunks.len() == 1 {
            return self.chunks[0] == other.chunks[0];
        }
        self.bytes().eq(other.bytes())
    }
}

impl Eq for Rope<'_> {}

impl PartialEq<&str> for Rope<'_> {
    fn eq(&self, other: &&str) -> bool {
        self.eq(*other)
    }
}

impl PartialEq<str> for Rope<'_> {
    fn eq(&self, other: &str) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.chunks.len() == 1 {
            return self.chunks[0] == other;
        }
        self.bytes().eq(other.bytes())
    }
}

impl PartialEq<String> for Rope<'_> {
    fn eq(&self, other: &String) -> bool {
        self.eq(other.as_str())
    }
}

impl PartialEq<Rope<'_>> for &str {
    fn eq(&self, other: &Rope<'_>) -> bool {
        other.eq(*self)
    }
}

impl PartialEq<Rope<'_>> for str {
    fn eq(&self, other: &Rope<'_>) -> bool {
        other.eq(self)
    }
}

impl PartialEq<Rope<'_>> for String {
    fn eq(&self, other: &Rope<'_>) -> bool {
        other.eq(self.as_str())
    }
}

impl PartialEq<Cow<'_, str>> for Rope<'_> {
    fn eq(&self, other: &Cow<'_, str>) -> bool {
        self.eq(other.as_ref())
    }
}

impl PartialEq<Rope<'_>> for Cow<'_, str> {
    fn eq(&self, other: &Rope<'_>) -> bool {
        other.eq(self.as_ref())
    }
}

impl PartialOrd for Rope<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rope<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bytes().cmp(other.bytes())
    }
}

impl Hash for Rope<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.chunks.iter() {
            state.write(chunk.as_bytes());
        }
        state.write_u8(0xff);
    }
}

// --- Conversions & Extensions ---

impl<'a> From<&'a [&'a str]> for Rope<'a> {
    fn from(slice: &'a [&'a str]) -> Self {
        Self::from_slice(slice)
    }
}

impl<'a> From<&'a str> for Rope<'a> {
    fn from(s: &'a str) -> Self {
        Self::from_chunk(s)
    }
}

impl<'a> From<Vec<&'a str>> for Rope<'a> {
    fn from(vec: Vec<&'a str>) -> Self {
        Self::from_vec(vec)
    }
}

impl<'a> From<Cow<'a, [&'a str]>> for Rope<'a> {
    fn from(chunks: Cow<'a, [&'a str]>) -> Self {
        Self { chunks }
    }
}

impl<'a> FromIterator<&'a str> for Rope<'a> {
    fn from_iter<T: IntoIterator<Item = &'a str>>(iter: T) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

impl<'a> Extend<&'a str> for Rope<'a> {
    fn extend<T: IntoIterator<Item = &'a str>>(&mut self, iter: T) {
        for s in iter {
            self.push_str(s);
        }
    }
}

// --- Integration: TruncateSubject ---

impl<'a> TruncateSubject<'a> for Rope<'a> {
    type Output = Rope<'a>;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        let mut state = truncate.new_state();
        let mut cutoff = None;
        let mut overflow_mark = "";

        for chunk in self.chunks.iter() {
            match state.assume(chunk) {
                EnsureTruncate::None => {}
                EnsureTruncate::At(idx, mark) => {
                    cutoff = Some(idx);
                    overflow_mark = mark;
                    break;
                }
            }
        }

        match cutoff {
            None => self,
            Some(idx) => {
                let mut out = self.slice(..idx);
                if !overflow_mark.is_empty() {
                    out.push_str(overflow_mark);
                }
                out
            }
        }
    }
}

// --- Integration: CString Conversion ---

impl<'a> TryToCString for Rope<'a> {
    fn try_to_cstring(&self) -> Result<CString, IntoCStringError> {
        let mut bytes = Vec::with_capacity(self.len());
        for chunk in self.chunks.iter() {
            bytes.extend_from_slice(chunk.as_bytes());
        }
        CString::new(bytes).map_err(IntoCStringError::from)
    }
}

impl<'a> TryIntoCString for Rope<'a> {
    fn try_into_cstring(self) -> Result<CString, IntoCStringError> {
        self.try_to_cstring()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty() {
        let r = Rope::empty();
        assert!(r.is_empty());
        assert_eq!(r.len(), 0);
        assert_eq!(r.as_str(), Some(""));
        assert_eq!(r.to_string(), "");
        assert_eq!(r, "");
    }

    #[test]
    fn test_from_slice_and_vec() {
        let parts = ["foo", "bar", "baz"];
        let r1 = Rope::from_slice(&parts);
        let r2 = Rope::from_vec(vec!["foo", "bar", "baz"]);

        assert_eq!(r1, r2);
        assert_eq!(r1, "foobarbaz");
        assert_eq!(r1.len(), 9);
        assert_eq!(r1.num_chunks(), 3);

        let chunk = Rope::from_chunk("single");
        assert_eq!(chunk, "single");
        assert_eq!(chunk.num_chunks(), 1);

        let stat = Rope::from_static("static");
        assert_eq!(stat, "static");
        assert_eq!(stat.num_chunks(), 1);
    }

    #[test]
    fn test_equality_across_chunk_splits() {
        let r1 = Rope::from_slice(&["hello ", "world"]);
        let r2 = Rope::from_slice(&["hel", "lo w", "orld"]);
        let r3 = Rope::from_slice(&["h", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d"]);

        assert_eq!(r1, r2);
        assert_eq!(r2, r3);
        assert_eq!(r1, "hello world");
        assert_eq!("hello world", r2);
        assert_eq!(r3, String::from("hello world"));
    }

    #[test]
    fn test_hash_consistency_across_splits() {
        use std::collections::hash_map::DefaultHasher;

        fn hash_val<T: Hash>(t: &T) -> u64 {
            let mut h = DefaultHasher::new();
            t.hash(&mut h);
            h.finish()
        }

        let r1 = Rope::from_slice(&["hello ", "world"]);
        let r2 = Rope::from_slice(&["hel", "lo w", "orld"]);
        assert_eq!(hash_val(&r1), hash_val(&r2));
    }

    #[test]
    fn test_sub_slicing_basic() {
        let rope = Rope::from_slice(&["hello ", "world!"]);

        // Whole
        assert_eq!(rope.slice(..), "hello world!");
        assert_eq!(rope.slice(0..12), "hello world!");

        // Sub-slice across chunk boundary
        assert_eq!(rope.slice(3..8), "lo wo");

        // Prefix
        assert_eq!(rope.slice(..5), "hello");

        // Suffix
        assert_eq!(rope.slice(6..), "world!");

        // Empty sub-slice
        assert_eq!(rope.slice(5..5), "");
    }

    #[test]
    fn test_sub_slicing_preserves_borrowed() {
        let parts = ["aaa", "bbb", "ccc", "ddd"];
        let rope = Rope::from_slice(&parts);

        // Aligns with chunk boundaries [1..3] => ["bbb", "ccc"]
        let sub = rope.slice(3..9);
        assert_eq!(sub, "bbbccc");
        assert!(matches!(sub.chunks, Cow::Borrowed(_)));
    }

    #[test]
    fn test_sub_slicing_boundary_checks() {
        let rope = Rope::from_slice(&["héllo ", "wörld"]);

        // Valid slices
        assert_eq!(rope.slice(0..3), "hé"); // 'é' is 2 bytes (offsets 1..3)
        assert_eq!(rope.slice(3..7), "llo ");

        // Out of bounds
        assert_eq!(rope.get(0..100), None);

        // Not a char boundary (byte 2 is inside 'é')
        assert_eq!(rope.get(0..2), None);
        assert_eq!(rope.get(2..5), None);
    }

    #[test]
    fn test_split_at() {
        let rope = Rope::from_slice(&["hello ", "world"]);
        let (left, right) = rope.split_at(6);
        assert_eq!(left, "hello ");
        assert_eq!(right, "world");
    }

    #[test]
    fn test_bytes_and_chars_iter() {
        let rope = Rope::from_slice(&["hél", "lo"]);

        let bytes: Vec<u8> = rope.bytes().collect();
        assert_eq!(bytes, "héllo".as_bytes());

        let rev_bytes: Vec<u8> = rope.bytes().rev().collect();
        let expected_rev: Vec<u8> = "héllo".bytes().rev().collect();
        assert_eq!(rev_bytes, expected_rev);

        let chars: Vec<char> = rope.chars().collect();
        assert_eq!(chars, vec!['h', 'é', 'l', 'l', 'o']);

        let rev_chars: Vec<char> = rope.chars().rev().collect();
        assert_eq!(rev_chars, vec!['o', 'l', 'l', 'é', 'h']);
    }

    #[test]
    fn test_char_indices() {
        let rope = Rope::from_slice(&["hél", "lo"]);
        let indices: Vec<(usize, char)> = rope.char_indices().collect();
        assert_eq!(
            indices,
            vec![(0, 'h'), (1, 'é'), (3, 'l'), (4, 'l'), (5, 'o')]
        );
    }

    #[test]
    fn test_lines_iteration() {
        let rope = Rope::from_slice(&["line 1\nli", "ne 2\r\nline 3\n"]);
        let lines: Vec<Rope> = rope.lines().collect();

        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "line 1");
        assert_eq!(lines[1], "line 2");
        assert_eq!(lines[2], "line 3");

        let empty = Rope::empty();
        assert_eq!(empty.lines().count(), 0);

        let single = Rope::from_chunk("single line");
        let single_lines: Vec<Rope> = single.lines().collect();
        assert_eq!(single_lines.len(), 1);
        assert_eq!(single_lines[0], "single line");
    }

    #[test]
    fn test_starts_and_ends_with() {
        let rope = Rope::from_slice(&["hello ", "cruel ", "world"]);

        assert!(rope.starts_with("hello"));
        assert!(rope.starts_with("hello cr"));
        assert!(!rope.starts_with("cruel"));

        assert!(rope.ends_with("world"));
        assert!(rope.ends_with("el world"));
        assert!(!rope.ends_with("cruel"));
    }

    #[test]
    fn test_find_and_rfind() {
        let rope = Rope::from_slice(&["ab_cde_", "cde_fg"]);

        assert_eq!(rope.find("cde"), Some(3));
        assert_eq!(rope.rfind("cde"), Some(7));
        assert_eq!(rope.find("e_c"), Some(5)); // spans chunk boundary
        assert_eq!(rope.find("xyz"), None);
    }

    #[test]
    fn test_contains_and_eq_ignore_ascii_case() {
        let rope = Rope::from_slice(&["Foo", "Bar"]);

        assert!(rope.contains("ooB"));
        assert!(rope.eq_ignore_ascii_case("foobar"));
        assert!(!rope.eq_ignore_ascii_case("foobaz"));
    }

    #[test]
    fn test_push_and_mutation() {
        let mut rope = Rope::from_slice(&["a", "b"]);
        rope.push_str("c");
        rope.push_rope(Rope::from_slice(&["d", "e"]));
        assert_eq!(rope, "abcde");
        assert_eq!(rope.num_chunks(), 5);

        // Compact removes empty chunks
        rope.chunks.to_mut().push("");
        assert_eq!(rope.num_chunks(), 6);
        rope.compact();
        assert_eq!(rope.num_chunks(), 5);

        rope.clear();
        assert!(rope.is_empty());
    }

    #[test]
    fn test_repeat() {
        let rope = Rope::from_slice(&["na", " "]);
        assert_eq!(rope.repeat(3), "na na na ");
        assert_eq!(rope.repeat(0), "");
    }

    #[test]
    fn test_formatting_and_debug() {
        let rope = Rope::from_slice(&["hello ", "world"]);
        assert_eq!(format!("{rope}"), "hello world");
        assert_eq!(format!("{rope:?}"), "\"hello world\"");
    }

    #[test]
    fn test_truncate_integration() {
        let rope = Rope::from_slice(&["hello ", "brave ", "world"]);
        let policy = Truncate::at(7); // "hello …"
        let truncated = rope.enforce(&policy);

        assert_eq!(truncated, "hello \u{2026}");
    }

    #[test]
    fn test_c_string_conversion() {
        let rope = Rope::from_slice(&["/etc/", "passwd"]);
        let cstr = rope.try_into_cstring().unwrap();
        assert_eq!(cstr.to_str().unwrap(), "/etc/passwd");

        let bad_rope = Rope::from_slice(&["bad\0", "apple"]);
        assert!(bad_rope.try_into_cstring().is_err());
    }

    #[test]
    fn test_rope_join() {
        let parts = ["usr", "local", "bin"];
        let rope = Rope::join(parts, "/");
        assert_eq!(rope, "usr/local/bin");
        assert_eq!(rope.num_chunks(), 5);

        let empty: [&str; 0] = [];
        let rope_empty = Rope::join(empty, "/");
        assert!(rope_empty.is_empty());
    }

    #[test]
    fn test_rope_len_in_and_weight() {
        use crate::unicode::{Byte, Char, Rune};

        let rope = Rope::from_slice(&["e\u{301}", "b"]);
        assert_eq!(*rope.len_in::<Rune>(), 2);
        assert_eq!(*rope.len_in::<Char>(), 3);
        assert_eq!(*rope.len_in::<Byte>(), 4);

        let w = rope.weight_in::<Rune>();
        assert_eq!(*w.bytes(), 4);
        assert_eq!(**w, 2);
    }

    #[test]
    fn test_c_string_from_fragments() {
        let rope = Rope::join(["/var", "log", "mirage.log"], "/");
        let cstr = rope.try_into_cstring().expect("valid path");
        assert_eq!(cstr.to_str().unwrap(), "/var/log/mirage.log");
    }
}
