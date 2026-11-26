//! Zero-copy composition and sub-slicing over borrowed chunks.
//!
//! [`Rope`] represents text as a contiguous sequence of string slices
//! (`&[&str]`); [`ByteRope`] is the same machinery over byte slices
//! (`&[&[u8]]`). Both allow constructing, inspecting, and sub-slicing values
//! composed from multiple disjoint slices without allocating an intermediate
//! `String`/`Vec<u8>` until explicitly requested.
//!
//! The two are one type, parameterized by chunk kind: [`Rope<'a, C>`] where `C`
//! is `str` (the default) or `[u8]`. Storage is [`Cow<'a, [&'a C]>`]: when
//! constructed from a borrowed slice of slices (`&[&str]` / `&[&[u8]]`), no
//! heap allocation occurs. Operations like [`Rope::slice`] preserve borrowed
//! sub-slices whenever the range aligns with existing chunk boundaries.
//!
//! The only behavioural difference between text and bytes is the *cut policy*:
//! a text rope refuses to cut inside a UTF-8 code point ([`Rope::get`] returns
//! `None`), while a byte rope can cut anywhere. That policy is the entirety of
//! the [`Chunk`] trait; everything else is shared.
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
//!
//! ```rust
//! use unicat::ByteRope;
//!
//! let rope = ByteRope::from_vec(vec![&b"\x7fELF"[..], &b"\x02\x01"[..]]);
//! assert_eq!(rope.len(), 6);
//!
//! // Bytes may be cut anywhere — no code-point boundaries to respect
//! assert_eq!(rope.slice(1..3).as_slice(), Some(&b"EL"[..]));
//! assert_eq!(rope.slice(3..5).to_vec(), b"F\x02");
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

// --- Chunk kinds ---

mod sealed {
    pub trait Sealed {}

    impl Sealed for str {}
    impl Sealed for [u8] {}
}

/// The chunk kinds a [`Rope`] can be built from: `str` for text, `[u8]` for
/// bytes.
///
/// This trait is sealed; it is implemented only for `str` and `[u8]`. It exists
/// so [`Rope`] can share its storage, slicing, and search machinery between the
/// two while keeping each kind's cut policy.
pub trait Chunk: sealed::Sealed + 'static {
    /// The chunk's bytes.
    fn as_bytes(&self) -> &[u8];

    /// Whether `rel` is a valid cut point within this chunk.
    ///
    /// For `str` this is a UTF-8 code point boundary check; for `[u8]` every
    /// position is a valid cut.
    fn is_cut(&self, rel: usize) -> bool;

    /// Sub-slices this chunk to `from..to`.
    ///
    /// ### Preconditions
    /// - `from <= to <= self.as_bytes().len()`
    /// - `from` and `to` are valid cut points (see [`Chunk::is_cut`]).
    fn sub(&self, from: usize, to: usize) -> &Self;

    /// The empty chunk of this kind.
    fn empty() -> &'static Self;
}

impl Chunk for str {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        str::as_bytes(self)
    }

    #[inline]
    fn is_cut(&self, rel: usize) -> bool {
        self.is_char_boundary(rel)
    }

    #[inline]
    fn sub(&self, from: usize, to: usize) -> &Self {
        &self[from..to]
    }

    #[inline]
    fn empty() -> &'static Self {
        ""
    }
}

impl Chunk for [u8] {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self
    }

    #[inline]
    fn is_cut(&self, _rel: usize) -> bool {
        true
    }

    #[inline]
    fn sub(&self, from: usize, to: usize) -> &Self {
        &self[from..to]
    }

    #[inline]
    fn empty() -> &'static Self {
        &[]
    }
}

/// A string or byte sequence represented as a sequence of borrowed chunks.
///
/// `C` selects the chunk kind: `str` (the default) for text, `[u8]` for raw
/// bytes ([`ByteRope`]). `Rope` supports standard inspection, search, and
/// iteration methods from [`str`] and [`String`], while providing zero-copy or
/// minimal-copy sub-slicing.
///
/// ```rust
/// use unicat::{ByteRope, Rope};
///
/// let text: Rope = Rope::from_slice(&["a", "b"]);
/// let bytes: ByteRope = ByteRope::from_vec(vec![&b"a"[..], &b"b"[..]]);
/// assert_eq!(text.chunks(), &["a", "b"]);
/// assert_eq!(bytes.chunks(), &[&b"a"[..], &b"b"[..]]);
/// ```
pub struct Rope<'a, C: ?Sized + Chunk = str> {
    chunks: Cow<'a, [&'a C]>,
}

impl<'a, C: ?Sized + Chunk> Clone for Rope<'a, C> {
    fn clone(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
        }
    }
}

impl<'a, C: ?Sized + Chunk> Default for Rope<'a, C> {
    fn default() -> Self {
        Self::new()
    }
}

/// A [`Rope`] over raw byte slices (`&[&[u8]]`).
///
/// Unlike [`Rope`], a byte rope can be sub-sliced at any byte offset: there are
/// no code point boundaries to respect. This makes it suitable for building
/// scatter/gather buffers from path, argument, and environment byte fragments
/// without materialising a contiguous `Vec<u8>` or a `CString`.
pub type ByteRope<'a> = Rope<'a, [u8]>;

impl<'a, C: ?Sized + Chunk> Rope<'a, C> {
    /// Borrows a slice of chunks without copying (private constructor).
    const fn from_borrowed(chunks: &'a [&'a C]) -> Self {
        Self {
            chunks: Cow::Borrowed(chunks),
        }
    }

    /// Takes ownership of a chunk vector (private constructor).
    fn from_owned(chunks: Vec<&'a C>) -> Self {
        Self {
            chunks: Cow::Owned(chunks),
        }
    }

    /// Creates an empty `Rope`.
    ///
    /// The chunk kind is normally inferred from the surrounding code.
    /// [`ByteRope`] pins it through the alias, so `ByteRope::new()` always
    /// resolves; a bare `Rope::new()` with nothing else constraining the kind
    /// needs a type annotation (`let rope: Rope = Rope::new();`).
    ///
    /// ```rust
    /// use unicat::{ByteRope, Rope};
    ///
    /// let rope: Rope = Rope::new();
    /// assert!(rope.is_empty());
    /// assert_eq!(rope.len(), 0);
    ///
    /// let bytes = ByteRope::new();
    /// assert!(bytes.is_empty());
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

    /// Creates a `Rope` borrowing an existing slice of chunks.
    ///
    /// No heap allocations occur, and the chunk kind is inferred from the
    /// slice.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let parts = ["a", "b", "c"];
    /// let rope = Rope::from_slice(&parts);
    /// assert_eq!(rope, "abc");
    /// ```
    #[inline]
    pub const fn from_slice(chunks: &'a [&'a C]) -> Self {
        Self {
            chunks: Cow::Borrowed(chunks),
        }
    }

    /// Creates a `Rope` owning a vector of chunks.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_vec(vec!["hello", " ", "world"]);
    /// assert_eq!(rope, "hello world");
    /// ```
    #[inline]
    pub fn from_vec(chunks: Vec<&'a C>) -> Self {
        Self {
            chunks: Cow::Owned(chunks),
        }
    }

    /// Creates a `Rope` from a single chunk.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_chunk("single");
    /// assert_eq!(rope, "single");
    /// ```
    pub fn from_chunk(chunk: &'a C) -> Self {
        if chunk.as_bytes().is_empty() {
            Self::empty()
        } else {
            Self::from_vec(vec![chunk])
        }
    }

    /// Composes an iterator of chunks with an interleaved delimiter into a
    /// `Rope`, without concatenating into an owned buffer.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let parts = ["usr", "local", "bin"];
    /// let path = Rope::join(parts, "/");
    /// assert_eq!(path, "usr/local/bin");
    /// assert_eq!(path.num_chunks(), 5);
    /// ```
    pub fn join<I>(items: I, delimiter: &'a C) -> Self
    where
        I: IntoIterator<Item = &'a C>,
    {
        let mut chunks = Vec::new();
        for item in items.into_iter().delimit(delimiter) {
            if !item.as_bytes().is_empty() {
                chunks.push(item);
            }
        }
        Self::from_owned(chunks)
    }

    /// Total length of the rope in bytes.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["héllo", " ", "world"]);
    /// assert_eq!(rope.len(), 12); // "héllo" is 6 bytes
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.as_bytes().len()).sum()
    }

    /// Returns `true` if the rope contains no bytes.
    ///
    /// ```rust
    /// use unicat::{ByteRope, Rope};
    ///
    /// assert!(ByteRope::empty().is_empty());
    /// assert!(Rope::from_slice(&["", ""]).is_empty());
    /// assert!(!Rope::from_slice(&["a"]).is_empty());
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chunks.iter().all(|c| c.as_bytes().is_empty())
    }

    /// Returns a slice of the underlying chunks.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["foo", "bar"]);
    /// assert_eq!(rope.chunks(), &["foo", "bar"]);
    /// ```
    #[inline]
    pub fn chunks(&self) -> &[&'a C] {
        &self.chunks
    }

    /// Returns the number of chunks composing the rope.
    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Unwraps the rope into its underlying `Vec<&'a C>` of chunks.
    pub fn into_chunks(self) -> Vec<&'a C> {
        self.chunks.into_owned()
    }

    /// If this rope can be represented as a single contiguous chunk without
    /// copying, returns `Some(&'a C)`.
    ///
    /// This is `Some` when the rope is empty or composed of exactly one
    /// non-empty chunk.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let single = Rope::from_slice(&["single"]);
    /// assert_eq!(single.as_chunk(), Some("single"));
    ///
    /// let multi = Rope::from_slice(&["multi", "ple"]);
    /// assert_eq!(multi.as_chunk(), None);
    /// ```
    pub fn as_chunk(&self) -> Option<&'a C> {
        let mut non_empty = self
            .chunks
            .iter()
            .copied()
            .filter(|c| !c.as_bytes().is_empty());
        match (non_empty.next(), non_empty.next()) {
            (None, None) => Some(C::empty()),
            (Some(first), None) => Some(first),
            _ => None,
        }
    }

    /// Returns the byte at the given index, if within bounds.
    #[inline]
    pub fn byte_at(&self, index: usize) -> Option<u8> {
        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let chunk_len = chunk.as_bytes().len();
            if index < offset + chunk_len {
                return Some(chunk.as_bytes()[index - offset]);
            }
            offset += chunk_len;
        }
        None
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
        self.chunks
            .iter()
            .flat_map(|c| c.as_bytes().iter().copied())
    }

    /// Returns a sub-rope over the given range, or `None` if the range is out
    /// of bounds or crosses a disallowed cut.
    ///
    /// For text, a cut may not fall inside a UTF-8 code point; for bytes every
    /// offset is a valid cut.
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
    pub fn get<R>(&self, range: R) -> Option<Self>
    where
        R: RangeBounds<usize>,
    {
        let total_len = self.len();
        let (start, end) = resolve_range(range, total_len)?;

        if start == end {
            return Some(Self::from_borrowed(&[]));
        }

        if start == 0 && end == total_len {
            return Some(self.clone());
        }

        let mut offset = 0;
        let mut start_chunk = None;
        let mut end_chunk = None;

        for (i, chunk) in self.chunks.iter().enumerate() {
            let chunk_len = chunk.as_bytes().len();
            let next_offset = offset + chunk_len;

            if start_chunk.is_none() && start < next_offset {
                let start_rel = start - offset;
                if !chunk.is_cut(start_rel) {
                    return None;
                }
                start_chunk = Some((i, start_rel));
            }

            if end_chunk.is_none() && end <= next_offset && end > offset {
                let end_rel = end - offset;
                if !chunk.is_cut(end_rel) {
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

        // Whole chunks that line up exactly can be borrowed in place.
        if sc_rel == 0
            && ec_rel == self.chunks[ec_idx].as_bytes().len()
            && let Cow::Borrowed(b) = self.chunks
        {
            return Some(Self {
                chunks: Cow::Borrowed(&b[sc_idx..=ec_idx]),
            });
        }

        let mut out = Vec::with_capacity(ec_idx - sc_idx + 1);
        if sc_idx == ec_idx {
            let chunk = self.chunks[sc_idx];
            out.push(chunk.sub(sc_rel, ec_rel));
        } else {
            let first = self.chunks[sc_idx];
            if sc_rel < first.as_bytes().len() {
                out.push(first.sub(sc_rel, first.as_bytes().len()));
            }
            out.extend_from_slice(&self.chunks[sc_idx + 1..ec_idx]);
            let last = self.chunks[ec_idx];
            if ec_rel > 0 {
                out.push(last.sub(0, ec_rel));
            }
        }
        Some(Self::from_owned(out))
    }

    /// Returns a sub-rope over the given range.
    ///
    /// # Panics
    /// Panics if the range is out of bounds or crosses a disallowed cut (for
    /// text, a position inside a UTF-8 code point).
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["alpha", "bravo", "charlie"]);
    /// assert_eq!(rope.slice(5..10), "bravo");
    /// assert_eq!(rope.slice(..5), "alpha");
    /// assert_eq!(rope.slice(10..), "charlie");
    /// ```
    pub fn slice<R>(&self, range: R) -> Self
    where
        R: RangeBounds<usize>,
    {
        self.get(range)
            .expect("byte index out of bounds or not a valid cut point")
    }

    /// Divides one rope into two at an index.
    ///
    /// The first will contain all bytes from `[0, mid)` (excluding the index
    /// byte itself) and the second will contain all bytes from `[mid, len)`.
    ///
    /// # Panics
    /// Panics if `mid` is not a valid cut (for text, not a UTF-8 code point
    /// boundary), or if it is beyond the end of the rope.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "world"]);
    /// let (left, right) = rope.split_at(6);
    /// assert_eq!(left, "hello ");
    /// assert_eq!(right, "world");
    /// ```
    pub fn split_at(&self, mid: usize) -> (Self, Self) {
        (self.slice(..mid), self.slice(mid..))
    }

    /// Appends a chunk to this rope.
    ///
    /// Transitions internal storage to an owned vector if currently borrowed.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let mut rope = Rope::from_slice(&["foo"]);
    /// rope.push("bar");
    /// assert_eq!(rope, "foobar");
    /// ```
    pub fn push(&mut self, chunk: &'a C) {
        if !chunk.as_bytes().is_empty() {
            self.chunks.to_mut().push(chunk);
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
    pub fn push_rope(&mut self, other: Rope<'a, C>) {
        for chunk in other.into_chunks() {
            self.push(chunk);
        }
    }

    /// Clears the rope, removing all chunks.
    pub fn clear(&mut self) {
        self.chunks.to_mut().clear();
    }

    /// Compresses the rope by removing empty chunks.
    pub fn compact(&mut self) {
        self.chunks.to_mut().retain(|c| !c.as_bytes().is_empty());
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
    pub fn repeat(&self, n: usize) -> Self {
        if n == 0 || self.is_empty() {
            return Self::from_borrowed(&[]);
        }
        if n == 1 {
            return self.clone();
        }
        let mut out = Vec::with_capacity(self.chunks.len() * n);
        for _ in 0..n {
            out.extend_from_slice(&self.chunks);
        }
        Self::from_owned(out)
    }

    /// Returns an iterator over the lines of the rope as sub-ropes.
    ///
    /// Lines are split on `\n` or `\r\n`; the terminators are stripped. For
    /// text this yields valid `&str` sub-ropes, for bytes it yields byte
    /// sub-ropes.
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
    pub fn lines(&self) -> Lines<'a, C> {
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
    pub fn starts_with(&self, pat: &C) -> bool {
        let pat = pat.as_bytes();
        if pat.is_empty() {
            return true;
        }
        self.matches_at(0, pat)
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
    pub fn ends_with(&self, pat: &C) -> bool {
        let pat = pat.as_bytes();
        match self.len().checked_sub(pat.len()) {
            Some(start) => self.matches_at(start, pat),
            None => false,
        }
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
    pub fn contains(&self, pat: &C) -> bool {
        self.find(pat).is_some()
    }

    /// Returns the byte index of the first match of the given pattern,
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
    pub fn find(&self, pat: &C) -> Option<usize> {
        let pat = pat.as_bytes();
        if pat.is_empty() {
            return Some(0);
        }
        if pat.len() > self.len() {
            return None;
        }
        if self.chunks.len() == 1 {
            return find_bytes(self.chunks[0].as_bytes(), pat);
        }

        let first_byte = pat[0];
        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let chunk_bytes = chunk.as_bytes();
            let mut chunk_pos = 0;
            while let Some(pos) = chunk_bytes[chunk_pos..]
                .iter()
                .position(|&b| b == first_byte)
            {
                let abs_idx = offset + chunk_pos + pos;
                if abs_idx + pat.len() > self.len() {
                    return None;
                }
                if self.is_cut(abs_idx) && self.matches_at(abs_idx, pat) {
                    return Some(abs_idx);
                }
                chunk_pos += pos + 1;
                if chunk_pos >= chunk_bytes.len() {
                    break;
                }
            }
            offset += chunk_bytes.len();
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
    pub fn rfind(&self, pat: &C) -> Option<usize> {
        let pat = pat.as_bytes();
        if pat.is_empty() {
            return Some(self.len());
        }
        if pat.len() > self.len() {
            return None;
        }
        if self.chunks.len() == 1 {
            return rfind_bytes(self.chunks[0].as_bytes(), pat);
        }

        let first_byte = pat[0];
        let max_start = self.len() - pat.len();

        (0..=max_start).rev().find(|&i| {
            self.byte_at(i) == Some(first_byte) && self.is_cut(i) && self.matches_at(i, pat)
        })
    }

    /// Returns `true` if `index` is a valid cut point in this rope.
    ///
    /// For text that means a UTF-8 code point boundary; for bytes, every index
    /// within `0..=len` is a valid cut.
    fn is_cut(&self, index: usize) -> bool {
        if index == 0 {
            return true;
        }
        let mut offset = 0;
        for chunk in self.chunks.iter() {
            let next = offset + chunk.as_bytes().len();
            if index < next {
                return chunk.is_cut(index - offset);
            }
            if index == next {
                return true;
            }
            offset = next;
        }
        false
    }

    /// Returns `true` if `pat` occurs at byte `index` (which must be in bounds
    /// for `pat`).
    fn matches_at(&self, index: usize, pat: &[u8]) -> bool {
        if index + pat.len() > self.len() {
            return false;
        }
        self.bytes()
            .skip(index)
            .take(pat.len())
            .eq(pat.iter().copied())
    }
}

impl<C: ?Sized + Chunk> Rope<'static, C> {
    /// Creates a `Rope` from a static chunk.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_static("constant");
    /// assert_eq!(rope, "constant");
    /// ```
    pub fn from_static(chunk: &'static C) -> Self {
        Self::from_chunk(chunk)
    }
}

// --- Text-specific API ---

impl<'a> Rope<'a> {
    /// Returns the rope as a single `&'a str` if it is empty or a single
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
    #[inline]
    pub fn as_str(&self) -> Option<&'a str> {
        self.as_chunk()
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
        self.is_cut(index)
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
    #[inline]
    pub fn push_str(&mut self, s: &'a str) {
        self.push(s);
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

// --- Byte-specific API ---

impl<'a> Rope<'a, [u8]> {
    /// Returns the rope as a single `&'a [u8]` if it is empty or a single
    /// non-empty chunk.
    ///
    /// ```rust
    /// use unicat::ByteRope;
    ///
    /// let single = ByteRope::from_vec(vec![&b"abc"[..]]);
    /// assert_eq!(single.as_slice(), Some(&b"abc"[..]));
    ///
    /// let multi = ByteRope::from_vec(vec![&b"ab"[..], &b"c"[..]]);
    /// assert_eq!(multi.as_slice(), None);
    /// ```
    #[inline]
    pub fn as_slice(&self) -> Option<&'a [u8]> {
        self.as_chunk()
    }

    /// Converts the rope into a [`Cow<'a, [u8]>`].
    ///
    /// If the rope consists of a single chunk (or is empty), this borrows with
    /// zero allocations.
    ///
    /// ```rust
    /// use std::borrow::Cow;
    /// use unicat::ByteRope;
    ///
    /// let single = ByteRope::from_vec(vec![&b"abc"[..]]);
    /// assert!(matches!(single.to_cow(), Cow::Borrowed(b"abc")));
    ///
    /// let multi = ByteRope::from_vec(vec![&b"ab"[..], &b"c"[..]]);
    /// assert!(matches!(multi.to_cow(), Cow::Owned(_)));
    /// ```
    pub fn to_cow(&self) -> Cow<'a, [u8]> {
        if let Some(slice) = self.as_slice() {
            Cow::Borrowed(slice)
        } else {
            Cow::Owned(self.to_vec())
        }
    }

    /// Allocates and returns a single contiguous [`Vec<u8>`] containing the
    /// entire rope content.
    ///
    /// ```rust
    /// use unicat::ByteRope;
    ///
    /// let rope = ByteRope::from_vec(vec![&b"foo"[..], &b"bar"[..]]);
    /// assert_eq!(rope.to_vec(), b"foobar");
    /// ```
    pub fn to_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len());
        for chunk in self.chunks.iter() {
            out.extend_from_slice(chunk);
        }
        out
    }

    /// Consumes the rope and returns a [`Vec<u8>`].
    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.to_vec()
    }
}

// --- Lines iterator ---

/// An iterator over the lines of a [`Rope`] as sub-ropes.
pub struct Lines<'a, C: ?Sized + Chunk = str> {
    rope: Rope<'a, C>,
    offset: usize,
}

impl<'a, C: ?Sized + Chunk> Iterator for Lines<'a, C> {
    type Item = Rope<'a, C>;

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

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(haystack.len());
    }
    if needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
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

/// Byte ropes have no `Display` impl (arbitrary bytes are not text); `Debug`
/// renders them as an escaped byte-string literal.
impl Debug for Rope<'_, [u8]> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "b\"")?;
        for byte in self.bytes() {
            for esc in std::ascii::escape_default(byte) {
                write!(f, "{}", esc as char)?;
            }
        }
        write!(f, "\"")
    }
}

// --- Equality & Comparisons ---

impl<C: ?Sized + Chunk> PartialEq for Rope<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.chunks.len() == 1 && other.chunks.len() == 1 {
            return self.chunks[0].as_bytes() == other.chunks[0].as_bytes();
        }
        self.bytes().eq(other.bytes())
    }
}

impl<C: ?Sized + Chunk> Eq for Rope<'_, C> {}

impl<C: ?Sized + Chunk> PartialOrd for Rope<'_, C> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<C: ?Sized + Chunk> Ord for Rope<'_, C> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bytes().cmp(other.bytes())
    }
}

impl<C: ?Sized + Chunk> Hash for Rope<'_, C> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.chunks.iter() {
            state.write(chunk.as_bytes());
        }
        state.write_u8(0xff);
    }
}

// --- Text equality ---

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

// --- Byte equality ---

impl PartialEq<&[u8]> for Rope<'_, [u8]> {
    fn eq(&self, other: &&[u8]) -> bool {
        self.eq(*other)
    }
}

impl PartialEq<[u8]> for Rope<'_, [u8]> {
    fn eq(&self, other: &[u8]) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.chunks.len() == 1 {
            return self.chunks[0] == other;
        }
        self.bytes().eq(other.iter().copied())
    }
}

impl PartialEq<Vec<u8>> for Rope<'_, [u8]> {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.eq(other.as_slice())
    }
}

impl PartialEq<Rope<'_, [u8]>> for &[u8] {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(*self)
    }
}

impl PartialEq<Rope<'_, [u8]>> for [u8] {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(self)
    }
}

impl PartialEq<Rope<'_, [u8]>> for Vec<u8> {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(self.as_slice())
    }
}

impl<const N: usize> PartialEq<&[u8; N]> for Rope<'_, [u8]> {
    fn eq(&self, other: &&[u8; N]) -> bool {
        self.eq(other.as_slice())
    }
}

impl<const N: usize> PartialEq<[u8; N]> for Rope<'_, [u8]> {
    fn eq(&self, other: &[u8; N]) -> bool {
        self.eq(other.as_slice())
    }
}

impl<const N: usize> PartialEq<Rope<'_, [u8]>> for &[u8; N] {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(self.as_slice())
    }
}

impl<const N: usize> PartialEq<Rope<'_, [u8]>> for [u8; N] {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(self.as_slice())
    }
}

impl PartialEq<Cow<'_, [u8]>> for Rope<'_, [u8]> {
    fn eq(&self, other: &Cow<'_, [u8]>) -> bool {
        self.eq(other.as_ref())
    }
}

impl PartialEq<Rope<'_, [u8]>> for Cow<'_, [u8]> {
    fn eq(&self, other: &Rope<'_, [u8]>) -> bool {
        other.eq(self.as_ref())
    }
}

// --- Conversions & Extensions ---

impl<'a, C: ?Sized + Chunk> From<&'a [&'a C]> for Rope<'a, C> {
    fn from(slice: &'a [&'a C]) -> Self {
        Self::from_borrowed(slice)
    }
}

impl<'a, C: ?Sized + Chunk> From<Vec<&'a C>> for Rope<'a, C> {
    fn from(vec: Vec<&'a C>) -> Self {
        Self::from_owned(vec)
    }
}

impl<'a, C: ?Sized + Chunk> From<Cow<'a, [&'a C]>> for Rope<'a, C> {
    fn from(chunks: Cow<'a, [&'a C]>) -> Self {
        Self { chunks }
    }
}

impl<'a> From<&'a str> for Rope<'a> {
    fn from(s: &'a str) -> Self {
        Self::from_chunk(s)
    }
}

impl<'a> From<&'a [u8]> for Rope<'a, [u8]> {
    fn from(bytes: &'a [u8]) -> Self {
        Self::from_chunk(bytes)
    }
}

impl<'a, C: ?Sized + Chunk> FromIterator<&'a C> for Rope<'a, C> {
    fn from_iter<T: IntoIterator<Item = &'a C>>(iter: T) -> Self {
        Self::from_owned(iter.into_iter().collect())
    }
}

impl<'a, C: ?Sized + Chunk> Extend<&'a C> for Rope<'a, C> {
    fn extend<T: IntoIterator<Item = &'a C>>(&mut self, iter: T) {
        for chunk in iter {
            self.push(chunk);
        }
    }
}

// --- Integration: TruncateSubject (text) ---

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

impl<'a> TryToCString for Rope<'a, [u8]> {
    fn try_to_cstring(&self) -> Result<CString, IntoCStringError> {
        let mut bytes = Vec::with_capacity(self.len());
        for chunk in self.chunks.iter() {
            bytes.extend_from_slice(chunk);
        }
        CString::new(bytes).map_err(IntoCStringError::from)
    }
}

impl<'a> TryIntoCString for Rope<'a, [u8]> {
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

        let empty: Rope = Rope::empty();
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
        assert!(!rope.ends_with("a much longer suffix than the rope"));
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

    // --- ByteRope ---

    #[test]
    fn test_byte_rope_basics() {
        let parts: [&[u8]; 3] = [b"foo", b"bar", b"baz"];
        let rope = ByteRope::from_slice(&parts);

        assert_eq!(rope, b"foobarbaz");
        assert_eq!(rope.len(), 9);
        assert_eq!(rope.num_chunks(), 3);
        assert_eq!(rope.as_slice(), None);
        assert_eq!(rope.to_vec(), b"foobarbaz");
        assert_eq!(rope.chunks(), &[&b"foo"[..], &b"bar"[..], &b"baz"[..]]);

        assert_eq!(ByteRope::new().as_slice(), Some(&b""[..]));
        assert!(ByteRope::new().is_empty());
    }

    #[test]
    fn test_byte_rope_slices_everywhere() {
        let parts: [&[u8]; 2] = [&b"h\xc3"[..], &b"\xa9llo"[..]];
        let rope = ByteRope::from_slice(&parts);

        // Byte 2 splits the 'é' sequence: text refuses, bytes allow.
        assert_eq!(rope.slice(0..2).as_slice(), Some(&b"h\xc3"[..]));
        assert_eq!(rope.slice(2..4).as_slice(), Some(&b"\xa9l"[..]));

        // Chunk-aligned slices stay borrowed
        let sub = rope.slice(0..2);
        assert!(matches!(sub.chunks, Cow::Borrowed(_)));

        // And multi-chunk slices gather pieces
        assert_eq!(rope.slice(1..4).to_vec(), b"\xc3\xa9l");

        // Bytes of the same content differ only at chunk boundaries
        let text = Rope::from_slice(&["h\u{e9}llo"]);
        assert_eq!(text.get(0..2), None);
        assert!(rope.get(0..2).is_some());
    }

    #[test]
    fn test_byte_rope_search_and_lines() {
        let parts: [&[u8]; 3] = [&b"ab_c"[..], &b"de_\x00"[..], &b"fg"[..]];
        let rope = ByteRope::from_slice(&parts);

        assert_eq!(rope.find(b"cde"), Some(3));
        assert_eq!(rope.find(b"e_\0"), Some(5));
        assert_eq!(rope.rfind(b"_"), Some(6));
        assert!(rope.contains(b"\0f"));
        assert!(rope.starts_with(b"ab_"));
        assert!(rope.ends_with(b"fg"));
        assert!(!rope.starts_with(b"zzz"));

        let lines = ByteRope::from_vec(vec![&b"one\r\n"[..], &b"two"[..]]);
        let collected: Vec<Vec<u8>> = lines.lines().map(|l| l.to_vec()).collect();
        assert_eq!(collected, vec![b"one".to_vec(), b"two".to_vec()]);
    }

    #[test]
    fn test_byte_rope_join_and_repeat() {
        let route = ByteRope::join([&b"usr"[..], &b"local"[..], &b"bin"[..]], b"/");
        assert_eq!(route.to_vec(), b"usr/local/bin");
        assert_eq!(route.num_chunks(), 5);

        let unit = ByteRope::from_vec(vec![&b"ab"[..], &b"\0\0"[..]]);
        assert_eq!(unit.repeat(2).to_vec(), b"ab\0\0ab\0\0");

        let mut built = ByteRope::from_vec(vec![&b"a"[..]]);
        built.push(b"b");
        built.push_rope(ByteRope::from_vec(vec![&b"c"[..], &b"d"[..]]));
        assert_eq!(built.to_vec(), b"abcd");
        built.compact();
        assert_eq!(built.num_chunks(), 4);
        built.clear();
        assert!(built.is_empty());
    }

    #[test]
    fn test_byte_rope_equality_hash_and_debug() {
        use std::collections::hash_map::DefaultHasher;

        fn hash_val<T: Hash>(t: &T) -> u64 {
            let mut h = DefaultHasher::new();
            t.hash(&mut h);
            h.finish()
        }

        let a = ByteRope::from_vec(vec![&b"hello "[..], &b"world"[..]]);
        let b = ByteRope::from_vec(vec![&b"hel"[..], &b"lo w"[..], &b"orld"[..]]);

        assert_eq!(a, b);
        assert_eq!(hash_val(&a), hash_val(&b));
        assert_eq!(a, b"hello world");
        assert_eq!(b"hello world", a);
        assert_eq!(a, b"hello world".to_vec());
        assert!(a < ByteRope::from_vec(vec![&b"hello world!"[..]]));

        assert_eq!(format!("{a:?}"), "b\"hello world\"");
        assert_eq!(
            format!("{:?}", ByteRope::from_vec(vec![&b"\x00\xff\n"[..]])),
            "b\"\\x00\\xff\\n\""
        );
    }

    #[test]
    fn test_byte_rope_cstring_conversion() {
        let rope = ByteRope::from_vec(vec![&b"/etc/"[..], &b"passwd"[..]]);
        let cstr = rope.try_into_cstring().unwrap();
        assert_eq!(cstr.to_str().unwrap(), "/etc/passwd");

        let bad = ByteRope::from_vec(vec![&b"bad\0"[..], &b"apple"[..]]);
        assert!(bad.try_to_cstring().is_err());
        assert!(bad.try_into_cstring().is_err());
    }

    #[test]
    fn test_byte_rope_borrow_preservation() {
        let parts: [&[u8]; 4] = [b"aaa", b"bbb", b"ccc", b"ddd"];
        let rope = ByteRope::from_slice(&parts);

        let sub = rope.slice(3..9);
        assert_eq!(sub.to_vec(), b"bbbccc");
        assert!(matches!(sub.chunks, Cow::Borrowed(_)));

        // Owned storage gathers instead of borrowing
        let owned = rope.repeat(2);
        assert!(matches!(owned.chunks, Cow::Owned(_)));
        assert_eq!(owned.slice(3..9).to_vec(), b"bbbccc");
    }
}
