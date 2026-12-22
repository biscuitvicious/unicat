//! Zero-copy composition and sub-slicing over borrowed chunks.
//!
//! This module provides two complementary types parameterized by chunk kind
//! (`C = str` by default, or `C = [u8]` for raw bytes):
//!
//! - [`Rope<'a, C>`] (and [`ByteRope<'a>`]): a lightweight, [`Copy`], pure read-only view over
//!   borrowed chunks. Construction from a slice, single chunk, or pair, as well as arbitrary
//!   sub-slicing ([`Rope::slice`], [`Rope::get`], [`Rope::split_at`]) and line iteration
//!   ([`Rope::lines`]), never allocate on the heap — even when a cut falls inside a chunk.
//! - [`RopeVec<'a, C>`] (and [`ByteRopeVec<'a>`]): an editable `Vec`-backed chunk list (`Vec<&'a
//!   C>`) for dynamically assembling borrowed chunks ([`RopeVec::push`], [`RopeVec::join`],
//!   [`FromIterator`], [`Extend`], [`Rope::repeat`]). It still borrows the underlying chunk
//!   contents without copying them into a contiguous `String` or `Vec<u8>`.
//!
//! Read-only APIs can accept `impl Into<Rope<'a, C>>` (or
//! `impl Into<ByteRope<'a>>`) to seamlessly take a [`Rope`], `&RopeVec`,
//! `&[&C]`, `&[&C; N]`, or single chunk without ceremony.
//!
//! The only behavioural difference between text and bytes is the *cut policy*:
//! a text rope refuses to cut inside a UTF-8 code point ([`Rope::get`] returns
//! `None`), while a byte rope can cut anywhere. That policy is the entirety of
//! the [`Chunk`] trait; everything else is shared.
//!
//! ```rust
//! use unicat::{Rope, RopeVec};
//!
//! // Pure zero-allocation view
//! let rope = Rope::from_slice(&["hello ", "world!"]);
//! assert_eq!(rope.len(), 12);
//! assert_eq!(rope, "hello world!");
//!
//! // Sub-slicing across chunk boundaries stays zero-allocation and Copy
//! let sub = rope.slice(3..8);
//! assert_eq!(sub, "lo wo");
//!
//! // Display and formatting without intermediate allocation
//! assert_eq!(format!("{rope}"), "hello world!");
//!
//! // Dynamic assembly of borrowed chunks
//! let mut built = RopeVec::from_slice(&["hello"]);
//! built.push_str(" ");
//! built.push_str("world!");
//! assert_eq!(built, rope);
//! ```
//!
//! ```rust
//! use unicat::ByteRope;
//!
//! let parts: [&[u8]; 2] = [b"\x7fELF", b"\x02\x01"];
//! let rope = ByteRope::from_slice(&parts);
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
    iter::FusedIterator,
    marker::PhantomData,
    ops::{Bound, Deref, RangeBounds},
    ptr::NonNull,
    slice,
};

use crate::{
    Delimit,
    ffi::{InteriorNulError, TryIntoCString, TryToCRope, TryToCString},
    trunc::{EnsureTruncate, Truncate, TruncateSubject},
    unicode::{Byte, Length, Unit, Weight},
};

// --- Chunk kinds ---

mod sealed {
    pub trait Sealed {}

    impl Sealed for str {}
    impl Sealed for [u8] {}
}

/// The chunk kinds a [`Rope`] or [`RopeVec`] can be built from: `str` for text,
/// `[u8]` for bytes.
///
/// This trait is sealed; it is implemented only for `str` and `[u8]`. It exists
/// so [`Rope`] and [`RopeVec`] can share their storage, slicing, and search
/// machinery between the two while keeping each kind's cut policy.
pub trait Chunk: sealed::Sealed + 'static {
    /// The chunk's bytes.
    fn as_bytes(&self) -> &[u8];

    /// The chunk's length in bytes.
    #[inline]
    fn len(&self) -> usize {
        self.as_bytes().len()
    }

    /// Returns `true` if the chunk contains no bytes.
    #[inline]
    fn is_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }

    /// Whether `rel` is a valid cut point within this chunk.
    ///
    /// For `str` this is a UTF-8 code point boundary check; for `[u8]` every
    /// position is a valid cut.
    fn is_cut(&self, rel: usize) -> bool;

    /// Sub-slices this chunk to `from..to`.
    ///
    /// ### Preconditions
    /// - `from <= to <= self.len()`
    /// - `from` and `to` are valid cut points (see [`Chunk::is_cut`]).
    fn sub(&self, from: usize, to: usize) -> &Self;

    /// The empty chunk of this kind.
    fn empty() -> &'static Self;

    /// A single NUL byte chunk of this kind (`"\0"` or `b"\0"`).
    fn nul() -> &'static Self;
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

    #[inline]
    fn nul() -> &'static Self {
        "\0"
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

    #[inline]
    fn nul() -> &'static Self {
        b"\0"
    }
}

/// Compact replacement for `&'a [&'a C]` that stores an internal trailing-NUL
/// flag in the MSB of the slice length, keeping [`Rope`] at 3 fat pointers (48
/// bytes on 64-bit).
///
/// Soundness: any valid Rust slice of `&C` fat pointers occupies at most
/// `isize::MAX` bytes, so `slice.len() <= isize::MAX / size_of::<&C>()`, which
/// guarantees the MSB of `len` is always zero.
struct MidSlice<'a, C: ?Sized + Chunk> {
    ptr: *const &'a C,
    len_and_nul: usize,
    _marker: PhantomData<&'a [&'a C]>,
}

// Match the Send/Sync bounds of `&'a [&'a C]`.
unsafe impl<C: ?Sized + Chunk + Sync> Send for MidSlice<'_, C> {}
unsafe impl<C: ?Sized + Chunk + Sync> Sync for MidSlice<'_, C> {}

impl<C: ?Sized + Chunk> Copy for MidSlice<'_, C> {}

impl<C: ?Sized + Chunk> Clone for MidSlice<'_, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, C: ?Sized + Chunk> MidSlice<'a, C> {
    const NUL_BIT: usize = 1usize << (usize::BITS - 1);
    const LEN_MASK: usize = !Self::NUL_BIT;

    const EMPTY: Self = Self {
        ptr: NonNull::dangling().as_ptr(),
        len_and_nul: 0,
        _marker: PhantomData,
    };

    #[inline]
    const fn from_slice(slice: &'a [&'a C]) -> Self {
        debug_assert!(slice.len() & Self::NUL_BIT == 0);
        Self {
            ptr: slice.as_ptr(),
            len_and_nul: slice.len(),
            _marker: PhantomData,
        }
    }

    #[inline]
    const fn len(self) -> usize {
        self.len_and_nul & Self::LEN_MASK
    }

    #[inline]
    const fn has_nul(self) -> bool {
        (self.len_and_nul & Self::NUL_BIT) != 0
    }

    #[inline]
    const fn with_nul(self, nul: bool) -> Self {
        let len_and_nul = if nul {
            self.len_and_nul | Self::NUL_BIT
        } else {
            self.len_and_nul & Self::LEN_MASK
        };
        Self {
            ptr: self.ptr,
            len_and_nul,
            _marker: PhantomData,
        }
    }

    #[inline]
    const fn as_slice(self) -> &'a [&'a C] {
        // SAFETY: `ptr` comes from either a valid `&'a [&'a C]` or
        // `NonNull::dangling()` (with len == 0), and `len()` strips the MSB
        // flag to recover the original slice length. Lifetime and covariance
        // are tied to `'a` via `_marker`.
        unsafe { slice::from_raw_parts(self.ptr, self.len()) }
    }
}

// ============================================================================
// Rope: pure read-only, Copy, zero-allocation view
// ============================================================================

/// A pure read-only, [`Copy`], zero-allocation view over a sequence of borrowed
/// chunks.
///
/// `C` selects the chunk kind: `str` (the default) for text, `[u8]` for raw
/// bytes ([`ByteRope`]). Internally a `Rope` holds an optional leading chunk,
/// a borrowed slice of middle chunks, and an optional trailing chunk, so every
/// sub-slice (`get`, `slice`, `split_at`, `lines`), single-chunk view, and
/// two-chunk view is allocation-free.
///
/// For dynamically assembling a growable list of borrowed chunks, see
/// [`RopeVec`].
///
/// ```rust
/// use unicat::{ByteRope, Rope};
///
/// let text: Rope = Rope::from_slice(&["a", "b"]);
/// let parts: [&[u8]; 2] = [b"a", b"b"];
/// let bytes: ByteRope = ByteRope::from_slice(&parts);
/// assert_eq!(text.chunks().collect::<Vec<_>>(), vec!["a", "b"]);
/// assert_eq!(
///     bytes.chunks().collect::<Vec<_>>(),
///     vec![&b"a"[..], &b"b"[..]]
/// );
/// ```
pub struct Rope<'a, C: ?Sized + Chunk = str> {
    // Invariant: `head` and `tail`, when `Some`, are always non-empty.
    head: Option<&'a C>,
    mid: MidSlice<'a, C>,
    tail: Option<&'a C>,
}

impl<'a, C: ?Sized + Chunk> Copy for Rope<'a, C> {}

impl<'a, C: ?Sized + Chunk> Clone for Rope<'a, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, C: ?Sized + Chunk> Default for Rope<'a, C> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// A read-only [`Rope`] over raw byte slices (`&[u8]`).
///
/// Unlike text [`Rope`], a byte rope can be sub-sliced at any byte offset:
/// there are no code point boundaries to respect. This makes it suitable for
/// passing scatter/gather buffers built from path, argument, and environment
/// byte fragments without materialising a contiguous `Vec<u8>` or `CString`.
pub type ByteRope<'a> = Rope<'a, [u8]>;

/// An iterator over the chunks of a [`Rope`].
///
/// Yields `head` (if present), then each chunk in `mid`, then `tail` (if
/// present). Supports forward and reverse iteration as well as exact length.
pub struct Chunks<'a, C: ?Sized + Chunk = str> {
    head: Option<&'a C>,
    mid: &'a [&'a C],
    tail: Option<&'a C>,
    nul: bool,
}

impl<'a, C: ?Sized + Chunk> Copy for Chunks<'a, C> {}

impl<'a, C: ?Sized + Chunk> Clone for Chunks<'a, C> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: ?Sized + Chunk + Debug> Debug for Chunks<'_, C> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(*self).finish()
    }
}

impl<'a, C: ?Sized + Chunk> Iterator for Chunks<'a, C> {
    type Item = &'a C;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(h) = self.head.take() {
            return Some(h);
        }
        if let Some((&first, rest)) = self.mid.split_first() {
            self.mid = rest;
            return Some(first);
        }
        if let Some(t) = self.tail.take() {
            return Some(t);
        }
        if self.nul {
            self.nul = false;
            return Some(C::nul());
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.head.is_some() as usize
            + self.mid.len()
            + self.tail.is_some() as usize
            + self.nul as usize;
        (len, Some(len))
    }
}

impl<'a, C: ?Sized + Chunk> DoubleEndedIterator for Chunks<'a, C> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.nul {
            self.nul = false;
            return Some(C::nul());
        }
        if let Some(t) = self.tail.take() {
            return Some(t);
        }
        if let Some((&last, rest)) = self.mid.split_last() {
            self.mid = rest;
            return Some(last);
        }
        self.head.take()
    }
}

impl<C: ?Sized + Chunk> ExactSizeIterator for Chunks<'_, C> {}
impl<C: ?Sized + Chunk> FusedIterator for Chunks<'_, C> {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkLoc {
    Head,
    Mid(usize),
    Tail,
}

impl<'a, C: ?Sized + Chunk> Rope<'a, C> {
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
            head: None,
            mid: MidSlice::EMPTY,
            tail: None,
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
            head: None,
            mid: MidSlice::from_slice(chunks),
            tail: None,
        }
    }

    /// Creates a `Rope` from a single chunk without heap allocation.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_chunk("single");
    /// assert_eq!(rope, "single");
    /// assert_eq!(rope.num_chunks(), 1);
    /// ```
    #[inline]
    pub fn from_chunk(chunk: &'a C) -> Self {
        if chunk.is_empty() {
            Self::empty()
        } else {
            Self {
                head: Some(chunk),
                mid: MidSlice::EMPTY,
                tail: None,
            }
        }
    }

    /// Creates a `Rope` from two chunks without heap allocation.
    ///
    /// Empty chunks are omitted.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_pair("hello ", "world");
    /// assert_eq!(rope, "hello world");
    /// assert_eq!(rope.num_chunks(), 2);
    /// ```
    #[inline]
    pub fn from_pair(first: &'a C, second: &'a C) -> Self {
        match (first.is_empty(), second.is_empty()) {
            (true, true) => Self::empty(),
            (true, false) => Self::from_chunk(second),
            (false, true) => Self::from_chunk(first),
            (false, false) => Self {
                head: Some(first),
                mid: MidSlice::EMPTY,
                tail: Some(second),
            },
        }
    }

    #[inline]
    pub(crate) const fn has_nul(&self) -> bool {
        self.mid.has_nul()
    }

    #[inline]
    pub(crate) const fn with_nul(self) -> Self {
        Self {
            head: self.head,
            mid: self.mid.with_nul(true),
            tail: self.tail,
        }
    }

    #[inline]
    pub(crate) const fn without_nul(self) -> Self {
        Self {
            head: self.head,
            mid: self.mid.with_nul(false),
            tail: self.tail,
        }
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
        self.chunks().map(Chunk::len).sum()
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
        !self.has_nul()
            && self.head.is_none()
            && self.tail.is_none()
            && self.mid.as_slice().iter().all(|c| c.is_empty())
    }

    /// Returns an iterator over the underlying chunks.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["foo", "bar"]);
    /// let chunks: Vec<&str> = rope.chunks().collect();
    /// assert_eq!(chunks, vec!["foo", "bar"]);
    /// ```
    #[inline]
    pub const fn chunks(&self) -> Chunks<'a, C> {
        Chunks {
            head: self.head,
            mid: self.mid.as_slice(),
            tail: self.tail,
            nul: self.has_nul(),
        }
    }

    /// Returns the number of chunks composing the rope.
    #[inline]
    pub const fn num_chunks(&self) -> usize {
        self.head.is_some() as usize
            + self.mid.len()
            + self.tail.is_some() as usize
            + self.has_nul() as usize
    }

    /// If this rope directly borrows a contiguous slice of chunks with no
    /// trimmed head or tail, returns that slice.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let parts = ["aaa", "bbb", "ccc"];
    /// let rope = Rope::from_slice(&parts);
    /// assert_eq!(rope.as_chunk_slice(), Some(&parts[..]));
    /// assert_eq!(rope.slice(3..6).as_chunk_slice(), Some(&parts[1..2]));
    /// assert_eq!(rope.slice(1..5).as_chunk_slice(), None);
    /// ```
    #[inline]
    pub const fn as_chunk_slice(&self) -> Option<&'a [&'a C]> {
        if !self.has_nul() && self.head.is_none() && self.tail.is_none() {
            Some(self.mid.as_slice())
        } else {
            None
        }
    }

    /// Returns the single chunk if the rope has structurally one slot (O(1)).
    #[inline]
    fn single_chunk(&self) -> Option<&'a C> {
        match (self.head, self.mid.as_slice(), self.tail, self.has_nul()) {
            (Some(c), &[], None, false)
            | (None, &[c], None, false)
            | (None, &[], Some(c), false) => Some(c),
            (None, &[], None, true) => Some(C::nul()),
            _ => None,
        }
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
        let mut non_empty = self.chunks().filter(|c| !c.is_empty());
        match (non_empty.next(), non_empty.next()) {
            (None, None) => Some(C::empty()),
            (Some(first), None) => Some(first),
            _ => None,
        }
    }

    /// Materialises this view's chunks into an editable [`RopeVec`].
    ///
    /// Copies only the chunk pointers into a `Vec`; the chunk bytes themselves
    /// remain borrowed.
    pub fn to_rope_vec(&self) -> RopeVec<'a, C> {
        RopeVec::from_vec(self.chunks().collect())
    }

    /// Returns the byte at the given index, if within bounds.
    #[inline]
    pub fn byte_at(&self, index: usize) -> Option<u8> {
        let mut offset = 0;
        for chunk in self.chunks() {
            let chunk_len = chunk.len();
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
    pub fn bytes(&self) -> impl DoubleEndedIterator<Item = u8> + use<'a, C> {
        self.chunks().flat_map(|c| c.as_bytes().iter().copied())
    }

    /// Returns a sub-rope over the given range, or `None` if the range is out
    /// of bounds or crosses a disallowed cut.
    ///
    /// For text, a cut may not fall inside a UTF-8 code point; for bytes every
    /// offset is a valid cut.
    ///
    /// This operation never allocates on the heap.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hello ", "beautiful ", "world!"]);
    /// assert_eq!(rope.get(6..15), Some(Rope::from_chunk("beautiful")));
    /// assert_eq!(rope.get(0..5), Some(Rope::from_chunk("hello")));
    /// assert_eq!(rope.get(100..200), None);
    /// ```
    pub fn get<R>(&self, range: R) -> Option<Self>
    where
        R: RangeBounds<usize>,
    {
        let total_len = self.len();
        let (start, end) = resolve_range(range, total_len)?;

        if start == end {
            return self.is_cut(start).then(Self::empty);
        }

        if start == 0 && end == total_len {
            return Some(*self);
        }

        if self.has_nul() {
            let body_len = total_len - 1;
            if start == body_len && end == total_len {
                return Some(Self::from_chunk(C::nul()));
            }
            let body = self.without_nul();
            return if end <= body_len {
                body.get(start..end)
            } else {
                body.get(start..body_len).map(Self::with_nul)
            };
        }

        let mid = self.mid.as_slice();
        let mut offset = 0;
        let mut start_pos: Option<(ChunkLoc, usize, &'a C)> = None;
        let mut end_pos: Option<(ChunkLoc, usize, &'a C)> = None;

        let mut visit = |loc: ChunkLoc, chunk: &'a C| -> Option<bool> {
            let chunk_len = chunk.len();
            let next_offset = offset + chunk_len;

            if start_pos.is_none() && start < next_offset {
                let start_rel = start - offset;
                if !chunk.is_cut(start_rel) {
                    return None;
                }
                start_pos = Some((loc, start_rel, chunk));
            }

            if end_pos.is_none() && end <= next_offset && end > offset {
                let end_rel = end - offset;
                if !chunk.is_cut(end_rel) {
                    return None;
                }
                end_pos = Some((loc, end_rel, chunk));
            }

            offset = next_offset;
            Some(start_pos.is_some() && end_pos.is_some())
        };

        let mut done = false;
        if let Some(h) = self.head {
            done = visit(ChunkLoc::Head, h)?;
        }
        if !done {
            for (i, &chunk) in mid.iter().enumerate() {
                if visit(ChunkLoc::Mid(i), chunk)? {
                    done = true;
                    break;
                }
            }
        }
        if !done && let Some(t) = self.tail {
            visit(ChunkLoc::Tail, t)?;
        }

        let (s_loc, s_rel, s_chunk) = start_pos?;
        let (e_loc, e_rel, e_chunk) = end_pos?;

        if s_loc == e_loc {
            if let ChunkLoc::Mid(i) = s_loc
                && s_rel == 0
                && e_rel == s_chunk.len()
            {
                return Some(Self::from_slice(&mid[i..=i]));
            }
            return Some(Self::from_chunk(s_chunk.sub(s_rel, e_rel)));
        }

        let out = match (s_loc, e_loc) {
            (ChunkLoc::Head, ChunkLoc::Tail) => Self {
                head: Some(s_chunk.sub(s_rel, s_chunk.len())),
                mid: MidSlice::from_slice(mid),
                tail: Some(e_chunk.sub(0, e_rel)),
            },
            (ChunkLoc::Head, ChunkLoc::Mid(ei)) => {
                let head = Some(s_chunk.sub(s_rel, s_chunk.len()));
                if e_rel == e_chunk.len() {
                    Self {
                        head,
                        mid: MidSlice::from_slice(&mid[..=ei]),
                        tail: None,
                    }
                } else {
                    Self {
                        head,
                        mid: MidSlice::from_slice(&mid[..ei]),
                        tail: Some(e_chunk.sub(0, e_rel)),
                    }
                }
            }
            (ChunkLoc::Mid(si), ChunkLoc::Tail) => {
                let tail = Some(e_chunk.sub(0, e_rel));
                if s_rel == 0 {
                    Self {
                        head: None,
                        mid: MidSlice::from_slice(&mid[si..]),
                        tail,
                    }
                } else {
                    Self {
                        head: Some(s_chunk.sub(s_rel, s_chunk.len())),
                        mid: MidSlice::from_slice(&mid[si + 1..]),
                        tail,
                    }
                }
            }
            (ChunkLoc::Mid(si), ChunkLoc::Mid(ei)) => {
                let (head, mid_start) = if s_rel == 0 {
                    (None, si)
                } else {
                    (Some(s_chunk.sub(s_rel, s_chunk.len())), si + 1)
                };
                let (mid_end, tail) = if e_rel == e_chunk.len() {
                    (ei + 1, None)
                } else {
                    (ei, Some(e_chunk.sub(0, e_rel)))
                };
                Self {
                    head,
                    mid: MidSlice::from_slice(&mid[mid_start..mid_end]),
                    tail,
                }
            }
            _ => unreachable!("start_pos always precedes end_pos when start < end"),
        };

        Some(out)
    }

    /// Returns a sub-rope over the given range without allocating.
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

    /// Divides one rope into two at an index without allocating.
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

    /// Returns a [`RopeVec`] with `self` repeated `n` times.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["a", "b"]);
    /// let repeated = rope.repeat(3);
    /// assert_eq!(repeated, "ababab");
    /// ```
    pub fn repeat(&self, n: usize) -> RopeVec<'a, C> {
        if n == 0 || self.is_empty() {
            return RopeVec::new();
        }
        let mut out = Vec::with_capacity(self.num_chunks() * n);
        for _ in 0..n {
            out.extend(self.chunks());
        }
        RopeVec::from_vec(out)
    }

    /// Returns an iterator over the lines of the rope as zero-allocation
    /// sub-ropes.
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
            rope: *self,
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
        let total_len = self.len();
        if pat.len() > total_len {
            return None;
        }
        if let Some(single) = self.single_chunk() {
            return find_bytes(single.as_bytes(), pat);
        }

        let first_byte = pat[0];
        let mut offset = 0;
        for chunk in self.chunks() {
            let chunk_bytes = chunk.as_bytes();
            let mut chunk_pos = 0;
            while let Some(pos) = chunk_bytes[chunk_pos..]
                .iter()
                .position(|&b| b == first_byte)
            {
                let abs_idx = offset + chunk_pos + pos;
                if abs_idx + pat.len() > total_len {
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
        let total_len = self.len();
        if pat.is_empty() {
            return Some(total_len);
        }
        if pat.len() > total_len {
            return None;
        }
        if let Some(single) = self.single_chunk() {
            return rfind_bytes(single.as_bytes(), pat);
        }

        let first_byte = pat[0];
        let max_start = total_len - pat.len();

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
        for chunk in self.chunks() {
            let next = offset + chunk.len();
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

    /// Returns `true` if `pat` occurs at byte `index`.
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
    /// Creates a `Rope` from a static chunk without allocating.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_static("constant");
    /// assert_eq!(rope, "constant");
    /// ```
    #[inline]
    pub fn from_static(chunk: &'static C) -> Self {
        Self::from_chunk(chunk)
    }
}

// --- Text-specific API for Rope ---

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
                    .chunks()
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
    /// Supports forward and reverse iteration.
    ///
    /// ```rust
    /// use unicat::Rope;
    ///
    /// let rope = Rope::from_slice(&["hél", "lo"]);
    /// let chars: Vec<char> = rope.chars().collect();
    /// assert_eq!(chars, vec!['h', 'é', 'l', 'l', 'o']);
    /// ```
    pub fn chars(&self) -> impl DoubleEndedIterator<Item = char> + use<'a> {
        self.chunks().flat_map(|c| c.chars())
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
    pub fn char_indices(&self) -> impl Iterator<Item = (usize, char)> + use<'a> {
        let mut offset = 0;
        self.chunks().flat_map(move |c| {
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
        for chunk in self.chunks() {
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

// --- Byte-specific API for Rope ---

impl<'a> Rope<'a, [u8]> {
    /// Returns the rope as a single `&'a [u8]` if it is empty or a single
    /// non-empty chunk.
    ///
    /// ```rust
    /// use unicat::ByteRope;
    ///
    /// let single = ByteRope::from_chunk(b"abc");
    /// assert_eq!(single.as_slice(), Some(&b"abc"[..]));
    ///
    /// let multi = ByteRope::from_pair(b"ab", b"c");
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
    /// let single = ByteRope::from_chunk(b"abc");
    /// assert!(matches!(single.to_cow(), Cow::Borrowed(b"abc")));
    ///
    /// let multi = ByteRope::from_pair(b"ab", b"c");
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
    /// let rope = ByteRope::from_pair(b"foo", b"bar");
    /// assert_eq!(rope.to_vec(), b"foobar");
    /// ```
    pub fn to_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len());
        for chunk in self.chunks() {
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

// ============================================================================
// RopeVec: editable Vec-backed chunk list over borrowed chunks
// ============================================================================

/// A dynamically assembled, editable list of borrowed chunks (`Vec<&'a C>`).
///
/// Unlike `String` or `Vec<u8>`, a `RopeVec` never copies the chunk contents
/// themselves — it owns only the `Vec` of chunk references. Borrow it as a
/// zero-allocation [`Rope`] via [`RopeVec::as_rope`] or `&rope_vec` wherever
/// `impl Into<Rope<'_, C>>` is accepted.
///
/// ```rust
/// use unicat::RopeVec;
///
/// let mut path = RopeVec::join(["usr", "local", "bin"], "/");
/// path.push_str("/mirage");
/// assert_eq!(path, "usr/local/bin/mirage");
/// assert_eq!(path.as_rope().slice(4..9), "local");
/// ```
pub struct RopeVec<'a, C: ?Sized + Chunk = str> {
    chunks: Vec<&'a C>,
}

impl<'a, C: ?Sized + Chunk> Clone for RopeVec<'a, C> {
    fn clone(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
        }
    }
}

impl<'a, C: ?Sized + Chunk> Default for RopeVec<'a, C> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// An editable [`RopeVec`] over raw byte slices (`Vec<&'a [u8]>`).
pub type ByteRopeVec<'a> = RopeVec<'a, [u8]>;

impl<'a, C: ?Sized + Chunk> RopeVec<'a, C> {
    /// Creates an empty `RopeVec` without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    /// Creates an empty `RopeVec` (synonym for [`RopeVec::new`]).
    #[inline]
    pub const fn empty() -> Self {
        Self::new()
    }

    /// Creates an empty `RopeVec` with space reserved for at least `capacity`
    /// chunk references.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(capacity),
        }
    }

    /// Creates a `RopeVec` taking ownership of an existing `Vec` of chunks.
    ///
    /// ```rust
    /// use unicat::RopeVec;
    ///
    /// let rope = RopeVec::from_vec(vec!["hello", " ", "world"]);
    /// assert_eq!(rope, "hello world");
    /// ```
    #[inline]
    pub fn from_vec(chunks: Vec<&'a C>) -> Self {
        Self { chunks }
    }

    /// Creates a `RopeVec` by copying the chunk pointers from a slice.
    #[inline]
    pub fn from_slice(chunks: &[&'a C]) -> Self {
        Self {
            chunks: chunks.to_vec(),
        }
    }

    /// Creates a `RopeVec` from a single chunk.
    #[inline]
    pub fn from_chunk(chunk: &'a C) -> Self {
        if chunk.is_empty() {
            Self::new()
        } else {
            Self::from_vec(vec![chunk])
        }
    }

    /// Creates a `RopeVec` from two chunks, omitting empty ones.
    #[inline]
    pub fn from_pair(first: &'a C, second: &'a C) -> Self {
        let mut out = Self::with_capacity(2);
        out.push(first);
        out.push(second);
        out
    }

    /// Materialises a [`Rope`] view into a `RopeVec`.
    #[inline]
    pub fn from_rope(rope: Rope<'a, C>) -> Self {
        rope.to_rope_vec()
    }

    /// Composes an iterator of chunks with an interleaved delimiter into a
    /// `RopeVec`, without concatenating into a contiguous buffer.
    ///
    /// ```rust
    /// use unicat::RopeVec;
    ///
    /// let parts = ["usr", "local", "bin"];
    /// let path = RopeVec::join(parts, "/");
    /// assert_eq!(path, "usr/local/bin");
    /// assert_eq!(path.num_chunks(), 5);
    /// ```
    pub fn join<I>(items: I, delimiter: &'a C) -> Self
    where
        I: IntoIterator<Item = &'a C>,
    {
        let mut chunks = Vec::new();
        for item in items.into_iter().delimit(delimiter) {
            if !item.is_empty() {
                chunks.push(item);
            }
        }
        Self::from_vec(chunks)
    }

    /// Borrows this `RopeVec` as a read-only [`Rope`] view.
    #[inline]
    pub fn as_rope(&self) -> Rope<'_, C> {
        Rope::from_slice(&self.chunks)
    }

    /// Returns a slice of the underlying chunks.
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
    #[inline]
    pub fn into_chunks(self) -> Vec<&'a C> {
        self.chunks
    }

    /// If this rope can be represented as a single contiguous chunk without
    /// copying, returns `Some(&'a C)`.
    pub fn as_chunk(&self) -> Option<&'a C> {
        let mut non_empty = self.chunks.iter().copied().filter(|c| !c.is_empty());
        match (non_empty.next(), non_empty.next()) {
            (None, None) => Some(C::empty()),
            (Some(first), None) => Some(first),
            _ => None,
        }
    }

    /// Appends a chunk to this rope, ignoring empty chunks.
    ///
    /// ```rust
    /// use unicat::RopeVec;
    ///
    /// let mut rope = RopeVec::from_slice(&["foo"]);
    /// rope.push("bar");
    /// assert_eq!(rope, "foobar");
    /// ```
    #[inline]
    pub fn push(&mut self, chunk: &'a C) {
        if !chunk.is_empty() {
            self.chunks.push(chunk);
        }
    }

    /// Appends all non-empty chunks from a slice to this rope.
    pub fn push_slice(&mut self, chunks: &[&'a C]) {
        for &chunk in chunks {
            self.push(chunk);
        }
    }

    /// Appends all non-empty chunks from another [`Rope`] to this rope.
    ///
    /// ```rust
    /// use unicat::{Rope, RopeVec};
    ///
    /// let mut a = RopeVec::from_slice(&["hello", " "]);
    /// let b = Rope::from_slice(&["world", "!"]);
    /// a.push_rope(b);
    /// assert_eq!(a, "hello world!");
    /// ```
    pub fn push_rope(&mut self, other: Rope<'a, C>) {
        for chunk in other.chunks() {
            self.push(chunk);
        }
    }

    /// Clears the rope, removing all chunks.
    #[inline]
    pub fn clear(&mut self) {
        self.chunks.clear();
    }

    /// Compresses the rope by removing empty chunks.
    #[inline]
    pub fn compact(&mut self) {
        self.chunks.retain(|c| !c.is_empty());
    }

    /// Total length of the rope in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_rope().len()
    }

    /// Returns `true` if the rope contains no bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_rope().is_empty()
    }

    /// Returns the byte at the given index, if within bounds.
    #[inline]
    pub fn byte_at(&self, index: usize) -> Option<u8> {
        self.as_rope().byte_at(index)
    }

    /// Returns an iterator over the bytes of the rope.
    #[inline]
    pub fn bytes(&self) -> impl DoubleEndedIterator<Item = u8> + '_ {
        self.as_rope().bytes()
    }

    /// Returns a zero-allocation sub-[`Rope`] over the given range, or `None`
    /// if the range is out of bounds or crosses a disallowed cut.
    #[inline]
    pub fn get<R>(&self, range: R) -> Option<Rope<'_, C>>
    where
        R: RangeBounds<usize>,
    {
        self.as_rope().get(range)
    }

    /// Returns a zero-allocation sub-[`Rope`] over the given range.
    #[inline]
    pub fn slice<R>(&self, range: R) -> Rope<'_, C>
    where
        R: RangeBounds<usize>,
    {
        self.as_rope().slice(range)
    }

    /// Divides this rope into two zero-allocation [`Rope`] views at `mid`.
    #[inline]
    pub fn split_at(&self, mid: usize) -> (Rope<'_, C>, Rope<'_, C>) {
        self.as_rope().split_at(mid)
    }

    /// Returns a new `RopeVec` with `self` repeated `n` times.
    pub fn repeat(&self, n: usize) -> Self {
        if n == 0 || self.is_empty() {
            return Self::new();
        }
        let mut out = Vec::with_capacity(self.chunks.len() * n);
        for _ in 0..n {
            out.extend_from_slice(&self.chunks);
        }
        Self::from_vec(out)
    }

    /// Returns an iterator over the lines of the rope as sub-ropes.
    #[inline]
    pub fn lines(&self) -> Lines<'_, C> {
        self.as_rope().lines()
    }

    /// Returns `true` if the rope starts with the given prefix.
    #[inline]
    pub fn starts_with(&self, pat: &C) -> bool {
        self.as_rope().starts_with(pat)
    }

    /// Returns `true` if the rope ends with the given suffix.
    #[inline]
    pub fn ends_with(&self, pat: &C) -> bool {
        self.as_rope().ends_with(pat)
    }

    /// Returns `true` if the given pattern matches a substring of the rope.
    #[inline]
    pub fn contains(&self, pat: &C) -> bool {
        self.as_rope().contains(pat)
    }

    /// Returns the byte index of the first match of the given pattern.
    #[inline]
    pub fn find(&self, pat: &C) -> Option<usize> {
        self.as_rope().find(pat)
    }

    /// Returns the byte index for the first character of the last match of the
    /// pattern in this rope.
    #[inline]
    pub fn rfind(&self, pat: &C) -> Option<usize> {
        self.as_rope().rfind(pat)
    }
}

impl<C: ?Sized + Chunk> RopeVec<'static, C> {
    /// Creates a `RopeVec` from a static chunk.
    #[inline]
    pub fn from_static(chunk: &'static C) -> Self {
        Self::from_chunk(chunk)
    }
}

// --- Text-specific API for RopeVec ---

impl<'a> RopeVec<'a> {
    /// Returns the rope as a single `&'a str` if it is empty or a single
    /// non-empty chunk.
    #[inline]
    pub fn as_str(&self) -> Option<&'a str> {
        self.as_chunk()
    }

    /// Appends a string slice to this rope.
    #[inline]
    pub fn push_str(&mut self, s: &'a str) {
        self.push(s);
    }

    /// Returns the length of the rope measured in the given [`Unit`].
    #[inline]
    pub fn len_in<U: Unit>(&self) -> Length<U> {
        self.as_rope().len_in::<U>()
    }

    /// Returns the weight (count in `U` plus total byte length) of the rope.
    #[inline]
    pub fn weight_in<U: Unit>(&self) -> Weight<U> {
        self.as_rope().weight_in::<U>()
    }

    /// Returns `true` if `index` lies on a UTF-8 code point boundary.
    #[inline]
    pub fn is_char_boundary(&self, index: usize) -> bool {
        self.as_rope().is_char_boundary(index)
    }

    /// Returns an iterator over the characters of the rope.
    #[inline]
    pub fn chars(&self) -> impl DoubleEndedIterator<Item = char> + '_ {
        self.as_rope().chars()
    }

    /// Returns an iterator over the characters of the rope and their byte
    /// offsets.
    #[inline]
    pub fn char_indices(&self) -> impl Iterator<Item = (usize, char)> + '_ {
        self.as_rope().char_indices()
    }

    /// Checks that two strings are an ASCII case-insensitive match.
    #[inline]
    pub fn eq_ignore_ascii_case(&self, other: &str) -> bool {
        self.as_rope().eq_ignore_ascii_case(other)
    }

    /// Converts the rope into a [`Cow<'a, str>`].
    pub fn to_cow(&self) -> Cow<'a, str> {
        if let Some(s) = self.as_str() {
            Cow::Borrowed(s)
        } else {
            Cow::Owned(self.to_string())
        }
    }

    /// Allocates and returns a single contiguous [`String`].
    #[allow(clippy::inherent_to_string_shadow_display)]
    #[inline]
    pub fn to_string(&self) -> String {
        self.as_rope().to_string()
    }

    /// Consumes the rope and returns a [`String`].
    #[inline]
    pub fn into_string(self) -> String {
        self.to_string()
    }
}

// --- Byte-specific API for RopeVec ---

impl<'a> RopeVec<'a, [u8]> {
    /// Returns the rope as a single `&'a [u8]` if it is empty or a single
    /// non-empty chunk.
    #[inline]
    pub fn as_slice(&self) -> Option<&'a [u8]> {
        self.as_chunk()
    }

    /// Converts the rope into a [`Cow<'a, [u8]>`].
    pub fn to_cow(&self) -> Cow<'a, [u8]> {
        if let Some(slice) = self.as_slice() {
            Cow::Borrowed(slice)
        } else {
            Cow::Owned(self.to_vec())
        }
    }

    /// Allocates and returns a single contiguous [`Vec<u8>`].
    #[inline]
    pub fn to_vec(&self) -> Vec<u8> {
        self.as_rope().to_vec()
    }

    /// Consumes the rope and returns a [`Vec<u8>`].
    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.to_vec()
    }
}

// ============================================================================
// Lines iterator
// ============================================================================

/// An iterator over the lines of a [`Rope`] as zero-allocation sub-ropes.
pub struct Lines<'a, C: ?Sized + Chunk = str> {
    rope: Rope<'a, C>,
    offset: usize,
}

impl<'a, C: ?Sized + Chunk> Clone for Lines<'a, C> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            rope: self.rope,
            offset: self.offset,
        }
    }
}

impl<'a, C: ?Sized + Chunk> Iterator for Lines<'a, C> {
    type Item = Rope<'a, C>;

    fn next(&mut self) -> Option<Self::Item> {
        let total = self.rope.len();
        if self.offset >= total {
            return None;
        }

        let rem = total - self.offset;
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
                let line = self.rope.slice(self.offset..total);
                self.offset = total;
                Some(line)
            }
        }
    }
}

impl<C: ?Sized + Chunk> FusedIterator for Lines<'_, C> {}

// ============================================================================
// Helpers
// ============================================================================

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

// ============================================================================
// Standard Formatting & Display
// ============================================================================

impl Display for Rope<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for chunk in self.chunks() {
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

impl Display for RopeVec<'_> {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.as_rope(), f)
    }
}

impl Debug for RopeVec<'_> {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.as_rope(), f)
    }
}

impl Debug for RopeVec<'_, [u8]> {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.as_rope(), f)
    }
}

// ============================================================================
// Equality, Ordering, Hashing
// ============================================================================

impl<C: ?Sized + Chunk> PartialEq for Rope<'_, C> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if let (Some(a), Some(b)) = (self.single_chunk(), other.single_chunk()) {
            return a.as_bytes() == b.as_bytes();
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
        for chunk in self.chunks() {
            state.write(chunk.as_bytes());
        }
        state.write_u8(0xff);
    }
}

impl<C: ?Sized + Chunk> PartialEq for RopeVec<'_, C> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_rope() == other.as_rope()
    }
}

impl<C: ?Sized + Chunk> Eq for RopeVec<'_, C> {}

impl<C: ?Sized + Chunk> PartialOrd for RopeVec<'_, C> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<C: ?Sized + Chunk> Ord for RopeVec<'_, C> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_rope().cmp(&other.as_rope())
    }
}

impl<C: ?Sized + Chunk> Hash for RopeVec<'_, C> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_rope().hash(state);
    }
}

impl<C: ?Sized + Chunk> PartialEq<RopeVec<'_, C>> for Rope<'_, C> {
    #[inline]
    fn eq(&self, other: &RopeVec<'_, C>) -> bool {
        *self == other.as_rope()
    }
}

impl<C: ?Sized + Chunk> PartialEq<Rope<'_, C>> for RopeVec<'_, C> {
    #[inline]
    fn eq(&self, other: &Rope<'_, C>) -> bool {
        self.as_rope() == *other
    }
}

// --- Text & Byte equality against std types ---

impl PartialEq<str> for Rope<'_> {
    fn eq(&self, other: &str) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if let Some(single) = self.single_chunk() {
            return single == other;
        }
        self.bytes().eq(other.bytes())
    }
}

impl PartialEq<str> for RopeVec<'_> {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_rope() == *other
    }
}

impl PartialEq<[u8]> for Rope<'_, [u8]> {
    fn eq(&self, other: &[u8]) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if let Some(single) = self.single_chunk() {
            return single == other;
        }
        self.bytes().eq(other.iter().copied())
    }
}

impl PartialEq<[u8]> for RopeVec<'_, [u8]> {
    #[inline]
    fn eq(&self, other: &[u8]) -> bool {
        self.as_rope() == *other
    }
}

macro_rules! impl_text_eq {
    ($ty:ident) => {
        impl PartialEq<&str> for $ty<'_> {
            fn eq(&self, other: &&str) -> bool {
                self.eq(*other)
            }
        }

        impl PartialEq<String> for $ty<'_> {
            fn eq(&self, other: &String) -> bool {
                self.eq(other.as_str())
            }
        }

        impl PartialEq<$ty<'_>> for &str {
            fn eq(&self, other: &$ty<'_>) -> bool {
                other.eq(*self)
            }
        }

        impl PartialEq<$ty<'_>> for str {
            fn eq(&self, other: &$ty<'_>) -> bool {
                other.eq(self)
            }
        }

        impl PartialEq<$ty<'_>> for String {
            fn eq(&self, other: &$ty<'_>) -> bool {
                other.eq(self.as_str())
            }
        }

        impl PartialEq<Cow<'_, str>> for $ty<'_> {
            fn eq(&self, other: &Cow<'_, str>) -> bool {
                self.eq(other.as_ref())
            }
        }

        impl PartialEq<$ty<'_>> for Cow<'_, str> {
            fn eq(&self, other: &$ty<'_>) -> bool {
                other.eq(self.as_ref())
            }
        }
    };
}

macro_rules! impl_byte_eq {
    ($ty:ident) => {
        impl PartialEq<&[u8]> for $ty<'_, [u8]> {
            fn eq(&self, other: &&[u8]) -> bool {
                self.eq(*other)
            }
        }

        impl PartialEq<Vec<u8>> for $ty<'_, [u8]> {
            fn eq(&self, other: &Vec<u8>) -> bool {
                self.eq(other.as_slice())
            }
        }

        impl PartialEq<$ty<'_, [u8]>> for &[u8] {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(*self)
            }
        }

        impl PartialEq<$ty<'_, [u8]>> for [u8] {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(self)
            }
        }

        impl PartialEq<$ty<'_, [u8]>> for Vec<u8> {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(self.as_slice())
            }
        }

        impl<const N: usize> PartialEq<&[u8; N]> for $ty<'_, [u8]> {
            fn eq(&self, other: &&[u8; N]) -> bool {
                self.eq(other.as_slice())
            }
        }

        impl<const N: usize> PartialEq<[u8; N]> for $ty<'_, [u8]> {
            fn eq(&self, other: &[u8; N]) -> bool {
                self.eq(other.as_slice())
            }
        }

        impl<const N: usize> PartialEq<$ty<'_, [u8]>> for &[u8; N] {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(self.as_slice())
            }
        }

        impl<const N: usize> PartialEq<$ty<'_, [u8]>> for [u8; N] {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(self.as_slice())
            }
        }

        impl PartialEq<Cow<'_, [u8]>> for $ty<'_, [u8]> {
            fn eq(&self, other: &Cow<'_, [u8]>) -> bool {
                self.eq(other.as_ref())
            }
        }

        impl PartialEq<$ty<'_, [u8]>> for Cow<'_, [u8]> {
            fn eq(&self, other: &$ty<'_, [u8]>) -> bool {
                other.eq(self.as_ref())
            }
        }
    };
}

impl_text_eq!(Rope);
impl_text_eq!(RopeVec);
impl_byte_eq!(Rope);
impl_byte_eq!(RopeVec);

// ============================================================================
// Conversions & Iteration
// ============================================================================

// --- Into Rope ---

impl<'a, C: ?Sized + Chunk> From<&'a [&'a C]> for Rope<'a, C> {
    #[inline]
    fn from(slice: &'a [&'a C]) -> Self {
        Self::from_slice(slice)
    }
}

impl<'a, const N: usize, C: ?Sized + Chunk> From<&'a [&'a C; N]> for Rope<'a, C> {
    #[inline]
    fn from(array: &'a [&'a C; N]) -> Self {
        Self::from_slice(array.as_slice())
    }
}

impl<'b, 'a: 'b, C: ?Sized + Chunk> From<&'b Rope<'a, C>> for Rope<'b, C> {
    #[inline]
    fn from(rope: &'b Rope<'a, C>) -> Self {
        *rope
    }
}

impl<'b, 'a: 'b, C: ?Sized + Chunk> From<&'b RopeVec<'a, C>> for Rope<'b, C> {
    #[inline]
    fn from(rope: &'b RopeVec<'a, C>) -> Self {
        rope.as_rope()
    }
}

impl<'a> From<&'a str> for Rope<'a> {
    #[inline]
    fn from(s: &'a str) -> Self {
        Self::from_chunk(s)
    }
}

impl<'a> From<&'a [u8]> for Rope<'a, [u8]> {
    #[inline]
    fn from(bytes: &'a [u8]) -> Self {
        Self::from_chunk(bytes)
    }
}

impl<'a, const N: usize> From<&'a [u8; N]> for Rope<'a, [u8]> {
    #[inline]
    fn from(bytes: &'a [u8; N]) -> Self {
        Self::from_chunk(bytes.as_slice())
    }
}

impl<'a, C: ?Sized + Chunk> IntoIterator for Rope<'a, C> {
    type Item = &'a C;
    type IntoIter = Chunks<'a, C>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.chunks()
    }
}

// --- Into RopeVec ---

impl<'a, C: ?Sized + Chunk> From<Vec<&'a C>> for RopeVec<'a, C> {
    #[inline]
    fn from(vec: Vec<&'a C>) -> Self {
        Self::from_vec(vec)
    }
}

impl<'a, C: ?Sized + Chunk> From<&[&'a C]> for RopeVec<'a, C> {
    #[inline]
    fn from(slice: &[&'a C]) -> Self {
        Self::from_slice(slice)
    }
}

impl<'a, const N: usize, C: ?Sized + Chunk> From<&[&'a C; N]> for RopeVec<'a, C> {
    #[inline]
    fn from(array: &[&'a C; N]) -> Self {
        Self::from_slice(array.as_slice())
    }
}

impl<'a, C: ?Sized + Chunk> From<Rope<'a, C>> for RopeVec<'a, C> {
    #[inline]
    fn from(rope: Rope<'a, C>) -> Self {
        rope.to_rope_vec()
    }
}

impl<'a> From<&'a str> for RopeVec<'a> {
    #[inline]
    fn from(s: &'a str) -> Self {
        Self::from_chunk(s)
    }
}

impl<'a> From<&'a [u8]> for RopeVec<'a, [u8]> {
    #[inline]
    fn from(bytes: &'a [u8]) -> Self {
        Self::from_chunk(bytes)
    }
}

impl<'a, const N: usize> From<&'a [u8; N]> for RopeVec<'a, [u8]> {
    #[inline]
    fn from(bytes: &'a [u8; N]) -> Self {
        Self::from_chunk(bytes.as_slice())
    }
}

impl<'a, C: ?Sized + Chunk> FromIterator<&'a C> for RopeVec<'a, C> {
    fn from_iter<T: IntoIterator<Item = &'a C>>(iter: T) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

impl<'a, C: ?Sized + Chunk> Extend<&'a C> for RopeVec<'a, C> {
    fn extend<T: IntoIterator<Item = &'a C>>(&mut self, iter: T) {
        for chunk in iter {
            self.push(chunk);
        }
    }
}

impl<'a, C: ?Sized + Chunk> IntoIterator for RopeVec<'a, C> {
    type Item = &'a C;
    type IntoIter = std::vec::IntoIter<&'a C>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.chunks.into_iter()
    }
}

impl<'b, 'a, C: ?Sized + Chunk> IntoIterator for &'b RopeVec<'a, C> {
    type Item = &'a C;
    type IntoIter = std::iter::Copied<std::slice::Iter<'b, &'a C>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.chunks.iter().copied()
    }
}

// ============================================================================
// Integration: TruncateSubject (text)
// ============================================================================

impl<'a> TruncateSubject<'a> for Rope<'a> {
    type Output = RopeVec<'a>;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        let mut state = truncate.new_state();
        let mut cutoff = None;
        let mut overflow_mark = "";

        for chunk in self.chunks() {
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
            None => self.to_rope_vec(),
            Some(idx) => {
                let mut out = self.slice(..idx).to_rope_vec();
                if !overflow_mark.is_empty() {
                    out.push_str(overflow_mark);
                }
                out
            }
        }
    }
}

impl<'a> TruncateSubject<'a> for RopeVec<'a> {
    type Output = RopeVec<'a>;

    fn enforce<U: Unit>(mut self, truncate: &Truncate<U>) -> Self::Output {
        let mut state = truncate.new_state();
        let mut cutoff = None;
        let mut overflow_mark = "";

        for &chunk in &self.chunks {
            match state.assume(chunk) {
                EnsureTruncate::None => {}
                EnsureTruncate::At(idx, mark) => {
                    cutoff = Some(idx);
                    overflow_mark = mark;
                    break;
                }
            }
        }

        if let Some(idx) = cutoff {
            let mut offset = 0;
            let mut keep = 0;
            for i in 0..self.chunks.len() {
                let chunk = self.chunks[i];
                let next = offset + chunk.len();
                if idx <= offset {
                    break;
                }
                if idx < next {
                    self.chunks[i] = &chunk[..idx - offset];
                    keep = i + 1;
                    break;
                }
                keep = i + 1;
                offset = next;
            }
            self.chunks.truncate(keep);
            if !overflow_mark.is_empty() {
                self.chunks.push(overflow_mark);
            }
        }

        self
    }
}

// ============================================================================
// CRope: NUL-terminated ByteRope view with no interior NUL bytes
// ============================================================================

/// A read-only, [`Copy`], zero-allocation view over borrowed byte chunks
/// guaranteed to contain no interior NUL bytes, with an implicit trailing
/// `\0` terminator.
///
/// Backed by [`ByteRope`] rather than text [`Rope`] to match C strings
/// (`CStr`/`CString`) and Unix paths/`OsStr`, which may contain arbitrary
/// non-UTF-8 bytes.
///
/// Because `CRope` dereferences to [`ByteRope`] and implements
/// `Into<ByteRope>`, it can be passed transparently anywhere a `ByteRope` is
/// expected (including scatter/gather writers such as `write_rope`). Methods
/// like [`ByteRope::len`] and [`ByteRope::chunks`] include the trailing
/// `b"\0"`.
///
/// ```rust
/// use unicat::{ByteRope, CRope};
///
/// let crope = CRope::try_from_bytes(b"hello").unwrap();
/// assert_eq!(crope.len(), 6);
/// assert_eq!(
///     crope.chunks().collect::<Vec<_>>(),
///     vec![&b"hello"[..], &b"\0"[..]]
/// );
/// assert_eq!(crope.as_body().to_vec(), b"hello");
///
/// let parts: [&[u8]; 3] = [b"/tmp", b"/", b"file"];
/// let joined = CRope::try_from_chunks(&parts).unwrap();
/// let as_rope: ByteRope<'_> = joined.into();
/// assert_eq!(as_rope.to_vec(), b"/tmp/file\0");
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CRope<'a>(ByteRope<'a>);

impl<'a> CRope<'a> {
    /// Validates that `rope` contains no NUL bytes and wraps it with an
    /// implicit trailing `\0`.
    ///
    /// Never allocates on the happy path; allocates only when constructing
    /// [`InteriorNulError`].
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if any chunk yielded by `rope` (including
    /// an already-present trailing `\0`) contains a zero byte.
    pub fn try_new(rope: impl Into<ByteRope<'a>>) -> Result<Self, InteriorNulError> {
        let body = rope.into();
        if let Some(position) = find_nul_byte(body) {
            return Err(InteriorNulError {
                position,
                bytes: body.to_vec(),
            });
        }
        Ok(Self(body.with_nul()))
    }

    /// Validates that `rope` contains no NUL bytes and wraps it with an
    /// implicit trailing `\0`, panicking on failure.
    ///
    /// # Panics
    /// Panics if `rope` contains a NUL byte.
    #[inline]
    pub fn new(rope: impl Into<ByteRope<'a>>) -> Self {
        Self::try_new(rope).unwrap_or_else(|e| panic!("{}", e))
    }

    /// Validates a single byte slice and wraps it with an implicit trailing `\0`.
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if `bytes` contains a zero byte.
    #[inline]
    pub fn try_from_bytes(bytes: &'a [u8]) -> Result<Self, InteriorNulError> {
        Self::try_new(ByteRope::from_chunk(bytes))
    }

    /// Validates a single byte slice and wraps it with an implicit trailing
    /// `\0`, panicking on failure.
    ///
    /// # Panics
    /// Panics if `bytes` contains a zero byte.
    #[inline]
    pub fn from_bytes(bytes: &'a [u8]) -> Self {
        Self::try_from_bytes(bytes).unwrap_or_else(|e| panic!("{}", e))
    }

    /// Validates a slice of byte chunks and wraps them with an implicit
    /// trailing `\0`.
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if any chunk contains a zero byte.
    #[inline]
    pub fn try_from_chunks(chunks: &'a [&'a [u8]]) -> Result<Self, InteriorNulError> {
        Self::try_new(ByteRope::from_slice(chunks))
    }

    /// Validates a slice of byte chunks and wraps them with an implicit
    /// trailing `\0`, panicking on failure.
    ///
    /// # Panics
    /// Panics if any chunk contains a zero byte.
    #[inline]
    pub fn from_chunks(chunks: &'a [&'a [u8]]) -> Self {
        Self::try_from_chunks(chunks).unwrap_or_else(|e| panic!("{}", e))
    }

    /// Returns the underlying [`ByteRope`] including the trailing `\0`.
    #[inline]
    pub const fn as_rope(&self) -> ByteRope<'a> {
        self.0
    }

    /// Returns a [`ByteRope`] view over the body bytes *without* the trailing
    /// `\0`.
    #[inline]
    pub const fn as_body(&self) -> ByteRope<'a> {
        self.0.without_nul()
    }
}

fn find_nul_byte(rope: ByteRope<'_>) -> Option<usize> {
    let mut offset = 0;
    for chunk in rope.chunks() {
        if !chunk.is_empty() {
            // SAFETY: `chunk` is valid for reads of `chunk.len()` bytes, and a
            // non-null return from `memchr` points within `chunk`.
            let found = unsafe { libc::memchr(chunk.as_ptr().cast(), 0, chunk.len()) };
            if !found.is_null() {
                let rel = unsafe { found.cast::<u8>().offset_from(chunk.as_ptr()) } as usize;
                return Some(offset + rel);
            }
            offset += chunk.len();
        }
    }
    None
}

impl<'a> Deref for CRope<'a> {
    type Target = ByteRope<'a>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Debug for CRope<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CRope").field(&self.0).finish()
    }
}

impl<'a> From<CRope<'a>> for ByteRope<'a> {
    #[inline]
    fn from(crope: CRope<'a>) -> Self {
        crope.0
    }
}

impl<'b, 'a: 'b> From<&'b CRope<'a>> for ByteRope<'b> {
    #[inline]
    fn from(crope: &'b CRope<'a>) -> Self {
        crope.0
    }
}

// ============================================================================
// Integration: CString & CRope Conversion
// ============================================================================

impl TryToCString for Rope<'_> {
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError> {
        let mut bytes = Vec::with_capacity(self.len());
        for chunk in self.chunks() {
            bytes.extend_from_slice(chunk.as_bytes());
        }
        CString::new(bytes).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for Rope<'_> {
    #[inline]
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.try_to_cstring()
    }
}

impl TryToCString for Rope<'_, [u8]> {
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError> {
        let mut bytes = Vec::with_capacity(self.len());
        for chunk in self.chunks() {
            bytes.extend_from_slice(chunk);
        }
        CString::new(bytes).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for Rope<'_, [u8]> {
    #[inline]
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.try_to_cstring()
    }
}

impl TryToCString for RopeVec<'_> {
    #[inline]
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError> {
        self.as_rope().try_to_cstring()
    }
}

impl TryIntoCString for RopeVec<'_> {
    #[inline]
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.try_to_cstring()
    }
}

impl TryToCString for RopeVec<'_, [u8]> {
    #[inline]
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError> {
        self.as_rope().try_to_cstring()
    }
}

impl TryIntoCString for RopeVec<'_, [u8]> {
    #[inline]
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.try_to_cstring()
    }
}

impl TryToCRope for Rope<'_, [u8]> {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_new(*self)
    }
}

impl TryToCRope for RopeVec<'_, [u8]> {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_new(self.as_rope())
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
        assert_eq!(r.num_chunks(), 0);
        assert_eq!(r.as_str(), Some(""));
        assert_eq!(r.to_string(), "");
        assert_eq!(r, "");
    }

    #[test]
    fn test_constructors() {
        let parts = ["foo", "bar", "baz"];
        let r1 = Rope::from_slice(&parts);
        let r2 = RopeVec::from_vec(vec!["foo", "bar", "baz"]);

        assert_eq!(r1, r2);
        assert_eq!(r2, r1);
        assert_eq!(r1, "foobarbaz");
        assert_eq!(r1.len(), 9);
        assert_eq!(r1.num_chunks(), 3);
        assert_eq!(r1.as_chunk_slice(), Some(&parts[..]));

        let chunk = Rope::from_chunk("single");
        assert_eq!(chunk, "single");
        assert_eq!(chunk.num_chunks(), 1);
        assert_eq!(chunk.as_str(), Some("single"));
        assert_eq!(Rope::from_chunk("").num_chunks(), 0);

        let pair = Rope::from_pair("left", "right");
        assert_eq!(pair, "leftright");
        assert_eq!(pair.num_chunks(), 2);
        assert_eq!(pair.chunks().collect::<Vec<_>>(), vec!["left", "right"]);
        assert_eq!(Rope::from_pair("", "only").num_chunks(), 1);
        assert_eq!(Rope::from_pair("only", "").num_chunks(), 1);
        assert_eq!(Rope::from_pair("", "").num_chunks(), 0);

        let stat = Rope::from_static("static");
        assert_eq!(stat, "static");
        assert_eq!(stat.num_chunks(), 1);
    }

    #[test]
    fn test_rope_is_copy_and_niche_sized() {
        fn assert_copy<T: Copy>(_: T) {}
        let rope = Rope::from_slice(&["a", "b"]);
        assert_copy(rope);
        // Option<&str> uses niche optimization: 3 fat pointers = 48 bytes on
        // 64-bit.
        assert_eq!(
            std::mem::size_of::<Rope<'_>>(),
            3 * std::mem::size_of::<&str>()
        );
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
        let v = RopeVec::from_vec(vec!["he", "llo world"]);
        assert_eq!(hash_val(&r1), hash_val(&r2));
        assert_eq!(hash_val(&r1), hash_val(&v));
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
    fn test_sub_slicing_preserves_chunk_slice_when_aligned() {
        let parts = ["aaa", "bbb", "ccc", "ddd"];
        let rope = Rope::from_slice(&parts);

        // Aligns with chunk boundaries [1..3] => ["bbb", "ccc"]
        let sub = rope.slice(3..9);
        assert_eq!(sub, "bbbccc");
        assert_eq!(sub.as_chunk_slice(), Some(&parts[1..3]));

        // Single whole chunk aligned in mid
        let single = rope.slice(3..6);
        assert_eq!(single, "bbb");
        assert_eq!(single.as_chunk_slice(), Some(&parts[1..2]));

        // Misaligned sub-slice uses head/mid/tail without allocation
        let mis = rope.slice(1..11);
        assert_eq!(mis, "aabbbcccdd");
        assert_eq!(mis.as_chunk_slice(), None);
        assert_eq!(
            mis.chunks().collect::<Vec<_>>(),
            vec!["aa", "bbb", "ccc", "dd"]
        );
    }

    #[test]
    fn test_nested_sub_slicing_across_head_mid_tail() {
        let parts = ["aaaa", "bbbb", "cccc", "dddd"];
        let rope = Rope::from_slice(&parts);

        // Trim both ends so head, mid, and tail are all populated
        let trimmed = rope.slice(1..15);
        assert_eq!(trimmed, "aaabbbbccccddd");
        assert_eq!(trimmed.num_chunks(), 4);

        // Head..Head
        assert_eq!(trimmed.slice(0..2), "aa");
        assert_eq!(trimmed.slice(1..3), "aa");
        // Head..Mid (whole mid chunk)
        let hm_whole = trimmed.slice(1..7);
        assert_eq!(hm_whole, "aabbbb");
        assert_eq!(hm_whole.chunks().collect::<Vec<_>>(), vec!["aa", "bbbb"]);
        // Head..Mid (partial mid chunk)
        let hm_part = trimmed.slice(1..9);
        assert_eq!(
            hm_part.chunks().collect::<Vec<_>>(),
            vec!["aa", "bbbb", "cc"]
        );
        // Head..Tail
        let ht = trimmed.slice(2..13);
        assert_eq!(ht, "abbbbccccdd");
        assert_eq!(
            ht.chunks().collect::<Vec<_>>(),
            vec!["a", "bbbb", "cccc", "dd"]
        );
        // Mid..Mid
        assert_eq!(trimmed.slice(4..10), "bbbccc");
        // Mid..Tail (aligned start)
        let mt_aligned = trimmed.slice(3..12);
        assert_eq!(
            mt_aligned.chunks().collect::<Vec<_>>(),
            vec!["bbbb", "cccc", "d"]
        );
        // Mid..Tail (partial start)
        let mt_part = trimmed.slice(5..13);
        assert_eq!(
            mt_part.chunks().collect::<Vec<_>>(),
            vec!["bb", "cccc", "dd"]
        );
        // Tail..Tail
        assert_eq!(trimmed.slice(12..14), "dd");

        // Adjacent mid chunks trimmed on both sides (empty mid slice between
        // head and tail)
        let adj = rope.slice(2..6);
        assert_eq!(adj, "aabb");
        assert_eq!(adj.chunks().collect::<Vec<_>>(), vec!["aa", "bb"]);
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
        assert_eq!(rope.get(2..2), None);
        assert_eq!(rope.get(3..3), Some(Rope::empty()));
    }

    #[test]
    fn test_chunks_double_ended_and_exact_size() {
        let parts = ["aa", "bb", "cc", "dd"];
        let trimmed = Rope::from_slice(&parts).slice(1..7);
        let mut iter = trimmed.chunks();
        assert_eq!(iter.len(), 4);
        assert_eq!(iter.next(), Some("a"));
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.next_back(), Some("d"));
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.next_back(), Some("cc"));
        assert_eq!(iter.next(), Some("bb"));
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next_back(), None);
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
    fn test_rope_vec_push_and_mutation() {
        let mut rope = RopeVec::from_slice(&["a", "b"]);
        rope.push_str("c");
        rope.push_rope(Rope::from_slice(&["d", "e"]));
        {
            // Short-lived slice borrows still preserve `'static` on `rope`.
            let local = ["f"];
            rope.push_slice(&local);
        }
        assert_eq!(rope, "abcdef");
        assert_eq!(rope.num_chunks(), 6);

        // Compact removes empty chunks
        rope.chunks.push("");
        assert_eq!(rope.num_chunks(), 7);
        rope.compact();
        assert_eq!(rope.num_chunks(), 6);

        rope.clear();
        assert!(rope.is_empty());
    }

    #[test]
    fn test_rope_vec_into_rope_boundary() {
        fn consume<'a>(r: impl Into<Rope<'a>>) -> String {
            r.into().to_string()
        }

        let parts = ["hello", " ", "world"];
        let rope = Rope::from_slice(&parts);
        let vec = RopeVec::from_slice(&parts);

        assert_eq!(consume(rope), "hello world");
        let rope_ref: &Rope = &rope;
        assert_eq!(consume(rope_ref), "hello world");
        assert_eq!(consume(&vec), "hello world");
        assert_eq!(consume(&parts), "hello world");
        assert_eq!(consume(&parts[..]), "hello world");
        assert_eq!(consume("single"), "single");
    }

    #[test]
    fn test_repeat() {
        let rope = Rope::from_slice(&["na", " "]);
        assert_eq!(rope.repeat(3), "na na na ");
        assert_eq!(rope.repeat(0), "");

        let vec = RopeVec::from_slice(&["na", " "]);
        assert_eq!(vec.repeat(3), "na na na ");
    }

    #[test]
    fn test_formatting_and_debug() {
        let rope = Rope::from_slice(&["hello ", "world"]);
        assert_eq!(format!("{rope}"), "hello world");
        assert_eq!(format!("{rope:?}"), "\"hello world\"");

        let vec = rope.to_rope_vec();
        assert_eq!(format!("{vec}"), "hello world");
        assert_eq!(format!("{vec:?}"), "\"hello world\"");
    }

    #[test]
    fn test_truncate_integration() {
        let rope = Rope::from_slice(&["hello ", "brave ", "world"]);
        let policy = Truncate::at(7); // "hello …"
        let truncated = rope.enforce(&policy);
        assert_eq!(truncated, "hello \u{2026}");

        // Mid-chunk truncation on RopeVec reuses its Vec in-place
        let vec = RopeVec::from_vec(vec!["hello ", "brave ", "world"]);
        let truncated_vec = vec.enforce(&Truncate::at(9)); // "hello br…"
        assert_eq!(truncated_vec, "hello br\u{2026}");
        assert_eq!(truncated_vec.chunks(), &["hello ", "br", "\u{2026}"]);

        // No-op truncation keeps RopeVec intact
        let fits = RopeVec::from_vec(vec!["hi", "!"]).enforce(&Truncate::at(10));
        assert_eq!(fits, "hi!");

        // Zero budget and exact-boundary truncation on RopeVec
        let zero = RopeVec::from_vec(vec!["hello", "world"]).enforce(&Truncate::at(0));
        assert_eq!(zero, "");
        assert_eq!(zero.num_chunks(), 0);

        let only_mark = RopeVec::from_vec(vec!["hello", "world"]).enforce(&Truncate::at(1));
        assert_eq!(only_mark, "\u{2026}");
        assert_eq!(only_mark.chunks(), &["\u{2026}"]);

        let boundary = RopeVec::from_vec(vec!["hello ", "world"]).enforce(&Truncate::at(7));
        assert_eq!(boundary, "hello \u{2026}");
        assert_eq!(boundary.chunks(), &["hello ", "\u{2026}"]);
    }

    #[test]
    fn test_rope_vec_iter_extend_and_lifetime_preserving_accessors() {
        let collected: RopeVec = ["alpha", "beta"].into_iter().collect();
        assert_eq!(collected, "alphabeta");

        let mut extended = RopeVec::from_chunk("start:");
        extended.extend(&collected);
        assert_eq!(extended, "start:alphabeta");

        let owned_chunks: Vec<&'static str> = extended.into_iter().collect();
        assert_eq!(owned_chunks, vec!["start:", "alpha", "beta"]);

        // `as_str` / `to_cow` preserve the `'a` chunk lifetime beyond the
        // borrow of `RopeVec`
        let extracted: &'static str = {
            let v = RopeVec::from_chunk("lives-forever");
            v.as_str().unwrap()
        };
        assert_eq!(extracted, "lives-forever");

        let cow: Cow<'static, str> = {
            let v = RopeVec::from_chunk("borrowed-static");
            v.to_cow()
        };
        assert!(matches!(cow, Cow::Borrowed("borrowed-static")));
    }

    #[test]
    fn test_empty_chunks_and_crlf_across_boundary() {
        let padded = Rope::from_slice(&["", "hello", ""]);
        assert!(!padded.is_empty());
        assert_eq!(padded.len(), 5);
        assert_eq!(padded.as_str(), Some("hello"));
        assert_eq!(padded.slice(1..4), "ell");
        assert_eq!(padded.slice(5..5), "");
        assert_eq!(padded.find("ell"), Some(1));

        let crlf = Rope::from_slice(&["first\r", "\nsecond\r\n", "\nlast"]);
        let lines: Vec<Rope> = crlf.lines().collect();
        assert_eq!(lines, vec!["first", "second", "", "last"]);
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
    fn test_rope_vec_join() {
        let parts = ["usr", "local", "bin"];
        let rope = RopeVec::join(parts, "/");
        assert_eq!(rope, "usr/local/bin");
        assert_eq!(rope.num_chunks(), 5);

        let empty: [&str; 0] = [];
        let rope_empty = RopeVec::join(empty, "/");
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
        let rope = RopeVec::join(["/var", "log", "mirage.log"], "/");
        let cstr = rope.try_into_cstring().expect("valid path");
        assert_eq!(cstr.to_str().unwrap(), "/var/log/mirage.log");
    }

    // --- ByteRope & ByteRopeVec ---

    #[test]
    fn test_byte_rope_basics() {
        let parts: [&[u8]; 3] = [b"foo", b"bar", b"baz"];
        let rope = ByteRope::from_slice(&parts);

        assert_eq!(rope, b"foobarbaz");
        assert_eq!(rope.len(), 9);
        assert_eq!(rope.num_chunks(), 3);
        assert_eq!(rope.as_slice(), None);
        assert_eq!(rope.to_vec(), b"foobarbaz");
        assert_eq!(
            rope.chunks().collect::<Vec<_>>(),
            vec![&b"foo"[..], &b"bar"[..], &b"baz"[..]]
        );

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

        // Chunk-aligned slices preserve the chunk slice
        let sub = rope.slice(0..2);
        assert_eq!(sub.as_chunk_slice(), Some(&parts[0..1]));

        // Multi-chunk slices gather pieces without allocation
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

        let lines = ByteRopeVec::from_vec(vec![&b"one\r\n"[..], &b"two"[..]]);
        let collected: Vec<Vec<u8>> = lines.lines().map(|l| l.to_vec()).collect();
        assert_eq!(collected, vec![b"one".to_vec(), b"two".to_vec()]);
    }

    #[test]
    fn test_byte_rope_vec_join_and_repeat() {
        let route = ByteRopeVec::join([&b"usr"[..], &b"local"[..], &b"bin"[..]], b"/");
        assert_eq!(route.to_vec(), b"usr/local/bin");
        assert_eq!(route.num_chunks(), 5);

        let unit = ByteRopeVec::from_vec(vec![&b"ab"[..], &b"\0\0"[..]]);
        assert_eq!(unit.repeat(2).to_vec(), b"ab\0\0ab\0\0");

        let mut built = ByteRopeVec::from_vec(vec![&b"a"[..]]);
        built.push(b"b");
        built.push_rope(ByteRope::from_pair(b"c", b"d"));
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

        let a = ByteRopeVec::from_vec(vec![&b"hello "[..], &b"world"[..]]);
        let b = ByteRopeVec::from_vec(vec![&b"hel"[..], &b"lo w"[..], &b"orld"[..]]);

        assert_eq!(a, b);
        assert_eq!(hash_val(&a), hash_val(&b));
        assert_eq!(a, b"hello world");
        assert_eq!(b"hello world", a);
        assert_eq!(a, b"hello world".to_vec());
        assert!(a < ByteRopeVec::from_vec(vec![&b"hello world!"[..]]));

        assert_eq!(format!("{a:?}"), "b\"hello world\"");
        assert_eq!(
            format!("{:?}", ByteRope::from_chunk(b"\x00\xff\n")),
            "b\"\\x00\\xff\\n\""
        );
    }

    #[test]
    fn test_byte_rope_cstring_conversion() {
        let rope = ByteRope::from_pair(b"/etc/", b"passwd");
        let cstr = rope.try_into_cstring().unwrap();
        assert_eq!(cstr.to_str().unwrap(), "/etc/passwd");

        let bad = ByteRopeVec::from_vec(vec![&b"bad\0"[..], &b"apple"[..]]);
        assert!(bad.try_to_cstring().is_err());
        assert!(bad.try_into_cstring().is_err());
    }

    #[test]
    fn test_byte_rope_into_boundary() {
        fn gather<'a>(r: impl Into<ByteRope<'a>>) -> Vec<u8> {
            r.into().to_vec()
        }

        let parts: [&[u8]; 3] = [b"foo", b"/", b"bar"];
        let rope = ByteRope::from_slice(&parts);
        let vec = ByteRopeVec::from_slice(&parts);

        assert_eq!(gather(rope), b"foo/bar");
        let rope_ref: &ByteRope = &rope;
        assert_eq!(gather(rope_ref), b"foo/bar");
        assert_eq!(gather(&vec), b"foo/bar");
        assert_eq!(gather(&parts), b"foo/bar");
        assert_eq!(gather(&parts[..]), b"foo/bar");
        assert_eq!(gather(b"raw"), b"raw");
        assert_eq!(gather(&b"slice"[..]), b"slice");
    }

    #[test]
    fn test_crope_layout_send_sync_and_covariance() {
        fn assert_send_sync<T: Send + Sync + Copy>() {}
        assert_send_sync::<Rope<'_>>();
        assert_send_sync::<ByteRope<'_>>();
        assert_send_sync::<CRope<'_>>();

        assert_eq!(
            std::mem::size_of::<CRope<'_>>(),
            3 * std::mem::size_of::<&[u8]>()
        );

        // Covariance: `'static` coerces to a shorter local lifetime.
        fn shrink<'a>(r: CRope<'static>) -> CRope<'a> {
            r
        }
        let s: CRope<'static> = CRope::from_bytes(b"static");
        let local = shrink(s);
        assert_eq!(local.to_vec(), b"static\0");
    }

    #[test]
    fn test_crope_basics_and_as_body() {
        let crope = CRope::try_from_bytes(b"hello").unwrap();
        assert!(!crope.is_empty());
        assert_eq!(crope.len(), 6);
        assert_eq!(crope.num_chunks(), 2);
        assert_eq!(
            crope.chunks().collect::<Vec<_>>(),
            vec![&b"hello"[..], &b"\0"[..]]
        );
        assert_eq!(
            crope.chunks().rev().collect::<Vec<_>>(),
            vec![&b"\0"[..], &b"hello"[..]]
        );
        assert_eq!(crope.chunks().len(), 2);
        assert_eq!(crope.as_chunk_slice(), None);
        assert_eq!(crope.as_slice(), None);

        let body = crope.as_body();
        assert_eq!(body.len(), 5);
        assert_eq!(body.to_vec(), b"hello");
        assert_eq!(body.as_slice(), Some(&b"hello"[..]));

        // Transparent Into<ByteRope> and Deref.
        let as_rope: ByteRope<'_> = crope.into();
        assert_eq!(as_rope.to_vec(), b"hello\0");
        let via_ref: ByteRope<'_> = (&crope).into();
        assert_eq!(via_ref.to_vec(), b"hello\0");
    }

    #[test]
    fn test_crope_empty_input() {
        let empty = CRope::try_from_bytes(b"").unwrap();
        assert!(!empty.is_empty());
        assert_eq!(empty.len(), 1);
        assert_eq!(empty.num_chunks(), 1);
        assert_eq!(empty.chunks().collect::<Vec<_>>(), vec![&b"\0"[..]]);
        assert_eq!(empty.chunks().rev().collect::<Vec<_>>(), vec![&b"\0"[..]]);
        assert_eq!(empty.as_slice(), Some(&b"\0"[..]));
        assert_eq!(empty.as_chunk_slice(), None);
        assert!(empty.as_body().is_empty());
        assert_eq!(empty.get(0..0).unwrap().to_vec(), b"");
        assert_eq!(empty.get(0..1).unwrap().to_vec(), b"\0");
        assert_eq!(empty.get(1..1).unwrap().to_vec(), b"");
        assert_eq!(empty.get(0..2), None);
    }

    #[test]
    fn test_crope_multi_chunk_and_pair_with_head_and_tail() {
        // Pair already uses both `head` and `tail`; MSB flag adds `\0` with no alloc.
        let pair = ByteRope::from_pair(b"foo", b"bar");
        let crope = CRope::try_new(pair).unwrap();
        assert_eq!(crope.num_chunks(), 3);
        assert_eq!(crope.len(), 7);
        assert_eq!(
            crope.chunks().collect::<Vec<_>>(),
            vec![&b"foo"[..], &b"bar"[..], &b"\0"[..]]
        );
        assert_eq!(
            crope.chunks().rev().collect::<Vec<_>>(),
            vec![&b"\0"[..], &b"bar"[..], &b"foo"[..]]
        );

        let parts: [&[u8]; 3] = [b"/tmp", b"/", b"file"];
        let joined = CRope::try_from_chunks(&parts).unwrap();
        assert_eq!(joined.num_chunks(), 4);
        assert_eq!(joined.len(), 10);
        assert_eq!(joined.to_vec(), b"/tmp/file\0");
        assert_eq!(joined.as_body().as_chunk_slice(), Some(&parts[..]));
        assert_eq!(joined.as_chunk_slice(), None);

        // Slicing across and up to the trailing NUL.
        assert_eq!(joined.slice(0..4).to_vec(), b"/tmp");
        assert_eq!(joined.slice(5..9).to_vec(), b"file");
        assert_eq!(joined.slice(5..).to_vec(), b"file\0");
        assert_eq!(joined.slice(9..).to_vec(), b"\0");
        assert_eq!(joined.slice(9..).as_slice(), Some(&b"\0"[..]));
        assert_eq!(joined.slice(10..).to_vec(), b"");
        let (left, right) = joined.split_at(5);
        assert_eq!(left.to_vec(), b"/tmp/");
        assert_eq!(right.to_vec(), b"file\0");
    }

    #[test]
    fn test_crope_rejects_interior_and_double_nul() {
        let parts: [&[u8]; 3] = [b"ab", b"c\0d", b"ef"];
        let err = CRope::try_from_chunks(&parts).unwrap_err();
        assert_eq!(err.position, 3);
        assert_eq!(err.bytes, b"abc\0def");

        // Passing an already-terminated CRope (via ByteRope) must be rejected.
        let existing = CRope::from_bytes(b"hello");
        let err = CRope::try_new(existing.as_rope()).unwrap_err();
        assert_eq!(err.position, 5);
        assert_eq!(err.bytes, b"hello\0");

        // ByteRope / ByteRopeVec TryToCRope integration.
        let vec = ByteRopeVec::from_slice(&[&b"a"[..], &b"b"[..]]);
        assert_eq!(vec.try_to_crope().unwrap().to_vec(), b"ab\0");
        let body = ByteRope::from_pair(b"x", b"y");
        assert_eq!(body.try_to_crope().unwrap().to_vec(), b"xy\0");
    }
}
