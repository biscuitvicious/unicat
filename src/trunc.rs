//! Rune-aware truncation with overflow marks and streaming joins.
//!
//! Pick a [`Truncate`] policy (`Truncate::at(10)` = at most 10 runes), then
//! apply it with [`Truncate::curtail_str`], [`Truncate::curtail`],
//! [`Truncate::curtail_mut`], or [`Truncate::join_str`]. Counting is generic
//! over [`Unit`] (runes by default; [`crate::unicode::Char`] /
//! [`crate::unicode::Byte`] via [`crate::unicode::IntoLength`]), while cuts
//! always land on rune
//! boundaries.
//!
//! ```rust
//! use unicat::Truncate;
//!
//! assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
//! assert_eq!(
//!     Truncate::at(3).join_str(["a", "b", "c"], ", "),
//!     "a,\u{2026}"
//! );
//! ```

use std::{borrow::Cow, ops::ControlFlow};

use crate::rope::{Rope, RopeVec};

use super::{
    Delimit,
    unicode::{Byte, Length, Unit, Weight, weigh},
};

/// Anything [`Truncate`] can consume: `&str`, `&String`, `String`, `&mut
/// String`.
///
/// Each input picks the cheapest matching method (`&str` borrows when the
/// text fits, `String` reuses its buffer, `&mut String` truncates in place).
///
/// ```rust
/// use unicat::{Truncate, TruncateSubject};
///
/// let policy = Truncate::at(4);
/// assert_eq!("hi".enforce(&policy), "hi");
/// assert_eq!(String::from("hello").enforce(&policy), "hel\u{2026}");
/// ```
pub trait TruncateSubject<'a> {
    /// Result type: `Cow<'a, str>` for borrows, `String` for owned, `&mut
    /// String` in place.
    type Output;

    /// Apply `truncate`, returning the truncated value.
    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output;
}

impl<'a> TruncateSubject<'a> for &'a str {
    type Output = Cow<'a, str>;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        truncate.curtail_str(self)
    }
}

impl<'a> TruncateSubject<'a> for &'a String {
    type Output = Cow<'a, str>;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        truncate.curtail_str(self)
    }
}

impl<'a> TruncateSubject<'a> for String {
    type Output = String;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        truncate.curtail(self)
    }
}

impl<'a> TruncateSubject<'a> for &'a mut String {
    type Output = &'a mut String;

    fn enforce<U: Unit>(self, truncate: &Truncate<U>) -> Self::Output {
        truncate.curtail_mut(self)
    }
}

/// Join borrowed pieces with a delimiter under a [`Truncate`] budget.
///
/// Implemented for every `IntoIterator<Item = &str>`; rune-aware (a rune is
/// *not* the same as `String::chars()`, though they often align).
///
/// ```rust
/// use unicat::{JoinTruncate, Truncate};
///
/// let joined = ["alpha", "bravo"].join_enforce(", ", &Truncate::at(20));
/// assert_eq!(joined, "alpha, bravo");
/// ```
///
/// Postcondition: the result is at most the policy's [`Length`], measured in
/// its [`Unit`] (runes by default).
pub trait JoinTruncate<'a>: IntoIterator<Item = &'a str> + Sized {
    /// Join with `delimiter`, truncating to the policy's budget.
    ///
    /// ```rust
    /// use unicat::{JoinTruncate, Truncate};
    /// assert_eq!(
    ///     ["a", "b", "c"].join_enforce(", ", &Truncate::at(3)),
    ///     "a,\u{2026}"
    /// );
    /// ```
    fn join_enforce<U: Unit>(self, delimiter: &'a str, truncate: &Truncate<U>) -> String;

    /// Join with `delimiter`, truncating to the policy's budget into a
    /// zero-copy [`RopeVec`].
    ///
    /// ```rust
    /// use unicat::{JoinTruncate, Truncate};
    ///
    /// let rope = ["alpha", "bravo", "charlie"].join_rope(", ", &Truncate::at(10));
    /// assert_eq!(rope, "alpha, br\u{2026}");
    /// ```
    fn join_rope<U: Unit>(self, delimiter: &'a str, truncate: &Truncate<U>) -> RopeVec<'a> {
        truncate.join_rope(self, delimiter)
    }
}

impl<'a, I> JoinTruncate<'a> for I
where
    I: IntoIterator<Item = &'a str>,
{
    fn join_enforce<U: Unit>(self, delimiter: &'a str, truncate: &Truncate<U>) -> String {
        let mut buffer = truncate.new_buffer();

        for item in self.into_iter().delimit(delimiter) {
            match buffer.append(item) {
                ControlFlow::Continue(_) => {}
                ControlFlow::Break(_) => break,
            }
        }

        buffer.into_string()
    }
}

/// A truncation policy: pass text through or cap it at a [`Length`] budget.
///
/// The budget counts in `U` ([`crate::unicode::Rune`] by default), but
/// cuts always land on rune boundaries. Any [`Overflow`] mark counts *towards*
/// the budget — the result never exceeds `max_len`, mark included.
///
/// ```rust
/// use unicat::{Overflow, Truncate, unicode::IntoLength};
///
/// assert_eq!(
///     Truncate::<unicat::unicode::Rune>::none().curtail_str("hello"),
///     "hello"
/// );
/// assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
/// assert_eq!(Truncate::at(3.chars()).curtail_str("hello"), "he\u{2026}");
/// assert_eq!(
///     Truncate::at(4)
///         .with(Overflow::Cut)
///         .curtail_str("hello world"),
///     "hell"
/// );
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Truncate<U: Unit> {
    /// No truncation. Pass-through; read full lines without any modification.
    #[default]
    None,

    /// Truncate to the given max length, _less_ the provided overflow mark
    /// which is embedded at the truncation point and counts towards the limit.
    ///
    /// The resulting string will unconditionally be at most the max length,
    /// _including_ any overflow mark / ellipsis.
    At(Length<U>, Overflow),
}

impl<U: Unit> Truncate<U> {
    /// No truncation. Pass-through.
    ///
    /// ```rust
    /// use unicat::{Truncate, unicode::Rune};
    /// assert_eq!(
    ///     Truncate::<Rune>::none().curtail_str("hello world"),
    ///     "hello world"
    /// );
    /// ```
    pub const fn none() -> Self {
        Truncate::None
    }

    /// Construct a truncation policy with the given truncation length and
    /// [`Overflow::Ellipsis`] (`…`) to mark the truncation point.
    ///
    /// When `U = Rune`, a bare `usize` works directly:
    /// ```ignore
    /// Truncate::at(256)
    /// ```
    /// For other units, pass an explicit [`Length`]:
    /// ```ignore
    /// Truncate::at(64.bytes())
    /// Truncate::at(80.chars())
    /// ```
    /// Override the default ellipsis with [`.with()`](Self::with).
    ///
    /// ```rust
    /// use unicat::Truncate;
    /// assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
    /// ```
    pub fn at(index: impl Into<Length<U>>) -> Self {
        Truncate::At(index.into(), Overflow::Ellipsis)
    }

    /// Override the overflow mark on a truncation policy.
    ///
    /// On [`Truncate::None`], returns `None` unchanged (overflow is
    /// irrelevant).
    /// On [`Truncate::At`], replaces the mark.
    ///
    /// ```rust
    /// use unicat::{Overflow, Truncate};
    /// assert_eq!(
    ///     Truncate::at(4).with(Overflow::Cut).curtail_str("hello"),
    ///     "hell"
    /// );
    /// assert_eq!(
    ///     Truncate::at(4)
    ///         .with(Overflow::Mark("..."))
    ///         .curtail_str("hello"),
    ///     "h..."
    /// );
    /// ```
    pub fn with(self, overflow: Overflow) -> Self {
        match self {
            Truncate::None => Truncate::None,
            Truncate::At(len, _) => Truncate::At(len, overflow),
        }
    }

    /// Fresh streaming buffer for this policy; feed with
    /// [`TruncateBuffer::append`].
    ///
    /// ```rust
    /// use std::ops::ControlFlow;
    /// use unicat::Truncate;
    /// let mut buf = Truncate::at(4).new_buffer();
    /// assert!(matches!(buf.append("hi"), ControlFlow::Continue(())));
    /// assert_eq!(buf.into_string(), "hi");
    /// ```
    pub fn new_buffer(&self) -> TruncateBuffer<U> {
        TruncateBuffer {
            state: self.new_state(),
            result: String::new(),
        }
    }

    /// Fresh zero-copy streaming buffer for this policy; feed with
    /// [`RopeTruncateBuffer::append`].
    ///
    /// ```rust
    /// use std::ops::ControlFlow;
    /// use unicat::Truncate;
    ///
    /// let mut buf = Truncate::at(4).new_rope_buffer();
    /// assert!(matches!(buf.append("hi"), ControlFlow::Continue(())));
    /// assert_eq!(buf.into_rope_vec(), "hi");
    /// ```
    pub fn new_rope_buffer<'a>(&self) -> RopeTruncateBuffer<'a, U> {
        RopeTruncateBuffer {
            state: self.new_state(),
            chunks: Vec::new(),
            total_len: 0,
            truncated: false,
        }
    }

    /// Fresh planning state for this policy; drive with
    /// [`TruncateState::assume`].
    ///
    /// ```rust
    /// use unicat::{EnsureTruncate, Truncate};
    /// let mut state = Truncate::at(4).new_state();
    /// assert!(matches!(state.assume("hi"), EnsureTruncate::None));
    /// ```
    pub fn new_state(&self) -> TruncateState<U> {
        match self {
            Truncate::None => TruncateState::max(),
            &Truncate::At(index, overflow) => TruncateState::new(index, overflow),
        }
    }

    /// Apply a truncation policy to a `&str`, returning a borrowed `Cow` when
    /// no truncation is needed — avoids unnecessary allocation when the string
    /// already fits.
    ///
    /// Truncate a `&str`, borrowing when it already fits.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Unit`] is counted towards the `max_len` (runes, chars, or bytes).
    ///
    /// ```rust
    /// use std::borrow::Cow;
    /// use unicat::Truncate;
    /// assert!(matches!(
    ///     Truncate::at(100).curtail_str("hi"),
    ///     Cow::Borrowed(_)
    /// ));
    /// assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
    /// ```
    ///
    /// Postcondition:
    /// - The returned string will have at most the length specified by the truncate's [`Length`],
    ///   measured in the corresponding unit.
    pub fn curtail_str<'a>(&self, subject: &'a str) -> Cow<'a, str> {
        match self.new_state().assume(subject) {
            EnsureTruncate::None => Cow::Borrowed(subject),
            EnsureTruncate::At(index, mark) => {
                let head = &subject[..index];
                if mark.is_empty() {
                    Cow::Borrowed(head)
                } else {
                    Cow::Owned(format!("{head}{mark}"))
                }
            }
        }
    }

    /// Truncate a `&str` into a zero-allocation [`Rope`], borrowing the input
    /// and the overflow mark without allocating an intermediate [`String`].
    ///
    /// Even when truncated, neither the prefix nor the overflow mark are
    /// copied; they are retained as borrowed slices in the returned [`Rope`].
    ///
    /// ```rust
    /// use unicat::{Rope, Truncate};
    ///
    /// let policy = Truncate::at(5);
    /// let rope = policy.curtail_rope("hello world");
    /// assert_eq!(rope, "hell\u{2026}");
    /// assert_eq!(rope.num_chunks(), 2);
    ///
    /// let fits = policy.curtail_rope("hi");
    /// assert_eq!(fits, "hi");
    /// assert_eq!(fits.num_chunks(), 1);
    /// ```
    pub fn curtail_rope<'a>(&self, subject: &'a str) -> Rope<'a> {
        match self.new_state().assume(subject) {
            EnsureTruncate::None => Rope::from_chunk(subject),
            EnsureTruncate::At(index, mark) => Rope::from_pair(&subject[..index], mark),
        }
    }

    /// Truncate an owned `String`, reusing its buffer.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Unit`] is counted towards the `max_len` (runes, chars, or bytes).
    /// When the text fits, the buffer is returned untouched (no reallocation).
    ///
    /// ```rust
    /// use unicat::Truncate;
    /// assert_eq!(
    ///     Truncate::at(5).curtail(String::from("hello world")),
    ///     "hell\u{2026}"
    /// );
    /// assert_eq!(Truncate::at(100).curtail(String::from("hi")), "hi");
    /// ```
    ///
    /// Postcondition:
    /// - The returned string will have at most the length specified by the truncate's [`Length`],
    ///   measured in the corresponding unit.
    pub fn curtail(&self, subject: String) -> String {
        let mut subject = subject;
        match self.new_state().assume(&subject) {
            EnsureTruncate::None => {}
            EnsureTruncate::At(index, mark) => {
                subject.truncate(index);
                subject.push_str(mark);
                subject.shrink_to_fit();
            }
        }
        subject
    }

    /// Truncate a `String` in place. O(1) amortized — reuses the buffer.
    ///
    /// When truncating, this method uses [`String::truncate`] to shorten the
    /// string, then appends the overflow mark, if any.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Unit`] is counted towards the `max_len` (runes, chars, or bytes).
    ///
    /// ```rust
    /// use unicat::Truncate;
    /// let mut s = String::from("hello world");
    /// Truncate::at(5).curtail_mut(&mut s);
    /// assert_eq!(s, "hell\u{2026}");
    /// ```
    ///
    /// Postcondition:
    /// - The returned string will have at most the length specified by the [`Truncate`]'s
    ///   `max_length`: [`Length`]`<U>`, measured in the corresponding unit.
    pub fn curtail_mut<'a>(&self, subject: &'a mut String) -> &'a mut String {
        match self.new_state().assume(subject) {
            EnsureTruncate::None => {}
            EnsureTruncate::At(index, mark) => {
                subject.truncate(index);
                subject.push_str(mark);
            }
        }
        subject
    }

    /// Join items with a delimiter, truncating the result if it exceeds a
    /// maximum length (in runes by default).
    ///
    /// Note: Runes are what we normally think of as distinct "letters" in text,
    /// however it is _not_ the same thing as `String::chars()` even though
    /// under many common circumstances it will align.
    ///
    /// ```rust
    /// use unicat::Truncate;
    /// assert_eq!(
    ///     Truncate::at(20).join_str(["alpha", "bravo"], ", "),
    ///     "alpha, bravo"
    /// );
    /// assert_eq!(
    ///     Truncate::at(10).join_str(["alpha", "bravo"], ", "),
    ///     "alpha, br\u{2026}"
    /// );
    /// ```
    ///
    /// Postconditions:
    /// - The returned string will have at most the length specified by the truncate's [`Length`],
    ///   measured in the corresponding unit.
    pub fn join_str<'a, I>(self, values: I, delimiter: &'a str) -> String
    where
        I: IntoIterator<Item = &'a str>,
    {
        values.join_enforce(delimiter, &self)
    }

    /// Join items with a delimiter into a zero-copy [`RopeVec`], truncating the
    /// result if it exceeds a maximum length (in runes by default).
    ///
    /// ```rust
    /// use unicat::Truncate;
    ///
    /// let rope = Truncate::at(10).join_rope(["alpha", "bravo"], ", ");
    /// assert_eq!(rope, "alpha, br\u{2026}");
    /// ```
    ///
    /// Postconditions:
    /// - The returned rope will have at most the length specified by the truncate's [`Length`],
    ///   measured in the corresponding unit.
    pub fn join_rope<'a, I>(&self, values: I, delimiter: &'a str) -> RopeVec<'a>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut buffer = self.new_rope_buffer();

        for item in values.into_iter().delimit(delimiter) {
            match buffer.append(item) {
                ControlFlow::Continue(_) => {}
                ControlFlow::Break(_) => break,
            }
        }

        buffer.into_rope_vec()
    }
}

/// What to show at the truncation point. Counts towards the budget.
///
/// A mark longer than the budget is replaced by its longest fitting suffix
/// (right end aligned); a zero budget therefore yields the empty string.
///
/// ```rust
/// use unicat::{Overflow, Truncate};
/// assert_eq!(
///     Truncate::at(4).with(Overflow::Cut).curtail_str("hello"),
///     "hell"
/// );
/// assert_eq!(
///     Truncate::at(4)
///         .with(Overflow::Ellipsis)
///         .curtail_str("hello"),
///     "hel\u{2026}"
/// );
/// assert_eq!(
///     Truncate::at(4)
///         .with(Overflow::Mark("..."))
///         .curtail_str("hello"),
///     "h..."
/// );
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Overflow {
    /// Clean cut at the max length (at most), with no marks or ellipses.
    #[default]
    Cut,

    /// Use an ellipsis to mark truncation, embedding `'…'` (U+2026,
    /// HORIZONTAL ELLIPSIS) at the end of the string.
    ///
    /// ```rust
    /// use unicat::{Overflow, Truncate};
    /// assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
    /// ```
    Ellipsis,

    /// Display a custom mark at truncation site. Any string is a valid mark.
    ///
    /// ```rust
    /// use unicat::{Overflow, Truncate};
    /// assert_eq!(
    ///     Truncate::at(4)
    ///         .with(Overflow::Mark("<<<"))
    ///         .curtail_str("hello"),
    ///     "h<<<"
    /// );
    /// ```
    Mark(&'static str),
}

impl Overflow {
    /// The literal text appended at the truncation point (`""` for
    /// [`Overflow::Cut`]).
    ///
    /// ```rust
    /// use unicat::Overflow;
    /// assert_eq!(Overflow::Cut.mark(), "");
    /// assert_eq!(Overflow::Ellipsis.mark(), "\u{2026}");
    /// assert_eq!(Overflow::Mark("<<<").mark(), "<<<");
    /// ```
    pub fn mark(self) -> &'static str {
        match self {
            Overflow::Cut => "",
            Overflow::Ellipsis => "…",
            Overflow::Mark(m) => m,
        }
    }
}

/// Incremental truncation buffer for joining streamed pieces.
///
/// Feed delimited pieces via [`TruncateBuffer::append`]; it returns
/// [`ControlFlow::Break`] once the budget is exhausted. Finish with
/// [`TruncateBuffer::into_string`]. This is what [`Truncate::join_str`] and
/// [`JoinTruncate::join_enforce`] use internally.
///
/// ```rust
/// use std::ops::ControlFlow;
/// use unicat::Truncate;
/// let mut buf = Truncate::at(4).new_buffer();
/// assert!(matches!(buf.append("hello"), ControlFlow::Break(())));
/// assert_eq!(buf.into_string(), "hel\u{2026}");
/// ```
///
/// `index` below is the cumulative byte offset (across all pieces fed so
/// far) of the last rune that fits within the content budget, so the bytes
/// to take from the current piece are `index - result.len()`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TruncateBuffer<U: Unit> {
    state: TruncateState<U>,
    result: String,
}

impl<U: Unit> TruncateBuffer<U> {
    /// Append one piece; `Break` means the budget is exhausted and no
    /// further pieces will fit.
    ///
    /// ```rust
    /// use std::ops::ControlFlow;
    /// use unicat::Truncate;
    /// let mut buf = Truncate::at(6).new_buffer();
    /// assert!(matches!(buf.append("hi"), ControlFlow::Continue(())));
    /// assert!(matches!(buf.append(" there"), ControlFlow::Break(())));
    /// assert_eq!(buf.into_string(), "hi th\u{2026}");
    /// ```
    pub fn append(&mut self, item: impl AsRef<str>) -> ControlFlow<()> {
        let item = item.as_ref();

        match self.state.assume(item) {
            EnsureTruncate::None => {
                self.result.push_str(item);
                ControlFlow::Continue(())
            }
            EnsureTruncate::At(index, mark) => {
                if index <= self.result.len() {
                    // Truncation point lies in an earlier piece.
                    self.result.truncate(index);
                } else {
                    self.result.push_str(&item[..index - self.result.len()]);
                }
                self.result.push_str(mark);
                ControlFlow::Break(())
            }
        }
    }

    /// The truncated result collected so far.
    ///
    /// Call after the last [`TruncateBuffer::append`]; any unused budget is
    /// simply left unused (no padding).
    ///
    /// ```rust
    /// use unicat::Truncate;
    /// let mut buf = Truncate::at(100).new_buffer();
    /// buf.append("hi");
    /// assert_eq!(buf.into_string(), "hi");
    /// ```
    pub fn into_string(self) -> String {
        self.result
    }
}

/// Incremental zero-copy truncation buffer for joining streamed string slices
/// into a [`RopeVec`].
///
/// Feed delimited pieces via [`RopeTruncateBuffer::append`]; it returns
/// [`ControlFlow::Break`] once the budget is exhausted. Finish with
/// [`RopeTruncateBuffer::into_rope_vec`], or borrow the current view via
/// [`RopeTruncateBuffer::as_rope`]. This is what [`Truncate::join_rope`] and
/// [`JoinTruncate::join_rope`] use internally.
///
/// ```rust
/// use std::ops::ControlFlow;
/// use unicat::Truncate;
///
/// let mut buf = Truncate::at(4).new_rope_buffer();
/// assert!(matches!(buf.append("hello"), ControlFlow::Break(())));
/// assert_eq!(buf.into_rope_vec(), "hel\u{2026}");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RopeTruncateBuffer<'a, U: Unit> {
    state: TruncateState<U>,
    chunks: Vec<&'a str>,
    total_len: usize,
    truncated: bool,
}

impl<'a, U: Unit> Default for RopeTruncateBuffer<'a, U> {
    fn default() -> Self {
        Self {
            state: TruncateState::default(),
            chunks: Vec::new(),
            total_len: 0,
            truncated: false,
        }
    }
}

impl<'a, U: Unit> RopeTruncateBuffer<'a, U> {
    /// Append one piece; `Break` means the budget is exhausted and no
    /// further pieces will fit.
    ///
    /// ```rust
    /// use std::ops::ControlFlow;
    /// use unicat::Truncate;
    ///
    /// let mut buf = Truncate::at(6).new_rope_buffer();
    /// assert!(matches!(buf.append("hi"), ControlFlow::Continue(())));
    /// assert!(matches!(buf.append(" there"), ControlFlow::Break(())));
    /// assert_eq!(buf.into_rope_vec(), "hi th\u{2026}");
    /// ```
    pub fn append(&mut self, item: &'a str) -> ControlFlow<()> {
        if self.truncated {
            return ControlFlow::Break(());
        }

        match self.state.assume(item) {
            EnsureTruncate::None => {
                if !item.is_empty() {
                    self.total_len += item.len();
                    self.chunks.push(item);
                }
                ControlFlow::Continue(())
            }
            EnsureTruncate::At(index, mark) => {
                self.truncated = true;
                if index <= self.total_len {
                    let mut cut_chunks = Vec::new();
                    let mut cur = 0;
                    for &chunk in &self.chunks {
                        let next = cur + chunk.len();
                        if index <= cur {
                            break;
                        } else if index < next {
                            cut_chunks.push(&chunk[..index - cur]);
                            break;
                        } else {
                            cut_chunks.push(chunk);
                        }
                        cur = next;
                    }
                    self.chunks = cut_chunks;
                } else {
                    let take = index - self.total_len;
                    if take > 0 {
                        self.chunks.push(&item[..take]);
                    }
                }
                if !mark.is_empty() {
                    self.chunks.push(mark);
                }
                ControlFlow::Break(())
            }
        }
    }

    /// Borrows the truncated result collected so far as a read-only [`Rope`].
    #[inline]
    pub fn as_rope(&self) -> Rope<'_> {
        Rope::from_slice(&self.chunks)
    }

    /// The truncated result collected so far as a zero-copy [`RopeVec`].
    ///
    /// ```rust
    /// use unicat::Truncate;
    ///
    /// let mut buf = Truncate::at(100).new_rope_buffer();
    /// buf.append("hi");
    /// assert_eq!(buf.into_rope_vec(), "hi");
    /// ```
    pub fn into_rope_vec(self) -> RopeVec<'a> {
        RopeVec::from_vec(self.chunks)
    }
}

/// Stateful truncation planning.
///
/// This encapsulates the logic for Pass 1 (full budget fit) and Pass 2 (mark
/// reservation) into a single pass, while allowing incremental updates to the
/// subject string. This is what powers [`TruncateBuffer`]; most callers
/// should use [`Truncate`] directly.
///
/// ```rust
/// use unicat::{EnsureTruncate, Truncate};
/// let mut state = Truncate::at(4).new_state();
/// assert!(matches!(state.assume("hi"), EnsureTruncate::None));
/// assert!(matches!(state.assume(" there"), EnsureTruncate::At(_, _)));
/// ```
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TruncateState<U: Unit> {
    // Total budget
    max_len: Length<U>,

    // The mark to append after the content, potentially itself truncated.
    // Always `'static` — all current marks are string literals.
    //
    // Invariants:
    // - mark.len() <= truncate.overflow.mark().len()
    // - mark_weight <= max_len
    mark: &'static str,
    mark_weight: Weight<U>,

    // Running state
    //
    // Invariant: <= max_len
    weight: Weight<U>,

    // Pass 2 boundary: last byte offset that fits within the max truncation
    // length.
    //
    // Invariant: <= max_len_on_truncate
    truncate_at: Length<Byte>,
}

impl<U: Unit> TruncateState<U> {
    /// Fresh state for `max_len` with the given overflow mark.
    ///
    /// The mark is pre-trimmed from the left so that `mark_weight <=
    /// max_len` always holds (a mark longer than the budget is replaced by
    /// its longest fitting suffix; the right end stays aligned).
    pub fn new(max_len: impl Into<Length<U>>, overflow: Overflow) -> Self {
        // Mark weight analysis (Pass 2 boundary) -- measure how much space the
        // mark would take if it were to be appended because of truncation.
        //
        // Measurement runs from the mark's right end leftwards, so a mark
        // that must itself be truncated keeps its tail and the right end of
        // the mark stays aligned with the right end of the output.
        //
        // Prepare such a truncated mark in advance so that if we end up having
        // to truncate, we can append the truncated version of the mark directly.
        let max_len = max_len.into();
        let mark = overflow.mark();

        let mut mark_weight = Weight::default();
        for next_rune in weigh(mark).rev() {
            let next_max = mark_weight + next_rune;
            if next_max <= max_len {
                mark_weight = next_max;
            } else {
                break;
            }
        }

        let truncate_mark_at = mark.len() - *mark_weight.bytes();
        debug_assert!(mark.is_char_boundary(truncate_mark_at));

        Self {
            max_len,
            mark: &mark[truncate_mark_at..],
            mark_weight,
            ..Self::default()
        }
    }

    /// Unbounded state: never truncates.
    pub fn max() -> TruncateState<U> {
        TruncateState::new(U::length_of(usize::MAX), Overflow::Cut)
    }

    /// Update the state with text that is to be appended to the end of the
    /// current result, returning an [`EnsureTruncate`] advising the required
    /// action.
    ///
    /// Returns `EnsureTruncate::At` if truncation is required, otherwise
    /// `EnsureTruncate::None`. `At(index, mark)` carries the cumulative
    /// byte offset at which to cut plus the (pre-trimmed) mark to append.
    pub fn assume(&mut self, subject: &str) -> EnsureTruncate {
        // Content budget once the (pre-trimmed) mark is reserved.
        // Safe: `new()` upholds `mark_weight <= max_len`.
        let content_budget = self.max_len - self.mark_weight;
        for next_rune in weigh(subject) {
            let next_weight = self.weight + next_rune;

            // Check full budget (Pass 1)
            if next_weight > self.max_len {
                return EnsureTruncate::At(*self.truncate_at, self.mark);
            }

            // Check content budget (Pass 2)
            if next_weight <= content_budget {
                self.truncate_at = next_weight.bytes();
            }

            self.weight = next_weight;
        }
        EnsureTruncate::None
    }
}

/// Result of checking whether text fits within the truncation budget.
///
/// Returned by [`TruncateState::assume`]. `At(index, mark)` means: cut the
/// accumulated text at byte offset `index`, then append `mark`.
///
/// ```rust
/// use unicat::{EnsureTruncate, Truncate};
/// let mut state = Truncate::at(4).new_state();
/// let verdict = state.assume("hello world");
/// assert!(matches!(verdict, EnsureTruncate::At(_, "\u{2026}")));
/// ```
#[derive(Debug)]
pub enum EnsureTruncate {
    /// Everything fed so far fits; keep appending.
    None,
    /// Budget exhausted: cut at the cumulative byte offset, then append the
    /// (pre-trimmed) mark.
    At(usize, &'static str),
}

#[cfg(test)]
mod tests;
