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
    /// - The returned string will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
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
    /// - The returned string will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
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
    /// - The returned string will have at most the length specified by the
    ///   [`Truncate`]'s `max_length`: [`Length`]`<U>`, measured in the
    ///   corresponding unit.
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
    /// - The returned string will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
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
    /// - The returned rope will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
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
mod tests {
    use super::{super::unicode::Rune, *};
    use std::borrow::Cow;
    use unicode_segmentation::UnicodeSegmentation;

    // --- curtail_str (borrowed) ---

    #[test]
    fn test_curtail_str_none_returns_borrowed() {
        let policy = Truncate::<Rune>::None;
        let result = policy.curtail_str("hello world");
        assert_eq!(result, "hello world");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_none_returns_borrowed_on_long_input() {
        let policy = Truncate::<Rune>::None;
        let long = "x".repeat(10_000);
        let result = policy.curtail_str(&long);
        assert_eq!(result, long);
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_at_short_enough_returns_borrowed() {
        let policy = Truncate::At(10.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_at_exact_fit_returns_borrowed() {
        let policy = Truncate::At(5.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_at_too_long_truncates_silently() {
        let policy = Truncate::At(5.into(), Overflow::Cut);
        let result = policy.curtail_str("hello world");
        // Cut has empty mark, so truncated slice stays Borrowed.
        assert_eq!(result, Cow::Borrowed("hello"));
    }

    #[test]
    fn test_curtail_str_at_zero_produces_empty() {
        let policy = Truncate::At(0.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        // Cut has empty mark, so truncated slice stays Borrowed.
        assert_eq!(result, Cow::Borrowed(""));
    }

    #[test]
    fn test_curtail_str_ellipsis_short_enough_returns_borrowed() {
        let policy = Truncate::At(10.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_ellipsis_exact_fit_returns_borrowed() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_ellipsis_too_long_appends_dots() {
        let policy = Truncate::At(8.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello world");
        // 8 runes total: 7 content + "…" (1) = "hello w…"
        assert_eq!(result, "hello w…");
        assert_eq!(result.chars().count(), 8);
        assert_eq!(result, Cow::Owned::<str>("hello w…".to_string()));
    }

    #[test]
    fn test_curtail_str_ellipsis_result_never_exceeds_max() {
        for max_len in 0..10 {
            let policy = Truncate::At(max_len.into(), Overflow::Ellipsis);
            let result = policy.curtail_str("abcdefghijklmnopqrstuvwxyz");
            assert!(
                result.chars().count() <= max_len,
                "max_len={}, result='{}' (len={})",
                max_len,
                result,
                result.chars().count(),
            );
        }
    }

    #[test]
    fn test_curtail_str_ellipsis_custom_mark() {
        let policy = Truncate::At(7.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello world");
        // 7 chars total: 6 content + "…" (1) = "hello …"
        assert_eq!(result, "hello …");
        assert_eq!(result.chars().count(), 7);
    }

    #[test]
    fn test_curtail_str_at_unicode_chars_not_bytes() {
        let policy = Truncate::At(3.into(), Overflow::Ellipsis);
        // "🦀🦀🦀🦀" = 4 runes, 16 bytes
        let result = policy.curtail_str("🦀🦀🦀🦀");
        // 3 runes: 2 crabs + "…"
        assert_eq!(result, "🦀🦀…");
        assert_eq!(result.chars().count(), 3);
        // 2 crabs (8 bytes) + "…" (3 bytes) = 11 bytes
        assert_eq!(result.len(), 11);
    }

    #[test]
    fn test_curtail_str_ellipsis_unicode_chars_not_bytes() {
        let policy = Truncate::At(3.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("🦀🦀🦀🦀");
        // 3 chars total: 2 content + "…" (1) = "🦀🦀…"
        assert_eq!(result, "🦀🦀…");
        assert_eq!(result.chars().count(), 3);
    }

    #[test]
    fn test_curtail_str_at_empty_input() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_ellipsis_empty_input() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_curtail_str_none_empty_input() {
        let policy = Truncate::<Rune>::None;
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    // --- curtail (owned) ---

    #[test]
    fn test_curtail_short_enough_returns_unchanged() {
        assert_eq!(Truncate::at(10).curtail_str("hello").into_owned(), "hello");
    }

    #[test]
    fn test_curtail_exact_fit_returns_unchanged() {
        assert_eq!(Truncate::at(5).curtail_str("hello").into_owned(), "hello");
    }

    #[test]
    fn test_curtail_too_long_appends_ellipsis() {
        // 8 runes total: 7 content + "…" (1) = "hello w…"
        let result = Truncate::at(8).curtail_str("hello world").into_owned();
        assert_eq!(result, "hello w…");
        assert_eq!(result.graphemes(true).count(), 8);
    }

    #[test]
    fn test_curtail_max_length_zero() {
        let result = Truncate::at(0).curtail_str("hello").into_owned();
        assert_eq!(result, "");
    }

    #[test]
    fn test_curtail_max_length_less_than_ellipsis() {
        // mark is 3 runes, budget is 1 — can only fit 1 rune of mark
        let result = Truncate::at(1)
            .with(Overflow::Mark("..."))
            .curtail_str("hello world")
            .into_owned();
        assert_eq!(result, ".");
        assert_eq!(result.graphemes(true).count(), 1);

        // budget 2 — fits 2 runes of mark
        let result = Truncate::at(2)
            .with(Overflow::Mark("..."))
            .curtail_str("hello world")
            .into_owned();
        assert_eq!(result, "..");
        assert_eq!(result.graphemes(true).count(), 2);
    }

    #[test]
    fn test_curtail_ellipsis_longer_than_max_produces_suffix_of_ellipsis() {
        let result = Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_str("abc")
            .into_owned();
        // Mark "xyz" (3 runes) exceeds budget of 1 — trimmed from the end.
        assert_eq!(result, "z");
    }

    #[test]
    fn test_curtail_empty_input() {
        assert_eq!(Truncate::at(5).curtail_str("").into_owned(), "");
    }

    #[test]
    fn test_curtail_unicode_chars_not_bytes() {
        // "🦀🦀🦀🦀" = 4 runes, 16 bytes. Ellipsis "…" = 1 rune.
        let result = Truncate::at(3).curtail_str("🦀🦀🦀🦀").into_owned();
        assert_eq!(result, "🦀🦀…");
        assert_eq!(result.graphemes(true).count(), 3);
    }

    #[test]
    fn test_curtail_postcondition_never_exceeds_max() {
        for max_len in 0..15 {
            for ellipsis in &["...", "…", "", "::::"] {
                let result = Truncate::at(max_len)
                    .with(Overflow::Mark(ellipsis))
                    .curtail_str("abcdefghijklmnopqrstuvwxyz")
                    .into_owned();
                assert!(
                    result.graphemes(true).count() <= max_len,
                    "max_len={}, ellipsis='{}', result='{}' (runes={})",
                    max_len,
                    ellipsis,
                    result,
                    result.graphemes(true).count(),
                );
            }
        }
    }

    // --- Rune boundary tests ---
    //
    // These tests exercise the boundary between:
    //   - Unicode scalar values       (chars())          — what Rust std gives you
    //   - Extended grapheme clusters  (graphemes(true))  — what we call "runes"
    //
    // Runes are the "one rune = one perceived character" model.
    //
    // They handle combining marks, regional indicators (flags), ZWJ sequences,
    // and skin tone modifiers as single units.

    #[test]
    fn test_curtail_combining_mark_not_split() {
        // "e" + combining acute accent = 2 scalar values, 1 extended grapheme.
        let decomposed = "e\u{0301}"; // é (NFD)
        assert_eq!(decomposed.chars().count(), 2, "2 scalar values");
        assert_eq!(decomposed.graphemes(true).count(), 1, "1 extended grapheme");

        let result = Truncate::at(1).curtail_str(decomposed).into_owned();
        assert_eq!(
            result, "e\u{0301}",
            "combining mark must not be severed from base"
        );
    }

    #[test]
    fn test_curtail_precomposed_equals_decomposed() {
        // Precomposed é (U+00E9) = 1 scalar value.
        // Decomposed é (e + U+0301) = 2 scalar values.
        // Both are 1 extended grapheme — truncation must treat them identically.
        let precomposed = "\u{00E9}";
        let decomposed = "e\u{0301}";

        assert_eq!(precomposed.chars().count(), 1);
        assert_eq!(decomposed.chars().count(), 2);

        assert_eq!(
            Truncate::at(1).curtail_str(precomposed).into_owned(),
            precomposed
        );
        assert_eq!(
            Truncate::at(1).curtail_str(decomposed).into_owned(),
            decomposed
        );
        assert_eq!(
            Truncate::at(2).curtail_str(precomposed).into_owned(),
            precomposed
        );
        assert_eq!(
            Truncate::at(2).curtail_str(decomposed).into_owned(),
            decomposed
        );
    }

    #[test]
    fn test_curtail_multiple_combining_marks() {
        // "e" + combining acute + combining diaeresis = 3 scalar values, 1 extended
        // grapheme.
        let triple = "e\u{0301}\u{0308}";
        assert_eq!(triple.chars().count(), 3, "3 scalar values");
        assert_eq!(triple.graphemes(true).count(), 1, "1 extended grapheme");

        let result = Truncate::at(1).curtail_str(triple).into_owned();
        assert_eq!(result, "e\u{0301}\u{0308}", "all combining marks preserved");
    }

    #[test]
    fn test_curtail_regional_indicator_flag_is_one_grapheme() {
        // 🇬🇧 = two regional indicator scalar values → 1 extended grapheme.
        let flag = "\u{1F1EC}\u{1F1E7}";
        assert_eq!(flag.chars().count(), 2, "2 scalar values");
        assert_eq!(flag.graphemes(true).count(), 1, "1 extended grapheme");

        let result = Truncate::at(1).curtail_str(flag).into_owned();
        assert_eq!(result, flag, "flag must not be split");
    }

    #[test]
    fn test_curtail_emoji_skin_tone_one_grapheme() {
        // 👍 + light skin tone modifier = 2 scalar values, 1 extended grapheme.
        let with_skin = "\u{1F44D}\u{1F3FB}";
        assert_eq!(with_skin.chars().count(), 2);
        assert_eq!(with_skin.graphemes(true).count(), 1);

        let result = Truncate::at(1).curtail_str(with_skin).into_owned();
        assert_eq!(
            result, with_skin,
            "skin tone modifier must not be split from base emoji"
        );
    }

    #[test]
    fn test_curtail_zwj_sequence_one_grapheme() {
        // 👨‍👩‍👧 = man + ZWJ + woman + ZWJ + girl = 5 scalar values, 1 extended grapheme.
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
        assert_eq!(family.chars().count(), 5);
        assert_eq!(family.graphemes(true).count(), 1);

        let result = Truncate::at(1).curtail_str(family).into_owned();
        assert_eq!(result, family, "ZWJ sequence must not be split");
    }

    #[test]
    fn test_curtail_grapheme_preserves_combining_marks() {
        // "éxyz" in decomposed form: 5 scalar values, 4 runes.
        let decomposed = "e\u{0301}xyz";
        let policy = Truncate::at(2);
        let result = policy.curtail_str(decomposed);
        // 2 runes: 1 for é + 1 for "…" (mark claims 1 rune from budget)
        assert_eq!(
            result, "e\u{0301}…",
            "base char + combining mark kept intact, then ellipsis"
        );
    }

    #[test]
    fn test_curtail_grapheme_preserves_flag() {
        // 🇬🇧ab = 4 scalar values, 3 runes.
        let flag_and_text = "\u{1F1EC}\u{1F1E7}ab";
        let policy = Truncate::at(2);
        let result = policy.curtail_str(flag_and_text);
        // 2 runes: 1 for flag + 1 for "…" (mark claims 1 rune from budget)
        assert_eq!(result, "\u{1F1EC}\u{1F1E7}…");
    }

    #[test]
    fn test_curtail_grapheme_ellipsis_with_combining_marks() {
        // 3 decomposed é's: each is 2 scalar values but 1 grapheme.
        let input = "e\u{0301}e\u{0301}e\u{0301}"; // ééé
        assert_eq!(input.chars().count(), 6);
        assert_eq!(input.graphemes(true).count(), 3);

        let policy = Truncate::at(2);
        let result = policy.curtail_str(input);
        // grapheme count 3 > 2, truncation kicks in.
        // take_chars = 2 - 3 = 0, content = "", remaining = 2, ".."
        assert_eq!(result.graphemes(true).count(), 2);
    }

    #[test]
    fn test_join_grapheme_aware() {
        // Each item is a combining-mark sequence: 1 grapheme, 2 scalar values each.
        let items = ["e\u{0301}", "a\u{0300}", "o\u{0302}"]; // é, à, ô
        let result = Truncate::at(10).join_str(items, " ");
        // "é à ô" = 5 graphemes, fits in 10.
        assert_eq!(*weigh(&result).sum::<Weight<Rune>>(), 5);
        assert!(result.contains("e\u{0301}"), "é base+accent preserved");
        assert!(result.contains("a\u{0300}"), "à base+accent preserved");
        assert!(result.contains("o\u{0302}"), "ô base+accent preserved");
    }

    #[test]
    fn test_join_does_not_split_grapheme() {
        // Each item is a flag: 2 scalar values, 1 extended grapheme each.
        let flags = [
            "\u{1F1EC}\u{1F1E7}", // 🇬🇧
            "\u{1F1FA}\u{1F1F8}", // 🇺🇸
            "\u{1F1E9}\u{1F1EA}", // 🇩🇪
        ];
        let result = Truncate::at(5).join_str(flags, " ");
        assert!(result.graphemes(true).count() <= 5);
        // The result must not contain a lone regional indicator severed from its pair.
        if result.contains('\u{1F1EC}') {
            assert!(
                result.contains("\u{1F1EC}\u{1F1E7}"),
                "flag must not be split"
            );
        }
    }

    #[test]
    fn test_grapheme_postcondition_never_exceeds_max() {
        // Stress test: combining marks, ZWJ sequences, and plain text.
        let input = "e\u{0301}\u{1F468}\u{200D}\u{1F469}hello";
        // Extended graphemes: é, 👨‍👩, h, e, l, l, o = 7

        for max_len in 0..10 {
            for ellipsis in &["...", "…", "", "::::"] {
                let result = Truncate::at(max_len)
                    .with(Overflow::Mark(ellipsis))
                    .curtail_str(input)
                    .into_owned();
                assert!(
                    result.graphemes(true).count() <= max_len,
                    "max_len={}, ellipsis='{}', result='{}' (graphemes={})",
                    max_len,
                    ellipsis,
                    result,
                    result.graphemes(true).count(),
                );
            }
        }
    }

    // --- curtail_mut (in-place) ---

    #[test]
    fn test_curtail_mut_noop_when_fits() {
        let mut s = String::from("hello");
        let cap = s.capacity();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_truncates_and_appends_mark() {
        let mut s = String::from("hello world");
        Truncate::at(8).curtail_mut(&mut s);
        assert_eq!(s, "hello w…");
        assert_eq!(s.graphemes(true).count(), 8);
    }

    #[test]
    fn test_curtail_mut_cut_no_mark() {
        let mut s = String::from("hello world");
        Truncate::at(5).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.graphemes(true).count(), 5);
    }

    #[test]
    fn test_curtail_mut_never_is_noop() {
        let mut s = String::from("hello world this is very long");
        let original = s.clone();
        Truncate::<Rune>::none().curtail_mut(&mut s);
        assert_eq!(s, original);
    }

    #[test]
    fn test_curtail_mut_mark_exceeds_budget() {
        let mut s = String::from("hello world");
        // Mark "xyz" is 3 runes, budget is 1 — only fits "z"
        Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_mut(&mut s);
        assert_eq!(s, "z");
        assert_eq!(s.graphemes(true).count(), 1);
    }

    #[test]
    fn test_curtail_mut_empty_string() {
        let mut s = String::new();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "");
    }

    #[test]
    fn test_curtail_mut_zero_budget() {
        let mut s = String::from("hello");
        Truncate::at(0).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_curtail_mut_preserves_capacity() {
        let mut s = String::from("hello world this is a long string");
        let cap = s.capacity();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "hello wor…");
        assert_eq!(
            s.capacity(),
            cap,
            "capacity should be preserved after in-place truncation"
        );
    }

    #[test]
    fn test_curtail_mut_grapheme_boundary_combining_mark() {
        // é (decomposed) = e + U+0301 = 1 grapheme, 2 scalar values
        let mut s = String::from("e\u{0301}xyz");
        Truncate::at(2).curtail_mut(&mut s);
        // 2 runes: é (1) + … (1) = "é…"
        assert_eq!(s, "e\u{0301}…");
        assert_eq!(s.graphemes(true).count(), 2);
    }

    #[test]
    fn test_curtail_mut_grapheme_boundary_flag() {
        // 🇬🇧 = 2 scalar values, 1 grapheme
        let mut s = String::from("\u{1F1EC}\u{1F1E7}ab");
        Truncate::at(2).curtail_mut(&mut s);
        // 2 runes: 🇬🇧 (1) + … (1) = "🇬🇧…"
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}…");
        assert_eq!(s.graphemes(true).count(), 2);
    }

    #[test]
    fn test_curtail_mut_exact_fit_is_noop() {
        let mut s = String::from("abc");
        let cap = s.capacity();
        Truncate::at(3).curtail_mut(&mut s);
        assert_eq!(s, "abc");
        assert_eq!(s.capacity(), cap);
    }

    // --- curtail_mut: behavioral parity ---

    #[test]
    fn test_curtail_mut_parity_with_apply() {
        let inputs = [
            "hello",
            "hello world",
            "",
            "a",
            "🦀🦀🦀",
            "e\u{0301}xyz",
            "\u{00E9}xyz",
            "\u{1F1EC}\u{1F1E7}ab",
            "\u{1F44D}\u{1F3FB}",
            "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
            "abc\u{0301}\u{0308}def",
            "aaaaaaaaaa",
            "hello world foo bar baz qux",
        ];

        let policies: Vec<Truncate<Rune>> = (0..=20)
            .flat_map(|budget| {
                vec![
                    Truncate::at(budget),
                    Truncate::at(budget).with(Overflow::Cut),
                    Truncate::at(budget).with(Overflow::Mark("...")),
                    Truncate::at(budget).with(Overflow::Mark("::::")),
                ]
            })
            .collect();

        for input in &inputs {
            for &policy in &policies {
                let mut s = String::from(*input);
                policy.curtail_mut(&mut s);
                let expected = policy.curtail_str(input).into_owned();
                assert_eq!(
                    s,
                    expected,
                    "apply_mut diverged from apply: input='{}', policy={:?}",
                    input.escape_unicode(),
                    policy
                );
            }
        }
    }

    // --- curtail_mut: budget boundary sweeps ---

    #[test]
    fn test_curtail_mut_budget_sweep_ellipsis() {
        let input = "hello world";
        for budget in 0..=15 {
            let mut s = String::from(input);
            Truncate::at(budget).curtail_mut(&mut s);
            assert!(
                s.graphemes(true).count() <= budget,
                "budget={}, result='{}' (runes={})",
                budget,
                s,
                s.graphemes(true).count()
            );
        }
    }

    #[test]
    fn test_curtail_mut_budget_sweep_cut() {
        let input = "hello world";
        for budget in 0..=15 {
            let mut s = String::from(input);
            Truncate::at(budget).with(Overflow::Cut).curtail_mut(&mut s);
            assert!(
                s.graphemes(true).count() <= budget,
                "budget={}, result='{}' (runes={})",
                budget,
                s,
                s.graphemes(true).count()
            );
            assert!(
                !s.contains('…'),
                "Cut mode should never produce ellipsis: budget={}, result='{}'",
                budget,
                s
            );
        }
    }

    #[test]
    fn test_curtail_mut_budget_sweep_custom_mark() {
        let input = "hello world";
        for budget in 0..=15 {
            let mut s = String::from(input);
            Truncate::at(budget)
                .with(Overflow::Mark("..."))
                .curtail_mut(&mut s);
            assert!(
                s.graphemes(true).count() <= budget,
                "budget={}, result='{}' (runes={})",
                budget,
                s,
                s.graphemes(true).count()
            );
        }
    }

    #[test]
    fn test_curtail_mut_budget_sweep_multibyte() {
        let input = "🦀🦀🦀🦀🦀";
        for budget in 0..=7 {
            let mut s = String::from(input);
            Truncate::at(budget).curtail_mut(&mut s);
            assert!(
                s.graphemes(true).count() <= budget,
                "budget={}, result='{}' (runes={})",
                budget,
                s,
                s.graphemes(true).count()
            );
        }
    }

    // --- curtail_mut: custom marks ---

    #[test]
    fn test_curtail_mut_custom_mark_triple_dot() {
        let mut s = String::from("hello world");
        Truncate::at(8)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, "hello...");
        assert_eq!(s.graphemes(true).count(), 8);
    }

    #[test]
    fn test_curtail_mut_custom_mark_empty_is_like_cut() {
        let mut s = String::from("hello world");
        Truncate::at(5).with(Overflow::Mark("")).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.graphemes(true).count(), 5);
    }

    #[test]
    fn test_curtail_mut_custom_mark_long() {
        let mut s = String::from("hello world");
        Truncate::at(10)
            .with(Overflow::Mark("::::"))
            .curtail_mut(&mut s);
        // 10 runes: 6 content + "::::" (4) = "hello ::::"
        assert_eq!(s, "hello ::::");
        assert_eq!(s.graphemes(true).count(), 10);
    }

    // --- curtail_mut: mark boundary cases ---

    #[test]
    fn test_curtail_mut_budget_equals_mark_length() {
        // Budget 1, mark "…" (1 rune) — no room for content
        let mut s = String::from("hello");
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(s, "…");
    }

    #[test]
    fn test_curtail_mut_budget_less_than_mark_length() {
        // Budget 2, mark "..." (3 runes) — trimmed mark
        let mut s = String::from("hello");
        Truncate::at(2)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, "..");
    }

    #[test]
    fn test_curtail_mut_budget_zero_with_ellipsis() {
        // Budget 0 — mark "…" (1 rune) exceeds budget, trimmed to empty
        let mut s = String::from("hello");
        Truncate::at(0).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_curtail_mut_budget_zero_with_cut() {
        let mut s = String::from("hello");
        Truncate::at(0).with(Overflow::Cut).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_curtail_mut_budget_one_with_triple_dot_mark() {
        // Budget 1, mark "..." (3 runes) — trimmed to "."
        let mut s = String::from("hello");
        Truncate::at(1)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, ".");
    }

    // --- curtail_mut: capacity preservation ---

    #[test]
    fn test_curtail_mut_capacity_preserved_ellipsis() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(5).curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_capacity_preserved_cut() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(5).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_capacity_preserved_custom_mark() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(8)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_capacity_preserved_mark_too_big() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_capacity_preserved_noop() {
        let mut s = String::from("short");
        let cap = s.capacity();
        Truncate::at(100).curtail_mut(&mut s);
        assert_eq!(s, "short");
        assert_eq!(s.capacity(), cap);
    }

    // --- curtail_mut: grapheme boundary safety ---

    #[test]
    fn test_curtail_mut_combining_mark_not_split() {
        let mut s = String::from("e\u{0301}"); // é (decomposed)
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "e\u{0301}",
            "combining mark must not be severed from base"
        );
    }

    #[test]
    fn test_curtail_mut_multiple_combining_marks() {
        // Budget 1 + Ellipsis = 0 room for content, so use Cut to preserve the
        // grapheme.
        let mut s = String::from("e\u{0301}\u{0308}xyz"); // e + acute + diaeresis
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "e\u{0301}\u{0308}", "all combining marks preserved");
    }

    #[test]
    fn test_curtail_mut_precomposed_equals_decomposed() {
        // Use strings long enough to actually trigger truncation.
        let precomposed = "\u{00E9}xyz"; // éxyz (NFC): 4 graphemes
        let decomposed = "e\u{0301}xyz"; // éxyz (NFD): 4 graphemes

        let mut s_pre = String::from(precomposed);
        let mut s_de = String::from(decomposed);

        // Budget 2: 1 content rune (é) + 1 mark rune (…)
        Truncate::at(2).curtail_mut(&mut s_pre);
        Truncate::at(2).curtail_mut(&mut s_de);

        // Both produce 2 graphemes: the é rune + ellipsis
        assert_eq!(s_pre.graphemes(true).count(), 2);
        assert_eq!(s_de.graphemes(true).count(), 2);
    }

    #[test]
    fn test_curtail_mut_flag_not_split() {
        let mut s = String::from("\u{1F1EC}\u{1F1E7}"); // 🇬🇧
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}", "flag must not be split");
    }

    #[test]
    fn test_curtail_mut_skin_tone_not_split() {
        let mut s = String::from("\u{1F44D}\u{1F3FB}"); // 👍🏻
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "\u{1F44D}\u{1F3FB}",
            "skin tone must not be split from base"
        );
    }

    #[test]
    fn test_curtail_mut_zwj_sequence_not_split() {
        let mut s = String::from("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"); // 👨‍👩‍👧
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
            "ZWJ sequence must not be split"
        );
    }

    #[test]
    fn test_curtail_mut_combining_mark_with_cut() {
        let mut s = String::from("e\u{0301}xyz");
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "e\u{0301}", "combining mark preserved even with Cut");
    }

    #[test]
    fn test_curtail_mut_flag_with_cut() {
        let mut s = String::from("\u{1F1EC}\u{1F1E7}ab");
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}", "flag preserved even with Cut");
    }

    // --- curtail_mut: multi-byte content ---

    #[test]
    fn test_curtail_mut_multibyte_crabs() {
        let mut s = String::from("🦀🦀🦀🦀");
        Truncate::at(3).curtail_mut(&mut s);
        assert_eq!(s, "🦀🦀…");
        assert_eq!(s.graphemes(true).count(), 3);
    }

    #[test]
    fn test_curtail_mut_mixed_ascii_and_multibyte() {
        let mut s = String::from("hello🦀world");
        Truncate::at(6).curtail_mut(&mut s);
        // Budget 6, mark 1 rune, content max 5: "hello" + "…" = "hello…"
        assert_eq!(s, "hello…");
        assert_eq!(s.graphemes(true).count(), 6);
    }

    #[test]
    fn test_curtail_mut_multibyte_cut_at_boundary() {
        let mut s = String::from("🦀🦀🦀");
        Truncate::at(2).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "🦀🦀");
        // Verify it's valid UTF-8
        assert!(s.is_char_boundary(s.len()));
    }

    // --- curtail_mut: repeated mutation ---

    #[test]
    fn test_curtail_mut_repeated_truncation_ellipsis() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();

        Truncate::at(15).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 15);
        assert_eq!(s.capacity(), cap);

        Truncate::at(8).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 8);
        assert_eq!(s.capacity(), cap);

        Truncate::at(3).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 3);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_repeated_truncation_cut() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();

        Truncate::at(10).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "hello worl");
        assert_eq!(s.capacity(), cap);

        Truncate::at(5).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.capacity(), cap);

        Truncate::at(2).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "he");
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_repeated_mixed_modes() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();

        Truncate::at(12).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 12);

        Truncate::at(8).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 8);
        assert!(!s.contains('…'));

        Truncate::at(4).curtail_mut(&mut s);
        assert_eq!(s.graphemes(true).count(), 4);
        assert!(s.ends_with('…'));

        assert_eq!(s.capacity(), cap);
    }

    // --- curtail_mut: exact fit edge cases ---

    #[test]
    fn test_curtail_mut_exact_fit_consumes_mark_space() {
        // Budget 10, mark "…" (1 rune), content "0123456789" (10 runes)
        // Content fits within budget by consuming the mark's reserved space
        let mut s = String::from("0123456789");
        let cap = s.capacity();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "0123456789");
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_curtail_mut_one_over_exact_fit_truncates() {
        // Budget 10, mark "…" (1 rune), content "0123456789A" (11 runes)
        // One over — must truncate to 9 content + mark
        let mut s = String::from("0123456789A");
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "012345678…");
        assert_eq!(s.graphemes(true).count(), 10);
    }

    #[test]
    fn test_curtail_mut_exact_fit_with_custom_mark() {
        // Budget 8, mark "..." (3 runes), content "abcde" (5 runes)
        // 5 + 3 = 8 — exact fit, no truncation
        let mut s = String::from("abcde");
        let cap = s.capacity();
        Truncate::at(8)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, "abcde");
        assert_eq!(s.capacity(), cap);
    }

    // --- join (streaming) ---

    #[test]
    fn test_join_fits() {
        let result = Truncate::at(100).join_str(["a", "b", "c"], ", ");
        assert_eq!(result, "a, b, c");
    }

    #[test]
    fn test_join_truncates() {
        let result = Truncate::at(12).join_str(["hello", "world", "foo"], ", ");
        assert!(
            result.graphemes(true).count() <= 12,
            "Result '{}' exceeds budget",
            result
        );
        assert!(result.ends_with("…"));
    }

    #[test]
    fn test_join_empty_items() {
        let items: Vec<&str> = vec![];
        let result = Truncate::at(100).join_str(items, ", ");
        assert_eq!(result, "");
    }

    #[test]
    fn test_join_single_item_too_long() {
        let result = Truncate::at(5).join_str(["superlongstring"], ", ");
        assert!(
            result.graphemes(true).count() <= 5,
            "Result '{}' exceeds budget",
            result
        );
        assert!(result.ends_with("…") || result.graphemes(true).count() <= 5);
    }

    #[test]
    fn test_join_exact_fit() {
        let result = Truncate::at(3).join_str(["abc"], ", ");
        assert_eq!(result, "abc");
    }

    #[test]
    fn test_join_max_length_zero() {
        let result = Truncate::at(0).join_str(["hello"], ", ");
        assert!(result.is_empty(), "Result should be empty");
    }

    #[test]
    fn test_join_postcondition_never_exceeds_max() {
        // Stress test the postcondition with various inputs
        for max_len in 0..30 {
            let result = Truncate::at(max_len)
                .join_str(["alpha", "bravo", "charlie", "delta", "echo"], ", ");
            assert!(
                *weigh(&result).sum::<Weight<Rune>>() <= max_len,
                "max_len={}, result='{}' (runes={})",
                max_len,
                result,
                *weigh(&result).sum::<Weight<Rune>>()
            );
        }
    }

    #[test]
    fn test_join_utf8_boundary_safety() {
        // "🦀" is 1 char, but 4 bytes.
        // This test ensures we truncate correctly based on character count.
        let result = Truncate::at(2)
            .with(Overflow::Mark("."))
            .join_str(["🦀🦀🦀"], ", ");
        // Budget 2 runes. Mark "." is 1 rune. Target content is 1 rune.
        // So "🦀" (1 rune) + "." (1 rune) -> "🦀."
        assert_eq!(result.graphemes(true).count(), 2);
        assert_eq!(result, "🦀.");
    }

    #[test]
    fn test_join_utf8_truncate_safety() {
        // Budget 4 runes, mark ".", delimiter ","
        // Items: ["🦀", "🦀", "🦀"]
        // Item 1: "🦀" (1 rune)
        // Delim: "," (1 rune)
        // Item 2: "🦀" (1 rune) -> Total 3 runes.
        // Delim: "," (1 rune) -> Total 4 runes.
        // Item 3: "🦀" (1 rune) -> Total 5 runes > 4 runes.
        // Target content: 4 - 1 = 3 runes.
        // Content should be "🦀,🦀" (3 runes)
        // Then add "." -> "🦀,🦀."
        let result = Truncate::at(4)
            .with(Overflow::Mark("."))
            .join_str(["🦀", "🦀", "🦀"], ",");
        assert_eq!(*weigh(&result).sum::<Weight<Rune>>(), 4);
        assert_eq!(result, "🦀,🦀.");
    }

    // --- JoinTruncate extension trait ---

    #[test]
    fn test_join_on_slice_str() {
        let result: String = ["alpha", "bravo", "charlie"].join_enforce(", ", &Truncate::at(20));
        assert_eq!(result, "alpha, bravo, charl…");
    }

    // --- TruncateSubject overloads ---

    #[test]
    fn test_subject_str_returns_cow() {
        let result = Truncate::at(5).curtail_str("hello world");
        assert!(matches!(result, Cow::Owned(_)));
        assert_eq!(result, "hell…");
    }

    #[test]
    fn test_subject_str_no_truncation_returns_borrowed() {
        let result = Truncate::at(100).curtail_str("hello");
        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_subject_string_returns_string() {
        let result = Truncate::at(5).curtail(String::from("hello world"));
        assert_eq!(result, "hell…");
    }

    #[test]
    fn test_subject_string_no_truncation_reuses_buffer() {
        let input = String::from("hello");
        let cap = input.capacity();
        let result = Truncate::at(100).curtail(input);
        assert_eq!(result, "hello");
        assert_eq!(result.capacity(), cap); // same buffer reused
    }

    // --- cross-unit budgets (Char / Byte) ---

    #[test]
    fn test_curtail_char_unit_counts_scalar_values() {
        use super::super::unicode::IntoLength;
        // "é" precomposed is 1 char; "e\u{301}" is 2 chars but 1 rune.
        let policy = Truncate::at(2.chars()).with(Overflow::Cut);
        assert_eq!(policy.curtail_str("héllo"), "hé");
        // Combining sequence exceeds a 1-char budget even though it is 1 rune.
        let one_char = Truncate::at(1.chars()).with(Overflow::Cut);
        assert_eq!(one_char.curtail_str("e\u{301}b"), "");
    }

    #[test]
    fn test_curtail_byte_unit_never_splits_rune() {
        use super::super::unicode::IntoLength;
        // "h" (1 byte) + "é" (2 bytes): a 2-byte budget fits only "h".
        let policy = Truncate::at(2.bytes()).with(Overflow::Cut);
        assert_eq!(policy.curtail_str("héllo"), "h");
        // 🦀 is 4 bytes; a 3-byte budget fits nothing, not a partial sequence.
        let tiny = Truncate::at(3.bytes()).with(Overflow::Cut);
        assert_eq!(tiny.curtail_str("🦀🦀"), "");
        let exact = Truncate::at(4.bytes()).with(Overflow::Cut);
        assert_eq!(exact.curtail_str("🦀🦀"), "🦀");
    }

    #[test]
    fn test_curtail_byte_unit_ellipsis_counts_bytes() {
        use super::super::unicode::IntoLength;
        // Ellipsis is 3 bytes; budget 4 bytes leaves 1 content byte.
        let policy = Truncate::at(4.bytes());
        assert_eq!(policy.curtail_str("hello"), "h…");
    }

    #[test]
    fn test_curtail_char_unit_ellipsis() {
        use super::super::unicode::IntoLength;
        let policy = Truncate::at(3.chars());
        assert_eq!(policy.curtail_str("hello"), "he…");
    }

    // --- streaming buffer / state ---

    #[test]
    fn test_buffer_matches_curtail() {
        use std::ops::ControlFlow;
        let policy = Truncate::at(5);
        let mut buf = policy.new_buffer();
        for piece in ["hello", " ", "world"].delimit("") {
            if matches!(buf.append(piece), ControlFlow::Break(())) {
                break;
            }
        }
        assert_eq!(buf.into_string(), policy.curtail_str("hello world"));
    }

    #[test]
    fn test_buffer_truncation_point_in_earlier_piece() {
        use std::ops::ControlFlow;
        // Budget 5 with ellipsis reserves 1 for the mark: "hello" fits the
        // full budget but only 4 content bytes, so the next piece forces a
        // cut back into the earlier piece.
        let mut buf = Truncate::at(5).new_buffer();
        assert!(matches!(buf.append("hello"), ControlFlow::Continue(())));
        assert!(matches!(buf.append(" world"), ControlFlow::Break(())));
        assert_eq!(buf.into_string(), "hell…");
    }

    #[test]
    fn test_state_assume_reports_offset_and_mark() {
        let mut state = Truncate::at(5).new_state();
        assert!(matches!(state.assume("hi"), EnsureTruncate::None));
        match state.assume("hello world") {
            EnsureTruncate::At(index, mark) => {
                assert_eq!(mark, "…");
                // Content budget is 4 (one reserved for the mark): "hi" + "he".
                assert_eq!(&"hihello world"[..index], "hihe");
            }
            EnsureTruncate::None => panic!("expected truncation"),
        }
    }

    // --- display / dissect / weigh ---

    #[test]
    fn test_length_display_pluralizes() {
        use super::super::unicode::{IntoLength, Rune};
        assert_eq!(Rune::length_of(1).to_string(), "1 rune");
        assert_eq!(Rune::length_of(2).to_string(), "2 runes");
        assert_eq!(1.chars().to_string(), "1 char");
        assert_eq!(2.chars().to_string(), "2 chars");
        assert_eq!(1.bytes().to_string(), "1 byte");
        assert_eq!(2.bytes().to_string(), "2 bytes");
    }

    #[test]
    fn test_weight_display_includes_bytes() {
        use super::super::unicode::{Byte, Rune, Weight};
        let w = weigh("hi").sum::<Weight<Rune>>();
        assert_eq!(w.to_string(), "2 runes (2 bytes)");
        let b = weigh::<Byte>("hi").sum::<Weight<Byte>>();
        assert_eq!(b.to_string(), "2 bytes");
    }

    #[test]
    fn test_dissect_and_weigh_are_double_ended() {
        use super::super::unicode::{Rune, dissect};
        let fwd: Vec<_> = dissect("ab").map(|g| g.as_str()).collect();
        let rev: Vec<_> = dissect("ab").rev().map(|g| g.as_str()).collect();
        assert_eq!(fwd, vec!["a", "b"]);
        assert_eq!(rev, vec!["b", "a"]);
        let mut weights = weigh::<Rune>("ab");
        assert_eq!(*weights.next_back().unwrap(), 1);
    }

    #[test]
    fn test_grapheme_accessors() {
        use super::super::unicode::{Byte, Char, Rune, dissect};
        let g = dissect("e\u{301}").next().unwrap();
        assert_eq!(g.as_str(), "e\u{301}");
        assert_eq!(*g.length_in::<Rune>(), 1);
        assert_eq!(*g.length_in::<Char>(), 2);
        assert_eq!(*g.length_in::<Byte>(), 3);
        let w = g.weight::<Rune>();
        assert_eq!(*w, Rune::length_of(1));
        assert_eq!(*w.bytes(), 3);
    }

    // --- Rope integration tests ---

    #[test]
    fn test_curtail_rope_fits() {
        let policy = Truncate::at(10);
        let rope = policy.curtail_rope("hello");
        assert_eq!(rope, "hello");
        assert_eq!(rope.num_chunks(), 1);
        assert_eq!(rope.as_str(), Some("hello"));
    }

    #[test]
    fn test_curtail_rope_truncated() {
        let policy = Truncate::at(5);
        let rope = policy.curtail_rope("hello world");
        assert_eq!(rope, "hell\u{2026}");
        assert_eq!(rope.num_chunks(), 2);
        assert_eq!(rope.chunks().collect::<Vec<_>>(), vec!["hell", "\u{2026}"]);
    }

    #[test]
    fn test_curtail_rope_cut() {
        let policy = Truncate::at(4).with(Overflow::Cut);
        let rope = policy.curtail_rope("hello");
        assert_eq!(rope, "hell");
        assert_eq!(rope.num_chunks(), 1);
        assert_eq!(rope.as_str(), Some("hell"));
    }

    #[test]
    fn test_curtail_rope_empty() {
        let policy = Truncate::at(5);
        let rope = policy.curtail_rope("");
        assert!(rope.is_empty());
        assert_eq!(rope.as_str(), Some(""));
    }

    #[test]
    fn test_join_rope() {
        let rope = Truncate::at(10).join_rope(["alpha", "bravo"], ", ");
        assert_eq!(rope, "alpha, br\u{2026}");
        assert_eq!(rope.chunks(), &["alpha", ", ", "br", "\u{2026}"]);
    }

    #[test]
    fn test_join_rope_fits() {
        let rope = Truncate::at(20).join_rope(["alpha", "bravo"], ", ");
        assert_eq!(rope, "alpha, bravo");
        assert_eq!(rope.chunks(), &["alpha", ", ", "bravo"]);
    }

    #[test]
    fn test_join_truncate_trait_join_rope() {
        let rope = ["foo", "bar", "baz"].join_rope("-", &Truncate::at(7));
        assert_eq!(rope, "foo-ba\u{2026}");
        assert_eq!(rope.chunks(), &["foo", "-", "ba", "\u{2026}"]);
    }

    #[test]
    fn test_rope_buffer_matches_curtail() {
        use std::ops::ControlFlow;
        let policy = Truncate::at(5);
        let mut buf = policy.new_rope_buffer();
        for piece in ["hello", " ", "world"].delimit("") {
            if matches!(buf.append(piece), ControlFlow::Break(())) {
                break;
            }
        }
        assert_eq!(buf.as_rope(), policy.curtail_str("hello world"));
        assert_eq!(buf.into_rope_vec(), policy.curtail_str("hello world"));
    }

    #[test]
    fn test_rope_buffer_truncation_point_in_earlier_piece() {
        use std::ops::ControlFlow;
        let mut buf = Truncate::at(5).new_rope_buffer();
        assert!(matches!(buf.append("hello"), ControlFlow::Continue(())));
        assert!(matches!(buf.append(" world"), ControlFlow::Break(())));
        let rope = buf.into_rope_vec();
        assert_eq!(rope, "hell\u{2026}");
        assert_eq!(rope.chunks(), &["hell", "\u{2026}"]);
    }
}
