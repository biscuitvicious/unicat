//! Unicode length measurement and rune (extended grapheme cluster) splitting.
//!
//! The central idea: text is always *split* on rune boundaries (what a reader
//! calls a "letter", e.g. `e` + combining acute stays together), while the
//! *budget* can be counted in three [`Unit`]s — runes, Unicode scalar values
//! ([`Char`]), or UTF-8 bytes ([`Byte`]).
//!
//! Start with [`dissect`] to split text, [`weigh`] to measure it, and
//! [`IntoLength`] to build budgets:
//!
//! ```rust
//! use unicat::unicode::{IntoLength, Rune, Unit, dissect, weigh};
//!
//! // Splitting is rune-aware: "e\u{301}" is one rune, two chars.
//! assert_eq!(dissect("e\u{301}b").count(), 2);
//! assert_eq!(weigh::<Rune>("hello").count(), 5);
//! assert_eq!(5.runes(), Rune::length_of(5));
//! ```

use std::{
    cmp,
    fmt::{self, Debug, Display, Formatter},
    hash::Hash,
    iter::Sum,
    marker::PhantomData,
    ops::{Add, AddAssign, Deref, Sub, SubAssign},
};

use unicode_segmentation::UnicodeSegmentation;

/// Enumerates the unit a [`Length`] or [`Weight`] is measured in.
///
/// We always split on rune boundaries (extended grapheme clusters), even if we
/// measure and count Unicode scalar values or UTF-8 bytes.
///
/// ```rust
/// use unicat::unicode::UnitTag;
///
/// assert_eq!(UnitTag::Rune.to_string(), "rune");
/// assert_eq!(UnitTag::Char.to_string(), "char");
/// assert_eq!(UnitTag::Byte.to_string(), "byte");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnitTag {
    /// Count and split on runes (extended grapheme clusters) — what we
    /// normally think of as the individual letters & symbols of our written
    /// alphabets.
    Rune,

    /// Count Unicode scalar values (`chars()`), splitting at rune boundaries.
    Char,

    /// Count UTF-8 bytes, splitting at rune boundaries.
    Byte,
}

impl Display for UnitTag {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            UnitTag::Rune => write!(f, "rune"),
            UnitTag::Char => write!(f, "char"),
            UnitTag::Byte => write!(f, "byte"),
        }
    }
}

/// A countable text unit: [`Rune`], [`Char`], or [`Byte`].
///
/// Implemented by the three marker types only; used as the phantom parameter
/// of [`Length`] and [`Weight`] so mixing units is a compile error.
///
/// ```rust
/// use unicat::unicode::{Byte, Char, Rune, Unit};
///
/// assert_eq!(Rune::length_of(2).to_string(), "2 runes");
/// assert_eq!(Char::length_of(1).to_string(), "1 char");
/// assert_eq!(Byte::length_of(1).to_string(), "1 byte");
/// ```
pub trait Unit: Sized + Copy + Display + Debug + Default + Eq + Hash {
    /// The [`UnitTag`] identifying this unit.
    fn tag() -> UnitTag;

    /// Build a [`Length`] of `count` units.
    ///
    /// Prefer the [`IntoLength`] helpers (`5.runes()`) at call sites.
    fn length_of(count: usize) -> Length<Self> {
        Length(count, PhantomData::<Self>)
    }
}

/// Runes (extended grapheme clusters): what a reader calls a "letter".
///
/// This is the default unit — a bare `usize` converts to `Length<Rune>`, so
/// `Truncate::at(10)` means ten runes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rune;

/// Unicode scalar values, i.e. Rust `char`s (`str::chars`).
///
/// A rune may contain several chars (e.g. `e` + combining acute is 1 rune
/// but 2 chars). Splitting still happens on rune boundaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Char;

/// UTF-8 bytes (`str::len`).
///
/// A rune may span several bytes (e.g. `🦀` is 1 rune but 4 bytes).
/// Splitting still happens on rune boundaries, never mid-sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Byte;

impl Unit for Rune {
    fn tag() -> UnitTag {
        UnitTag::Rune
    }
}

impl Unit for Char {
    fn tag() -> UnitTag {
        UnitTag::Char
    }
}

impl Unit for Byte {
    fn tag() -> UnitTag {
        UnitTag::Byte
    }
}

impl Display for Rune {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", Self::tag())
    }
}

impl Display for Char {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", Self::tag())
    }
}

impl Display for Byte {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", Self::tag())
    }
}

/// A measured length in a given [`Unit`].
///
/// A bare `usize` converts to `Length<Rune>` via [`From`]; use the
/// [`IntoLength`] helpers for explicit units. Supports arithmetic with
/// [`Length`], [`Weight`], and `usize` in the same unit, plus comparison
/// against `usize`.
///
/// ```rust
/// use unicat::unicode::{IntoLength, Rune, Unit};
///
/// let budget = 10.runes();
/// assert_eq!(*budget, 10usize);
/// assert_eq!((budget + 5.runes()).to_string(), "15 runes");
/// assert_eq!(Rune::length_of(1).to_string(), "1 rune");
/// // A bare usize means runes:
/// let also: unicat::unicode::Length<Rune> = 10.into();
/// assert_eq!(also, budget);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Length<U: Unit>(usize, PhantomData<U>);

impl<U: Unit> Display for Length<U> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}{}",
            self.0,                             // "17", " ",
            U::tag(),                           // "rune"/"char"/"byte",
            if self.0 != 1 { "s" } else { "" }  // "s"; pluralize if not 1
        )
    }
}

impl<U: Unit> Deref for Length<U> {
    type Target = usize;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<U: Unit> Add for Length<U> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0, PhantomData)
    }
}

impl<U: Unit> AddAssign for Length<U> {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += *rhs;
    }
}

impl<U: Unit> Sub for Length<U> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0, PhantomData)
    }
}

impl<U: Unit> SubAssign for Length<U> {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= *rhs;
    }
}

impl<U: Unit> From<Weight<U>> for Length<U> {
    fn from(weight: Weight<U>) -> Self {
        *weight
    }
}

impl<U: Unit> Add<Weight<U>> for Length<U> {
    type Output = Self;

    fn add(self, rhs: Weight<U>) -> Self::Output {
        self + *rhs
    }
}

impl<U: Unit> Sub<Weight<U>> for Length<U> {
    type Output = Self;

    fn sub(self, rhs: Weight<U>) -> Self::Output {
        self - *rhs
    }
}

impl<U: Unit> Add<usize> for Length<U> {
    type Output = Self;

    fn add(self, rhs: usize) -> Self::Output {
        Self(*self + rhs, self.1)
    }
}

impl<U: Unit> Sub<usize> for Length<U> {
    type Output = Self;

    fn sub(self, rhs: usize) -> Self::Output {
        Self(*self - rhs, self.1)
    }
}

impl<U: Unit> PartialEq<usize> for Length<U> {
    fn eq(&self, other: &usize) -> bool {
        self.0 == *other
    }
}

impl<U: Unit> PartialOrd<usize> for Length<U> {
    fn partial_cmp(&self, other: &usize) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(other)
    }
}

/// Builds a [`Length`] in a chosen [`Unit`] from a `usize`.
///
/// ```rust
/// use unicat::unicode::IntoLength;
///
/// assert_eq!(64.bytes().to_string(), "64 bytes");
/// assert_eq!(80.chars().to_string(), "80 chars");
/// assert_eq!(10.runes().to_string(), "10 runes");
/// ```
pub trait IntoLength: Sized {
    /// Budget in UTF-8 bytes (`str::len`).
    ///
    /// ```rust
    /// use unicat::unicode::IntoLength;
    /// assert_eq!(*4.bytes(), 4usize);
    /// ```
    fn bytes(self) -> Length<Byte>;

    /// Budget in Unicode scalar values (`str::chars`).
    ///
    /// ```rust
    /// use unicat::unicode::IntoLength;
    /// assert_eq!(*4.chars(), 4usize);
    /// ```
    fn chars(self) -> Length<Char>;

    /// Budget in runes (extended grapheme clusters).
    ///
    /// ```rust
    /// use unicat::unicode::IntoLength;
    /// assert_eq!(*4.runes(), 4usize);
    /// ```
    fn runes(self) -> Length<Rune>;
}

impl IntoLength for usize {
    fn bytes(self) -> Length<Byte> {
        Byte::length_of(self)
    }

    fn chars(self) -> Length<Char> {
        Char::length_of(self)
    }

    fn runes(self) -> Length<Rune> {
        Rune::length_of(self)
    }
}

impl From<usize> for Length<Rune> {
    fn from(len: usize) -> Self {
        Rune::length_of(len)
    }
}

impl<U: Unit> From<Length<U>> for usize {
    fn from(len: Length<U>) -> Self {
        *len
    }
}

/// Measures each rune's [`Weight`] in turn (double-ended).
///
/// Each item is one rune's count in `U` plus its byte length; summing the
/// iterator gives the whole string's [`Weight`]. Splitting is always on rune
/// boundaries regardless of `U`.
///
/// ```rust
/// use std::iter::Sum;
/// use unicat::unicode::{Rune, Weight, weigh};
///
/// let total = weigh("hello").sum::<Weight<Rune>>();
/// assert_eq!(*total, 5);
/// assert_eq!(weigh::<Rune>("e\u{301}b").count(), 2); // one combining rune + b
/// ```
pub fn weigh<U: Unit>(subject: &str) -> impl DoubleEndedIterator<Item = Weight<U>> {
    dissect(subject).map(|g| g.weight())
}

/// Splits a string into runes (extended grapheme clusters).
///
/// Yields one [`Grapheme`] per rune, in order (double-ended). Measuring is
/// generic over [`Unit`]; use [`Grapheme::weight`] for the count in a given
/// unit.
///
/// ```rust
/// use unicat::unicode::dissect;
///
/// let runes: Vec<&str> = dissect("e\u{301}b").map(|g| g.as_str()).collect();
/// assert_eq!(runes, vec!["e\u{301}", "b"]);
/// // Double-ended: the last rune comes first in reverse.
/// assert_eq!(
///     dissect("ab").rev().map(|g| g.as_str()).collect::<Vec<_>>(),
///     vec!["b", "a"]
/// );
/// ```
pub fn dissect<'a>(subject: &'a str) -> impl DoubleEndedIterator<Item = Grapheme<'a>> {
    subject.graphemes(true).map(Grapheme)
}

/// One rune (extended grapheme cluster) borrowed from the source string.
///
/// Obtained from [`dissect`]; derefs to the rune's `&str` and can be
/// measured with [`Grapheme::length_in`] / [`Grapheme::weight`].
///
/// ```rust
/// use unicat::unicode::{Byte, Char, Rune, dissect};
///
/// let g = dissect("e\u{301}").next().unwrap();
/// assert_eq!(g.as_str(), "e\u{301}");
/// assert_eq!(*g.length_in::<Rune>(), 1);
/// assert_eq!(*g.length_in::<Char>(), 2);
/// assert_eq!(*g.length_in::<Byte>(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grapheme<'a>(&'a str);

impl<'a> Grapheme<'a> {
    /// The underlying rune text.
    ///
    /// ```rust
    /// use unicat::unicode::dissect;
    /// assert_eq!(dissect("hi").next().unwrap().as_str(), "h");
    /// ```
    pub fn as_str(&self) -> &'a str {
        self.0
    }

    /// Count of units in this rune (always `1` for [`Rune`]).
    ///
    /// ```rust
    /// use unicat::unicode::{Char, dissect};
    /// let g = dissect("\u{1F980}").next().unwrap(); // 🦀: 1 rune, 1 char, 4 bytes
    /// assert_eq!(*g.length_in::<Char>(), 1);
    /// ```
    pub fn length_in<U: Unit>(&self) -> Length<U> {
        let count = match U::tag() {
            UnitTag::Rune => 1,
            UnitTag::Char => self.chars().count(),
            UnitTag::Byte => self.len(),
        };
        U::length_of(count)
    }

    /// [`Weight`] of this rune: the count in `U` plus its byte length.
    ///
    /// ```rust
    /// use unicat::unicode::{Byte, Rune, dissect};
    /// let w = dissect("a").next().unwrap().weight::<Rune>();
    /// assert_eq!(*w, 1);
    /// assert_eq!(*w.bytes(), 1);
    /// let wb = dissect("\u{1F980}").next().unwrap().weight::<Byte>();
    /// assert_eq!(*wb, 4);
    /// assert_eq!(*wb.bytes(), 4);
    /// ```
    pub fn weight<U: Unit>(&self) -> Weight<U> {
        Weight(self.length_in(), self.length_in::<Byte>())
    }
}

impl<'a> AsRef<str> for Grapheme<'a> {
    fn as_ref(&self) -> &str {
        self.0
    }
}

impl<'a> Deref for Grapheme<'a> {
    type Target = &'a str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Measured weight of consumed text: the count in `U` plus its byte length.
///
/// Produced by [`weigh`] and [`Grapheme::weight`]; accumulates with `+`/`-`
/// and compares against [`Length`]`<U>` (the unit count only). Displays as
/// `"3 runes (5 bytes)"`, or just `"5 bytes"` for [`Byte`].
///
/// ```rust
/// use unicat::unicode::{Byte, Rune, Weight, weigh};
///
/// let total = weigh("hi").sum::<Weight<Rune>>();
/// assert_eq!(total.to_string(), "2 runes (2 bytes)");
/// let bytes = weigh::<Byte>("hi").sum::<Weight<Byte>>();
/// assert_eq!(bytes.to_string(), "2 bytes");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Weight<U: Unit>(Length<U>, Length<Byte>);

impl<U: Unit> Weight<U> {
    /// Creates a new `Weight` from the given unit length and byte length.
    pub fn new(len: Length<U>, bytes: Length<Byte>) -> Self {
        Self(len, bytes)
    }

    /// Byte length of the consumed text.
    ///
    /// ```rust
    /// use unicat::unicode::{Rune, dissect};
    /// let w = dissect("\u{1F980}").next().unwrap().weight::<Rune>();
    /// assert_eq!(*w.bytes(), 4);
    /// ```
    pub fn bytes(&self) -> Length<Byte> {
        self.1
    }
}

impl<U: Unit> Display for Weight<U> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match U::tag() {
            UnitTag::Byte => write!(f, "{}", self.0),
            _ => write!(f, "{} ({})", self.0, self.1),
        }
    }
}

impl<U: Unit> Deref for Weight<U> {
    type Target = Length<U>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<U: Unit> Sum for Weight<U> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |acc, item| acc + item)
    }
}

impl<U: Unit> Add for Weight<U> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(*self + *rhs, self.1 + rhs.1)
    }
}

impl<U: Unit> AddAssign for Weight<U> {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
        self.1 += rhs.1;
    }
}

impl<U: Unit> Sub for Weight<U> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(*self - *rhs, self.1 - rhs.1)
    }
}

impl<U: Unit> SubAssign for Weight<U> {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
        self.1 -= rhs.1;
    }
}

impl<U: Unit> PartialEq<Length<U>> for Weight<U> {
    fn eq(&self, other: &Length<U>) -> bool {
        self.0 == *other
    }
}

impl<U: Unit> PartialOrd<Length<U>> for Weight<U> {
    fn partial_cmp(&self, other: &Length<U>) -> Option<cmp::Ordering> {
        self.0.partial_cmp(other)
    }
}
