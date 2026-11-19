use std::{
    cmp,
    fmt::{self, Debug, Display, Formatter},
    hash::Hash,
    iter::Sum,
    marker::PhantomData,
    ops::{Add, AddAssign, Deref, DerefMut, Sub, SubAssign},
};

use unicode_segmentation::UnicodeSegmentation;

/// Enumerates the different types of glyphs we can count and split on.
///
/// We always split on rune boundaries (extended grapheme clusters), even if we
/// measure and count Unicode scalar values or UTF-8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GlyphTag {
    /// Count and split on runes (extended grapheme clusters) — what we
    /// normally think of as the individual letters & symbols of our written
    /// alphabets.
    Rune,

    /// Count Unicode scalar values (`chars()`), splitting at rune boundaries.
    Char,

    /// Count UTF-8 bytes, splitting at rune boundaries.
    Byte,
}

impl Display for GlyphTag {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            GlyphTag::Rune => write!(f, "rune"),
            GlyphTag::Char => write!(f, "char"),
            GlyphTag::Byte => write!(f, "byte"),
        }
    }
}

pub trait Glyph: Sized + Copy + Clone + Display + Debug + Default + Eq + PartialEq + Hash {
    fn tag() -> GlyphTag;

    fn of(len: usize) -> Length<Self> {
        Length(len, PhantomData::<Self>)
    }

    fn len(grapheme: &str) -> Length<Self> {
        match Self::tag() {
            GlyphTag::Rune => 1,
            GlyphTag::Char => grapheme.chars().count(),
            GlyphTag::Byte => grapheme.len(),
        }
        .glyphs()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rune;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Char;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Byte;

impl Glyph for Rune {
    fn tag() -> GlyphTag {
        GlyphTag::Rune
    }
}

impl Glyph for Char {
    fn tag() -> GlyphTag {
        GlyphTag::Char
    }
}

impl Glyph for Byte {
    fn tag() -> GlyphTag {
        GlyphTag::Byte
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

/// Unicode length measurement: how we count "length" for a given unit.
///
/// Defaults to runes via [`From<usize>`].
/// Use the [`IntoLength`] extension methods on `usize` for explicit modes:
///
/// ```ignore
/// 10              // → Length<Rune>(10) (default)
/// 10.runes()      // → Length<Rune>(10)
/// 10.chars()      // → Length<Char>(10)
/// 10.bytes()      // → Length<Byte>(10)
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Length<G: Glyph>(usize, PhantomData<G>);

impl<G: Glyph> Display for Length<G> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}{}",
            self.0,                             // "17", " ",
            G::tag(),                           // "rune"/"char"/"byte",
            if self.0 != 1 { "s" } else { "" }  // "s"; pluralize if not 1
        )
    }
}

impl<G: Glyph> Deref for Length<G> {
    type Target = usize;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<G: Glyph> Add for Length<G> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.add(*rhs)
    }
}

impl<G: Glyph> AddAssign for Length<G> {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += *rhs;
    }
}

impl<G: Glyph> Sub for Length<G> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self.sub(*rhs)
    }
}

impl<G: Glyph> SubAssign for Length<G> {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= *rhs;
    }
}

impl<G: Glyph> From<Weight<G>> for Length<G> {
    fn from(weight: Weight<G>) -> Self {
        *weight
    }
}

impl<G: Glyph> Add<Weight<G>> for Length<G> {
    type Output = Self;

    fn add(self, rhs: Weight<G>) -> Self::Output {
        self + *rhs
    }
}

impl<G: Glyph> Sub<Weight<G>> for Length<G> {
    type Output = Self;

    fn sub(self, rhs: Weight<G>) -> Self::Output {
        self - *rhs
    }
}

impl<G: Glyph> Add<usize> for Length<G> {
    type Output = Self;

    fn add(self, rhs: usize) -> Self::Output {
        Self(*self + rhs, self.1)
    }
}

impl<G: Glyph> Sub<usize> for Length<G> {
    type Output = Self;

    fn sub(self, rhs: usize) -> Self::Output {
        Self(*self - rhs, self.1)
    }
}

impl<G: Glyph> PartialEq<usize> for Length<G> {
    fn eq(&self, other: &usize) -> bool {
        self.0 == *other
    }
}

impl<G: Glyph> PartialOrd<usize> for Length<G> {
    fn partial_cmp(&self, other: &usize) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(other)
    }
}

/// Extension trait for constructing [`Length`] from `usize` literals.
///
/// ```ignore
/// use unicat::unicode::IntoLength;
/// let byte_budget = 64.bytes();     // Length<Byte>(64)
/// let char_budget = 80.chars();     // Length<Char>(80)
/// ```
pub trait IntoLength: Sized {
    /// Budget in UTF-8 bytes.
    fn bytes(self) -> Length<Byte>;

    /// Budget in Unicode scalar values (`chars()`).
    fn chars(self) -> Length<Char>;

    /// Budget in runes (extended grapheme clusters).
    fn runes(self) -> Length<Rune>;

    /// Budget in glyph `G`
    fn glyphs<G: Glyph>(self) -> Length<G>;
}

impl IntoLength for usize {
    fn bytes(self) -> Length<Byte> {
        Byte::of(self)
    }

    fn chars(self) -> Length<Char> {
        Char::of(self)
    }

    fn runes(self) -> Length<Rune> {
        Rune::of(self)
    }

    fn glyphs<G: Glyph>(self) -> Length<G> {
        G::of(self)
    }
}

impl From<usize> for Length<Rune> {
    fn from(len: usize) -> Self {
        Rune::of(len)
    }
}

impl<G: Glyph> From<Length<G>> for usize {
    fn from(glyphs: Length<G>) -> Self {
        *glyphs
    }
}

/// Returns an iterator over the [`Weight`]s of the runes (extended grapheme
/// clusters) in the given string. Each [`Weight`] of the iterator provides the
/// number of glyphs (runes/chars/bytes) as well as the byte length of the
/// rune.
pub fn runes<G: Glyph>(subject: &str) -> impl DoubleEndedIterator<Item = Weight<G>> {
    subject
        .graphemes(true)
        .map(|grapheme| RuneGlyph(grapheme).weight())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RuneGlyph<'a>(&'a str);

impl<'a> RuneGlyph<'a> {
    fn weight<G: Glyph>(&self) -> Weight<G> {
        Weight(G::len(self.0), self.0.len().bytes())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Weight<G: Glyph>(Length<G>, Length<Byte>);

impl<G: Glyph> Weight<G> {
    pub fn bytes(&self) -> Length<Byte> {
        self.1
    }
}

impl<G: Glyph> Display for Weight<G> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match G::tag() {
            GlyphTag::Rune | GlyphTag::Char => write!(f, "{}/{}", self.0, self.1),
            GlyphTag::Byte => write!(f, "{}", self.0),
        }
    }
}

impl<G: Glyph> Deref for Weight<G> {
    type Target = Length<G>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<G: Glyph> DerefMut for Weight<G> {
    fn deref_mut(&mut self) -> &mut Length<G> {
        &mut self.0
    }
}

impl<G: Glyph> Sum for Weight<G> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |acc, item| acc + item)
    }
}

impl<G: Glyph> Add for Weight<G> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(*self + *rhs, self.1 + rhs.1)
    }
}

impl<G: Glyph> AddAssign for Weight<G> {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
        self.1 += rhs.1;
    }
}

impl<G: Glyph> Sub for Weight<G> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(*self - *rhs, self.1 - rhs.1)
    }
}

impl<G: Glyph> SubAssign for Weight<G> {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
        self.1 -= rhs.1;
    }
}

impl<G: Glyph> PartialEq<Length<G>> for Weight<G> {
    fn eq(&self, other: &Length<G>) -> bool {
        self.0 == *other
    }
}

impl<G: Glyph> PartialOrd<Length<G>> for Weight<G> {
    fn partial_cmp(&self, other: &Length<G>) -> Option<cmp::Ordering> {
        self.0.partial_cmp(other)
    }
}
