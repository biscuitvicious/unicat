use std::{borrow::Cow, ops::ControlFlow};

use super::{
    Delimit,
    unicode::{Byte, Glyph, IntoLength, Length, Weight, runes},
};

/// Types that can be used as input to [`Truncate`].
pub trait TruncateSubject<'a> {
    type Output;

    fn enforce<G: Glyph>(self, truncate: &Truncate<G>) -> Self::Output;
}

impl<'a> TruncateSubject<'a> for &'a str {
    type Output = Cow<'a, str>;

    fn enforce<G: Glyph>(self, truncate: &Truncate<G>) -> Self::Output {
        truncate.curtail_str(self)
    }
}

impl<'a> TruncateSubject<'a> for &'a String {
    type Output = Cow<'a, str>;

    fn enforce<G: Glyph>(self, truncate: &Truncate<G>) -> Self::Output {
        truncate.curtail_str(self)
    }
}

impl<'a> TruncateSubject<'a> for String {
    type Output = String;

    fn enforce<G: Glyph>(self, truncate: &Truncate<G>) -> Self::Output {
        truncate.curtail(self)
    }
}

impl<'a> TruncateSubject<'a> for &'a mut String {
    type Output = &'a mut String;

    fn enforce<G: Glyph>(self, truncate: &Truncate<G>) -> Self::Output {
        truncate.curtail_mut(self)
    }
}

pub trait JoinTruncate<'a>: IntoIterator<Item = &'a str> + Sized {
    /// Join items with a delimiter, truncating the result if it exceeds a
    /// maximum length (in runes by default).
    ///
    /// Note: Runes are what we normally think of as distinct "letters" in text,
    /// however it is _not_ the same thing as `String::chars()` even though
    /// under many common circumstances it will align.
    ///
    /// Postconditions:
    /// - The returned string will have at most the budget specified by
    ///   `truncate`, measured in the corresponding unit (runes by default).
    fn join_enforce<G: Glyph>(self, delimiter: &'a str, truncate: &Truncate<G>) -> String;
}

impl<'a, I> JoinTruncate<'a> for I
where
    I: IntoIterator<Item = &'a str>,
{
    fn join_enforce<G: Glyph>(self, delimiter: &'a str, truncate: &Truncate<G>) -> String {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Truncate<G: Glyph> {
    /// No truncation. Pass-through; read full lines without any modification.
    #[default]
    None,

    /// Truncate to the given max length, _less_ the provided overflow mark
    /// which is embedded at the truncation point and counts towards the limit.
    ///
    /// The resulting string will unconditionally be at most the max length,
    /// _including_ any overflow mark / ellipsis.
    At(Length<G>, Overflow),
}

impl<G: Glyph> Truncate<G> {
    /// No truncation. Pass-through.
    pub const fn none() -> Self {
        Truncate::None
    }

    /// Construct a truncation policy with the given truncation length and
    /// [`Overflow::Ellipsis`] (`…`) to mark the truncation point.
    ///
    /// When `G = Runes`, a bare `usize` works directly:
    /// ```ignore
    /// Truncate::at(256)
    /// ```
    /// For other glyph units, pass an explicit [`Length`]:
    /// ```ignore
    /// Truncate::at(64.bytes())
    /// Truncate::at(80.chars())
    /// ```
    /// Override the default ellipsis with [`.with()`](Self::overflow).
    pub fn at(index: impl Into<Length<G>>) -> Self {
        Truncate::At(index.into(), Overflow::Ellipsis)
    }

    /// Override the overflow mark on a truncation policy.
    ///
    /// On [`Truncate::None`], returns `None` unchanged (overflow is
    /// irrelevant).
    /// On [`Truncate::At`], replaces the mark.
    ///
    /// ```ignore
    /// Truncate::at(256)                        // Ellipsis (default)
    /// Truncate::at(256).with(Overflow::Cut)
    /// Truncate::at(256).with(Overflow::Mark("..."))
    /// ```
    pub fn with(self, overflow: Overflow) -> Self {
        match self {
            Truncate::None => Truncate::None,
            Truncate::At(len, _) => Truncate::At(len, overflow),
        }
    }

    pub fn new_buffer(&self) -> TruncateBuffer<G> {
        TruncateBuffer {
            state: self.new_state(),
            result: String::new(),
        }
    }

    pub fn new_state(&self) -> TruncateState<G> {
        match self {
            Truncate::None => TruncateState::max(),
            &Truncate::At(index, overflow) => TruncateState::new(index, overflow),
        }
    }

    /// Apply a truncation policy to a `&str`, returning a borrowed `Cow` when
    /// no truncation is needed — avoids unnecessary allocation when the string
    /// already fits.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Glyph`] is counted towards the `max_len` (runes, chars, or bytes).
    ///
    /// Postcondition:
    /// - The returned string will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
    pub fn curtail_str<'a>(&self, subject: &'a str) -> Cow<'a, str> {
        match self.new_state().assume(subject) {
            EnsureTruncate::None => Cow::Borrowed(subject),
            EnsureTruncate::At(index, mark) => Cow::Borrowed(&subject[..index]) + mark,
        }
    }

    /// Apply a truncation policy to a `String`, returning the modified
    /// `String` back.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Glyph`] is counted towards the `max_len` (runes, chars, or bytes).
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

    /// In-place truncation. O(1) amortized — reuses the existing buffer.
    ///
    /// When truncating, this method uses [`String::truncate`] to shorten the
    /// string, then appends the overflow mark, if any.
    ///
    /// All modes always split at rune boundaries regardless of what type of
    /// [`Glyph`] is counted towards the `max_len` (runes, chars, or bytes).
    ///
    /// Postcondition:
    /// - The returned string will have at most the length specified by the
    ///   [`Truncate`]'s `max_length`: [`Length`]<[`Glyph`]>, measured in the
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
    /// Postconditions:
    /// - The returned string will have at most the length specified by the
    ///   truncate's [`Length`], measured in the corresponding unit.
    pub fn join_str<'a, I>(self, values: I, delimiter: &'a str) -> String
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut buffer = self.new_buffer();
        for value in values.into_iter().delimit(delimiter) {
            match buffer.append(value) {
                ControlFlow::Continue(_) => {}
                ControlFlow::Break(_) => break,
            }
        }
        buffer.into_string()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Overflow {
    // Clean cut at the max length (at most), with no marks or ellipses.
    #[default]
    Cut,

    /// Use an ellipsis to mark truncation, embedding `'…'` (U+2026,
    /// HORIZONTAL ELLIPSIS) at the end of the string.
    ///
    /// ```ignore
    /// Truncate::at(256).with(Overflow::Ellipsis)
    /// ```
    Ellipsis,

    /// Display a custom mark at truncation site. Any string is a valid mark.
    ///
    /// ```ignore
    /// Truncate::at(256).with(Overflow::Mark("<<<"))
    /// ```
    Mark(&'static str),
}

impl Overflow {
    pub fn mark(self) -> &'static str {
        match self {
            Overflow::Cut => "",
            Overflow::Ellipsis => "…",
            Overflow::Mark(m) => m,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TruncateBuffer<G: Glyph> {
    state: TruncateState<G>,
    result: String,
}

impl<G: Glyph> TruncateBuffer<G> {
    fn append(&mut self, item: impl AsRef<str>) -> ControlFlow<()> {
        let item = item.as_ref();

        match self.state.assume(item) {
            EnsureTruncate::None => {
                self.result.push_str(item);
                ControlFlow::Continue(())
            }
            EnsureTruncate::At(index, mark) => {
                if index <= self.result.len() {
                    self.result.truncate(index);
                } else {
                    self.result.push_str(&item[..index - self.result.len()]);
                }
                self.result.push_str(mark);
                ControlFlow::Break(())
            }
        }
    }

    fn into_string(self) -> String {
        self.result
    }
}

/// Stateful truncation planning.
///
/// This encapsulates the logic for Pass 1 (full budget fit) and Pass 2 (mark
/// reservation) into a single pass, while allowing incremental updates to the
/// subject string.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TruncateState<G: Glyph> {
    // Total budget
    max_len: Length<G>,

    // The mark to append after the content, potentially itself truncated.
    // Always `'static` — all current marks are string literals.
    //
    // Invariants:
    // - mark.len() <= truncate.overflow.mark().len()
    // - mark_weight <= max_len
    mark: &'static str,
    mark_weight: Weight<G>,

    // Running state
    //
    // Invariant: <= max_len
    weight: Weight<G>,

    // Pass 2 boundary: last byte offset that fits within the max truncation
    // length.
    //
    // Invariant: <= max_len_on_truncate
    truncate_at: Length<Byte>,
}

impl<G: Glyph> TruncateState<G> {
    fn new(max_len: impl Into<Length<G>>, overflow: Overflow) -> Self {
        // Mark weight analysis (Pass 2 boundary) -- measure how much space the
        // mark would take if it were to be appended because of truncation
        //
        // Measurement is done in reverse so that if we have to truncate the
        // mark, we truncate from the right end of the mark leftwards, so that
        // the right end of the mark aligns with the right end of the output
        //
        // Prepare such a truncated mark in advance so that if we end up having
        // to truncate, we can append the truncated version of the mark directly
        let max_len = max_len.into();
        let mark = overflow.mark();

        let (Ok(mark_weight) | Err(mark_weight)) =
            runes(mark).try_rfold(Weight::default(), |max_so_far, next_rune| {
                Some(max_so_far + next_rune)
                    .filter(|&next_max| next_max <= max_len)
                    .ok_or(max_so_far)
            });

        let truncate_mark_at = mark.len() - *mark_weight.bytes();

        Self {
            max_len,
            mark: &mark[truncate_mark_at..],
            mark_weight,
            ..Self::default()
        }
    }

    fn max() -> TruncateState<G> {
        TruncateState::new(usize::MAX.glyphs(), Overflow::Cut)
    }

    /// Update the state with text that is to be appended to the end of the
    /// current result, returning a [`CheckResult`] advising the required
    /// action.
    ///
    /// Returns `CheckResult::At` if truncation is required, otherwise
    /// `CheckResult::None`.
    fn assume(&mut self, subject: &str) -> EnsureTruncate {
        for next_rune in runes(subject) {
            let next_weight = self.weight + next_rune;

            // Check full budget (Pass 1)
            if next_weight > self.max_len {
                return EnsureTruncate::At(*self.truncate_at, self.mark);
            }

            // Check content budget (Pass 2)
            if next_weight <= self.max_len - self.mark_weight {
                self.truncate_at = next_weight.bytes();
            }

            self.weight = next_weight;
        }
        EnsureTruncate::None
    }
}

/// Result of checking whether text fits within the truncation budget.
#[derive(Debug)]
enum EnsureTruncate {
    None,
    At(usize, &'static str),
}

#[cfg(test)]
mod tests {
    use super::{super::unicode::Rune, *};
    use std::borrow::Cow;
    use unicode_segmentation::UnicodeSegmentation;

    // --- Truncate::apply ---

    #[test]
    fn test_truncation_none_returns_borrowed() {
        let policy = Truncate::<Rune>::None;
        let result = policy.curtail_str("hello world");
        assert_eq!(result, "hello world");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_none_returns_borrowed_on_long_input() {
        let policy = Truncate::<Rune>::None;
        let long = "x".repeat(10_000);
        let result = policy.curtail_str(&long);
        assert_eq!(result, long);
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_at_short_enough_returns_borrowed() {
        let policy = Truncate::At(10.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_at_exact_fit_returns_borrowed() {
        let policy = Truncate::At(5.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_at_too_long_truncates_silently() {
        let policy = Truncate::At(5.into(), Overflow::Cut);
        let result = policy.curtail_str("hello world");
        // Cut has empty mark, so truncated slice stays Borrowed.
        assert_eq!(result, Cow::Borrowed("hello"));
    }

    #[test]
    fn test_truncation_at_zero_produces_empty() {
        let policy = Truncate::At(0.into(), Overflow::Cut);
        let result = policy.curtail_str("hello");
        // Cut has empty mark, so truncated slice stays Borrowed.
        assert_eq!(result, Cow::Borrowed(""));
    }

    #[test]
    fn test_truncation_ellipsis_short_enough_returns_borrowed() {
        let policy = Truncate::At(10.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_ellipsis_exact_fit_returns_borrowed() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello");
        assert_eq!(result, "hello");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_ellipsis_too_long_appends_dots() {
        let policy = Truncate::At(8.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello world");
        // 8 runes total: 7 content + "…" (1) = "hello w…"
        assert_eq!(result, "hello w…");
        assert_eq!(result.chars().count(), 8);
        assert_eq!(result, Cow::Owned::<str>("hello w…".to_string()));
    }

    #[test]
    fn test_truncation_ellipsis_result_never_exceeds_max() {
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
    fn test_truncation_ellipsis_custom_mark() {
        let policy = Truncate::At(7.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("hello world");
        // 7 chars total: 6 content + "…" (1) = "hello …"
        assert_eq!(result, "hello …");
        assert_eq!(result.chars().count(), 7);
    }

    #[test]
    fn test_truncation_at_unicode_chars_not_bytes() {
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
    fn test_truncation_ellipsis_unicode_chars_not_bytes() {
        let policy = Truncate::At(3.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("🦀🦀🦀🦀");
        // 3 chars total: 2 content + "…" (1) = "🦀🦀…"
        assert_eq!(result, "🦀🦀…");
        assert_eq!(result.chars().count(), 3);
    }

    #[test]
    fn test_truncation_at_empty_input() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_ellipsis_empty_input() {
        let policy = Truncate::At(5.into(), Overflow::Ellipsis);
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn test_truncation_none_empty_input() {
        let policy = Truncate::<Rune>::None;
        let result = policy.curtail_str("");
        assert_eq!(result, "");
        assert!(matches!(result, std::borrow::Cow::Borrowed(_)));
    }

    // --- truncate ---

    #[test]
    fn test_truncate_short_enough_returns_unchanged() {
        assert_eq!(Truncate::at(10).curtail_str("hello").into_owned(), "hello");
    }

    #[test]
    fn test_truncate_exact_fit_returns_unchanged() {
        assert_eq!(Truncate::at(5).curtail_str("hello").into_owned(), "hello");
    }

    #[test]
    fn test_truncate_too_long_appends_ellipsis() {
        // 8 runes total: 7 content + "…" (1) = "hello w…"
        let result = Truncate::at(8).curtail_str("hello world").into_owned();
        assert_eq!(result, "hello w…");
        assert_eq!(result.graphemes(true).count(), 8);
    }

    #[test]
    fn test_truncate_max_length_zero() {
        let result = Truncate::at(0).curtail_str("hello").into_owned();
        assert_eq!(result, "");
    }

    #[test]
    fn test_truncate_max_length_less_than_ellipsis() {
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
    fn test_truncate_ellipsis_longer_than_max_produces_suffix_of_ellipsis() {
        let result = Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_str("abc")
            .into_owned();
        // Mark "xyz" (3 runes) exceeds budget of 1 — trimmed from the end.
        assert_eq!(result, "z");
    }

    #[test]
    fn test_truncate_empty_input() {
        assert_eq!(Truncate::at(5).curtail_str("").into_owned(), "");
    }

    #[test]
    fn test_truncate_unicode_chars_not_bytes() {
        // "🦀🦀🦀🦀" = 4 runes, 16 bytes. Ellipsis "…" = 1 rune.
        let result = Truncate::at(3).curtail_str("🦀🦀🦀🦀").into_owned();
        assert_eq!(result, "🦀🦀…");
        assert_eq!(result.graphemes(true).count(), 3);
    }

    #[test]
    fn test_truncate_postcondition_never_exceeds_max() {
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
    fn test_truncate_combining_mark_not_split() {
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
    fn test_truncate_precomposed_equals_decomposed() {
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
    fn test_truncate_multiple_combining_marks() {
        // "e" + combining acute + combining diaeresis = 3 scalar values, 1 extended
        // grapheme.
        let triple = "e\u{0301}\u{0308}";
        assert_eq!(triple.chars().count(), 3, "3 scalar values");
        assert_eq!(triple.graphemes(true).count(), 1, "1 extended grapheme");

        let result = Truncate::at(1).curtail_str(triple).into_owned();
        assert_eq!(result, "e\u{0301}\u{0308}", "all combining marks preserved");
    }

    #[test]
    fn test_truncate_regional_indicator_flag_is_one_grapheme() {
        // 🇬🇧 = two regional indicator scalar values → 1 extended grapheme.
        let flag = "\u{1F1EC}\u{1F1E7}";
        assert_eq!(flag.chars().count(), 2, "2 scalar values");
        assert_eq!(flag.graphemes(true).count(), 1, "1 extended grapheme");

        let result = Truncate::at(1).curtail_str(flag).into_owned();
        assert_eq!(result, flag, "flag must not be split");
    }

    #[test]
    fn test_truncate_emoji_skin_tone_one_grapheme() {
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
    fn test_truncate_zwj_sequence_one_grapheme() {
        // 👨‍👩‍👧 = man + ZWJ + woman + ZWJ + girl = 5 scalar values, 1 extended grapheme.
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
        assert_eq!(family.chars().count(), 5);
        assert_eq!(family.graphemes(true).count(), 1);

        let result = Truncate::at(1).curtail_str(family).into_owned();
        assert_eq!(result, family, "ZWJ sequence must not be split");
    }

    #[test]
    fn test_truncation_apply_preserves_combining_marks() {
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
    fn test_truncation_apply_preserves_flag() {
        // 🇬🇧ab = 4 scalar values, 3 runes.
        let flag_and_text = "\u{1F1EC}\u{1F1E7}ab";
        let policy = Truncate::at(2);
        let result = policy.curtail_str(flag_and_text);
        // 2 runes: 1 for flag + 1 for "…" (mark claims 1 rune from budget)
        assert_eq!(result, "\u{1F1EC}\u{1F1E7}…");
    }

    #[test]
    fn test_truncation_apply_ellipsis_with_combining_marks() {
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
    fn test_truncating_join_grapheme_aware() {
        // Each item is a combining-mark sequence: 1 grapheme, 2 scalar values each.
        let items = ["e\u{0301}", "a\u{0300}", "o\u{0302}"]; // é, à, ô
        let result = Truncate::at(10).join_str(items, " ");
        // "é à ô" = 5 graphemes, fits in 10.
        assert_eq!(*runes(&result).sum::<Weight<Rune>>(), 5);
        assert!(result.contains("e\u{0301}"), "é base+accent preserved");
        assert!(result.contains("a\u{0300}"), "à base+accent preserved");
        assert!(result.contains("o\u{0302}"), "ô base+accent preserved");
    }

    #[test]
    fn test_truncating_join_does_not_split_grapheme() {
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

    // --- apply_mut (in-place) ---

    #[test]
    fn test_apply_mut_noop_when_fits() {
        let mut s = String::from("hello");
        let cap = s.capacity();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_truncates_and_appends_mark() {
        let mut s = String::from("hello world");
        Truncate::at(8).curtail_mut(&mut s);
        assert_eq!(s, "hello w…");
        assert_eq!(s.graphemes(true).count(), 8);
    }

    #[test]
    fn test_apply_mut_cut_no_mark() {
        let mut s = String::from("hello world");
        Truncate::at(5).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.graphemes(true).count(), 5);
    }

    #[test]
    fn test_apply_mut_never_is_noop() {
        let mut s = String::from("hello world this is very long");
        let original = s.clone();
        Truncate::<Rune>::none().curtail_mut(&mut s);
        assert_eq!(s, original);
    }

    #[test]
    fn test_apply_mut_mark_exceeds_budget() {
        let mut s = String::from("hello world");
        // Mark "xyz" is 3 runes, budget is 1 — only fits "z"
        Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_mut(&mut s);
        assert_eq!(s, "z");
        assert_eq!(s.graphemes(true).count(), 1);
    }

    #[test]
    fn test_apply_mut_empty_string() {
        let mut s = String::new();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "");
    }

    #[test]
    fn test_apply_mut_zero_budget() {
        let mut s = String::from("hello");
        Truncate::at(0).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_apply_mut_preserves_capacity() {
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
    fn test_apply_mut_grapheme_boundary_combining_mark() {
        // é (decomposed) = e + U+0301 = 1 grapheme, 2 scalar values
        let mut s = String::from("e\u{0301}xyz");
        Truncate::at(2).curtail_mut(&mut s);
        // 2 runes: é (1) + … (1) = "é…"
        assert_eq!(s, "e\u{0301}…");
        assert_eq!(s.graphemes(true).count(), 2);
    }

    #[test]
    fn test_apply_mut_grapheme_boundary_flag() {
        // 🇬🇧 = 2 scalar values, 1 grapheme
        let mut s = String::from("\u{1F1EC}\u{1F1E7}ab");
        Truncate::at(2).curtail_mut(&mut s);
        // 2 runes: 🇬🇧 (1) + … (1) = "🇬🇧…"
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}…");
        assert_eq!(s.graphemes(true).count(), 2);
    }

    #[test]
    fn test_apply_mut_exact_fit_is_noop() {
        let mut s = String::from("abc");
        let cap = s.capacity();
        Truncate::at(3).curtail_mut(&mut s);
        assert_eq!(s, "abc");
        assert_eq!(s.capacity(), cap);
    }

    // --- apply_mut: behavioral parity ---

    #[test]
    fn test_apply_mut_parity_with_apply() {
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

    // --- apply_mut: budget boundary sweeps ---

    #[test]
    fn test_apply_mut_budget_sweep_ellipsis() {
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
    fn test_apply_mut_budget_sweep_cut() {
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
    fn test_apply_mut_budget_sweep_custom_mark() {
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
    fn test_apply_mut_budget_sweep_multibyte() {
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

    // --- apply_mut: custom marks ---

    #[test]
    fn test_apply_mut_custom_mark_triple_dot() {
        let mut s = String::from("hello world");
        Truncate::at(8)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, "hello...");
        assert_eq!(s.graphemes(true).count(), 8);
    }

    #[test]
    fn test_apply_mut_custom_mark_empty_is_like_cut() {
        let mut s = String::from("hello world");
        Truncate::at(5).with(Overflow::Mark("")).curtail_mut(&mut s);
        assert_eq!(s, "hello");
        assert_eq!(s.graphemes(true).count(), 5);
    }

    #[test]
    fn test_apply_mut_custom_mark_long() {
        let mut s = String::from("hello world");
        Truncate::at(10)
            .with(Overflow::Mark("::::"))
            .curtail_mut(&mut s);
        // 10 runes: 6 content + "::::" (4) = "hello ::::"
        assert_eq!(s, "hello ::::");
        assert_eq!(s.graphemes(true).count(), 10);
    }

    // --- apply_mut: mark boundary cases ---

    #[test]
    fn test_apply_mut_budget_equals_mark_length() {
        // Budget 1, mark "…" (1 rune) — no room for content
        let mut s = String::from("hello");
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(s, "…");
    }

    #[test]
    fn test_apply_mut_budget_less_than_mark_length() {
        // Budget 2, mark "..." (3 runes) — trimmed mark
        let mut s = String::from("hello");
        Truncate::at(2)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, "..");
    }

    #[test]
    fn test_apply_mut_budget_zero_with_ellipsis() {
        // Budget 0 — mark "…" (1 rune) exceeds budget, trimmed to empty
        let mut s = String::from("hello");
        Truncate::at(0).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_apply_mut_budget_zero_with_cut() {
        let mut s = String::from("hello");
        Truncate::at(0).with(Overflow::Cut).curtail_mut(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn test_apply_mut_budget_one_with_triple_dot_mark() {
        // Budget 1, mark "..." (3 runes) — trimmed to "."
        let mut s = String::from("hello");
        Truncate::at(1)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s, ".");
    }

    // --- apply_mut: capacity preservation ---

    #[test]
    fn test_apply_mut_capacity_preserved_ellipsis() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(5).curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_capacity_preserved_cut() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(5).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_capacity_preserved_custom_mark() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(8)
            .with(Overflow::Mark("..."))
            .curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_capacity_preserved_mark_too_big() {
        let mut s = String::from("hello world foo bar baz");
        let cap = s.capacity();
        Truncate::at(1)
            .with(Overflow::Mark("xyz"))
            .curtail_mut(&mut s);
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_capacity_preserved_noop() {
        let mut s = String::from("short");
        let cap = s.capacity();
        Truncate::at(100).curtail_mut(&mut s);
        assert_eq!(s, "short");
        assert_eq!(s.capacity(), cap);
    }

    // --- apply_mut: grapheme boundary safety ---

    #[test]
    fn test_apply_mut_combining_mark_not_split() {
        let mut s = String::from("e\u{0301}"); // é (decomposed)
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "e\u{0301}",
            "combining mark must not be severed from base"
        );
    }

    #[test]
    fn test_apply_mut_multiple_combining_marks() {
        // Budget 1 + Ellipsis = 0 room for content, so use Cut to preserve the
        // grapheme.
        let mut s = String::from("e\u{0301}\u{0308}xyz"); // e + acute + diaeresis
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "e\u{0301}\u{0308}", "all combining marks preserved");
    }

    #[test]
    fn test_apply_mut_precomposed_equals_decomposed() {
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
    fn test_apply_mut_flag_not_split() {
        let mut s = String::from("\u{1F1EC}\u{1F1E7}"); // 🇬🇧
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}", "flag must not be split");
    }

    #[test]
    fn test_apply_mut_skin_tone_not_split() {
        let mut s = String::from("\u{1F44D}\u{1F3FB}"); // 👍🏻
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "\u{1F44D}\u{1F3FB}",
            "skin tone must not be split from base"
        );
    }

    #[test]
    fn test_apply_mut_zwj_sequence_not_split() {
        let mut s = String::from("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"); // 👨‍👩‍👧
        Truncate::at(1).curtail_mut(&mut s);
        assert_eq!(
            s, "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
            "ZWJ sequence must not be split"
        );
    }

    #[test]
    fn test_apply_mut_combining_mark_with_cut() {
        let mut s = String::from("e\u{0301}xyz");
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "e\u{0301}", "combining mark preserved even with Cut");
    }

    #[test]
    fn test_apply_mut_flag_with_cut() {
        let mut s = String::from("\u{1F1EC}\u{1F1E7}ab");
        Truncate::at(1).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "\u{1F1EC}\u{1F1E7}", "flag preserved even with Cut");
    }

    // --- apply_mut: multi-byte content ---

    #[test]
    fn test_apply_mut_multibyte_crabs() {
        let mut s = String::from("🦀🦀🦀🦀");
        Truncate::at(3).curtail_mut(&mut s);
        assert_eq!(s, "🦀🦀…");
        assert_eq!(s.graphemes(true).count(), 3);
    }

    #[test]
    fn test_apply_mut_mixed_ascii_and_multibyte() {
        let mut s = String::from("hello🦀world");
        Truncate::at(6).curtail_mut(&mut s);
        // Budget 6, mark 1 rune, content max 5: "hello" + "…" = "hello…"
        assert_eq!(s, "hello…");
        assert_eq!(s.graphemes(true).count(), 6);
    }

    #[test]
    fn test_apply_mut_multibyte_cut_at_boundary() {
        let mut s = String::from("🦀🦀🦀");
        Truncate::at(2).with(Overflow::Cut).curtail_mut(&mut s);
        assert_eq!(s, "🦀🦀");
        // Verify it's valid UTF-8
        assert!(s.is_char_boundary(s.len()));
    }

    // --- apply_mut: repeated mutation ---

    #[test]
    fn test_apply_mut_repeated_truncation_ellipsis() {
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
    fn test_apply_mut_repeated_truncation_cut() {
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
    fn test_apply_mut_repeated_mixed_modes() {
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

    // --- apply_mut: exact fit edge cases ---

    #[test]
    fn test_apply_mut_exact_fit_consumes_mark_space() {
        // Budget 10, mark "…" (1 rune), content "0123456789" (10 runes)
        // Content fits within budget by consuming the mark's reserved space
        let mut s = String::from("0123456789");
        let cap = s.capacity();
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "0123456789");
        assert_eq!(s.capacity(), cap);
    }

    #[test]
    fn test_apply_mut_one_over_exact_fit_truncates() {
        // Budget 10, mark "…" (1 rune), content "0123456789A" (11 runes)
        // One over — must truncate to 9 content + mark
        let mut s = String::from("0123456789A");
        Truncate::at(10).curtail_mut(&mut s);
        assert_eq!(s, "012345678…");
        assert_eq!(s.graphemes(true).count(), 10);
    }

    #[test]
    fn test_apply_mut_exact_fit_with_custom_mark() {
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

    // --- truncating_join ---

    #[test]
    fn test_truncating_join_fits() {
        let result = Truncate::at(100).join_str(["a", "b", "c"], ", ");
        assert_eq!(result, "a, b, c");
    }

    #[test]
    fn test_truncating_join_truncates() {
        let result = Truncate::at(12).join_str(["hello", "world", "foo"], ", ");
        assert!(
            result.graphemes(true).count() <= 12,
            "Result '{}' exceeds budget",
            result
        );
        assert!(result.ends_with("…"));
    }

    #[test]
    fn test_truncating_join_empty_items() {
        let items: Vec<&str> = vec![];
        let result = Truncate::at(100).join_str(items, ", ");
        assert_eq!(result, "");
    }

    #[test]
    fn test_truncating_join_single_item_too_long() {
        let result = Truncate::at(5).join_str(["superlongstring"], ", ");
        assert!(
            result.graphemes(true).count() <= 5,
            "Result '{}' exceeds budget",
            result
        );
        assert!(result.ends_with("…") || result.graphemes(true).count() <= 5);
    }

    #[test]
    fn test_truncating_join_exact_fit() {
        let result = Truncate::at(3).join_str(["abc"], ", ");
        assert_eq!(result, "abc");
    }

    #[test]
    fn test_truncating_join_max_length_zero() {
        let result = Truncate::at(0).join_str(["hello"], ", ");
        assert!(result.is_empty(), "Result should be empty");
    }

    #[test]
    fn test_truncating_join_postcondition_never_exceeds_max() {
        // Stress test the postcondition with various inputs
        for max_len in 0..30 {
            let result = Truncate::at(max_len)
                .join_str(["alpha", "bravo", "charlie", "delta", "echo"], ", ");
            assert!(
                *runes(&result).sum::<Weight<Rune>>() <= max_len,
                "max_len={}, result='{}' (runes={})",
                max_len,
                result,
                *runes(&result).sum::<Weight<Rune>>()
            );
        }
    }

    #[test]
    fn test_truncating_join_utf8_boundary_safety() {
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
    fn test_truncating_join_utf8_truncate_safety() {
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
        assert_eq!(*runes(&result).sum::<Weight<Rune>>(), 4);
        assert_eq!(result, "🦀,🦀.");
    }

    // --- JoinTruncate extension trait ---

    #[test]
    fn test_truncating_join_on_slice_str() {
        let result: String = ["alpha", "bravo", "charlie"].join_enforce(", ", &Truncate::at(20));
        assert_eq!(result, "alpha, bravo, charl…");
    }

    // --- Truncate::apply overloads ---

    #[test]
    fn test_apply_str_ref_returns_cow() {
        let result = Truncate::at(5).curtail_str("hello world");
        assert!(matches!(result, Cow::Owned(_)));
        assert_eq!(result, "hell…");
    }

    #[test]
    fn test_apply_str_ref_no_truncation_returns_borrowed() {
        let result = Truncate::at(100).curtail_str("hello");
        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_apply_string_returns_string() {
        let result = Truncate::at(5).curtail(String::from("hello world"));
        assert_eq!(result, "hell…");
    }

    #[test]
    fn test_apply_string_no_truncation_reuses_buffer() {
        let input = String::from("hello");
        let cap = input.capacity();
        let result = Truncate::at(100).curtail(input);
        assert_eq!(result, "hello");
        assert_eq!(result.capacity(), cap); // same buffer reused
    }
}
