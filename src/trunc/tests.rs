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
        let result =
            Truncate::at(max_len).join_str(["alpha", "bravo", "charlie", "delta", "echo"], ", ");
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
