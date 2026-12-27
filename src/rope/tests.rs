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
