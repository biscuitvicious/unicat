# unicat

Unicode-aware strings: measuring, truncating, zero-copy ropes, and `CString` conversion.

## Modules

- **`unicode`** — count text in runes (grapheme clusters), `char`s, or bytes (`Length`), split it into runes (`dissect`), and measure it (`weigh`).
- **`trunc`** — cap text at a `Truncate` budget with an `Overflow` mark via `Truncate::curtail_str`, `Truncate::curtail`, `Truncate::curtail_mut`, or `Truncate::join_str`.
- **`ffi`** — fallible `CString` conversions (`TryIntoCString`).
- **`rope`** — zero-copy composition and sub-slicing over borrowed chunks (`Rope` / `RopeVec` for `&str`, `ByteRope` / `ByteRopeVec` for `&[u8]`).

## Example

```rust
use unicat::{Rope, Truncate, unicode::IntoLength};

assert_eq!(Truncate::at(5).curtail_str("hello world"), "hell\u{2026}");
assert_eq!(Truncate::at(4).curtail_str("hello"), "hel\u{2026}");

let rope = Rope::from_slice(&["hello ", "world"]);
assert_eq!(rope.slice(3..8), "lo wo");
```

## License

[MIT](LICENSE)
