//! FFI utility traits and types for ergonomic conversion between Rust strings
//! and [`CString`].
//!
//! This module provides a set of traits that simplify the conversion of various
//! string-like types (e.g., [`String`], [`&str`], [`Path`], [`PathBuf`]) into
//! [`CString`], with support for both borrowing and consuming conversions, as
//! well as fluent error mapping to [`nix::Result`] and [`std::io::Result`].

use std::{
    borrow::Cow,
    ffi::{CString, NulError, OsStr, OsString},
    fmt::{self, Display},
    io,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    str,
};

use crate::rope::CRope;

// --- Core Traits ---

/// Base trait for fallible conversion into a [`CString`] by consuming `self`.
pub trait TryIntoCString: Sized {
    /// Attempts to convert `self` into a [`CString`].
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if the input contains a null byte.
    fn try_into_cstring(self) -> Result<CString, InteriorNulError>;
}

/// Extension trait providing convenience methods for [`TryIntoCString`].
///
/// This trait is automatically implemented for any type that implements
/// [`TryIntoCString`].
pub trait IntoCString: TryIntoCString {
    /// Converts `self` into a [`CString`], panicking if the conversion fails.
    ///
    /// # Panics
    /// Panics if the input contains a null byte.
    fn into_cstring(self) -> CString {
        self.try_into_cstring().unwrap_or_else(|e| panic!("{}", e))
    }
}

impl<T: TryIntoCString> IntoCString for T {}

/// Base trait for fallible conversion into a [`CString`] by borrowing `self`.
pub trait TryToCString {
    /// Attempts to convert `&self` into a [`CString`].
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if the data contains a null byte.
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError>;
}

/// Blanket implementation: if `&T` can be converted to [`CString`], then `T`
/// can be converted to [`CString`] by reference.
impl<T: ?Sized> TryToCString for T
where
    for<'a> &'a T: TryIntoCString,
{
    fn try_to_cstring(&self) -> Result<CString, InteriorNulError> {
        self.try_into_cstring()
    }
}

/// Extension trait providing convenience methods for [`TryToCString`].
///
/// This trait is automatically implemented for any type that implements
/// [`TryToCString`].
pub trait ToCString: TryToCString {
    /// Converts `&self` into a [`CString`], panicking if the conversion fails.
    ///
    /// # Panics
    /// Panics if the data contains a null byte.
    fn to_cstring(&self) -> CString {
        self.try_to_cstring().unwrap_or_else(|e| panic!("{}", e))
    }
}

impl<T: TryToCString> ToCString for T {}

/// Base trait for fallible conversion of an iterator into a [`Vec<CString>`].
pub trait TryIntoCStrings: Sized {
    /// Attempts to convert all items in `self` into [`CString`]s.
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if any item contains a null byte. The error
    /// will correspond to the first failure encountered.
    fn try_into_cstrings(self) -> Result<Vec<CString>, InteriorNulError>;
}

/// Extension trait providing convenience methods for [`TryIntoCStrings`].
///
/// This trait is automatically implemented for any type that implements
/// [`TryIntoCStrings`].
pub trait IntoCStrings: TryIntoCStrings {
    /// Converts all items in `self` into [`CString`]s, panicking if any
    /// conversion fails.
    ///
    /// # Panics
    /// Panics if any item contains a null byte.
    fn into_cstrings(self) -> Vec<CString> {
        self.try_into_cstrings().unwrap_or_else(|e| panic!("{}", e))
    }
}

impl<T: TryIntoCStrings> IntoCStrings for T {}

/// Base trait for fallible, zero-allocation conversion into a NUL-terminated
/// [`CRope`] by borrowing `self`.
pub trait TryToCRope {
    /// Attempts to view `&self` as a NUL-terminated [`CRope`] without allocating.
    ///
    /// # Errors
    /// Returns [`InteriorNulError`] if the data contains an interior null byte.
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError>;
}

/// Extension trait providing panicking convenience conversion into [`CRope`].
///
/// This trait is automatically implemented for any type that implements
/// [`TryToCRope`].
pub trait ToCRope: TryToCRope {
    /// Views `&self` as a NUL-terminated [`CRope`], panicking if the data
    /// contains an interior null byte.
    ///
    /// # Panics
    /// Panics if the data contains an interior null byte.
    fn to_crope(&self) -> CRope<'_> {
        self.try_to_crope().unwrap_or_else(|e| panic!("{}", e))
    }
}

impl<T: TryToCRope + ?Sized> ToCRope for T {}

// --- Error & Result Extensions ---

/// Error returned when a conversion to [`CString`] or [`CRope`] fails due to an
/// interior null byte.
#[derive(Debug, thiserror::Error)]
pub struct InteriorNulError {
    /// The position of the first null byte found.
    pub position: usize,
    /// The original bytes that caused the error.
    pub bytes: Vec<u8>,
}

impl Display for InteriorNulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "String contains null byte at position {} in data: '{:?}'",
            self.position,
            String::from_utf8_lossy(&self.bytes)
        )
    }
}

impl From<NulError> for InteriorNulError {
    fn from(e: NulError) -> Self {
        Self {
            position: e.nul_position(),
            bytes: e.into_vec(),
        }
    }
}

/// Extension trait for `Result<T, InteriorNulError>` to provide fluent error
/// mapping.
///
/// This allows for ergonomic conversion between string types and C-compatible
/// formats while matching the error handling patterns of the calling code
/// (e.g., [`nix`] or [`std::io`]).
///
/// # Example
/// ```ignore
/// use unicat::ffi::{TryToCString, CStringResultExt};
///
/// let c_path = "/tmp/file".try_to_cstring().nix()?;
/// ```
pub trait CStringResultExt<T> {
    /// Maps the error to [`nix::Error::EINVAL`].
    fn nix(self) -> nix::Result<T>;

    /// Maps the error to [`std::io::Error`] with
    /// [`std::io::ErrorKind::InvalidInput`].
    fn io(self) -> io::Result<T>;
}

impl<T> CStringResultExt<T> for Result<T, InteriorNulError> {
    fn nix(self) -> nix::Result<T> {
        self.map_err(|_| nix::errno::Errno::EINVAL)
    }

    fn io(self) -> io::Result<T> {
        self.map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }
}

// --- Implementations ---

impl TryIntoCString for String {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for &String {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.as_str().try_into_cstring()
    }
}

impl TryIntoCString for &str {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for Vec<u8> {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for &Vec<u8> {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.as_slice().try_into_cstring()
    }
}

impl TryIntoCString for &[u8] {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for PathBuf {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.into_os_string().into_encoded_bytes()).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for &PathBuf {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.as_path().try_into_cstring()
    }
}

impl TryIntoCString for &Path {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.as_os_str().as_bytes()).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for OsString {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.as_os_str().as_bytes()).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for &OsStr {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.as_bytes()).map_err(InteriorNulError::from)
    }
}

impl TryIntoCString for &OsString {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        self.as_os_str().try_into_cstring()
    }
}

impl<'a> TryIntoCString for Cow<'a, [u8]> {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.into_owned()).map_err(InteriorNulError::from)
    }
}

impl<'a> TryIntoCString for Cow<'a, str> {
    fn try_into_cstring(self) -> Result<CString, InteriorNulError> {
        CString::new(self.into_owned()).map_err(InteriorNulError::from)
    }
}

impl<I, T> TryIntoCStrings for I
where
    I: IntoIterator<Item = T>,
    T: TryIntoCString,
{
    fn try_into_cstrings(self) -> Result<Vec<CString>, InteriorNulError> {
        self.into_iter().map(|s| s.try_into_cstring()).collect()
    }
}

// --- TryToCRope Implementations ---

impl TryToCRope for str {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_bytes())
    }
}

impl TryToCRope for String {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_bytes())
    }
}

impl TryToCRope for [u8] {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self)
    }
}

impl<const N: usize> TryToCRope for [u8; N] {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_slice())
    }
}

impl TryToCRope for Vec<u8> {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_slice())
    }
}

impl TryToCRope for Path {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_os_str().as_bytes())
    }
}

impl TryToCRope for PathBuf {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_os_str().as_bytes())
    }
}

impl TryToCRope for OsStr {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_bytes())
    }
}

impl TryToCRope for OsString {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_bytes())
    }
}

impl TryToCRope for Cow<'_, str> {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_bytes())
    }
}

impl TryToCRope for Cow<'_, [u8]> {
    #[inline]
    fn try_to_crope(&self) -> Result<CRope<'_>, InteriorNulError> {
        CRope::try_from_bytes(self.as_ref())
    }
}

// --- CStr/CString -> String/str Implementations ---

#[allow(dead_code)]
fn from_utf8_lossy<F>(mut input: &[u8], mut push: F)
where
    F: FnMut(&str),
{
    loop {
        match str::from_utf8(input) {
            Ok(valid) => {
                push(valid);
                break;
            }

            Err(error) => {
                let (valid, invalid) = input.split_at(error.valid_up_to());

                unsafe { push(str::from_utf8_unchecked(valid)) }
                push("\u{FFFD}");

                if let Some(invalid_len) = error.error_len() {
                    input = &invalid[invalid_len..]
                } else {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_into_cstrings_normal() {
        let strs = vec!["hello".to_string(), "world".to_string()];
        let result = strs.into_cstrings();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].to_str().unwrap(), "hello");
        assert_eq!(result[1].to_str().unwrap(), "world");
    }

    #[test]
    fn test_into_cstrings_empty() {
        let strs: Vec<String> = vec![];
        let result = strs.into_cstrings();
        assert!(result.is_empty());
    }

    #[test]
    #[should_panic(expected = "String contains null byte at position 5")]
    fn test_into_cstring_with_null_byte_panics() {
        "hello\0world".into_cstring();
    }

    #[test]
    #[should_panic(expected = "String contains null byte at position 2")]
    fn test_into_cstrings_one_bad_apple_panics() {
        let strs = vec!["good", "ba\0d", "also_good"];
        strs.into_cstrings();
    }

    #[test]
    fn test_try_into_cstring_with_null_byte_fails() {
        let result = "hello\0world".try_to_cstring();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.position, 5);
        assert_eq!(err.bytes, b"hello\0world");
    }

    #[test]
    fn test_try_into_cstrings_one_bad_apple_fails() {
        let strs = vec!["good", "ba\0d", "also_good"];
        let result = strs.try_into_cstrings();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.position, 2);
        assert_eq!(err.bytes, b"ba\0d");
    }

    #[test]
    fn test_path_into_cstring() {
        let path = Path::new("/tmp/test.txt");
        let cstr = path.into_cstring();
        assert_eq!(cstr.to_str().unwrap(), "/tmp/test.txt");

        let path_buf = PathBuf::from("/etc/passwd");
        let cstr = path_buf.into_cstring();
        assert_eq!(cstr.to_str().unwrap(), "/etc/passwd");
    }

    #[test]
    fn test_paths_into_cstrings() {
        let paths = vec![Path::new("/a"), Path::new("/b")];
        let cstrs = paths.into_cstrings();
        assert_eq!(cstrs.len(), 2);
        assert_eq!(cstrs[0].to_str().unwrap(), "/a");
        assert_eq!(cstrs[1].to_str().unwrap(), "/b");
    }

    #[test]
    fn test_into_cstring_empty() {
        assert_eq!("".into_cstring().to_bytes_with_nul(), b"\0");
        assert_eq!(Path::new("").into_cstring().to_bytes_with_nul(), b"\0");
        assert_eq!(Vec::<u8>::new().into_cstring().to_bytes_with_nul(), b"\0");
    }

    #[test]
    fn test_into_cstring_invalid_utf8() {
        // CString doesn't care about UTF-8, only null bytes.
        let invalid_utf8 = b"\xFF\xFE\xFD";
        let cstr = invalid_utf8.into_cstring();
        assert_eq!(cstr.to_bytes(), invalid_utf8);
    }

    #[test]
    fn test_into_cstring_null_at_edges() {
        assert!("\0start".try_to_cstring().is_err());
        assert!("end\0".try_to_cstring().is_err());
    }

    #[test]
    fn test_into_cstring_cow() {
        let borrowed: Cow<'_, str> = Cow::Borrowed("hello");
        assert_eq!(borrowed.into_cstring().to_str().unwrap(), "hello");

        let owned: Cow<'_, str> = Cow::Owned("world".to_string());
        assert_eq!(owned.into_cstring().to_str().unwrap(), "world");

        let borrowed_bytes: Cow<'_, [u8]> = Cow::Borrowed(b"bytes");
        assert_eq!(borrowed_bytes.into_cstring().to_bytes(), b"bytes");
    }

    #[test]
    fn test_try_to_cstring_nix() {
        let result = "bad\0apple".try_to_cstring().nix();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), nix::Error::EINVAL);
    }

    #[test]
    fn test_into_cstrings_iterator_chain() {
        use std::iter::once;
        let iter = once("first").chain(once("second"));
        let result = iter.into_cstrings();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].to_str().unwrap(), "first");
        assert_eq!(result[1].to_str().unwrap(), "second");
    }

    #[test]
    fn test_try_into_cstrings_nix() {
        let strs = vec!["good", "ba\0d"];
        let result = strs.try_into_cstrings().nix();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), nix::Error::EINVAL);
    }

    #[test]
    fn test_try_into_cstrings_io() {
        let strs = vec!["good", "ba\0d"];
        let result = strs.try_into_cstrings().io();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn test_all_implementations_error_messages() {
        let input = "bad\0apple";
        let expected_msg = "String contains null byte at position 3 in data: '\"bad\\0apple\"'";

        // &str
        assert_eq!(
            input.try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );

        // String
        assert_eq!(
            input.to_string().try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );

        // Cow<'_, str>
        let cow_str: Cow<'_, str> = Cow::Borrowed(input);
        assert_eq!(
            cow_str.try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );

        // &[u8]
        assert_eq!(
            input.as_bytes().try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );

        // Vec<u8>
        assert_eq!(
            input
                .as_bytes()
                .to_vec()
                .try_to_cstring()
                .unwrap_err()
                .to_string(),
            expected_msg
        );

        // Cow<'_, [u8]>
        let cow_bytes: Cow<'_, [u8]> = Cow::Borrowed(input.as_bytes());
        assert_eq!(
            cow_bytes.try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );

        // &Path
        let path = Path::new(input);
        assert_eq!(path.try_to_cstring().unwrap_err().to_string(), expected_msg);

        // PathBuf
        let path_buf = PathBuf::from(input);
        assert_eq!(
            path_buf.try_to_cstring().unwrap_err().to_string(),
            expected_msg
        );
    }

    #[test]
    fn test_into_cstrings_error_propagation() {
        // When collecting results, it stops at the first error.
        let inputs = vec!["good", "bad\0", "another_bad\0"];
        let result = inputs.try_into_cstrings();

        assert!(result.is_err());
        let err = result.unwrap_err();

        // Should be the first error encountered
        assert_eq!(err.position, 3);
        assert_eq!(err.bytes, b"bad\0");
        assert_eq!(
            err.to_string(),
            "String contains null byte at position 3 in data: '\"bad\\0\"'"
        );
    }

    #[test]
    fn test_try_to_crope_all_types() {
        let s: &str = "hello";
        assert_eq!(s.try_to_crope().unwrap().to_vec(), b"hello\0");
        assert_eq!(s.to_crope().to_vec(), b"hello\0");

        let string = String::from("world");
        assert_eq!(string.try_to_crope().unwrap().to_vec(), b"world\0");

        let bytes: &[u8] = b"\xff\xfe";
        assert_eq!(bytes.try_to_crope().unwrap().to_vec(), b"\xff\xfe\0");

        let arr = b"abc";
        assert_eq!(arr.try_to_crope().unwrap().to_vec(), b"abc\0");

        let vec = b"vec".to_vec();
        assert_eq!(vec.try_to_crope().unwrap().to_vec(), b"vec\0");

        let path = Path::new("/tmp/x");
        assert_eq!(path.try_to_crope().unwrap().to_vec(), b"/tmp/x\0");

        let path_buf = PathBuf::from("/etc/hosts");
        assert_eq!(path_buf.try_to_crope().unwrap().to_vec(), b"/etc/hosts\0");

        let os_str = OsStr::new("osstr");
        assert_eq!(os_str.try_to_crope().unwrap().to_vec(), b"osstr\0");

        let os_string = OsString::from("osstring");
        assert_eq!(os_string.try_to_crope().unwrap().to_vec(), b"osstring\0");

        let cow_str: Cow<'_, str> = Cow::Borrowed("cow");
        assert_eq!(cow_str.try_to_crope().unwrap().to_vec(), b"cow\0");

        let cow_bytes: Cow<'_, [u8]> = Cow::Owned(b"cb".to_vec());
        assert_eq!(cow_bytes.try_to_crope().unwrap().to_vec(), b"cb\0");
    }

    #[test]
    fn test_try_to_crope_errors_and_result_ext() {
        let err = "bad\0apple".try_to_crope().unwrap_err();
        assert_eq!(err.position, 3);
        assert_eq!(err.bytes, b"bad\0apple");

        assert_eq!(
            "bad\0apple".try_to_crope().nix().unwrap_err(),
            nix::Error::EINVAL
        );
        assert_eq!(
            "bad\0apple".try_to_crope().io().unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    #[should_panic(expected = "String contains null byte at position 3")]
    fn test_to_crope_panics_on_interior_nul() {
        "foo\0bar".to_crope();
    }
}
