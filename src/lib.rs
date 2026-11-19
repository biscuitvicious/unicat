use std::iter::once;

pub mod ffi;
pub mod trunc;
pub mod unicode;

pub use ffi::*;
pub use trunc::*;
pub use unicode::*;

pub trait Delimit<T> {
    fn delimit(self, delimiter: T) -> impl Iterator<Item = T>;
}

impl<I, T> Delimit<T> for I
where
    I: IntoIterator<Item = T>,
    T: Copy,
{
    fn delimit(self, delimiter: T) -> impl Iterator<Item = T> {
        let mut first = true;
        self.into_iter().flat_map(move |item| {
            let prefix = if first {
                first = false;
                None
            } else {
                Some(delimiter)
            };
            prefix.into_iter().chain(once(item))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delimit_empty() {
        let items: Vec<i32> = vec![];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, Vec::<i32>::new());
    }

    #[test]
    fn test_delimit_single() {
        let items = vec![1];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, vec![1]);
    }

    #[test]
    fn test_delimit_multiple() {
        let items = vec![1, 2, 3];
        let delimited: Vec<i32> = items.delimit(0).collect();
        assert_eq!(delimited, vec![1, 0, 2, 0, 3]);
    }
}
