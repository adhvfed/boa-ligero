use std::{cell::Cell, collections::VecDeque};

use crate::{
    builtins::{Array, iterable::IteratorRecord},
    native_function::{CoroutineBranch, CoroutineState, NativeCoroutine},
};

/// The two buffering policies in the [Iterator Chunking proposal][spec].
///
/// [spec]: https://tc39.es/proposal-iterator-chunking/
#[derive(Clone, Copy)]
pub(crate) enum Chunking {
    Chunks,
    Windows { allow_partial: bool },
}

impl Chunking {
    pub(crate) fn coroutine(self, iterated: IteratorRecord, size: usize) -> NativeCoroutine {
        let allow_partial = match self {
            Self::Chunks => true,
            Self::Windows { allow_partial } => allow_partial,
        };
        // The size can be 2^32 - 1 even for an empty iterator. Grow only as
        // values arrive, and keep the buffer in the traced coroutine state.
        NativeCoroutine::from_copy_closure_with_captures(
            move |completion, state, context| {
                let Some((mut iterated, mut buffer)) = state.take() else {
                    return CoroutineState::Break(Ok(()));
                };
                iterated.if_abrupt_close_iterator(completion, context)?;

                while let Some(value) = iterated.step_value(context).branch()? {
                    iterated.consume_loop_iteration(context).branch()?;
                    if buffer.len() == size {
                        buffer.pop_front();
                    }
                    buffer.push_back(value);
                    if buffer.len() == size {
                        let array = match self {
                            Self::Chunks => {
                                Array::create_array_from_list(buffer.drain(..), context)
                            }
                            Self::Windows { .. } => {
                                Array::create_array_from_list(buffer.iter().cloned(), context)
                            }
                        };
                        state.set(Some((iterated, buffer)));
                        return CoroutineState::Continue(array.into());
                    }
                }

                // Exhaustion is final even if we yield once more. A subsequent
                // return() must not close the exhausted source. A full buffer
                // here is a window that has already been yielded.
                if allow_partial && !buffer.is_empty() && buffer.len() < size {
                    let array = Array::create_array_from_list(buffer, context);
                    return CoroutineState::Continue(array.into());
                }
                CoroutineState::Break(Ok(()))
            },
            Cell::new(Some((iterated, VecDeque::new()))),
        )
    }
}
