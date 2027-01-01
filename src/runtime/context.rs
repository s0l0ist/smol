use std::cell::{Cell, RefCell};
use std::fmt;
use std::marker::PhantomData;

use super::Handle;

thread_local! {
    static CURRENT_RUNTIME: RefCell<Option<Handle>> = const { RefCell::new(None) };
    static BLOCKING_ALLOWED: Cell<bool> = const { Cell::new(true) };
    static COOP_WORKER_INDEX: Cell<Option<usize>> = const { Cell::new(None) };
    static IN_BLOCK_IN_PLACE: Cell<bool> = const { Cell::new(false) };
}

/// Guard returned by [`Runtime::enter`](super::Runtime::enter) and
/// [`Handle::enter`].
///
/// While this guard is alive, [`Handle::current`], [`Handle::try_current`], and
/// [`crate::spawn`] target the entered runtime. Dropping the guard restores the
/// previously active runtime context on the current thread.
pub struct EnterGuard {
    previous: Option<Handle>,
    previous_blocking_allowed: bool,
    _not_send: PhantomData<*const ()>,
}

impl Drop for EnterGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        let _ = CURRENT_RUNTIME.try_with(|cell| {
            *cell.borrow_mut() = previous;
        });
        let _ = BLOCKING_ALLOWED.try_with(|cell| {
            cell.set(self.previous_blocking_allowed);
        });
    }
}

impl fmt::Debug for EnterGuard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("EnterGuard").finish_non_exhaustive()
    }
}

pub(crate) fn enter(handle: Handle) -> EnterGuard {
    let previous = CURRENT_RUNTIME
        .try_with(|cell| cell.borrow_mut().replace(handle))
        .ok()
        .flatten();
    let previous_blocking_allowed = BLOCKING_ALLOWED
        .try_with(|cell| cell.replace(false))
        .unwrap_or(true);
    EnterGuard {
        previous,
        previous_blocking_allowed,
        _not_send: PhantomData,
    }
}

pub(crate) fn try_current() -> Option<Handle> {
    CURRENT_RUNTIME
        .try_with(|cell| cell.borrow().clone())
        .ok()
        .flatten()
}

pub(crate) fn set_thread_handle(handle: Option<Handle>) {
    let blocking_allowed = handle.is_none();
    let _ = CURRENT_RUNTIME.try_with(|cell| {
        *cell.borrow_mut() = handle;
    });
    let _ = BLOCKING_ALLOWED.try_with(|cell| {
        cell.set(blocking_allowed);
    });
}

pub(crate) fn set_coop_worker_index(index: Option<usize>) {
    let _ = COOP_WORKER_INDEX.try_with(|cell| {
        cell.set(index);
    });
}

pub(crate) fn is_blocking_allowed() -> bool {
    BLOCKING_ALLOWED.try_with(Cell::get).unwrap_or(true)
}

pub(crate) fn in_block_in_place() -> bool {
    IN_BLOCK_IN_PLACE.try_with(Cell::get).unwrap_or(false)
}

pub(crate) fn worker_index() -> Option<usize> {
    if in_block_in_place() {
        return None;
    }
    if let Some(index) = COOP_WORKER_INDEX.try_with(Cell::get).ok().flatten() {
        return Some(index);
    }
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    {
        ::preempt::current_worker_index()
    }
    #[cfg(not(all(any(unix, windows), feature = "preempt")))]
    {
        None
    }
}

pub(crate) struct BlockInPlaceGuard {
    previous_in_block_in_place: bool,
    previous_blocking_allowed: bool,
    _not_send: PhantomData<*const ()>,
}

impl BlockInPlaceGuard {
    pub(crate) fn enter() -> Self {
        let previous_in_block_in_place = IN_BLOCK_IN_PLACE
            .try_with(|cell| cell.replace(true))
            .unwrap_or(false);
        let previous_blocking_allowed = BLOCKING_ALLOWED
            .try_with(|cell| cell.replace(true))
            .unwrap_or(true);
        Self {
            previous_in_block_in_place,
            previous_blocking_allowed,
            _not_send: PhantomData,
        }
    }
}

impl Drop for BlockInPlaceGuard {
    fn drop(&mut self) {
        let _ = IN_BLOCK_IN_PLACE.try_with(|cell| {
            cell.set(self.previous_in_block_in_place);
        });
        let _ = BLOCKING_ALLOWED.try_with(|cell| {
            cell.set(self.previous_blocking_allowed);
        });
    }
}
