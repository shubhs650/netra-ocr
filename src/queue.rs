// SPDX-License-Identifier: Apache-2.0

//! A queue between threads that holds a limited number of items.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

pub struct Queue<T> {
    state: Mutex<State<T>>,
    limit: usize,
    has_item: Condvar,
    has_room: Condvar,
}

struct State<T> {
    items: VecDeque<T>,
    is_closed: bool,
}

impl<T> Queue<T> {
    pub fn new(limit: usize) -> Queue<T> {
        Queue {
            state: Mutex::new(State { items: VecDeque::new(), is_closed: false }),
            limit,
            has_item: Condvar::new(),
            has_room: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for room and adds an item. If the queue is closed, the item is dropped.
    pub fn push(&self, item: T) {
        let mut state = self.lock();
        while state.items.len() >= self.limit && !state.is_closed {
            state = self.has_room.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if !state.is_closed {
            state.items.push_back(item);
            self.has_item.notify_one();
        }
    }

    /// Waits for an item. Returns `None` once the queue is closed and empty.
    pub fn pop(&self) -> Option<T> {
        let mut state = self.lock();
        loop {
            if let Some(item) = state.items.pop_front() {
                self.has_room.notify_one();
                return Some(item);
            }
            if state.is_closed {
                return None;
            }
            state = self.has_item.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Lets the threads that wait go on. Items that are already in the queue can still be taken.
    pub fn close(&self) {
        self.lock().is_closed = true;
        self.has_item.notify_all();
        self.has_room.notify_all();
    }
}
