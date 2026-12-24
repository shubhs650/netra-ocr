// SPDX-License-Identifier: Apache-2.0

//! Gives the workers something to do: pages first, and lines of another worker's page if there
//! are no more.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

pub enum Task<P, H> {
    Page(P),
    /// Another worker has more to do than it needs to do alone.
    Help(H),
}

pub struct Crew<P, H> {
    state: Mutex<State<P, H>>,
    workers: usize,
    limit: usize,
    has_task: Condvar,
    has_room: Condvar,
}

struct State<P, H> {
    pages: VecDeque<P>,
    calls: VecDeque<H>,
    /// Workers that wait for a task.
    idle: usize,
    is_closed: bool,
}

impl<P, H> Crew<P, H> {
    /// At most `limit` pages wait for the `workers`.
    pub fn new(workers: usize, limit: usize) -> Crew<P, H> {
        let state = State {
            pages: VecDeque::with_capacity(limit),
            calls: VecDeque::with_capacity(workers),
            idle: 0,
            is_closed: false,
        };
        Crew {
            state: Mutex::new(state),
            workers,
            limit,
            has_task: Condvar::new(),
            has_room: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<P, H>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for room and adds a page. After `close`, the page is dropped.
    pub fn add(&self, page: P) {
        let mut state = self.lock();
        while state.pages.len() >= self.limit && !state.is_closed {
            state = self.has_room.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if !state.is_closed {
            state.pages.push_back(page);
            self.has_task.notify_one();
        }
    }

    /// Says that no more pages come. The workers still do those that wait.
    pub fn close(&self) {
        self.lock().is_closed = true;
        self.has_task.notify_all();
        self.has_room.notify_all();
    }

    /// Hands a copy of `share` to every worker that has nothing to do.
    pub fn call(&self, share: &H)
    where
        H: Clone,
    {
        let mut state = self.lock();
        while state.idle > state.pages.len() + state.calls.len() {
            state.calls.push_back(share.clone());
            self.has_task.notify_one();
        }
    }

    /// A worker's next task. Waits for one, and returns `None` once no worker can get any more.
    pub fn next(&self) -> Option<Task<P, H>> {
        let mut state = self.lock();
        state.idle += 1;
        loop {
            if let Some(page) = state.pages.pop_front() {
                state.idle -= 1;
                self.has_room.notify_one();
                return Some(Task::Page(page));
            }
            if let Some(call) = state.calls.pop_front() {
                state.idle -= 1;
                return Some(Task::Help(call));
            }
            // A worker that is busy with a page may still call.
            if state.is_closed && state.idle == self.workers {
                self.has_task.notify_all();
                return None;
            }
            state = self.has_task.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}
