use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

#[derive(Default)]
struct QueueState {
    next_ticket: u64,
    serving: u64,
    active: usize,
    cancelled: BTreeSet<u64>,
    /// The active generations per backend — tracked only under the
    /// tenant-concurrency switch (the conflict matrix's input).
    active_backends: std::collections::HashMap<String, usize>,
}

pub(crate) struct FifoQueue {
    state: Mutex<QueueState>,
    changed: Condvar,
    max_active: NonZeroUsize,
    /// The tenant-concurrency switch (2.1.0): when ON, a generation whose
    /// backend differs from every ACTIVE generation may run in parallel
    /// (the conflict matrix — different devices never contend for the same
    /// compute resource, measured 2026-12-28); same-backend generations
    /// serialize exactly as the 2.0.0 queue did. OFF = the backend tag is
    /// ignored entirely and the queue is the historical global FIFO.
    resource_aware: bool,
}

impl FifoQueue {
    /// Builds the concurrency-limited FIFO queue; a zero limit is rejected
    /// (at least one generation must be able to run).
    pub(crate) fn new(max_active: usize) -> Result<Self, String> {
        Self::with_mode(max_active, false)
    }

    /// Builds the queue with the tenant-concurrency switch.
    pub(crate) fn with_mode(max_active: usize, resource_aware: bool) -> Result<Self, String> {
        let max_active = NonZeroUsize::new(max_active)
            .ok_or_else(|| "Maximum concurrent generations must be greater than 0.".to_string())?;
        Ok(Self {
            state: Mutex::new(QueueState::default()),
            changed: Condvar::new(),
            max_active,
            resource_aware,
        })
    }

    /// Takes the next ticket number (wrapping) and returns a cancellable
    /// ticket; nothing is reserved until the ticket is acquired.
    pub(crate) fn enqueue(self: &Arc<Self>) -> QueueTicket {
        let mut state = self.lock_state();
        let number = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        QueueTicket {
            queue: Arc::clone(self),
            number,
            acquired: false,
        }
    }

    /// Blocks until the ticket is at the head AND an active slot is free
    /// AND (under the switch) no active generation holds the same backend.
    /// Cancelled tickets are skipped only when they reach the head, so later
    /// requests can never jump the queue; every state change wakes all waiters.
    fn acquire_inner(
        self: &Arc<Self>,
        mut ticket: QueueTicket,
        backend: Option<String>,
    ) -> QueueGuard {
        let mut state = self.lock_state();
        // Ticket order preserves FIFO fairness while active tracks the configured parallelism limit.
        // 票号顺序保证 FIFO 公平性，active 则记录当前并行推理数量。
        while state.serving != ticket.number
            || state.active >= self.max_active.get()
            || self.backend_blocked(&state, &backend)
        {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.active += 1;
        if let Some(backend) = &backend {
            *state.active_backends.entry(backend.clone()).or_insert(0) += 1;
        }
        state.serving = state.serving.wrapping_add(1);
        advance_cancelled(&mut state);
        ticket.acquired = true;
        drop(ticket);
        self.changed.notify_all();
        QueueGuard {
            queue: Arc::clone(self),
            backend,
        }
    }

    /// The conflict matrix at acquire time: under the switch, a generation
    /// waits while another active generation holds its backend (same-device
    /// tenants serialize — different devices never contend for the same
    /// compute resource).
    fn backend_blocked(&self, state: &QueueState, backend: &Option<String>) -> bool {
        self.resource_aware
            && backend
                .as_ref()
                .is_some_and(|backend| state.active_backends.get(backend).copied().unwrap_or(0) > 0)
    }

    /// Marks a ticket cancelled — a head ticket advances immediately, others
    /// join the cancelled set for later skipping.
    fn cancel(&self, ticket: u64) {
        let mut state = self.lock_state();
        if state.serving == ticket {
            state.serving = state.serving.wrapping_add(1);
            advance_cancelled(&mut state);
        } else {
            state.cancelled.insert(ticket);
        }
        self.changed.notify_all();
    }

    /// Mutex lock with poisoned-lock recovery.
    fn lock_state(&self) -> MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Skips abandoned tickets only while they sit at the head of the serving
/// line.
fn advance_cancelled(state: &mut QueueState) {
    // Skip abandoned tickets only when they reach the head, so later requests cannot jump the queue.
    // 只有取消票到达队首时才跳过，避免后续请求越过仍在等待的请求。
    while state.cancelled.remove(&state.serving) {
        state.serving = state.serving.wrapping_add(1);
    }
}

pub(crate) struct QueueTicket {
    queue: Arc<FifoQueue>,
    number: u64,
    acquired: bool,
}

impl QueueTicket {
    /// Consumes the ticket into a queue guard — the point where the request
    /// starts holding one active generation slot. None = the historical
    /// serial semantics (the switch ignores the tag entirely); a Some
    /// backend opts into the conflict matrix under the switch.
    pub(crate) fn acquire_as(self, backend: Option<String>) -> QueueGuard {
        let queue = Arc::clone(&self.queue);
        queue.acquire_inner(self, backend)
    }
}

impl Drop for QueueTicket {
    /// An unacquired dropped ticket cancels itself, so abandoned requests never
    /// block the queue.
    fn drop(&mut self) {
        if !self.acquired {
            self.queue.cancel(self.number);
        }
    }
}

pub(crate) struct QueueGuard {
    queue: Arc<FifoQueue>,
    backend: Option<String>,
}

impl Drop for QueueGuard {
    /// Releases one active slot (and the backend's conflict-matrix entry)
    /// and wakes the waiters.
    fn drop(&mut self) {
        let mut state = self.queue.lock_state();
        state.active -= 1;
        if let Some(backend) = &self.backend {
            if let Some(count) = state.active_backends.get_mut(backend) {
                *count -= 1;
                if *count == 0 {
                    state.active_backends.remove(backend);
                }
            }
        }
        self.queue.changed.notify_all();
    }
}

impl Default for FifoQueue {
    /// One-slot queue — the default single-concurrent-generation posture.
    fn default() -> Self {
        Self::new(1).expect("one is a valid generation limit")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn serves_waiters_in_ticket_order() {
        let queue = Arc::new(FifoQueue::default());
        let first = queue.enqueue();
        let first_guard = first.acquire_as(None);
        let second = queue.enqueue();
        let third = queue.enqueue();
        let (tx, rx) = mpsc::channel();

        std::thread::scope(|scope| {
            let second_tx = tx.clone();
            scope.spawn(move || {
                let _guard = second.acquire_as(None);
                second_tx.send(2).unwrap();
            });
            scope.spawn(move || {
                let _guard = third.acquire_as(None);
                tx.send(3).unwrap();
            });
            drop(first_guard);
        });

        assert_eq!(rx.into_iter().collect::<Vec<_>>(), [2, 3]);
    }

    #[test]
    fn cancelled_request_does_not_block_following_requests() {
        let queue = Arc::new(FifoQueue::default());
        let first = queue.enqueue();
        let cancelled = queue.enqueue();
        let third = queue.enqueue();
        drop(cancelled);

        drop(first.acquire_as(None));
        drop(third.acquire_as(None));
    }

    #[test]
    fn permits_only_the_configured_number_of_active_tickets() {
        let queue = Arc::new(FifoQueue::new(2).unwrap());
        let first_guard = queue.enqueue().acquire_as(None);
        let second_guard = queue.enqueue().acquire_as(None);
        let third = queue.enqueue();
        let (started_tx, started_rx) = mpsc::channel();
        let (acquired_tx, acquired_rx) = mpsc::channel();

        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _guard = third.acquire_as(None);
                acquired_tx.send(()).unwrap();
            });
            started_rx.recv().unwrap();
            assert!(acquired_rx.recv_timeout(Duration::from_millis(50)).is_err());

            drop(first_guard);
            acquired_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("the third ticket should acquire the released slot");
            drop(second_guard);
            worker.join().unwrap();
        });
    }

    /// The conflict matrix under the switch: two same-backend tenants
    /// serialize even when a permit is free (the resource they'd contend
    /// for is the same); the release unblocks the waiter.
    #[test]
    fn same_backend_serializes_under_the_switch() {
        let queue = Arc::new(FifoQueue::with_mode(2, true).unwrap());
        let first_guard = queue.enqueue().acquire_as(Some("vulkan".into()));
        let (started_tx, started_rx) = mpsc::channel();
        let (acquired_tx, acquired_rx) = mpsc::channel();

        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _guard = queue.enqueue().acquire_as(Some("vulkan".into()));
                acquired_tx.send(()).unwrap();
            });
            started_rx.recv().unwrap();
            // A free permit exists (max 2, one active) — the same backend
            // blocks anyway.
            assert!(acquired_rx.recv_timeout(Duration::from_millis(50)).is_err());
            drop(first_guard);
            acquired_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("the release unblocks the same-backend waiter");
            worker.join().unwrap();
        });
    }

    /// Different-backend tenants share the window: both acquire with a
    /// free permit, no serialization (the measured-zero-interference
    /// property, encoded).
    #[test]
    fn different_backends_share_the_window() {
        let queue = Arc::new(FifoQueue::with_mode(2, true).unwrap());
        let first_guard = queue.enqueue().acquire_as(Some("vulkan".into()));
        let second_guard = queue.enqueue().acquire_as(Some("cpu".into()));
        // Both hold slots simultaneously — no drop needed to prove it.
        drop(first_guard);
        drop(second_guard);
    }

    /// Switch off: the backend tag is ignored — the historical global FIFO
    /// (max_active caps everything, backends never bypass).
    #[test]
    fn switch_off_keeps_the_global_fifo() {
        let queue = Arc::new(FifoQueue::with_mode(1, false).unwrap());
        let first_guard = queue.enqueue().acquire_as(Some("vulkan".into()));
        let (started_tx, started_rx) = mpsc::channel();
        let (acquired_tx, acquired_rx) = mpsc::channel();

        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _guard = queue.enqueue().acquire_as(Some("cpu".into()));
                acquired_tx.send(()).unwrap();
            });
            started_rx.recv().unwrap();
            // A DIFFERENT backend still waits: the switch is off.
            assert!(acquired_rx.recv_timeout(Duration::from_millis(50)).is_err());
            drop(first_guard);
            acquired_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("the release unblocks the waiter");
            worker.join().unwrap();
        });
    }

    #[test]
    fn rejects_a_zero_generation_limit() {
        assert!(FifoQueue::new(0).is_err());
    }
}
