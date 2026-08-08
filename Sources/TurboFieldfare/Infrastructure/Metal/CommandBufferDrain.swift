import Foundation
import Metal

/// Drain bookkeeping for committed command buffers.
///
/// Metal has no cancellation: once `commit()` returns, the submission lives in
/// the driver and in the kernel. Dropping the Swift reference does not abort
/// it, it only loses the handle needed to wait for it. The single invariant
/// this file exists to enforce is therefore:
///
///   INV-1 (drain-before-unwind) — no function that has called `commit()` may
///   yield control (by `return`, by `throw`, or by unwinding) without having
///   waited for every command buffer it committed. Errors propagate *after*
///   the drain, never before.
///
/// A command buffer abandoned mid-flight keeps dereferencing whatever the CPU
/// does next to the buffers it reads; the resulting GPU fault wedges the
/// client's firmware channel, and the process then blocks in the kernel during
/// teardown (`?E`, unkillable, only a reboot clears it).

/// A committed command buffer we still owe a wait to.
///
/// The closures capture the command buffer, so tracking one also retains it.
/// `MTLCommandBuffer` is a protocol and Swift cannot retroactively conform a
/// protocol to another protocol, so a struct of closures is the seam that lets
/// this logic be tested without a GPU.
struct PendingCommandBuffer {
    private let waitFn: () -> Void
    private let errorFn: () -> (any Error)?

    init(_ cb: MTLCommandBuffer) {
        self.waitFn = cb.waitUntilCompleted
        self.errorFn = { cb.error }
    }

    /// Test seam: no Metal involved.
    init(wait: @escaping () -> Void,
         error: @escaping () -> (any Error)? = { nil }) {
        self.waitFn = wait
        self.errorFn = error
    }

    func wait() { waitFn() }

    var error: (any Error)? { errorFn() }
}

/// Command buffers this scope committed and has not waited for yet.
struct InFlightCommandBuffers {
    private var pending: [PendingCommandBuffer] = []

    /// Command buffers drained by `drainAll` while unwinding. Zero in normal
    /// operation; any other value means work was abandoned in flight.
    private(set) var orphanedDrainCount: Int = 0

    var count: Int { pending.count }
    var isEmpty: Bool { pending.isEmpty }

    mutating func track(_ cb: PendingCommandBuffer) {
        pending.append(cb)
    }

    /// Forget the tracked buffers without waiting. Only legal once the caller
    /// has established that they completed (same in-order queue, a later
    /// command buffer already waited on).
    mutating func untrackAll() {
        pending.removeAll(keepingCapacity: true)
    }

    /// Wait for every tracked buffer, in commit order, and return the first
    /// error seen.
    ///
    /// This never throws and never short-circuits: stopping at the first error
    /// would leave the remaining buffers unwaited, which is exactly the leak
    /// this type exists to prevent. Idempotent — a second call is a no-op.
    @discardableResult
    mutating func drainAll() -> (any Error)? {
        guard !pending.isEmpty else { return nil }
        orphanedDrainCount += pending.count
        var first: (any Error)?
        for cb in pending {
            cb.wait()
            if first == nil { first = cb.error }
        }
        pending.removeAll(keepingCapacity: true)
        return first
    }

    /// FIFO drain of the oldest tracked buffer. Waits before it can throw.
    mutating func drainFirst() throws {
        guard !pending.isEmpty else { return }
        let cb = pending.removeFirst()
        cb.wait()
        try checkCommandBufferError(cb.error)
    }
}

/// Wait until `queue` has finished everything committed to it, or until
/// `timeout` expires. Returns `false` on timeout, which means the queue is
/// wedged.
///
/// This is a teardown barrier, not a health check: it never throws. It works
/// without tracking anything because the queue is unique and in-order (see
/// `MetalContext`), so an empty command buffer committed last can only complete
/// after everything ahead of it.
///
/// The wait is bounded here — unlike the unbounded drain inside the pipeline,
/// where returning with work in flight *is* the bug — so that a pre-existing
/// wedge is reported instead of silently inherited.
func drainCommandQueue(_ queue: MTLCommandQueue,
                       timeout: DispatchTimeInterval) -> Bool {
    guard let cb = queue.makeCommandBuffer() else { return false }
    cb.label = "tf.drain.barrier"
    let done = DispatchSemaphore(value: 0)
    // Never throw from a completion handler: libdispatch cannot unwind an
    // exception through a block and would abort uncatchably. Signal only.
    cb.addCompletedHandler { _ in done.signal() }
    cb.commit()
    return done.wait(timeout: .now() + timeout) == .success
}

/// First non-nil error, having inspected every slot.
///
/// Enforces INV-5: an error on one command buffer must not prevent the others
/// in the same group from being inspected.
func firstCommandBufferError(_ errors: [(any Error)?]) -> (any Error)? {
    for error in errors {
        if let error { return error }
    }
    return nil
}
