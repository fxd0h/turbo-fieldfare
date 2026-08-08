import Foundation
import Testing

@testable import TurboFieldfare

/// Tier A: pure CPU. These use the `PendingCommandBuffer(wait:error:)` seam, so
/// no Metal device, no command queue, and no model are involved.
@Suite struct InFlightCommandBuffersTests {
    private enum SyntheticError: Error, Equatable {
        case first
        case second
    }

    /// Recording fake standing in for a committed command buffer.
    private final class FakeCommandBuffer: @unchecked Sendable {
        let name: String
        let error: (any Error)?
        private(set) var waitCount = 0
        private let log: Log

        final class Log: @unchecked Sendable {
            private(set) var waits: [String] = []
            private(set) var errorReads: [String] = []
            func recordWait(_ name: String) { waits.append(name) }
            func recordErrorRead(_ name: String) { errorReads.append(name) }
        }

        init(_ name: String, error: (any Error)? = nil, log: Log) {
            self.name = name
            self.error = error
            self.log = log
        }

        var pending: PendingCommandBuffer {
            PendingCommandBuffer(
                wait: {
                    self.waitCount += 1
                    self.log.recordWait(self.name)
                },
                error: {
                    self.log.recordErrorRead(self.name)
                    return self.error
                })
        }
    }

    /// The bug this test exists for: `finishPendingRoutedCommand` used to throw
    /// on the first failing buffer of the group and never inspect — let alone
    /// wait for — the other two.
    @Test func drainAllWaitsOnEveryBufferEvenWhenTheFirstFailed() {
        let log = FakeCommandBuffer.Log()
        let a = FakeCommandBuffer("a", error: SyntheticError.first, log: log)
        let b = FakeCommandBuffer("b", log: log)
        let c = FakeCommandBuffer("c", log: log)

        var inFlight = InFlightCommandBuffers()
        inFlight.track(a.pending)
        inFlight.track(b.pending)
        inFlight.track(c.pending)

        let error = inFlight.drainAll()

        #expect(log.waits == ["a", "b", "c"])
        #expect(a.waitCount == 1)
        #expect(b.waitCount == 1)
        #expect(c.waitCount == 1)
        #expect(error as? SyntheticError == .first)
        #expect(inFlight.isEmpty)
    }

    @Test func drainAllReturnsTheFirstErrorInCommitOrder() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        inFlight.track(FakeCommandBuffer("ok", log: log).pending)
        inFlight.track(FakeCommandBuffer("bad1", error: SyntheticError.first, log: log).pending)
        inFlight.track(FakeCommandBuffer("bad2", error: SyntheticError.second, log: log).pending)

        #expect(inFlight.drainAll() as? SyntheticError == .first)
        #expect(log.waits == ["ok", "bad1", "bad2"])
    }

    @Test func drainAllPreservesCommitOrder() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        for name in ["shared", "phase1Hit", "routed"] {
            inFlight.track(FakeCommandBuffer(name, log: log).pending)
        }
        inFlight.drainAll()
        #expect(log.waits == ["shared", "phase1Hit", "routed"])
    }

    @Test func drainAllIsIdempotent() {
        let log = FakeCommandBuffer.Log()
        let a = FakeCommandBuffer("a", error: SyntheticError.first, log: log)
        var inFlight = InFlightCommandBuffers()
        inFlight.track(a.pending)

        #expect(inFlight.drainAll() as? SyntheticError == .first)
        #expect(inFlight.drainAll() == nil)
        #expect(a.waitCount == 1)
        #expect(log.waits == ["a"])
    }

    /// Protects the happy path: `produceToken`'s `defer` runs on every token
    /// and must not touch the GPU when the pipeline drained normally.
    @Test func emptyDrainIsFree() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        #expect(inFlight.isEmpty)
        #expect(inFlight.drainAll() == nil)
        #expect(log.waits.isEmpty)
        #expect(inFlight.orphanedDrainCount == 0)
    }

    /// `untrackAll` is the normal-path exit: the buffers completed behind a
    /// later one the caller already waited on, so no wait is owed.
    @Test func untrackAllDropsWithoutWaitingAndLeavesOrphanCountAtZero() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        inFlight.track(FakeCommandBuffer("a", log: log).pending)
        inFlight.track(FakeCommandBuffer("b", log: log).pending)

        inFlight.untrackAll()

        #expect(inFlight.isEmpty)
        #expect(log.waits.isEmpty)
        #expect(inFlight.orphanedDrainCount == 0)
        #expect(inFlight.drainAll() == nil)
    }

    @Test func orphanedDrainCountAccumulatesOnlyWhatWasActuallyDrained() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        inFlight.track(FakeCommandBuffer("a", log: log).pending)
        inFlight.track(FakeCommandBuffer("b", log: log).pending)
        inFlight.drainAll()
        #expect(inFlight.orphanedDrainCount == 2)

        inFlight.track(FakeCommandBuffer("c", log: log).pending)
        inFlight.untrackAll()
        #expect(inFlight.orphanedDrainCount == 2)

        inFlight.track(FakeCommandBuffer("d", log: log).pending)
        inFlight.drainAll()
        #expect(inFlight.orphanedDrainCount == 3)
    }

    @Test func drainFirstIsFIFOAndWaitsBeforeThrowing() {
        let log = FakeCommandBuffer.Log()
        let a = FakeCommandBuffer("a", error: SyntheticError.first, log: log)
        let b = FakeCommandBuffer("b", log: log)
        var inFlight = InFlightCommandBuffers()
        inFlight.track(a.pending)
        inFlight.track(b.pending)

        #expect(throws: SyntheticError.self) {
            try inFlight.drainFirst()
        }
        // The wait happened before the throw was observed.
        #expect(log.waits == ["a"])
        #expect(a.waitCount == 1)
        // And the survivor is still tracked, so the caller's `defer` can drain it.
        #expect(inFlight.count == 1)

        try? inFlight.drainFirst()
        #expect(log.waits == ["a", "b"])
        #expect(inFlight.isEmpty)
    }

    @Test func drainFirstOnEmptyListIsANoOp() throws {
        var inFlight = InFlightCommandBuffers()
        try inFlight.drainFirst()
        #expect(inFlight.isEmpty)
    }

    /// Mirrors the prefill tile loop: bounded pending depth, a throw partway
    /// through, and a `defer` that must still wait for everything committed.
    /// Asserts the property that matters — waits == commits, always.
    @Test func tileLoopPatternWaitsForEveryCommitEvenWhenTheLoopThrows() {
        let log = FakeCommandBuffer.Log()
        let maxPendingDepth = 1
        var commits = 0
        var maxObservedInFlight = 0

        func runTiles(failingAtTile: Int) {
            var inFlight = InFlightCommandBuffers()
            defer { inFlight.drainAll() }
            for tile in 0..<8 {
                if tile == failingAtTile { return }  // stands in for a `throw`
                inFlight.track(FakeCommandBuffer("tile\(tile)", log: log).pending)
                commits += 1
                maxObservedInFlight = max(maxObservedInFlight, inFlight.count)
                while inFlight.count > maxPendingDepth {
                    try? inFlight.drainFirst()
                }
            }
            while !inFlight.isEmpty {
                try? inFlight.drainFirst()
            }
        }

        runTiles(failingAtTile: 5)

        #expect(commits == 5)
        #expect(log.waits.count == commits)
        #expect(log.waits == (0..<5).map { "tile\($0)" })
        #expect(maxObservedInFlight <= maxPendingDepth + 1)
    }

    @Test func tileLoopPatternDrainsRemainderWhenADrainItselfFails() {
        let log = FakeCommandBuffer.Log()
        var inFlight = InFlightCommandBuffers()
        // Tile 0 faulted; draining it throws. Tiles 1 and 2 are already
        // committed and must still be waited for.
        inFlight.track(FakeCommandBuffer("tile0", error: SyntheticError.first, log: log).pending)
        inFlight.track(FakeCommandBuffer("tile1", log: log).pending)
        inFlight.track(FakeCommandBuffer("tile2", log: log).pending)

        func body() throws {
            defer { inFlight.drainAll() }
            try inFlight.drainFirst()
            Issue.record("expected the faulted tile drain to throw")
        }

        #expect(throws: SyntheticError.self) { try body() }
        #expect(log.waits == ["tile0", "tile1", "tile2"])
        #expect(inFlight.orphanedDrainCount == 2)
    }
}

@Suite struct FirstCommandBufferErrorTests {
    private enum SyntheticError: Error, Equatable {
        case shared
        case phase1Hit
        case routed
    }

    @Test func returnsTheFirstNonNilError() {
        #expect(firstCommandBufferError([nil,
                                         SyntheticError.phase1Hit,
                                         SyntheticError.routed])
            as? SyntheticError == .phase1Hit)
    }

    @Test func returnsNilWhenEveryBufferSucceeded() {
        #expect(firstCommandBufferError([nil, nil, nil]) == nil)
        #expect(firstCommandBufferError([]) == nil)
    }

    @Test func inspectsEverySlotIncludingAbsentOnes() {
        // The routed group is (sharedCB?, phase1HitCB?, cb); the optional
        // members are frequently nil and must not mask a later error.
        #expect(firstCommandBufferError([nil, nil, SyntheticError.routed])
            as? SyntheticError == .routed)
        #expect(firstCommandBufferError([SyntheticError.shared, nil, SyntheticError.routed])
            as? SyntheticError == .shared)
    }
}

@Suite struct RingCursorTests {
    @Test func neverRepeatsAnIndexWithinOneFullTurn() {
        var cursor = RingCursor(depth: MoE.routedArgRingDepth)
        var seen: Set<Int> = []
        for _ in 0..<MoE.routedArgRingDepth {
            seen.insert(cursor.next())
        }
        #expect(seen.count == MoE.routedArgRingDepth)
        #expect(seen == Set(0..<MoE.routedArgRingDepth))
    }

    @Test func wrapsAroundInOrder() {
        var cursor = RingCursor(depth: 4)
        let observed = (0..<9).map { _ in cursor.next() }
        #expect(observed == [0, 1, 2, 3, 0, 1, 2, 3, 0])
    }

    /// The routed pipeline keeps one command-buffer group in flight, so the
    /// buffer handed out now must not be reused until at least three more
    /// layers have gone by.
    @Test func leavesMarginOverTheRoutedPipelineDepth() {
        let routedPipelineDepth = 1
        #expect(MoE.routedArgRingDepth - routedPipelineDepth >= 3)

        var cursor = RingCursor(depth: MoE.routedArgRingDepth)
        let first = cursor.next()
        var reuseDistance = 0
        while true {
            reuseDistance += 1
            if cursor.next() == first { break }
        }
        #expect(reuseDistance >= routedPipelineDepth + 1)
        #expect(reuseDistance == MoE.routedArgRingDepth)
    }

    @Test func depthOneDegeneratesToASingleBuffer() {
        var cursor = RingCursor(depth: 1)
        #expect((0..<3).map { _ in cursor.next() } == [0, 0, 0])
    }
}
