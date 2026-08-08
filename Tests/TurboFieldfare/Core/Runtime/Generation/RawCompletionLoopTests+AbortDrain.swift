import Foundation
import Metal
import Testing

@testable import TurboFieldfare

/// The abort path is the one that wedged the driver: a `throw` crossing a
/// commit→drain window leaves command buffers in flight forever, because Metal
/// has no cancellation. These tests drive a producer that commits real (but
/// trivial) GPU work and then fails, and assert the INV-1 contract holds under
/// both a mid-generation `throw` and a task cancellation.
///
/// Tier B: real Metal, 4-byte blits, no model.
/// `waitUntilCompleted` is unavailable from async contexts; the production
/// runner routes through an equivalent non-async helper.
private func blockingWait(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
}

@Suite struct RawCompletionAbortDrainTests {
    private enum ProducerFault: Error, Equatable {
        case malformedDecode
    }

    /// Commits a trivial command buffer per token without waiting — the shape
    /// of the routed pipeline — and applies the INV-1 drain-before-unwind
    /// contract around it.
    private final class CommittingLogitProducer: LogitProducer, @unchecked Sendable {
        let vocabSize: Int
        private let ctx: MetalContext
        private let source: MTLBuffer
        private let destination: MTLBuffer
        private let failAtCall: Int?
        private let token: Int32
        private(set) var commits = 0
        private(set) var waits = 0
        private(set) var orphanDrains = 0
        private(set) var calls = 0

        init(ctx: MetalContext, vocabSize: Int, token: Int32, failAtCall: Int?) throws {
            self.ctx = ctx
            self.vocabSize = vocabSize
            self.token = token
            self.failAtCall = failAtCall
            let byteCount = MemoryLayout<UInt32>.stride
            guard let source = ctx.device.makeBuffer(length: byteCount,
                                                     options: .storageModeShared),
                  let destination = ctx.device.makeBuffer(length: byteCount,
                                                          options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            self.source = source
            self.destination = destination
        }

        func reset() {}

        func produce(token inputToken: Int32, position: Int, into logits: MTLBuffer) async throws {
            var inFlight = InFlightCommandBuffers()
            defer {
                inFlight.drainAll()
                orphanDrains += inFlight.orphanedDrainCount
            }

            guard let cb = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw ModelError.residentBufferWrapFailed
            }
            blit.copy(from: source, sourceOffset: 0,
                      to: destination, destinationOffset: 0,
                      size: MemoryLayout<UInt32>.stride)
            blit.endEncoding()
            // Commit without waiting: from here on, unwinding without a drain
            // would abandon live GPU work.
            cb.commit()
            inFlight.track(PendingCommandBuffer(
                wait: { [self] in
                    waits += 1
                    cb.waitUntilCompleted()
                },
                error: { cb.error }))
            commits += 1

            calls += 1
            if let failAtCall, calls >= failAtCall {
                throw ProducerFault.malformedDecode
            }
            try Task.checkCancellation()

            // Happy path, mirroring `finishPendingRoutedCommand`: wait
            // explicitly, then untrack so the `defer` has nothing to do.
            waits += 1
            blockingWait(cb)
            inFlight.untrackAll()
            try checkCommandBufferError(cb.error)

            let ptr = logits.contents().bindMemory(to: Float16.self, capacity: vocabSize)
            for i in 0..<vocabSize { ptr[i] = Float16(-30.0) }
            ptr[Int(token)] = Float16(30.0)
        }
    }

    @Test func aThrowMidGenerationLeavesNothingInFlight() async throws {
        let ctx = try MetalContext()
        let tok = try await GFTokenizer.load()
        let idA = try #require(tok.encode("a", addBOS: false).first)
        let producer = try CommittingLogitProducer(ctx: ctx,
                                                   vocabSize: tok.vocabSize,
                                                   token: idA,
                                                   failAtCall: 4)
        let promptIds = tok.encode("go", addBOS: true)
        let scratch = try RawCompletionScratch(context: ctx, vocab: tok.vocabSize)

        await #expect(throws: ProducerFault.self) {
            _ = try await runRawCompletion(
                producer: producer, tokenizer: tok,
                promptIds: promptIds,
                config: GenerationConfig(maxNewTokens: 64, temperature: 0),
                context: ctx, scratch: scratch,
                prefillConfig: .off
            ) { _ in }
        }

        #expect(producer.commits > 0)
        // Every commit was waited for, including the one on the failing call.
        #expect(producer.waits == producer.commits)
        // Exactly one of those waits came from unwinding — the failing call.
        #expect(producer.orphanDrains == 1)
        // And the queue really is idle, immediately.
        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
    }

    @Test func cancellationMidDecodeLeavesNothingInFlight() async throws {
        let ctx = try MetalContext()
        let tok = try await GFTokenizer.load()
        let idA = try #require(tok.encode("a", addBOS: false).first)
        let producer = try CommittingLogitProducer(ctx: ctx,
                                                   vocabSize: tok.vocabSize,
                                                   token: idA,
                                                   failAtCall: nil)
        let promptIds = tok.encode("go", addBOS: true)
        let scratch = try RawCompletionScratch(context: ctx, vocab: tok.vocabSize)

        let task = Task {
            try await runRawCompletion(
                producer: producer, tokenizer: tok,
                promptIds: promptIds,
                config: GenerationConfig(maxNewTokens: 100_000, temperature: 0),
                context: ctx, scratch: scratch,
                prefillConfig: .off
            ) { progress in
                if case .token(let index, _, _) = progress, index == 2 {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
        }
        await #expect(throws: (any Error).self) { _ = try await task.value }

        #expect(producer.commits > 0)
        #expect(producer.waits == producer.commits)
        #expect(producer.orphanDrains == 1)
        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
    }

    /// The counterfactual: without the drain, the same abort returns with work
    /// still committed. Kept trivial (a 4-byte blit) so the abandoned buffer is
    /// harmless, and drained explicitly at the end of the test.
    @Test func withoutTheDrainAnAbortReturnsWithWorkStillCommitted() throws {
        let ctx = try MetalContext()
        let byteCount = MemoryLayout<UInt32>.stride
        let source = try #require(ctx.device.makeBuffer(length: byteCount,
                                                        options: .storageModeShared))
        let destination = try #require(ctx.device.makeBuffer(length: byteCount,
                                                             options: .storageModeShared))
        var tracked = InFlightCommandBuffers()

        func abortingScopeWithoutDrain() throws {
            let cb = try #require(ctx.queue.makeCommandBuffer())
            let blit = try #require(cb.makeBlitCommandEncoder())
            blit.copy(from: source, sourceOffset: 0,
                      to: destination, destinationOffset: 0, size: byteCount)
            blit.endEncoding()
            cb.commit()
            tracked.track(.init(cb))
            throw ProducerFault.malformedDecode
        }

        #expect(throws: ProducerFault.self) { try abortingScopeWithoutDrain() }
        // This is the bug in one line: the scope is gone, the work is not.
        #expect(tracked.count == 1)

        tracked.drainAll()
        #expect(tracked.orphanedDrainCount == 1)
        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
    }
}
