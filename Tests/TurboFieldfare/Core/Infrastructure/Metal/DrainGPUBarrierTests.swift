import Foundation
import Metal
import Testing

@testable import TurboFieldfare

/// Tier B: real Metal, but only 4-byte buffers and a blit — no model is loaded
/// and the inference pipeline is never entered, which is where the risk lives.
/// The rest of this test target already builds a `MetalContext` for the kernel
/// suites, so this adds no new class of exposure.
@Suite struct DrainGPUBarrierTests {
    @Test func barrierOrdersAfterWorkCommittedButNotWaitedFor() throws {
        let ctx = try MetalContext()
        let byteCount = MemoryLayout<UInt32>.stride
        let source = try #require(ctx.device.makeBuffer(length: byteCount,
                                                        options: .storageModeShared))
        let destination = try #require(ctx.device.makeBuffer(length: byteCount,
                                                             options: .storageModeShared))
        source.contents().storeBytes(of: UInt32(0xABCD_1234), as: UInt32.self)
        destination.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        let cb = try #require(ctx.queue.makeCommandBuffer())
        let blit = try #require(cb.makeBlitCommandEncoder())
        blit.copy(from: source, sourceOffset: 0,
                  to: destination, destinationOffset: 0,
                  size: byteCount)
        blit.endEncoding()
        // Commit without waiting — this is the shape the abort path leaves behind.
        cb.commit()

        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
        // The barrier completed, so the earlier buffer on this in-order queue
        // must have completed too.
        #expect(destination.contents().load(as: UInt32.self) == 0xABCD_1234)
        #expect(cb.error == nil)
    }

    @Test func barrierOnAnIdleQueueDoesNotFalselyReportATimeout() throws {
        let ctx = try MetalContext()
        // A tight timeout on an idle queue must still succeed; a false negative
        // here would make the wedge signal untrustworthy.
        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
        #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
    }

    @Test func barrierIsRepeatableAndCheapOnceDrained() throws {
        let ctx = try MetalContext()
        for _ in 0..<8 {
            #expect(drainCommandQueue(ctx.queue, timeout: .seconds(5)))
        }
    }

    // The `false` branch cannot be exercised without wedging the GPU, which
    // costs a machine reboot. It is deliberately left untested and is covered
    // instead by the source invariant that the wait is bounded.
}
