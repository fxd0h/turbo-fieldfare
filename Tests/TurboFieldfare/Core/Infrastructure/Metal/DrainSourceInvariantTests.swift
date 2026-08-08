import Foundation
import Testing

@testable import TurboFieldfare

/// Lint-as-test. The GPU pipeline cannot be exercised in CI without loading the
/// model, so the drain invariants are pinned textually instead. Deliberately
/// brittle and cheap: the point is to stop the fix from eroding when someone
/// adds a new `commit()` or reintroduces a trap into the hot path.
///
/// (There is precedent for lint-shaped checks in this repo: `Scripts/check_markdown_links.rb`.)
@Suite struct DrainSourceInvariantTests {
    private static let packageRoot: URL = {
        var dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while dir.path != "/" {
            if FileManager.default.fileExists(
                atPath: dir.appendingPathComponent("Package.swift").path) {
                return dir
            }
            dir = dir.deletingLastPathComponent()
        }
        fatalError("could not locate the package root from \(#filePath)")
    }()

    private static func source(_ relativePath: String) throws -> String {
        try String(contentsOf: packageRoot.appendingPathComponent(relativePath),
                   encoding: .utf8)
    }

    private static let runnerPath =
        "Sources/TurboFieldfare/Runtime/Inference/RealForwardRunner.swift"
    private static let rawCompletionPath =
        "Sources/TurboFieldfare/Runtime/Generation/RawCompletion.swift"

    /// Text of one method, delimited by the signature of the next one.
    private static func body(of signature: String,
                             upTo next: String,
                             in source: String) throws -> Substring {
        let start = try #require(source.range(of: signature),
                                 "missing \(signature)")
        let end = try #require(source.range(of: next, range: start.upperBound..<source.endIndex),
                               "missing \(next) after \(signature)")
        return source[start.lowerBound..<end.lowerBound]
    }

    // MARK: - INV-4: never trap with work in flight

    @Test func noForceUnwrappedCommandBufferCreationAnywhereInSources() throws {
        let sourcesRoot = Self.packageRoot.appendingPathComponent("Sources")
        let files = FileManager.default.enumerator(at: sourcesRoot,
                                                   includingPropertiesForKeys: nil)?
            .compactMap { $0 as? URL }
            .filter { $0.pathExtension == "swift" } ?? []
        #expect(!files.isEmpty)

        var offenders: [String] = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            if text.contains("makeCommandBuffer()!") {
                offenders.append(file.lastPathComponent)
            }
        }
        #expect(offenders.isEmpty,
                Comment(rawValue: "makeCommandBuffer()! turns a driver failure into a "
                      + "fatalError with command buffers in flight: \(offenders)"))
    }

    @Test func theRunnerHasNoForceTryAndNoPreconditionInThePipeline() throws {
        let runner = try Self.source(Self.runnerPath)
        #expect(!runner.contains("try!"))
        #expect(!runner.contains("precondition("),
                Comment(rawValue: "a precondition inside the forward pipeline aborts the "
                      + "process with committed command buffers unwaited"))
    }

    @Test func rawCompletionSamplingDoesNotForceUnwrap() throws {
        let rawCompletion = try Self.source(Self.rawCompletionPath)
        #expect(!rawCompletion.contains("makeCommandBuffer()!"))
        #expect(!rawCompletion.contains("try!"))
    }

    // MARK: - INV-1: drain before unwind

    @Test func produceTokenTracksEveryCommitAndDrainsOnUnwind() throws {
        let runner = try Self.source(Self.runnerPath)
        let produceToken = try Self.body(of: "private func produceToken(",
                                         upTo: "private func runSync(",
                                         in: runner)

        // The safety net itself.
        #expect(produceToken.contains("var inFlight = InFlightCommandBuffers()"))
        #expect(produceToken.contains("defer {"))
        #expect(produceToken.contains("inFlight.drainAll()"))

        // Every commit that is not immediately followed by its own wait must be
        // tracked. `sharedCB`, `phase1HitCB` and `routedCB` are those three.
        #expect(produceToken.contains("sharedCB.commit()"))
        #expect(produceToken.contains("inFlight.track(.init(sharedCB))"))
        #expect(produceToken.contains("inFlight.track(.init(cb))"))
        #expect(produceToken.contains("routedCB.commit()"))
        #expect(produceToken.contains("inFlight.track(.init(routedCB))"))

        // Guards against a new untracked commit sneaking in: count the commits
        // that are not the immediately-waited ones.
        let commits = produceToken.components(separatedBy: ".commit()").count - 1
        let tracks = produceToken.components(separatedBy: "inFlight.track(").count - 1
        // `cb.commit()` at the top of the layer is waited two lines later.
        #expect(commits == tracks + 1,
                Comment(rawValue: "found \(commits) commits but only \(tracks) tracked; a "
                      + "new commit must either be waited inline or tracked for the drain"))
    }

    @Test func finishPendingRoutedCommandInspectsEveryBufferBeforeThrowing() throws {
        let runner = try Self.source(Self.runnerPath)
        let fn = try Self.body(of: "func finishPendingRoutedCommand(",
                               upTo: "func writeActiveSlots(",
                               in: runner)
        #expect(fn.contains("firstCommandBufferError("),
                "INV-5: throwing on the first failing buffer skips the others")
        #expect(fn.contains("inFlight.untrackAll()"))
        // Throwing before the counter update loses the timing on the error path.
        let counterIndex = try #require(fn.range(of: "totalCb2Nanos"))
        let throwIndex = try #require(fn.range(of: "throw error"))
        #expect(counterIndex.lowerBound < throwIndex.lowerBound)
    }

    @Test func prefillTileLoopDrainsPendingTilesOnUnwind() throws {
        let runner = try Self.source(Self.runnerPath)
        let fn = try Self.body(of: "private func executePrefillChunk(",
                               upTo: "private func produceToken(",
                               in: runner)
        let declIndex = try #require(fn.range(of: "var pendingTiles: [PendingPrefillTile] = []"))
        let tail = fn[declIndex.upperBound...]
        let deferIndex = try #require(tail.range(of: "defer {"),
                                      "the tile loop must drain committed tiles on unwind")
        let deferBlock = tail[deferIndex.lowerBound...].prefix(600)
        #expect(deferBlock.contains("while !pendingTiles.isEmpty"))
        #expect(deferBlock.contains("withExtendedLifetime"))
        #expect(deferBlock.contains("waitUntilCompleted"))
    }

    // MARK: - INV-3: reset and continuation are barriers

    @Test func resetDrainsTheGPUBeforeHandingKVPagesBackToTheKernel() throws {
        let runner = try Self.source(Self.runnerPath)
        let fn = try Self.body(of: "public func reset() {",
                               upTo: "public var continuationPosition",
                               in: runner)
        let drainIndex = try #require(fn.range(of: "drainGPU()"),
                                      "reset() must drain before kv.reset()'s MADV_DONTNEED")
        let kvResetIndex = try #require(fn.range(of: "kv?.reset()"))
        #expect(drainIndex.lowerBound < kvResetIndex.lowerBound,
                "MADV_DONTNEED on GPU-mapped pages must not race in-flight work")
    }

    @Test func prepareForContinuationDrainsTheGPU() throws {
        let runner = try Self.source(Self.runnerPath)
        let fn = try Self.body(of: "public func prepareForContinuation(",
                               upTo: "private func resetTransientState(",
                               in: runner)
        #expect(fn.contains("drainGPU()"))
    }

    @Test func theQueueBarrierNeverThrowsFromItsCompletionHandler() throws {
        let drain = try Self.source(
            "Sources/TurboFieldfare/Infrastructure/Metal/CommandBufferDrain.swift")
        let fn = try Self.body(of: "func drainCommandQueue(",
                               upTo: "/// First non-nil error",
                               in: drain)
        let handlerIndex = try #require(fn.range(of: "addCompletedHandler"))
        let handler = fn[handlerIndex.lowerBound...].prefix(120)
        // libdispatch cannot unwind an exception through a block; a throw here
        // would abort uncatchably.
        #expect(!handler.contains("try"))
        #expect(handler.contains("signal()"))
        #expect(fn.contains("DispatchSemaphore"),
                "the barrier must be bounded so a pre-existing wedge is reported, not inherited")
        #expect(!fn.contains("makeCommandBuffer()!"))
    }

    @Test func drainGPUCountsTimeoutsSoTheServerCanSeeAWedge() throws {
        let runner = try Self.source(Self.runnerPath)
        let fn = try Self.body(of: "public func drainGPU(",
                               upTo: "public func reset() {",
                               in: runner)
        #expect(fn.contains("drainCommandQueue(ctx.queue"))
        #expect(fn.contains("gpuDrainTimeouts &+= 1"))
    }

    // MARK: - INV-2: no rewrite under GPU

    @Test func theRoutedArgumentBufferIsARingNotASingleBuffer() throws {
        let moe = try Self.source("Sources/TurboFieldfare/Kernels/MoE/MoE.swift")
        #expect(!moe.contains("reusableRoutedArgBuffer"),
                Comment(rawValue: "a single reused argument buffer is rewritten from the "
                      + "CPU while a command buffer may still be reading it"))
        #expect(moe.contains("routedArgBufferRing"))
        #expect(moe.contains("routedArgRingCursor.next()"))
        #expect(MoE.routedArgRingDepth >= 4)
    }

    // MARK: - INV-3 at the client edge

    @Test func unloadDrainsBeforeReleasingGPUBackedMemory() throws {
        let client = try Self.source(
            "Sources/TurboFieldfareApp/Core/Inference/RealInferenceClient.swift")
        let fn = try Self.body(of: "func unload() {",
                               upTo: "func run(request:",
                               in: client)
        let drainIndex = try #require(fn.range(of: "drainGPU()"))
        let releaseIndex = try #require(fn.range(of: "runner = nil"))
        #expect(drainIndex.lowerBound < releaseIndex.lowerBound,
                "releasing the runner munmaps the weights and frees the expert slots")
    }
}
