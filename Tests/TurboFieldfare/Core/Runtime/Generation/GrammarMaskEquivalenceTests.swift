import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The acceptance mask must be the simulation, not an approximation of it.
///
/// A mask is built from `GrammarStateKey`, which throws away everything a
/// single token cannot observe: the container stack below the top eight, and
/// the exact depth once it is far from both ends. That is only sound if every
/// token whose bytes DO read past the window comes back as residue instead of a
/// verdict. These tests walk reachable states, build the mask, and compare it
/// against the byte simulation for the entire vocabulary — accepted bits must
/// simulate to accept, clear non-residue bits must simulate to reject.
@Suite struct GrammarMaskEquivalenceTests {

    private typealias Vocabulary = GrammarFuzzVocabulary

    private struct Classification {
        var accepted = 0
        var rejected = 0
        var residue = 0
    }

    private struct Coverage {
        var states = 0
        var unkeyable = 0
        var tagsSeen: Set<UInt64> = []
        var depthClassesSeen: Set<UInt64> = []
        var statesWithResidue = 0
        var residueMax = 0
        var acceptedTotal = 0
        var rejectedTotal = 0
    }

    // MARK: - Harness

    private func makeTable(dialect: JSONByteAutomaton.Dialect) -> TokenByteTable {
        switch dialect {
        case .strict:
            return TokenByteTable(pieceLookup: Vocabulary.lookup,
                                  blockedIDs: Vocabulary.jsonBlockedIDs.union(Vocabulary.stopIDs))
        case .gemmaToolArguments:
            let blocked: Set<Int32> = [Vocabulary.Marker.toolCallStart,
                                       Vocabulary.Marker.toolCallEnd,
                                       Vocabulary.Marker.toolResponse,
                                       Vocabulary.Marker.toolResponseEnd,
                                       Vocabulary.Marker.channelStart,
                                       Vocabulary.Marker.channelEnd,
                                       Vocabulary.Marker.endOfTurn,
                                       Vocabulary.Marker.eos,
                                       Vocabulary.Marker.bos,
                                       Vocabulary.Marker.pad]
            return TokenByteTable(pieceLookup: Vocabulary.lookup, blockedIDs: blocked,
                                  allowedMarkerIDs: [Vocabulary.Marker.escape])
        }
    }

    private func makeProvider(dialect: JSONByteAutomaton.Dialect) -> GrammarMaskProvider {
        switch dialect {
        case .strict:
            return GrammarMaskProvider(pieceLookup: Vocabulary.lookup, owner: nil,
                                       dialect: .strict,
                                       blockedIDs: Vocabulary.jsonBlockedIDs
                                           .union(Vocabulary.stopIDs),
                                       allowedMarkerIDs: [])
        case .gemmaToolArguments:
            let blocked: Set<Int32> = [Vocabulary.Marker.toolCallStart,
                                       Vocabulary.Marker.toolCallEnd,
                                       Vocabulary.Marker.toolResponse,
                                       Vocabulary.Marker.toolResponseEnd,
                                       Vocabulary.Marker.channelStart,
                                       Vocabulary.Marker.channelEnd,
                                       Vocabulary.Marker.endOfTurn,
                                       Vocabulary.Marker.eos,
                                       Vocabulary.Marker.bos,
                                       Vocabulary.Marker.pad]
            return GrammarMaskProvider(pieceLookup: Vocabulary.lookup, owner: nil,
                                       dialect: .gemmaToolArguments, blockedIDs: blocked,
                                       allowedMarkerIDs: [Vocabulary.Marker.escape])
        }
    }

    /// `#expect` cannot call mutating members inline; route bytes through here.
    private func step(_ automaton: inout JSONByteAutomaton, _ byte: UInt8) -> Bool {
        automaton.consume(byte)
    }

    /// The exact predicate a mask claims to encode, for content tokens.
    private func simulates(_ automaton: JSONByteAutomaton, _ id: Int32,
                           table: TokenByteTable) -> Bool {
        guard let bytes = table.bytes(for: id), !bytes.isEmpty else { return false }
        var candidate = automaton
        for byte in bytes where !candidate.consume(byte) { return false }
        return true
    }

    @discardableResult
    private func compare(_ automaton: JSONByteAutomaton, provider: GrammarMaskProvider,
                         table: TokenByteTable, coverage: inout Coverage) -> Classification? {
        coverage.states += 1
        guard let key = automaton.stateKey else {
            coverage.unkeyable += 1
            return nil
        }
        coverage.tagsSeen.insert(key.modeTag)
        coverage.depthClassesSeen.insert(key.depthClass)
        guard let mask = provider.acceptWords(for: automaton, vocab: Vocabulary.count) else {
            Issue.record("a keyable state produced no mask")
            return nil
        }
        let residue = Set(mask.residue)
        coverage.residueMax = max(coverage.residueMax, mask.residue.count)
        if !mask.residue.isEmpty { coverage.statesWithResidue += 1 }
        var classification = Classification()
        for id in 0..<Int32(Vocabulary.count) {
            let word = Int(id) >> 6
            let bit = mask.accept[word] & (UInt64(1) << UInt64(Int(id) & 63)) != 0
            let isResidue = residue.contains(id)
            if bit, isResidue {
                Issue.record("id \(id) is both accepted and residue")
                return classification
            }
            let truth = simulates(automaton, id, table: table)
            if bit {
                classification.accepted += 1
                if !truth { Issue.record("mask accepted \(id) but the simulation rejects it") }
            } else if isResidue {
                classification.residue += 1
            } else {
                classification.rejected += 1
                if truth { Issue.record("mask rejected \(id) but the simulation accepts it") }
            }
        }
        coverage.acceptedTotal += classification.accepted
        coverage.rejectedTotal += classification.rejected
        return classification
    }

    // MARK: - Reachable-state walks

    private func walkStates(seed: UInt64, dialect: JSONByteAutomaton.Dialect,
                            steps: Int, _ visit: (JSONByteAutomaton) -> Void) {
        var rng = SplitMix64(seed: seed)
        var automaton = JSONByteAutomaton(dialect: dialect)
        let table = makeTable(dialect: dialect)
        let ids = (0..<Int32(Vocabulary.count)).shuffled(using: &rng)
        for _ in 0..<steps {
            visit(automaton)
            var moved = false
            for id in ids {
                guard let bytes = table.bytes(for: id), !bytes.isEmpty else { continue }
                var candidate = automaton
                var ok = true
                for byte in bytes where !candidate.consume(byte) { ok = false; break }
                guard ok else { continue }
                automaton = candidate
                moved = true
                break
            }
            guard moved else { return }
            if automaton.isComplete { return }
        }
    }

    @Test(.timeLimit(.minutes(5)))
    func masksAgreeWithSimulationOverReachableStates() {
        var coverage = Coverage()
        for dialect in JSONByteAutomaton.Dialect.allCases {
            let provider = makeProvider(dialect: dialect)
            let table = makeTable(dialect: dialect)
            for index in 0..<180 {
                let seed = 0x2545_F491_4F6C_DD1D &* UInt64(index) &+ 7
                walkStates(seed: seed, dialect: dialect, steps: 14) { automaton in
                    compare(automaton, provider: provider, table: table, coverage: &coverage)
                }
            }
        }
        #expect(coverage.states > 1_000)
        #expect(coverage.acceptedTotal > 1_000)
        #expect(coverage.rejectedTotal > 10_000)
        // Anti-vacuity on the key space: the walks must actually visit the
        // structural modes, the string modes, numbers and literals.
        #expect(coverage.tagsSeen.count >= 8)
        #expect(coverage.depthClassesSeen.contains(0))
    }

    /// The states random walks do not reach: past the window, and at the depth
    /// cap. This is where the depth classes stop being exact and the residue
    /// has to appear.
    @Test func deepStatesExerciseTheWindowAndProduceResidue() {
        var coverage = Coverage()
        let provider = makeProvider(dialect: .strict)
        let table = makeTable(dialect: .strict)
        for depth in [1, 5, 8, 9, 12, 40, 64, 119, 120, 124, 127, 128] {
            var automaton = JSONByteAutomaton()
            for level in 0..<depth {
                // Alternate containers so the window carries real information.
                #expect(step(&automaton, level.isMultiple(of: 2) ? UInt8(ascii: "{")
                                                                : UInt8(ascii: "[")))
                if level.isMultiple(of: 2) {
                    for byte in Array("\"k\":".utf8) { #expect(step(&automaton, byte)) }
                }
            }
            // Land on `afterValue`, the mode that reads the top container.
            #expect(step(&automaton, UInt8(ascii: "1")))
            #expect(step(&automaton, UInt8(ascii: " ")))
            compare(automaton, provider: provider, table: table, coverage: &coverage)
        }
        #expect(coverage.unkeyable == 0)
        #expect(coverage.depthClassesSeen.contains(9), "the MID depth class was never visited")
        #expect(coverage.depthClassesSeen.contains(10), "the depth cap was never visited")
        #expect(coverage.statesWithResidue >= 1, "no state ever produced residue")
        // Residue is meant to be a handful of deep-closing tokens, not a bucket
        // the mask quietly gives up into.
        #expect(coverage.residueMax <= 64)
    }

    /// The theorem, directly: two states that differ only below the window
    /// accept exactly the same tokens, except for the residue.
    @Test func deepStacksWithIdenticalWindowsAcceptIdentically() {
        func build(depth: Int) -> JSONByteAutomaton {
            var automaton = JSONByteAutomaton()
            // A distinct bottom, then a shared top-eight of alternating arrays
            // and objects.
            for _ in 0..<(depth - 8) { #expect(step(&automaton, UInt8(ascii: "["))) }
            for level in 0..<8 {
                #expect(step(&automaton, level.isMultiple(of: 2) ? UInt8(ascii: "{")
                                                                : UInt8(ascii: "[")))
                if level.isMultiple(of: 2) {
                    for byte in Array("\"k\":".utf8) { #expect(step(&automaton, byte)) }
                }
            }
            #expect(step(&automaton, UInt8(ascii: "1")))
            #expect(step(&automaton, UInt8(ascii: " ")))
            return automaton
        }
        let shallow = build(depth: 40)
        let deep = build(depth: 60)
        #expect(shallow.stateKey == deep.stateKey)

        let provider = makeProvider(dialect: .strict)
        let table = makeTable(dialect: .strict)
        guard let mask = provider.acceptWords(for: shallow, vocab: Vocabulary.count) else {
            Issue.record("no mask for a MID state")
            return
        }
        let residue = Set(mask.residue)
        var agreed = 0
        var differed = 0
        for id in 0..<Int32(Vocabulary.count) where !residue.contains(id) {
            let a = simulates(shallow, id, table: table)
            let b = simulates(deep, id, table: table)
            #expect(a == b, "id \(id) split two states with the same key")
            if a == b { agreed += 1 } else { differed += 1 }
        }
        #expect(differed == 0)
        #expect(agreed > 100)
        // And the residue is not empty here — otherwise the theorem is being
        // tested on a case where it had nothing to prove.
        #expect(!residue.isEmpty)
    }

    /// Soundness of the abstraction itself: a windowed run that trapped may not
    /// be trusted, and a windowed run that did not trap must match the exact
    /// one — state for state, not just verdict for verdict.
    @Test func theWindowedStackNeverAnswersWhatItCannotKnow() {
        let plain = TokenByteTable(pieceLookup: Vocabulary.lookup, blockedIDs: [])
        var checked = 0
        var trapped = 0
        for depth in [0, 3, 8, 9, 20, 64, 119, 120, 128] {
            var exact = JSONByteAutomaton()
            for level in 0..<depth {
                #expect(step(&exact, level.isMultiple(of: 2) ? UInt8(ascii: "{")
                                                            : UInt8(ascii: "[")))
                if level.isMultiple(of: 2) {
                    for byte in Array("\"k\":".utf8) { #expect(step(&exact, byte)) }
                }
            }
            if depth > 0 {
                #expect(step(&exact, UInt8(ascii: "1")))
                #expect(step(&exact, UInt8(ascii: " ")))
            }
            guard let key = exact.stateKey else { continue }
            let (rootMode, rootStack) = key.initialState()
            for id in 0..<Int32(Vocabulary.count) {
                guard let bytes = plain.bytes(for: id), !bytes.isEmpty else { continue }
                var windowMode = rootMode
                var windowStack = rootStack
                var windowVerdict = true
                for byte in bytes {
                    if !JSONByteAutomaton.step(byte, mode: &windowMode, stack: &windowStack,
                                               dialect: .strict) {
                        windowVerdict = false
                        break
                    }
                    if windowStack.trapped { break }
                }
                var exactCopy = exact
                var exactVerdict = true
                for byte in bytes where !exactCopy.consume(byte) { exactVerdict = false; break }
                checked += 1
                if windowStack.trapped {
                    trapped += 1
                    continue                       // residue: no claim is made
                }
                #expect(windowVerdict == exactVerdict,
                        "windowed run disagreed for id \(id) at depth \(depth)")
            }
        }
        #expect(checked > 1_000)
        #expect(trapped >= 1, "no windowed run ever trapped; the guard is untested")
    }

    /// Through the public surface: `admissibleMask` and `tryAccept` are the
    /// same predicate. `tryAccept` commits, so each probe gets its own filter.
    @Test(arguments: ["", "{", "{\"a\":", "{\"a\":\"x", "{\"a\":1", "{\"a\":[1,2]",
                      "{\"a\":tr", "{\"a\":\"\\", "{\"a\":1}"])
    func theFilterMaskMatchesTryAccept(prefix: String) {
        func filter(fedWith text: String) -> JSONTokenFilter {
            let filter = Vocabulary.jsonFilter()
            for byte in Array(text.utf8) {
                // Feed one byte at a time through the byte-fallback pieces.
                let id = Int32(32 + Int(byte))
                #expect(filter.tryAccept(id), "prefix byte \(byte) rejected")
            }
            return filter
        }
        let subject = filter(fedWith: prefix)
        guard let mask = subject.admissibleMask(vocab: Vocabulary.count) else {
            Issue.record("no mask for prefix \(String(reflecting: prefix))")
            return
        }
        let residue = Set(mask.residue)
        let extra = Set(mask.extra)
        var accepted = 0
        for id in 0..<Int32(Vocabulary.count) {
            let predicted = mask.contains(id) || extra.contains(id)
                || (residue.contains(id) && mask.verify(id))
            let truth = filter(fedWith: prefix).tryAccept(id)
            #expect(predicted == truth,
                    "id \(id) — mask says \(predicted), tryAccept says \(truth)")
            if truth { accepted += 1 }
        }
        #expect(accepted > 0)
    }

    /// A mask is a pure function of the key, so evicting it and rebuilding must
    /// give the same answer — and the cache must stay inside its budget.
    @Test func theMaskCacheStaysWithinItsBudgetAndRebuildsIdentically() {
        let vocabulary = GrammarVocabulary(count: Vocabulary.count,
                                           pieceLookup: Vocabulary.lookup)
        let blocked = vocabulary.blockedWords(
            blockedIDs: Vocabulary.jsonBlockedIDs.union(Vocabulary.stopIDs),
            allowedMarkerIDs: [])
        // Two entries' worth of budget, so a walk over many states must evict.
        let entryBytes = ((Vocabulary.count + 63) / 64) * 8 + 64
        let cache = GrammarMaskCache(vocabulary: vocabulary, dialect: .strict,
                                     blocked: blocked, byteBudget: 2 * entryBytes)
        var keys: [GrammarStateKey] = []
        var automaton = JSONByteAutomaton()
        for byte in Array("{\"a\":[1,2,{\"b\":true}],\"c\":\"x\"}".utf8) {
            if let key = automaton.stateKey { keys.append(key) }
            #expect(step(&automaton, byte))
        }
        #expect(keys.count > 8)
        var first: [GrammarStateKey: [UInt64]] = [:]
        for key in keys { first[key] = cache.entry(for: key).accept }
        #expect(cache.stats.bytes <= 2 * entryBytes + entryBytes)
        #expect(cache.stats.evictions > 0, "the budget was never exercised")
        for key in keys {
            #expect(cache.entry(for: key).accept == first[key],
                    "a rebuilt mask differed from the evicted one")
        }
    }

    /// The two shapes with no exact key must say so rather than guess.
    @Test func statesWithNoExactKeyRefuseToProduceAMask() {
        var escape = JSONByteAutomaton()
        for byte in Array("{\"a\":\"\\u00".utf8) { #expect(step(&escape, byte)) }
        #expect(escape.stateKey == nil)
        #expect(Vocabulary.jsonFilter().admissibleMask(vocab: 0) == nil)

        var midScalar = JSONByteAutomaton(dialect: .gemmaToolArguments)
        for byte in Array("{a:<|\"|>".utf8) { #expect(step(&midScalar, byte)) }
        #expect(step(&midScalar, 0xF0))
        #expect(midScalar.stateKey == nil)

        // One digit earlier the escape still has an exact key.
        var early = JSONByteAutomaton()
        for byte in Array("{\"a\":\"\\u0".utf8) { #expect(step(&early, byte)) }
        #expect(early.stateKey != nil)
    }
}

/// The same equivalence at a vocabulary size where the mask DFS actually has a
/// trie to walk. The adversarial vocabulary is a few hundred pieces, which
/// hardly exercises the longest-common-prefix pruning the build depends on;
/// eight thousand word-shaped pieces share prefixes the way a real SentencePiece
/// vocabulary does, so a mistake in "a rejected prefix rejects its whole
/// subtree" has somewhere to show up.
@Suite struct GrammarMaskWideVocabularyTests {

    private static let count = 8_192

    private static let pieces: [String] = {
        var pieces: [String] = ["<eos>", "<turn|>", "<bos>", "<pad>"]
        for byte in 0..<256 { pieces.append(String(format: "<0x%02X>", byte)) }
        pieces += ["{\"", "\":\"", "\",\"", "\"}", "\":", "\":[", "],", "[", "]",
                   "{", "}", ",", ":", "\"", "true", "false", "null", "tru", "fals",
                   "nul", "0", "1", "2", "0.87", "-12", "1e9", " ", "\n", "\\", "\\u",
                   "\\ud83d", "\\n", "d800", "dc00", "\u{00E9}", "\u{1F601}", "\u{0300}",
                   "}}}}}}}}}}", "]}]}]}]}]}", "<unused7>", "<td>"]
        // Word pieces with heavy prefix sharing, both bare and space-marked.
        let alphabet = Array("abcdefghijklmnopqrstuvwxyz")
        var index = 0
        while pieces.count < count {
            var word = ""
            var value = index
            for _ in 0..<(2 + index % 7) {
                word.append(alphabet[value % alphabet.count])
                value /= alphabet.count
            }
            pieces.append(index.isMultiple(of: 3) ? "\u{2581}" + word : word)
            index += 1
        }
        return pieces
    }()

    private static var lookup: TokenByteTable.PieceLookup {
        { id in
            guard id >= 0, Int(id) < pieces.count else { return nil }
            return pieces[Int(id)]
        }
    }

    private static let stopIDs: Set<Int32> = [0, 1]
    private static let blockedIDs: Set<Int32> = [2, 3]

    private func step(_ automaton: inout JSONByteAutomaton, _ byte: UInt8) -> Bool {
        automaton.consume(byte)
    }

    @Test(.timeLimit(.minutes(5)))
    func theMaskMatchesSimulationOverEightThousandPieces() {
        let table = TokenByteTable(pieceLookup: Self.lookup,
                                   blockedIDs: Self.blockedIDs.union(Self.stopIDs))
        let provider = GrammarMaskProvider(pieceLookup: Self.lookup, owner: nil,
                                           dialect: .strict,
                                           blockedIDs: Self.blockedIDs.union(Self.stopIDs),
                                           allowedMarkerIDs: [])
        var totalAccepted = 0
        var totalRejected = 0
        var totalResidue = 0
        let prefixes = ["", "{", "{\"a", "{\"a\":", "{\"a\":\"x", "{\"a\":1", "{\"a\":tr",
                        "{\"a\":[", "{\"a\":1}", "{\"a\":\"x\\", "{\"a\":\"x\\u0",
                        "{\"a\":\"\u{00E9}"]
        var deep = JSONByteAutomaton()
        for level in 0..<40 {
            #expect(step(&deep, level.isMultiple(of: 2) ? UInt8(ascii: "{")
                                                       : UInt8(ascii: "[")))
            if level.isMultiple(of: 2) {
                for byte in Array("\"k\":".utf8) { #expect(step(&deep, byte)) }
            }
        }
        #expect(step(&deep, UInt8(ascii: "1")))
        #expect(step(&deep, UInt8(ascii: " ")))

        var states: [JSONByteAutomaton] = [deep]
        for prefix in prefixes {
            var automaton = JSONByteAutomaton()
            var reachable = true
            for byte in Array(prefix.utf8) where !step(&automaton, byte) { reachable = false; break }
            if reachable { states.append(automaton) }
        }
        #expect(states.count == prefixes.count + 1)

        for automaton in states {
            guard let mask = provider.acceptWords(for: automaton, vocab: Self.count) else {
                continue
            }
            let residue = Set(mask.residue)
            for id in 0..<Int32(Self.count) {
                let bit = mask.accept[Int(id) >> 6] & (UInt64(1) << UInt64(Int(id) & 63)) != 0
                var candidate = automaton
                var truth = true
                if let bytes = table.bytes(for: id), !bytes.isEmpty {
                    for byte in bytes where !candidate.consume(byte) { truth = false; break }
                } else {
                    truth = false
                }
                if bit {
                    totalAccepted += 1
                    #expect(truth, "mask accepted \(id) but the simulation rejects it")
                } else if residue.contains(id) {
                    totalResidue += 1
                } else {
                    totalRejected += 1
                    #expect(!truth, "mask rejected \(id) but the simulation accepts it")
                }
            }
        }
        #expect(totalAccepted > 8_000)
        #expect(totalRejected > 50_000)
        #expect(totalResidue >= 1, "the deep state produced no residue")
    }
}
