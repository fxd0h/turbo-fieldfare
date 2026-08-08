import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// CPU-only attribution for the constrained-decoding overhead.
///
/// No model, no Metal, no tokenizer on disk: a synthetic vocabulary and a fixed
/// token trace driven through the frozen 27def3c filter and through the current
/// one, so the two halves of the cost can be separated before anyone spends GPU
/// time on it.
///
/// The two halves are:
///
///   * the happy path — one `tryAccept` per generated token, which used to copy
///     a heap-backed automaton, allocate on every `{`, `[` and literal byte, and
///     hand back a fresh `[UInt8]`;
///   * the veto path — the probability-ordered fallback, which used to maintain
///     its 256-candidate set with a linear minimum per insertion and, when none
///     of those candidates were legal, sort the entire vocabulary.
///
/// The assertions are deliberately loose (a catastrophic regression fails, a
/// noisy machine does not); the numbers are printed.
@Suite struct GrammarOverheadBenchTests {

    // MARK: - Vocabularies

    /// A realistic-shaped vocabulary: 256 byte-fallback pieces, a handful of
    /// JSON structural pieces, and a long tail of prose-like word pieces. The
    /// tail is what makes the veto path expensive — at a structural state every
    /// one of those words is illegal.
    private struct BenchVocabulary {
        let pieces: [String]
        var count: Int { pieces.count }

        init(count: Int) {
            var pieces: [String] = ["<eos>", "<turn|>", "<bos>", "<pad>"]
            for byte in 0..<256 { pieces.append(String(format: "<0x%02X>", byte)) }
            pieces += ["{\"", "\":\"", "\",\"", "\"}", "\":", "\":[", "],", "[", "]",
                       "{", "}", ",", ":", "\"", "true", "false", "null",
                       "0", "1", "2", "0.87", "-12", "1e9", " ", "\n"]
            let alphabet = Array("abcdefghijklmnopqrstuvwxyz")
            var index = 0
            while pieces.count < count {
                var word = ""
                var value = index
                let length = 3 + (index % 9)
                for _ in 0..<length {
                    word.append(alphabet[value % alphabet.count])
                    value /= alphabet.count
                    value += 7
                }
                pieces.append(index.isMultiple(of: 3) ? "\u{2581}" + word : word)
                index += 1
            }
            self.pieces = pieces
        }

        func lookup() -> TokenByteTable.PieceLookup {
            let pieces = self.pieces
            return { id in
                guard id >= 0, Int(id) < pieces.count else { return nil }
                return pieces[Int(id)]
            }
        }

        func id(_ text: String) -> Int32 { Int32(pieces.firstIndex(of: text)!) }
    }

    private static let stopIDs: Set<Int32> = [0, 1]
    private static let blockedIDs: Set<Int32> = [2, 3]

    /// A shared vocabulary is pinned to the lifetime of an owner object, the way
    /// production pins it to the tokenizer. Without one, every filter — and a
    /// filter is built per generation — would rebuild the flat vocabulary, which
    /// would be the only thing this benchmark measured.
    private final class VocabularyOwner: @unchecked Sendable {}
    private static let vetoOwner = VocabularyOwner()

    /// `swift test` builds `-Onone`, where the generic transition is not
    /// specialised and every `#expect`-free helper is a real call. The happy
    /// path in particular is dominated by that: the shape of the win (no ARC,
    /// no allocation) only shows once the optimiser runs. The veto path is
    /// algorithmic and shows in both.
    private static var configurationNote: String {
        #if DEBUG
        return "debug build (-Onone): absolute numbers are not release numbers"
        #else
        return "release build"
        #endif
    }

    private static func nanoseconds(_ body: () -> Void) -> UInt64 {
        let start = DispatchTime.now().uptimeNanoseconds
        body()
        return DispatchTime.now().uptimeNanoseconds - start
    }

    // MARK: - Happy path

    @Test(.timeLimit(.minutes(5)))
    func happyPathCostPerToken() {
        let vocabulary = BenchVocabulary(count: 4_096)
        let lookup = vocabulary.lookup()
        // One long document with the shapes a structured response actually has:
        // nesting, arrays, literals, numbers and strings. A flat run of
        // key/value pairs never pushes the container stack and never spells a
        // literal, which is precisely what the old heap-backed representation
        // charged for — benchmarking that trace would hide the change.
        let openObj = vocabulary.id("{\""), mid = vocabulary.id("\":\"")
        let colon = vocabulary.id("\":"), colonArray = vocabulary.id("\":[")
        let openBrace = vocabulary.id("{"), closeBrace = vocabulary.id("}")
        let closeBracket = vocabulary.id("]"), comma = vocabulary.id(",")
        let quote = vocabulary.id("\""), literalTrue = vocabulary.id("true")
        let literalNull = vocabulary.id("null"), number = vocabulary.id("0.87")
        var trace: [Int32] = [openBrace]
        let entries = 300
        for index in 0..<entries {
            if index > 0 { trace.append(comma) }
            trace.append(quote)
            trace.append(Int32(300 + (index % 8) * 20))
            switch index % 4 {
            case 0:
                trace.append(mid)
                trace.append(Int32(400 + (index % 5) * 10))
                trace.append(quote)
            case 1:
                trace.append(colonArray)
                trace.append(number); trace.append(comma)
                trace.append(literalTrue); trace.append(comma)
                trace.append(literalNull); trace.append(closeBracket)
            case 2:
                trace.append(colon); trace.append(openObj)
                trace.append(Int32(320)); trace.append(mid); trace.append(Int32(420))
                trace.append(quote); trace.append(closeBrace)
            default:
                trace.append(colon); trace.append(number)
            }
        }
        trace.append(closeBrace)

        let repetitions = 40
        var oldAccepted = 0
        var newAccepted = 0

        // Warm both piece caches so the measurement is steady state, which is
        // what a generation loop sees after its first few tokens.
        for _ in 0..<2 {
            let warmOld = ReferenceJSONTokenFilter(pieceLookup: lookup,
                                                   blockedIDs: Self.blockedIDs,
                                                   stopIDs: Self.stopIDs)
            let warmNew = JSONTokenFilter(pieceLookup: lookup, blockedIDs: Self.blockedIDs,
                                          stopIDs: Self.stopIDs)
            for id in trace {
                _ = warmOld.tryAccept(id)
                _ = warmNew.tryAccept(id)
            }
        }

        let oldNanos = Self.nanoseconds {
            for _ in 0..<repetitions {
                let filter = ReferenceJSONTokenFilter(pieceLookup: lookup,
                                                      blockedIDs: Self.blockedIDs,
                                                      stopIDs: Self.stopIDs)
                for id in trace where filter.tryAccept(id) { oldAccepted += 1 }
            }
        }
        let newNanos = Self.nanoseconds {
            for _ in 0..<repetitions {
                let filter = JSONTokenFilter(pieceLookup: lookup, blockedIDs: Self.blockedIDs,
                                             stopIDs: Self.stopIDs)
                for id in trace where filter.tryAccept(id) { newAccepted += 1 }
            }
        }

        // The two filters must have taken the same decisions, or the numbers
        // are measuring different work.
        #expect(oldAccepted == newAccepted)
        #expect(oldAccepted == trace.count * repetitions)

        let tokens = Double(trace.count * repetitions)
        let oldPerToken = Double(oldNanos) / tokens
        let newPerToken = Double(newNanos) / tokens
        print("""
            [bench] happy path, \(Int(tokens)) tryAccept calls — \(Self.configurationNote)
                    before: \(String(format: "%.1f", oldPerToken)) ns/token
                    after:  \(String(format: "%.1f", newPerToken)) ns/token
                    speedup: \(String(format: "%.2f", oldPerToken / max(newPerToken, 0.001)))x
            """)
        // A shared machine makes wall-clock a poor assertion, so the guard is
        // set where only a catastrophic regression trips it. What is actually
        // asserted above is that both filters took the same decisions; the
        // numbers are for the reader.
        #expect(newPerToken < oldPerToken * 10, "the happy path regressed catastrophically")
    }

    // MARK: - Veto path

    @Test(.timeLimit(.minutes(10)))
    func vetoPathCostPerFallback() {
        let requested = ProcessInfo.processInfo.environment["TURBO_FIELDFARE_BENCH_VOCAB"]
            .flatMap(Int.init)
        let count = requested ?? 65_536
        let vocabulary = BenchVocabulary(count: count)
        let lookup = vocabulary.lookup()

        // A descending-probability vector, which is what a real softmax looks
        // like: a few hundred plausible ids and a long tail.
        var probs = [Float16](repeating: 0, count: count)
        var rng = SplitMix64(seed: 0x5EED_1234)
        for id in 0..<count {
            probs[id] = Float16(Float(UInt16.random(in: 0...1024, using: &rng)) / 65_536)
        }
        // The prose words dominate, as they do in a real distribution.
        for id in 300..<min(count, 1_200) {
            probs[id] = Float16(Float(UInt16.random(in: 1024...4096, using: &rng)) / 8_192)
        }

        func makeFilter(prefix: String) -> JSONTokenFilter {
            let filter = JSONTokenFilter(pieceLookup: lookup, blockedIDs: Self.blockedIDs,
                                         stopIDs: Self.stopIDs,
                                         vocabularyOwner: Self.vetoOwner)
            for byte in Array(prefix.utf8) {
                #expect(filter.tryAccept(Int32(4 + Int(byte))), "prefix byte \(byte) rejected")
            }
            return filter
        }
        func makeReference(prefix: String) -> JSONTokenFilter {
            makeFilter(prefix: prefix)
        }

        // Two states with opposite characters: `expectValue` admits ~30 tokens,
        // so the capped candidate set is all illegal and the old code fell
        // through to the full sort; inside a string almost everything is legal
        // and the first stage answers immediately.
        for (label, prefix) in [("expectValue (structural)", "{\"k\":"),
                                ("inString (dense)", "{\"k\":\"a")] {
            let repetitions = label.hasPrefix("expectValue") ? 12 : 60
            // Prime the mask so the measurement is steady state; the build cost
            // is reported separately below.
            let primer = makeFilter(prefix: prefix)
            _ = primer.admissibleMask(vocab: count)

            var oldPick: Int32?
            var newPick: Int32?
            let oldNanos = Self.nanoseconds {
                for _ in 0..<repetitions {
                    probs.withUnsafeMutableBufferPointer { buffer in
                        oldPick = referenceGrammarFallbackToken(probs: buffer.baseAddress!,
                                                                vocab: count,
                                                                filter: makeReference(prefix: prefix))
                    }
                }
            }
            let newNanos = Self.nanoseconds {
                for _ in 0..<repetitions {
                    probs.withUnsafeMutableBufferPointer { buffer in
                        newPick = grammarFallbackToken(probs: buffer.baseAddress!,
                                                       vocab: count,
                                                       filter: makeFilter(prefix: prefix))
                    }
                }
            }
            #expect(oldPick == newPick, "the two fallbacks disagreed in \(label)")
            let oldPer = Double(oldNanos) / Double(repetitions) / 1_000
            let newPer = Double(newNanos) / Double(repetitions) / 1_000
            print("""
                [bench] veto path — \(label), vocab \(count) — \(Self.configurationNote)
                        before: \(String(format: "%.1f", oldPer)) µs/veto
                        after:  \(String(format: "%.1f", newPer)) µs/veto
                        speedup: \(String(format: "%.2f", oldPer / max(newPer, 0.001)))x
                """)
            #expect(newPer < oldPer * 10, "the veto path regressed catastrophically in \(label)")
        }
    }

    // MARK: - Mask economics

    @Test(.timeLimit(.minutes(5)))
    func maskBuildCostAndFootprint() {
        let count = 65_536
        let vocabulary = BenchVocabulary(count: count)
        let lookup = vocabulary.lookup()
        let flat = GrammarVocabulary(count: count, pieceLookup: lookup)
        let blocked = flat.blockedWords(blockedIDs: Self.blockedIDs.union(Self.stopIDs),
                                        allowedMarkerIDs: [])
        let cache = GrammarMaskCache(vocabulary: flat, dialect: .strict, blocked: blocked)

        var automaton = JSONByteAutomaton()
        var keys: [(String, GrammarStateKey)] = []
        for (label, prefix) in [("expectValue", "{\"k\":"), ("inString", "{\"k\":\"a"),
                                ("afterValue", "{\"k\":1 "), ("expectKey", "{\"k\":1,"),
                                ("complete", "{\"k\":1}")] {
            automaton = JSONByteAutomaton()
            for byte in Array(prefix.utf8) { _ = automaton.consume(byte) }
            if let key = automaton.stateKey { keys.append((label, key)) }
        }
        #expect(keys.count == 5)

        for (label, key) in keys {
            let nanos = Self.nanoseconds { _ = cache.entry(for: key) }
            let entry = cache.entry(for: key)
            let admitted = entry.accept.reduce(0) { $0 + $1.nonzeroBitCount }
            print("""
                [bench] mask build — \(label): \
                \(String(format: "%.2f", Double(nanos) / 1_000_000)) ms, \
                \(admitted) of \(count) ids admitted, residue \(entry.residue.count)
                """)
        }
        let stats = cache.stats
        print("""
            [bench] mask cache: \(stats.entries) entries, \(stats.bytes) bytes \
            (\(String(format: "%.2f", Double(stats.bytes) / 1_048_576)) MiB), \
            builds \(stats.builds), residueMax \(stats.residueMax)
            """)
        // 32 KiB per entry at this vocabulary size; five states is a fifth of
        // the default 4 MiB budget.
        #expect(stats.bytes < 4 << 20)
        #expect(stats.builds == 5)
    }
}
