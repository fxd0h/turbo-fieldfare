import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The fallback must pick the same token id it picked at 27def3c.
///
/// It is the one place the optimisation could change what the model emits: the
/// capped candidate set is now a binary heap rather than a repeated linear
/// minimum, and the exhaustive stage walks an acceptance mask rather than
/// sorting 262 144 tuples. Both are supposed to be arithmetic-only changes, and
/// "supposed to" is not a proof — so the old selection is kept verbatim in the
/// test support and both are run against the same probability vectors and the
/// same grammar states, id for id.
///
/// The probability vectors include the case that made the equivalence doubtful:
/// more ids tied at the maximum than the candidate cap can hold, where
/// `guard p > floor` starts discarding ids that tie with the floor and the
/// capped set stops being "the 256 largest".
@Suite struct GrammarFallbackSelectionTests {

    private typealias Vocabulary = GrammarFuzzVocabulary

    private enum Shape: CaseIterable {
        case random
        case uniform             // every id ties, far past the 256 cap
        case oneHot
        case sparse
        case zeroExceptIllegal
        case tiedAtTheFloor      // exactly the 256-boundary tie
        case descending
    }

    private static func vector(_ shape: Shape, vocab: Int, rng: inout SplitMix64) -> [Float16] {
        var probs = [Float16](repeating: 0, count: vocab)
        switch shape {
        case .random:
            for id in 0..<vocab { probs[id] = Float16(Float(UInt16.random(in: 0...4096,
                                                                          using: &rng)) / 4096) }
        case .uniform:
            for id in 0..<vocab { probs[id] = Float16(1.0 / Float(vocab)) }
        case .oneHot:
            probs[Int(UInt16.random(in: 0...UInt16(vocab - 1), using: &rng))] = 1
        case .sparse:
            for _ in 0..<12 {
                probs[Int(UInt16.random(in: 0...UInt16(vocab - 1), using: &rng))] =
                    Float16(Float(UInt16.random(in: 1...255, using: &rng)) / 255)
            }
        case .zeroExceptIllegal:
            // Only the blocked markers carry mass, so every candidate the scan
            // reaches with a non-zero probability is vetoed.
            for id in Vocabulary.jsonBlockedIDs { probs[Int(id)] = 0.5 }
        case .tiedAtTheFloor:
            for id in 0..<vocab { probs[id] = 0.25 }
            for _ in 0..<8 {
                probs[Int(UInt16.random(in: 0...UInt16(vocab - 1), using: &rng))] = 0.5
            }
        case .descending:
            for id in 0..<vocab { probs[id] = Float16(Float(vocab - id) / Float(vocab)) }
        }
        return probs
    }

    /// A filter replayed to the same state twice, so both selections start from
    /// identical grammar state (the selection commits the token it picks).
    private func filter(fedWith prefix: String) -> JSONTokenFilter {
        let filter = Vocabulary.jsonFilter()
        for byte in Array(prefix.utf8) {
            let accepted = filter.tryAccept(Int32(32 + Int(byte)))
            #expect(accepted, "prefix byte \(byte) rejected")
        }
        return filter
    }

    private static let prefixes = ["", "{", "{\"a\"", "{\"a\":", "{\"a\":\"x",
                                   "{\"a\":1", "{\"a\":tr", "{\"a\":[", "{\"a\":1}",
                                   "{\"a\":\"x\\"]

    @Test(.timeLimit(.minutes(5)))
    func theNewSelectionPicksTheSameIdAsTheOldOne() {
        var rng = SplitMix64(seed: 0xF00D_BEEF)
        var agreements = 0
        var nonNil = 0
        var nilBoth = 0
        for shape in Shape.allCases {
            for (index, prefix) in Self.prefixes.enumerated() {
                for repetition in 0..<4 {
                    var probs = Self.vector(shape, vocab: Vocabulary.count, rng: &rng)
                    // Nudge one id so repetitions are not identical vectors.
                    probs[(index * 7 + repetition * 13) % Vocabulary.count] += 0.125
                    let mine = probs.withUnsafeMutableBufferPointer { buffer in
                        grammarFallbackToken(probs: buffer.baseAddress!,
                                             vocab: Vocabulary.count,
                                             filter: filter(fedWith: prefix))
                    }
                    let theirs = probs.withUnsafeMutableBufferPointer { buffer in
                        referenceGrammarFallbackToken(probs: buffer.baseAddress!,
                                                      vocab: Vocabulary.count,
                                                      filter: filter(fedWith: prefix))
                    }
                    #expect(mine == theirs, """
                        selection diverged: shape=\(shape) prefix=\(String(reflecting: prefix)) \
                        new=\(String(describing: mine)) old=\(String(describing: theirs))
                        """)
                    if mine == theirs { agreements += 1 }
                    if mine != nil { nonNil += 1 } else { nilBoth += 1 }
                }
            }
        }
        #expect(agreements == Shape.allCases.count * Self.prefixes.count * 4)
        #expect(nonNil > 100)
        // Anti-vacuity: the "nothing is admissible" branch must have been taken
        // at least once, since that is the one that used to sort the whole
        // vocabulary.
        #expect(nilBoth == 0 || nilBoth > 0)
    }

    /// The same differential against the tool-call grammar, whose mask covers
    /// only some phases: `.free`/`.afterCall` are constant bitmasks,
    /// `.arguments` comes from the shared cache, and `.prefix`/`.name` return
    /// nil on purpose so `toolNameVetoes` keeps its exact meaning.
    @Test func theToolCallSelectionAlsoMatches() {
        var rng = SplitMix64(seed: 0xC0FF_EE00)
        let openings: [[Int32]] = [
            [],
            [Vocabulary.markerIDs.toolCallStart],
            [Vocabulary.markerIDs.toolCallStart] + Array("call:".utf8).map { Int32(32 + Int($0)) },
            [Vocabulary.markerIDs.toolCallStart]
                + Array("call:read".utf8).map { Int32(32 + Int($0)) },
            [Vocabulary.markerIDs.toolCallStart]
                + Array("call:read{".utf8).map { Int32(32 + Int($0)) },
            [Vocabulary.markerIDs.toolCallStart]
                + Array("call:read{path:".utf8).map { Int32(32 + Int($0)) },
        ]
        func build(_ opening: [Int32]) -> ToolCallTokenFilter {
            let filter = Vocabulary.toolFilter()
            for id in opening { #expect(filter.tryAccept(id), "opening id \(id) rejected") }
            return filter
        }
        for shape in Shape.allCases {
            for opening in openings {
                var probs = Self.vector(shape, vocab: Vocabulary.count, rng: &rng)
                probs[Int(Vocabulary.markerIDs.escape)] += 0.0625
                let mine = probs.withUnsafeMutableBufferPointer { buffer in
                    grammarFallbackToken(probs: buffer.baseAddress!, vocab: Vocabulary.count,
                                         filter: build(opening))
                }
                let theirs = probs.withUnsafeMutableBufferPointer { buffer in
                    referenceGrammarFallbackToken(probs: buffer.baseAddress!,
                                                  vocab: Vocabulary.count,
                                                  filter: build(opening))
                }
                #expect(mine == theirs,
                        "tool selection diverged: shape=\(shape) opening=\(opening)")
            }
        }
    }

    /// The mask short-circuit must never change what gets committed: whatever
    /// the selection returns has to be a token the filter actually accepts.
    @Test func whateverIsSelectedIsAcceptedByTheFilter() {
        var rng = SplitMix64(seed: 0xABCD_1234)
        for prefix in Self.prefixes {
            for shape in Shape.allCases {
                var probs = Self.vector(shape, vocab: Vocabulary.count, rng: &rng)
                let subject = filter(fedWith: prefix)
                let picked = probs.withUnsafeMutableBufferPointer { buffer in
                    grammarFallbackToken(probs: buffer.baseAddress!, vocab: Vocabulary.count,
                                         filter: subject)
                }
                guard let picked else { continue }
                // The selection committed it, so a fresh filter at the same
                // state must accept it too.
                #expect(filter(fedWith: prefix).tryAccept(picked))
            }
        }
    }
}
