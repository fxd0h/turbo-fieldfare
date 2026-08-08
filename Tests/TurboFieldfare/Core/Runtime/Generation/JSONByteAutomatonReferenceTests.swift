import Testing
import Foundation
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The contract for the plain-old-data rewrite: `JSONByteAutomaton` must agree
/// with the frozen 27def3c implementation on every byte of every stream, in
/// both dialects.
///
/// "No observable behaviour changes" was previously pinned nowhere — the suites
/// cover the cases someone thought of. This drives both automata in lockstep
/// over biased random byte streams and compares the `consume` verdict plus
/// `isComplete` and `canStop` after each byte, which is the whole observable
/// surface. It also covers the one place where a rejection is NOT
/// state-preserving (a partial `<|"|>` match resets its matcher before
/// re-dispatching), because the reference has that quirk too.
@Suite struct JSONByteAutomatonReferenceTests {

    private enum Bias: CaseIterable {
        case jsonish            // structural bytes and ASCII
        case escapeHeavy        // backslashes and hex
        case delimiterFragments // `<`, `|`, `"`, `>` in every order
        case splitUTF8          // leads and continuations, valid and not
        case deepNesting        // brackets only
        case longNumbers        // digits, dots, signs, exponents
        case wholeByteRange     // anything at all
    }

    private static func nextByte(_ bias: Bias, _ rng: inout SplitMix64) -> UInt8 {
        switch bias {
        case .jsonish:
            let alphabet = Array(#"{}[],:"\ tfn0123456789.-+eE abcxyz"#.utf8)
            return alphabet.randomElement(using: &rng)!
        case .escapeHeavy:
            let alphabet = Array(#"\u"nrtbf/0123456789abcdefABCDEF"#.utf8)
            return alphabet.randomElement(using: &rng)!
        case .delimiterFragments:
            let alphabet = Array(#"<|">{}:,a1"#.utf8)
            return alphabet.randomElement(using: &rng)!
        case .splitUTF8:
            let alphabet: [UInt8] = [0xC2, 0xC3, 0xC0, 0xC1, 0xE0, 0xE1, 0xED, 0xEE,
                                     0xF0, 0xF4, 0xF5, 0xFF, 0x80, 0x8F, 0x9F, 0xA0,
                                     0xBF, 0xCC, 0x0D, 0x22, 0x5C, 0x3C]
            return alphabet.randomElement(using: &rng)!
        case .deepNesting:
            let alphabet = Array("[]{}\"a:,1".utf8)
            return alphabet.randomElement(using: &rng)!
        case .longNumbers:
            let alphabet = Array("0123456789.-+eE,]}[".utf8)
            return alphabet.randomElement(using: &rng)!
        case .wholeByteRange:
            return UInt8.random(in: 0...255, using: &rng)
        }
    }

    private struct Coverage {
        var accepted = 0
        var rejected = 0
        var completed = 0
        var stoppable = 0
        var deepestDepth = 0
    }

    private func lockstep(seed: UInt64, bias: Bias, dialect: JSONByteAutomaton.Dialect,
                          steps: Int, coverage: inout Coverage) -> Bool {
        var rng = SplitMix64(seed: seed)
        var subject = JSONByteAutomaton(
            dialect: dialect == .strict ? .strict : .gemmaToolArguments)
        var reference = ReferenceJSONByteAutomaton(
            dialect: dialect == .strict ? .strict : .gemmaToolArguments)
        var trace: [UInt8] = []
        // The deep-nesting bias wants to reach the 128 cap, which random bytes
        // will not do on their own.
        var forced = bias == .deepNesting ? Int.random(in: 0...130, using: &rng) : 0
        var depth = 0
        for _ in 0..<steps {
            let byte: UInt8
            if forced > 0 {
                forced -= 1
                byte = dialect == .strict ? UInt8(ascii: "[") : UInt8(ascii: "{")
            } else {
                byte = Self.nextByte(bias, &rng)
            }
            trace.append(byte)
            let mine = subject.consume(byte)
            let theirs = reference.consume(byte)
            guard mine == theirs else {
                Issue.record("""
                    consume diverged at byte \(trace.count): mine=\(mine) reference=\(theirs) \
                    seed=\(seed) bias=\(bias) dialect=\(dialect) trace=\(trace)
                    """)
                return false
            }
            guard subject.isComplete == reference.isComplete,
                  subject.canStop == reference.canStop else {
                Issue.record("""
                    state diverged at byte \(trace.count) seed=\(seed) bias=\(bias) \
                    dialect=\(dialect) trace=\(trace)
                    """)
                return false
            }
            if mine {
                coverage.accepted += 1
                if byte == UInt8(ascii: "[") || byte == UInt8(ascii: "{") { depth += 1 }
                if byte == UInt8(ascii: "]") || byte == UInt8(ascii: "}") { depth -= 1 }
                coverage.deepestDepth = max(coverage.deepestDepth, depth)
            } else {
                coverage.rejected += 1
            }
            if subject.isComplete { coverage.completed += 1 }
            if subject.canStop { coverage.stoppable += 1 }
        }
        return true
    }

    @Test(.timeLimit(.minutes(5)))
    func theRewriteMatchesTheFrozenAutomatonByteForByte() {
        let requested = ProcessInfo.processInfo.environment["TURBO_FIELDFARE_FUZZ_WALKS"]
            .flatMap(Int.init)
        let walks = max(requested ?? 50_000, 50_000)
        var coverage = Coverage()
        let biases = Bias.allCases
        for index in 0..<walks {
            let seed = 0x9E37_79B9_7F4A_7C15 &* UInt64(index) &+ 0x1234_5678
            let bias = biases[index % biases.count]
            let dialect: JSONByteAutomaton.Dialect =
                (index / biases.count).isMultiple(of: 2) ? .strict : .gemmaToolArguments
            let steps = bias == .deepNesting ? 160 : 40
            guard lockstep(seed: seed, bias: bias, dialect: dialect,
                           steps: steps, coverage: &coverage) else { return }
        }
        // Anti-vacuity: a lockstep that only ever rejects proves nothing.
        #expect(coverage.accepted > 100_000)
        #expect(coverage.rejected > 100_000)
        #expect(coverage.completed > 100)
        #expect(coverage.stoppable > 100)
        #expect(coverage.deepestDepth >= JSONByteAutomaton.maxDepth)
    }

    /// The prefixes the fuzz will not stumble on: exact openings that park the
    /// automaton in each of the sixteen modes, then every byte from both.
    @Test(arguments: JSONByteAutomaton.Dialect.allCases)
    func everyModeAgreesOnEveryByte(dialect: JSONByteAutomaton.Dialect) {
        let openings: [String]
        switch dialect {
        case .strict:
            openings = ["", " ", "{", "{\"", "{\"a", "{\"a\"", "{\"a\":", "{\"a\":1",
                        "{\"a\":1,", "{\"a\":\"", "{\"a\":\"x\\", "{\"a\":\"\\u",
                        "{\"a\":\"\\u0", "{\"a\":\"\\ud800", "{\"a\":\"\\ud800\\",
                        "{\"a\":\"\\ud800\\u", "{\"a\":true", "{\"a\":tr", "{\"a\":n",
                        "{\"a\":f", "[", "[1", "[1.", "[1.5", "[1e", "[1e+", "[0",
                        "[-", "{}", "[]", "1", "12345678901234567890",
                        "{\"a\":\"\u{00E9}", "{\"a\":\"\u{1F601}"]
        case .gemmaToolArguments:
            openings = ["", "{", "{a", "{a:", "{a:1", "{a:1,", "{a:<", "{a:<|",
                        "{a:<|\"", "{a:<|\"|", "{a:<|\"|>", "{a:<|\"|>x",
                        "{a:<|\"|>x<", "{a:<|\"|>x<|", "{a:<|\"|>\\", "{a:<|\"|>\\u",
                        "{a:<|\"|>\\ud800", "{a:{", "{a:[", "{a:[1", "{a:true",
                        "{a:tr", "{a:null", "{a:0", "{a:0.", "{a:123456789012345",
                        "{a:<|\"|>\u{00E9}", "{a:<|\"|>\u{0300}", "{}", "{a:{}}"]
        }
        for opening in openings {
            for byte in UInt8(0)...UInt8(255) {
                var subject = JSONByteAutomaton(dialect: dialect)
                var reference = ReferenceJSONByteAutomaton(
                    dialect: dialect == .strict ? .strict : .gemmaToolArguments)
                var reachable = true
                for prefixByte in Array(opening.utf8) {
                    let mine = subject.consume(prefixByte)
                    let theirs = reference.consume(prefixByte)
                    #expect(mine == theirs, "prefix \(opening) diverged")
                    if !mine { reachable = false; break }
                }
                guard reachable else { break }
                let mine = subject.consume(byte)
                let theirs = reference.consume(byte)
                #expect(mine == theirs,
                        "opening \(String(reflecting: opening)) + byte \(byte) diverged")
                #expect(subject.isComplete == reference.isComplete)
                #expect(subject.canStop == reference.canStop)
            }
        }
    }
}
