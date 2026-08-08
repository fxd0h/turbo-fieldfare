import Foundation

/// POD pieces of `JSONByteAutomaton`.
///
/// The automaton used to carry two heap references — a `[Container]` stack and
/// an `.inLiteral([UInt8])` payload — which made `var candidate = automaton`
/// (once per sampled token, and once per candidate during a fallback sweep) a
/// pair of retains, and made every `{`, `[` and literal byte a malloc. Nothing
/// here touches the heap: the whole state is 24 bytes of registers, so copying
/// it is free, hashing it is trivial, and a depth-first walk over the vocabulary
/// can keep one snapshot per token byte on the stack.

// MARK: - Container stack

@usableFromInline
enum JSONContainer: UInt8, Sendable, Equatable {
    case object = 1
    case array = 2
}

/// The open containers, two bits each, index 0 = bottom. `maxDepth` is 128 and
/// a container has two habitants, so the whole stack is 256 bits.
@usableFromInline
struct JSONContainerBits: Sendable, Equatable, Hashable {
    @usableFromInline var w0: UInt64 = 0
    @usableFromInline var w1: UInt64 = 0
    @usableFromInline var w2: UInt64 = 0
    @usableFromInline var w3: UInt64 = 0

    @usableFromInline
    init() {}

    @inline(__always)
    @usableFromInline
    func value(at index: Int) -> UInt8 {
        let shift = UInt64((index & 31) << 1)
        let word: UInt64
        switch index >> 5 {
        case 0: word = w0
        case 1: word = w1
        case 2: word = w2
        default: word = w3
        }
        return UInt8((word >> shift) & 0b11)
    }

    @inline(__always)
    @usableFromInline
    mutating func set(_ raw: UInt8, at index: Int) {
        let shift = UInt64((index & 31) << 1)
        let clear = ~(UInt64(0b11) << shift)
        let bits = UInt64(raw) << shift
        switch index >> 5 {
        case 0: w0 = (w0 & clear) | bits
        case 1: w1 = (w1 & clear) | bits
        case 2: w2 = (w2 & clear) | bits
        default: w3 = (w3 & clear) | bits
        }
    }
}

/// The five stack questions the transition asks. Writing them as a protocol and
/// the transition once, generically, is what keeps the windowed simulation used
/// to build acceptance masks from becoming a second implementation of JSON:
/// there is one `JSONByteAutomaton.step`, specialised twice.
///
/// `trapped` reports that a read fell below what the view actually knows. The
/// exact view can never set it; the windowed one does, and its caller then
/// classifies the token as residue instead of trusting the answer.
@usableFromInline
protocol JSONContainerStackView {
    mutating func isEmptyStack() -> Bool
    mutating func canPush() -> Bool
    mutating func topContainer() -> JSONContainer?
    mutating func push(_ container: JSONContainer)
    mutating func pop()
    var trapped: Bool { get }
}

/// The stack a live automaton carries: every entry is known, so no read can
/// trap and the compiler folds the `trapped` branches away.
@usableFromInline
struct ExactContainerStack: JSONContainerStackView, Sendable, Equatable, Hashable {
    @usableFromInline var bits = JSONContainerBits()
    @usableFromInline var depth: UInt8 = 0

    @usableFromInline
    init() {}

    @usableFromInline
    var trapped: Bool { false }

    @inline(__always)
    @usableFromInline
    mutating func isEmptyStack() -> Bool { depth == 0 }

    @inline(__always)
    @usableFromInline
    mutating func canPush() -> Bool { Int(depth) < JSONByteAutomaton.maxDepth }

    @inline(__always)
    @usableFromInline
    mutating func topContainer() -> JSONContainer? {
        depth == 0 ? nil : JSONContainer(rawValue: bits.value(at: Int(depth) - 1))
    }

    @inline(__always)
    @usableFromInline
    mutating func push(_ container: JSONContainer) {
        bits.set(container.rawValue, at: Int(depth))
        depth &+= 1
    }

    @inline(__always)
    @usableFromInline
    mutating func pop() { depth &-= 1 }
}

// MARK: - Mode payloads

@usableFromInline
enum JSONStringKind: UInt8, Sendable, Equatable, Hashable {
    case objectKey = 0
    case value = 1
    case gemmaValue = 2
}

/// `GemmaToolCallParser` lexes an `[Character]`, so a raw scalar that
/// grapheme-joins with an adjacent ASCII character hides that character from
/// it. Both directions have to be blocked inside a `<|"|>` string.
@usableFromInline
enum JSONGraphemeGuard: UInt8, Sendable, Equatable, Hashable {
    case none = 0
    /// The previous scalar is Grapheme_Cluster_Break=Prepend: it would swallow a
    /// following `<` (the closing delimiter) or `\` (an escape).
    case forward = 1
    /// The previous character is structurally significant to the parser — the
    /// opening delimiter's `>`, or the last character of an escape — so a
    /// combining scalar here would fuse with it and hide it.
    case backward = 2
}

/// The restricted range for the first continuation byte of a UTF-8 sequence.
/// The WHATWG table has exactly four restricted leads plus the generic case, so
/// the old `ClosedRange<UInt8>?` collapses to three bits.
@usableFromInline
enum JSONFirstRange: UInt8, Sendable, Equatable, Hashable {
    case any = 0            // 0x80...0xBF
    case a0BF = 1           // lead E0
    case x809F = 2          // lead ED
    case x90BF = 3          // lead F0
    case x808F = 4          // lead F4

    @inline(__always)
    @usableFromInline
    var lowerBound: UInt8 {
        switch self {
        case .any, .x809F, .x808F: return 0x80
        case .a0BF: return 0xA0
        case .x90BF: return 0x90
        }
    }

    @inline(__always)
    @usableFromInline
    var upperBound: UInt8 {
        switch self {
        case .any, .a0BF, .x90BF: return 0xBF
        case .x809F: return 0x9F
        case .x808F: return 0x8F
        }
    }

    @inline(__always)
    @usableFromInline
    func contains(_ byte: UInt8) -> Bool {
        byte >= lowerBound && byte <= upperBound
    }
}

/// The suffix a `t`/`f`/`n` opener still owes. The old `.inLiteral([UInt8])`
/// allocated a fresh array per consumed byte; the ten reachable suffixes are a
/// word plus a match count.
@usableFromInline
enum JSONLiteralWord: UInt8, Sendable, Equatable, Hashable {
    case rue = 0
    case alse = 1
    case ull = 2

    @inline(__always)
    @usableFromInline
    var count: UInt8 { self == .alse ? 4 : 3 }

    @inline(__always)
    @usableFromInline
    func byte(at index: UInt8) -> UInt8 {
        switch self {
        case .rue:
            switch index {
            case 0: return UInt8(ascii: "r")
            case 1: return UInt8(ascii: "u")
            default: return UInt8(ascii: "e")
            }
        case .alse:
            switch index {
            case 0: return UInt8(ascii: "a")
            case 1: return UInt8(ascii: "l")
            case 2: return UInt8(ascii: "s")
            default: return UInt8(ascii: "e")
            }
        case .ull:
            switch index {
            case 0: return UInt8(ascii: "u")
            case 1: return UInt8(ascii: "l")
            default: return UInt8(ascii: "l")
            }
        }
    }
}

@usableFromInline
enum JSONNumberPhase: Sendable, Equatable, Hashable {
    case afterMinus
    case leadingZero
    /// Saturates at 255. The only read is `digits < digitCap`; the strict
    /// dialect has no cap (so saturation is unobservable) and the Gemma dialect
    /// caps at 15, far below the saturation point.
    case intDigits(UInt8)
    case afterDot
    case fracDigits(UInt8)
    case afterExpMark
    case afterExpSign
    case expDigits

    /// Phases at which the number is a valid JSON number if it ends here.
    @usableFromInline
    var isTerminal: Bool {
        switch self {
        case .leadingZero, .intDigits, .fracDigits, .expDigits: return true
        case .afterMinus, .afterDot, .afterExpMark, .afterExpSign: return false
        }
    }
}

@usableFromInline
enum JSONMode: Sendable, Equatable, Hashable {
    case expectValue
    case expectValueOrClose   // right after '['
    case expectKeyOrClose     // right after '{'
    case expectKey            // after ',' inside an object
    case expectColon
    /// `remaining == 0` means no UTF-8 sequence is in flight. The scalar value
    /// is deliberately NOT tracked here: inside a `"`-delimited string only
    /// `remaining` and `first` are ever read, and `.inString` never reaches the
    /// Gemma paths that need the finished scalar.
    case inString(kind: JSONStringKind, remaining: UInt8, first: JSONFirstRange)
    case stringEscape(kind: JSONStringKind)
    case stringUnicode(kind: JSONStringKind, remaining: UInt8, value: UInt16, expectLow: Bool)
    // A completed high surrogate owes exactly `\` + `u` + a low escape.
    case stringHighSurrogate(kind: JSONStringKind, sawBackslash: Bool)
    case inBareKey                                  // Gemma dialect only
    case gemmaOpen(matched: UInt8)                  // 1...4 delimiter bytes
    /// `delimiter > 0` implies `remaining == 0`: a partial delimiter is ASCII.
    /// Here the accumulated scalar IS read — the dialect needs it to decide
    /// whether it grapheme-merges with an adjacent structural character.
    case inGemmaString(delimiter: UInt8, remaining: UInt8, first: JSONFirstRange,
                       value: UInt32, guard: JSONGraphemeGuard)
    case inNumber(JSONNumberPhase)
    case inLiteral(word: JSONLiteralWord, matched: UInt8)
    case afterValue
    case complete
}

// MARK: - Grapheme classification cache

/// `mergesForward`/`mergesBackward` answer a Unicode question by building two
/// `String`s and counting characters — tens of nanoseconds each, and
/// `rangeHasGraphemeBase` asks it up to 4096 times for one byte. The answer is a
/// pure function of the scalar, so it is memoised. Only the BMP is tabulated
/// (32 KiB); astral scalars fall through to the stdlib, which is where the
/// emoji live and where the very first probe almost always answers.
final class JSONGraphemeClasses: @unchecked Sendable {
    static let shared = JSONGraphemeClasses()

    private static let tabulated = 0x1_0000
    private let lock = NSLock()
    private var knownForward = [UInt64](repeating: 0, count: tabulated / 64)
    private var valueForward = [UInt64](repeating: 0, count: tabulated / 64)
    private var knownBackward = [UInt64](repeating: 0, count: tabulated / 64)
    private var valueBackward = [UInt64](repeating: 0, count: tabulated / 64)

    /// True when this scalar grapheme-merges with a following `<`, which would
    /// hide the closing `<|"|>` from `GemmaToolCallParser`: its lexer scans an
    /// `[Character]`, so a Grapheme_Cluster_Break=Prepend scalar (U+0600,
    /// U+0D4E, …) swallows the delimiter's first byte and the string never
    /// terminates. Asking the stdlib instead of hardcoding the class keeps the
    /// check exact for whatever Unicode version is linked. The same probe
    /// covers `\`, because Prepend joins with anything that follows it.
    static func computeMergesForward(_ scalar: Unicode.Scalar) -> Bool {
        guard !scalar.isASCII else { return false }
        var probe = String(scalar)
        probe.append("<")
        return probe.count == 1
    }

    /// True when this scalar joins onto the preceding character — a combining
    /// mark, ZWJ, and everything else Unicode lets attach backwards. Any ASCII
    /// base answers the same question here (the base-sensitive rules are Hangul,
    /// emoji-ZWJ and regional indicators, none of which an ASCII character
    /// triggers), so one representative probe covers every position the dialect
    /// guards.
    static func computeMergesBackward(_ scalar: Unicode.Scalar) -> Bool {
        guard !scalar.isASCII else { return false }
        var probe = ">"
        probe.unicodeScalars.append(scalar)
        return probe.count == 1
    }

    func mergesForward(_ scalar: Unicode.Scalar) -> Bool {
        guard !scalar.isASCII else { return false }
        let value = Int(scalar.value)
        guard value < Self.tabulated else { return Self.computeMergesForward(scalar) }
        return lookup(value, known: &knownForward, cached: &valueForward,
                      compute: Self.computeMergesForward, scalar: scalar)
    }

    func mergesBackward(_ scalar: Unicode.Scalar) -> Bool {
        guard !scalar.isASCII else { return false }
        let value = Int(scalar.value)
        guard value < Self.tabulated else { return Self.computeMergesBackward(scalar) }
        return lookup(value, known: &knownBackward, cached: &valueBackward,
                      compute: Self.computeMergesBackward, scalar: scalar)
    }

    private func lookup(_ value: Int, known: inout [UInt64], cached: inout [UInt64],
                        compute: (Unicode.Scalar) -> Bool, scalar: Unicode.Scalar) -> Bool {
        let word = value >> 6
        let bit = UInt64(1) << UInt64(value & 63)
        lock.lock()
        if known[word] & bit != 0 {
            let answer = cached[word] & bit != 0
            lock.unlock()
            return answer
        }
        lock.unlock()
        let answer = compute(scalar)
        lock.lock()
        known[word] |= bit
        if answer { cached[word] |= bit }
        lock.unlock()
        return answer
    }
}
