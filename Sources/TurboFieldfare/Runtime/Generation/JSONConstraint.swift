import Foundation

/// Byte-level JSON acceptor for constrained decoding.
///
/// Operates on raw UTF-8 bytes so tokenizer pieces that split multi-byte
/// codepoints (byte-fallback `<0xNN>` tokens, SentencePiece surface splits)
/// never confuse it: inside a string every byte ≥ 0x20 is legal, including
/// UTF-8 continuation bytes, so a codepoint split across two tokens is
/// accepted byte by byte.
///
/// The grammar is RFC 8259 JSON with surrogate pairing enforced in `\uXXXX`
/// escapes: a high surrogate must be followed immediately by `\u` + a low
/// surrogate, and a lone low surrogate is rejected — Foundation's JSON
/// parsers refuse lone surrogates, so allowing them would break the
/// decodable-output guarantee. Root may be any JSON value. A root-level bare number is the one case where "complete"
/// cannot be decided without lookahead (more digits may follow); `canStop`
/// reports it as stoppable while `isComplete` stays false until a terminator
/// byte lands.
///
/// Inside strings the automaton validates UTF-8 sequence structure (lead and
/// continuation ranges per the WHATWG table, rejecting overlongs, surrogates
/// and > U+10FFFF), so a document it completes is always decodable text — a
/// grammar-driven fallback can never splice invalid bytes into a string.
///
/// The state is plain old data (see `JSONAutomatonState.swift`): copying it is
/// a register move, so the copy-on-try the token filters perform costs nothing,
/// and a mask builder can keep one snapshot per token byte on the stack.
public struct JSONByteAutomaton: Sendable, Equatable, Hashable {
    /// Containers deeper than this are rejected; matches llama.cpp's default
    /// guard against runaway nesting. It also bounds the unbounded recursion in
    /// `GemmaToolCallParser`'s `object()`/`value()`.
    public static let maxDepth = 128

    /// Which language the automaton accepts. `.strict` is RFC 8259 — the
    /// `--force-json` path, unchanged. `.gemmaToolArguments` is the tool-call
    /// argument dialect the Gemma 4 chat template renders and
    /// `GemmaToolCallParser` reads: an object root with BARE keys at every
    /// depth, strings delimited by the `<|"|>` escape token instead of quotes,
    /// and bounded numbers with no exponent.
    public enum Dialect: UInt8, Sendable, Equatable, Hashable, CaseIterable {
        case strict = 0
        case gemmaToolArguments = 1
    }

    /// The tokenizer's escape token, used verbatim as the dialect's string
    /// delimiter. It has no proper border, so its KMP failure function is
    /// identically zero: on a mismatch the matcher resets to zero and
    /// re-dispatches the current byte, which is byte for byte the leftmost scan
    /// `GemmaToolCallParser.gemmaString()` performs.
    @usableFromInline
    static let gemmaDelimiterCount = 5

    @inline(__always)
    @usableFromInline
    static func gemmaDelimiterByte(_ index: Int) -> UInt8 {
        switch index {                       // `<|"|>`
        case 0: return UInt8(ascii: "<")
        case 1: return UInt8(ascii: "|")
        case 2: return UInt8(ascii: "\"")
        case 3: return UInt8(ascii: "|")
        default: return UInt8(ascii: ">")
        }
    }

    /// Digits accepted on each side of the decimal point in the Gemma dialect.
    /// `Decimal(string:)` returns nil past an implementation-defined magnitude
    /// and the parser turns that nil into `.malformed`, so bounding the literal
    /// removes Foundation's boundary from the subset argument.
    @usableFromInline
    static let maximumNumberDigits: UInt8 = 15

    @usableFromInline var stack = ExactContainerStack()
    @usableFromInline var mode: JSONMode = .expectValue

    public let dialect: Dialect

    public init(dialect: Dialect = .strict) {
        self.dialect = dialect
    }

    /// The root value is closed; only trailing whitespace may follow.
    public var isComplete: Bool { mode == .complete }

    /// EOS would leave valid JSON here. True at `complete`, and also for a
    /// root-level bare number sitting on a terminal phase.
    public var canStop: Bool {
        if mode == .complete { return true }
        if case .inNumber(let phase) = mode, stack.depth == 0 { return phase.isTerminal }
        return false
    }

    /// Feed one byte. Returns false when the byte cannot extend a valid JSON
    /// document.
    public mutating func consume(_ byte: UInt8) -> Bool {
        Self.step(byte, mode: &mode, stack: &stack, dialect: dialect)
    }

    // MARK: - Transition

    /// The one and only JSON transition. `S` is `ExactContainerStack` for a
    /// live automaton and `WindowedContainerStack` when a mask is being built
    /// from a state key; both specialisations are compiled from this source, so
    /// the windowed run can never drift from the exact one.
    @_specialize(exported: false, kind: full, where S == ExactContainerStack)
    @_specialize(exported: false, kind: full, where S == WindowedContainerStack)
    @usableFromInline
    static func step<S: JSONContainerStackView>(_ byte: UInt8,
                                                mode: inout JSONMode,
                                                stack: inout S,
                                                dialect: Dialect) -> Bool {
        switch mode {
        case .expectValue, .expectValueOrClose:
            if isWhitespace(byte) { return true }
            if byte == UInt8(ascii: "]"), mode == .expectValueOrClose {
                return closeContainer(&mode, &stack)
            }
            return startValue(byte, &mode, &stack, dialect)

        case .expectKeyOrClose:
            if isWhitespace(byte) { return true }
            if byte == UInt8(ascii: "}") { return closeContainer(&mode, &stack) }
            return startKey(byte, &mode, dialect)

        case .expectKey:
            if isWhitespace(byte) { return true }
            return startKey(byte, &mode, dialect)

        case .expectColon:
            if isWhitespace(byte) { return true }
            if byte == UInt8(ascii: ":") { mode = .expectValue; return true }
            return false

        case .inBareKey:
            if isWhitespace(byte) { mode = .expectColon; return true }
            if byte == UInt8(ascii: ":") { mode = .expectValue; return true }
            return isBareKeyByte(byte)

        case .inString(let kind, let remaining, let first):
            if remaining > 0 {
                guard first.contains(byte) else { return false }
                mode = .inString(kind: kind, remaining: remaining - 1, first: .any)
                return true
            }
            switch byte {
            case UInt8(ascii: "\""):
                mode = closedStringMode(kind, &stack)
                return true
            case UInt8(ascii: "\\"):
                mode = .stringEscape(kind: kind)
                return true
            case 0x00..<0x20:
                return false
            case 0x20...0x7F:
                return true
            default:
                guard let lead = utf8Lead(byte) else { return false }
                mode = .inString(kind: kind, remaining: lead.remaining, first: lead.first)
                return true
            }

        case .gemmaOpen(let matched):
            guard byte == gemmaDelimiterByte(Int(matched)) else { return false }
            mode = Int(matched) == gemmaDelimiterCount - 1
                ? .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0,
                                 guard: .backward)
                : .gemmaOpen(matched: matched + 1)
            return true

        case .inGemmaString(let delimiter, let remaining, let first, let value,
                            let graphemeGuard):
            if remaining > 0 {
                guard first.contains(byte) else { return false }
                let accumulated = value << 6 | UInt32(byte & 0x3F)
                let rest = remaining - 1
                if rest == 0 {
                    guard let scalar = Unicode.Scalar(accumulated) else { return false }
                    if graphemeGuard == .backward, mergesBackward(scalar) { return false }
                    mode = .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0,
                                          guard: mergesForward(scalar) ? .forward : .none)
                    return true
                }
                // Prune sequence prefixes every continuation byte would have to
                // reject, which would strand the fallback scan mid-codepoint:
                // after `CC` under a backward guard all 64 completions are
                // combining marks.
                guard graphemeGuard != .backward
                        || rangeHasGraphemeBase(pendingScalarRange(remaining: rest,
                                                                  first: .any,
                                                                  value: accumulated)) else {
                    return false
                }
                mode = .inGemmaString(delimiter: 0, remaining: rest, first: .any,
                                      value: accumulated, guard: graphemeGuard)
                return true
            }
            if delimiter > 0 {
                if byte == gemmaDelimiterByte(Int(delimiter)) {
                    mode = Int(delimiter) == gemmaDelimiterCount - 1
                        ? endedValueMode(&stack)
                        : .inGemmaString(delimiter: delimiter + 1, remaining: 0, first: .any,
                                         value: 0, guard: .none)
                    return true
                }
                mode = .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0,
                                      guard: .none)
                return step(byte, mode: &mode, stack: &stack, dialect: dialect)
            }
            switch byte {
            case UInt8(ascii: "<"):
                // A Prepend scalar would swallow this byte in the parser's
                // grapheme-cluster lexer, hiding the closing delimiter.
                guard graphemeGuard != .forward else { return false }
                mode = .inGemmaString(delimiter: 1, remaining: 0, first: .any, value: 0,
                                      guard: .none)
                return true
            case UInt8(ascii: "\\"):
                guard graphemeGuard != .forward else { return false }
                mode = .stringEscape(kind: .gemmaValue)
                return true
            case 0x09, 0x0A, 0x0D:
                mode = .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0,
                                      guard: .none)
                return true
            case 0x00..<0x20:
                return false
            case 0x20...0x7F:
                // ASCII never joins backwards onto an ASCII character, so it
                // always clears the guard and is always available — which is
                // what keeps the fallback scan from running out of options.
                mode = .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0,
                                      guard: .none)
                return true
            default:
                guard let lead = utf8Lead(byte) else { return false }
                guard graphemeGuard != .backward
                        || rangeHasGraphemeBase(pendingScalarRange(remaining: lead.remaining,
                                                                  first: lead.first,
                                                                  value: lead.value)) else {
                    return false
                }
                mode = .inGemmaString(delimiter: 0, remaining: lead.remaining,
                                      first: lead.first, value: lead.value,
                                      guard: graphemeGuard)
                return true
            }

        case .stringEscape(let kind):
            switch byte {
            case UInt8(ascii: "\""), UInt8(ascii: "\\"), UInt8(ascii: "/"),
                 UInt8(ascii: "b"), UInt8(ascii: "f"), UInt8(ascii: "n"),
                 UInt8(ascii: "r"), UInt8(ascii: "t"):
                mode = openStringMode(kind)
                return true
            case UInt8(ascii: "u"):
                mode = .stringUnicode(kind: kind, remaining: 4, value: 0, expectLow: false)
                return true
            default:
                return false
            }

        case .stringUnicode(let kind, let remaining, let value, let expectLow):
            guard let digit = hexValue(byte) else { return false }
            let accumulated = value << 4 | UInt16(digit)
            if remaining > 1 {
                // Prune escape prefixes no digit can complete, or the fallback
                // scan strands the automaton mid-escape with the whole
                // vocabulary vetoed: after `\udc2` every hex digit spells a
                // lone low surrogate, and under `\u` + expectLow every prefix
                // outside D8...DF can never reach one.
                let shift = UInt16(4 * (remaining - 1))
                let lowest = accumulated << shift
                let highest = lowest | ((1 << shift) - 1)
                let lowSurrogates: ClosedRange<UInt16> = 0xDC00...0xDFFF
                let reachable = expectLow
                    ? (lowest...highest).overlaps(lowSurrogates)
                    : !(lowest >= lowSurrogates.lowerBound
                        && highest <= lowSurrogates.upperBound)
                guard reachable else { return false }
                mode = .stringUnicode(kind: kind, remaining: remaining - 1,
                                      value: accumulated, expectLow: expectLow)
                return true
            }
            let isHigh = (0xD800...0xDBFF).contains(accumulated)
            let isLow = (0xDC00...0xDFFF).contains(accumulated)
            if expectLow {
                guard isLow else { return false }
                mode = openStringMode(kind)
                return true
            }
            if isLow { return false }               // lone low surrogate
            mode = isHigh
                ? .stringHighSurrogate(kind: kind, sawBackslash: false)
                : openStringMode(kind)
            return true

        case .stringHighSurrogate(let kind, let sawBackslash):
            if !sawBackslash {
                guard byte == UInt8(ascii: "\\") else { return false }
                mode = .stringHighSurrogate(kind: kind, sawBackslash: true)
                return true
            }
            guard byte == UInt8(ascii: "u") else { return false }
            mode = .stringUnicode(kind: kind, remaining: 4, value: 0, expectLow: true)
            return true

        case .inNumber(let phase):
            if let next = numberPhase(phase, byte, dialect) {
                mode = .inNumber(next)
                return true
            }
            guard phase.isTerminal else { return false }
            // The number ends where a non-number byte lands; close the value
            // and let the terminator byte act on the new mode. Nothing the
            // recursive call can do mutates the stack before it returns false,
            // so restoring the mode restores the whole state.
            let saved = mode
            mode = endedValueMode(&stack)
            if step(byte, mode: &mode, stack: &stack, dialect: dialect) { return true }
            mode = saved
            return false

        case .inLiteral(let word, let matched):
            guard byte == word.byte(at: matched) else { return false }
            let next = matched + 1
            mode = next == word.count ? endedValueMode(&stack)
                                      : .inLiteral(word: word, matched: next)
            return true

        case .afterValue:
            if isWhitespace(byte) { return true }
            let top = stack.topContainer()
            switch (top, byte) {
            case (.object, UInt8(ascii: ",")): mode = .expectKey; return true
            case (.object, UInt8(ascii: "}")): return closeContainer(&mode, &stack)
            case (.array, UInt8(ascii: ",")): mode = .expectValue; return true
            case (.array, UInt8(ascii: "]")): return closeContainer(&mode, &stack)
            default: return false
            }

        case .complete:
            return isWhitespace(byte)
        }
    }

    // MARK: - Transitions

    /// An object key. `.strict` wants `"`; the Gemma dialect wants a bare
    /// identifier — the chat template renders keys unquoted at every depth
    /// (`format_argument` propagates `escape_keys=False` into nested mappings)
    /// and the parser rejects quoted ones, which is failure cause #1 in the
    /// upstream report.
    @inline(__always)
    @usableFromInline
    static func startKey(_ byte: UInt8, _ mode: inout JSONMode, _ dialect: Dialect) -> Bool {
        switch dialect {
        case .strict:
            guard byte == UInt8(ascii: "\"") else { return false }
            mode = .inString(kind: .objectKey, remaining: 0, first: .any)
            return true
        case .gemmaToolArguments:
            guard isBareKeyByte(byte) else { return false }
            mode = .inBareKey
            return true
        }
    }

    @usableFromInline
    static func startValue<S: JSONContainerStackView>(_ byte: UInt8,
                                                      _ mode: inout JSONMode,
                                                      _ stack: inout S,
                                                      _ dialect: Dialect) -> Bool {
        if dialect == .gemmaToolArguments {
            // The tool-call body is always an argument object.
            guard !stack.isEmptyStack() || byte == UInt8(ascii: "{") else { return false }
            if byte == UInt8(ascii: "<") {
                mode = .gemmaOpen(matched: 1)
                return true
            }
            // The parser's `"`-delimited path silently eats interior
            // whitespace, so a quoted string would decode to something other
            // than what was generated. Only the escape-token delimiter passes.
            guard byte != UInt8(ascii: "\"") else { return false }
        }
        switch byte {
        case UInt8(ascii: "\""):
            mode = .inString(kind: .value, remaining: 0, first: .any)
        case UInt8(ascii: "{"):
            guard stack.canPush() else { return false }
            stack.push(.object)
            mode = .expectKeyOrClose
        case UInt8(ascii: "["):
            guard stack.canPush() else { return false }
            stack.push(.array)
            mode = .expectValueOrClose
        case UInt8(ascii: "t"):
            mode = .inLiteral(word: .rue, matched: 0)
        case UInt8(ascii: "f"):
            mode = .inLiteral(word: .alse, matched: 0)
        case UInt8(ascii: "n"):
            mode = .inLiteral(word: .ull, matched: 0)
        case UInt8(ascii: "-"):
            mode = .inNumber(.afterMinus)
        case UInt8(ascii: "0"):
            mode = .inNumber(.leadingZero)
        case UInt8(ascii: "1")...UInt8(ascii: "9"):
            mode = .inNumber(.intDigits(1))
        default:
            return false
        }
        return true
    }

    @inline(__always)
    @usableFromInline
    static func closeContainer<S: JSONContainerStackView>(_ mode: inout JSONMode,
                                                          _ stack: inout S) -> Bool {
        stack.pop()
        mode = stack.isEmptyStack() ? .complete : .afterValue
        return true
    }

    @inline(__always)
    @usableFromInline
    static func endedValueMode<S: JSONContainerStackView>(_ stack: inout S) -> JSONMode {
        stack.isEmptyStack() ? .complete : .afterValue
    }

    /// Back into the string body after an escape. The escape's raw text is
    /// ASCII, so nothing can be swallowed forwards — but its last character is
    /// one the parser's `escapedFragment` compares literally, so a combining
    /// scalar must not fuse onto it.
    @inline(__always)
    @usableFromInline
    static func openStringMode(_ kind: JSONStringKind) -> JSONMode {
        kind == .gemmaValue
            ? .inGemmaString(delimiter: 0, remaining: 0, first: .any, value: 0, guard: .backward)
            : .inString(kind: kind, remaining: 0, first: .any)
    }

    @inline(__always)
    @usableFromInline
    static func closedStringMode<S: JSONContainerStackView>(_ kind: JSONStringKind,
                                                            _ stack: inout S) -> JSONMode {
        kind == .objectKey ? .expectColon : endedValueMode(&stack)
    }

    /// The bare-key alphabet `GemmaToolCallParser.objectKey()` accepts,
    /// narrowed to ASCII so the trie and the fallback scan stay byte-local.
    @inline(__always)
    @usableFromInline
    static func isBareKeyByte(_ byte: UInt8) -> Bool {
        switch byte {
        case UInt8(ascii: "A")...UInt8(ascii: "Z"),
             UInt8(ascii: "a")...UInt8(ascii: "z"),
             UInt8(ascii: "0")...UInt8(ascii: "9"),
             UInt8(ascii: "_"), UInt8(ascii: "-"),
             UInt8(ascii: "."), UInt8(ascii: "$"):
            return true
        default:
            return false
        }
    }

    @inline(__always)
    @usableFromInline
    static func mergesForward(_ scalar: Unicode.Scalar) -> Bool {
        JSONGraphemeClasses.shared.mergesForward(scalar)
    }

    @inline(__always)
    @usableFromInline
    static func mergesBackward(_ scalar: Unicode.Scalar) -> Bool {
        JSONGraphemeClasses.shared.mergesBackward(scalar)
    }

    /// The exact set of scalars an unfinished UTF-8 sequence can still reach,
    /// honouring the lead byte's restricted first-continuation range.
    @usableFromInline
    static func pendingScalarRange(remaining: UInt8, first: JSONFirstRange,
                                   value: UInt32) -> ClosedRange<UInt32> {
        let tailBits = UInt32(6 * (Int(remaining) - 1))
        let head = value << 6
        let lowest = (head | UInt32(first.lowerBound & 0x3F)) << tailBits
        let highest = ((head | UInt32(first.upperBound & 0x3F)) << tailBits)
            | ((1 << tailBits) - 1)
        return lowest...highest
    }

    /// True when some scalar in the range does not join backwards. Scanning
    /// stops at the first one, which is the answer for all but the runs of pure
    /// combining marks the check exists to catch.
    @usableFromInline
    static func rangeHasGraphemeBase(_ range: ClosedRange<UInt32>) -> Bool {
        for value in range {
            guard let scalar = Unicode.Scalar(value) else { continue }
            if !mergesBackward(scalar) { return true }
        }
        return false
    }

    @usableFromInline
    static func numberPhase(_ phase: JSONNumberPhase, _ byte: UInt8,
                            _ dialect: Dialect) -> JSONNumberPhase? {
        let isDigit = (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte)
        let isExponentMark = byte == UInt8(ascii: "e") || byte == UInt8(ascii: "E")
        let allowsExponent = dialect == .strict
        let bounded = dialect != .strict
        switch phase {
        case .afterMinus:
            guard isDigit else { return nil }
            return byte == UInt8(ascii: "0") ? .leadingZero : .intDigits(1)
        case .leadingZero:
            if byte == UInt8(ascii: ".") { return .afterDot }
            if isExponentMark, allowsExponent { return .afterExpMark }
            return nil
        case .intDigits(let digits):
            if isDigit {
                if bounded {
                    return digits < maximumNumberDigits ? .intDigits(digits + 1) : nil
                }
                return .intDigits(digits >= 255 ? 255 : digits + 1)
            }
            if byte == UInt8(ascii: ".") { return .afterDot }
            if isExponentMark, allowsExponent { return .afterExpMark }
            return nil
        case .afterDot:
            return isDigit ? .fracDigits(1) : nil
        case .fracDigits(let digits):
            if isDigit {
                if bounded {
                    return digits < maximumNumberDigits ? .fracDigits(digits + 1) : nil
                }
                return .fracDigits(digits >= 255 ? 255 : digits + 1)
            }
            if isExponentMark, allowsExponent { return .afterExpMark }
            return nil
        case .afterExpMark:
            if isDigit { return .expDigits }
            if byte == UInt8(ascii: "+") || byte == UInt8(ascii: "-") { return .afterExpSign }
            return nil
        case .afterExpSign:
            return isDigit ? .expDigits : nil
        case .expDigits:
            return isDigit ? .expDigits : nil
        }
    }

    @usableFromInline
    struct UTF8Lead {
        @usableFromInline var remaining: UInt8
        @usableFromInline var first: JSONFirstRange
        @usableFromInline var value: UInt32
    }

    /// WHATWG UTF-8 lead-byte table: continuation count owed plus the
    /// restricted range for the first continuation where the lead demands one
    /// (rejects overlongs, surrogates and codepoints past U+10FFFF). `value`
    /// seeds the scalar accumulator with the lead's payload bits. Returns nil
    /// for bytes that cannot start a sequence (bare continuations, C0/C1,
    /// F5...FF).
    @inline(__always)
    @usableFromInline
    static func utf8Lead(_ byte: UInt8) -> UTF8Lead? {
        switch byte {
        case 0xC2...0xDF: return UTF8Lead(remaining: 1, first: .any, value: UInt32(byte & 0x1F))
        case 0xE0:        return UTF8Lead(remaining: 2, first: .a0BF, value: UInt32(byte & 0x0F))
        case 0xE1...0xEC: return UTF8Lead(remaining: 2, first: .any, value: UInt32(byte & 0x0F))
        case 0xED:        return UTF8Lead(remaining: 2, first: .x809F, value: UInt32(byte & 0x0F))
        case 0xEE...0xEF: return UTF8Lead(remaining: 2, first: .any, value: UInt32(byte & 0x0F))
        case 0xF0:        return UTF8Lead(remaining: 3, first: .x90BF, value: UInt32(byte & 0x07))
        case 0xF1...0xF3: return UTF8Lead(remaining: 3, first: .any, value: UInt32(byte & 0x07))
        case 0xF4:        return UTF8Lead(remaining: 3, first: .x808F, value: UInt32(byte & 0x07))
        default:          return nil
        }
    }

    @inline(__always)
    @usableFromInline
    static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }

    @inline(__always)
    @usableFromInline
    static func hexValue(_ byte: UInt8) -> UInt8? {
        switch byte {
        case UInt8(ascii: "0")...UInt8(ascii: "9"): return byte - UInt8(ascii: "0")
        case UInt8(ascii: "a")...UInt8(ascii: "f"): return byte - UInt8(ascii: "a") + 10
        case UInt8(ascii: "A")...UInt8(ascii: "F"): return byte - UInt8(ascii: "A") + 10
        default: return nil
        }
    }
}

/// Filters sampled token ids through `JSONByteAutomaton` for one generation.
///
/// Token → bytes goes through the tokenizer's piece table, not `decode()`:
/// SentencePiece pieces carry the space marker `▁` (mapped to a space) and
/// byte-fallback pieces `<0xNN>` carry one raw byte. Special/control tokens
/// (turn, channel, tool markers) are never valid JSON output and are blocked
/// by id; unknown `<...>` marker-shaped pieces are blocked by pattern because
/// the detokenizer strips them from the output, which would desync the
/// automaton from the emitted text.
public final class JSONTokenFilter: TokenGrammarFilter {
    public typealias PieceLookup = TokenByteTable.PieceLookup

    private let table: TokenByteTable
    private let stopIDs: Set<Int32>
    /// The same ids, ascending. A generation has at most a handful of stop
    /// tokens, and `tryAccept` asks about them once per sampled token: a linear
    /// scan over three `Int32`s beats hashing into a `Set` every time.
    private let stopIDList: [Int32]
    private var automaton = JSONByteAutomaton()
    private let masks: GrammarMaskProvider

    public convenience init(tokenizer: GFTokenizer, extraStopIDs: Set<Int32> = []) {
        let underlying = tokenizer.tokenizer
        self.init(
            pieceLookup: { underlying.convertIdToToken(Int($0)) },
            blockedIDs: [tokenizer.bosID, tokenizer.padID,
                         tokenizer.toolCallStartID, tokenizer.toolCallEndID,
                         tokenizer.toolResponseID, tokenizer.toolResponseEndID,
                         tokenizer.channelStartID, tokenizer.channelEndID],
            stopIDs: tokenizer.stopTokenIDs.union(extraStopIDs),
            vocabularyOwner: GrammarVocabulary.owner(of: tokenizer))
    }

    public init(pieceLookup: @escaping PieceLookup,
                blockedIDs: Set<Int32>,
                stopIDs: Set<Int32>,
                vocabularyOwner: AnyObject? = nil) {
        let blocked = blockedIDs.union(stopIDs)
        self.table = TokenByteTable(pieceLookup: pieceLookup, blockedIDs: blocked)
        self.stopIDs = stopIDs
        self.stopIDList = stopIDs.sorted()
        self.masks = GrammarMaskProvider(pieceLookup: pieceLookup,
                                         owner: vocabularyOwner,
                                         dialect: .strict,
                                         blockedIDs: blocked,
                                         allowedMarkerIDs: [])
    }

    public var isComplete: Bool { automaton.isComplete }

    /// Times the grammar rejected the sampled token, forcing the
    /// probability-ordered fallback. Recorded by the generation loop.
    public private(set) var vetoCount = 0

    public func noteVeto() { vetoCount += 1 }

    /// Raw bytes of the last content token `tryAccept` committed (empty for
    /// an accepted stop token). The generation loop emits THESE bytes instead
    /// of detokenizer text under forceJSON: the detokenizer's `cleanUp` pass
    /// (` ,` → `,` — swift-transformers defaults it on) and its strict flush
    /// of byte-fallback tails can both drop grammar-validated bytes, breaking
    /// the valid-JSON guarantee at the output while the automaton believes it
    /// held.
    public private(set) var lastAcceptedBytes: [UInt8] = []

    /// True when the token may be emitted next: stop tokens pass only where
    /// EOS would leave valid JSON; content tokens pass when every byte
    /// advances the automaton (committed on success).
    public func tryAccept(_ id: Int32) -> Bool {
        if stopIDList.contains(id) {
            guard automaton.canStop else { return false }
            lastAcceptedBytes.removeAll(keepingCapacity: true)
            return true
        }
        var candidate = automaton
        let accepted = table.withBytes(of: id) { bytes -> Bool in
            guard !bytes.isEmpty else { return false }
            for byte in bytes {
                guard candidate.consume(byte) else { return false }
            }
            return true
        }
        guard accepted else { return false }
        automaton = candidate
        lastAcceptedBytes = table.array(for: id)
        return true
    }

    /// Which tokens the grammar admits right now, as a bitmask, for the
    /// probability-ordered fallback. nil when the state cannot be reduced to a
    /// cacheable key (a token boundary landing mid-`\uXXXX` past its second
    /// digit) — the caller then falls back to per-token simulation.
    public func admissibleMask(vocab: Int) -> GrammarAdmissible? {
        guard let words = masks.acceptWords(for: automaton, vocab: vocab) else { return nil }
        let extra = automaton.canStop ? stopIDs.filter { $0 >= 0 && Int($0) < vocab }.sorted()
                                      : []
        return GrammarAdmissible(words: words.accept,
                                 residue: words.residue,
                                 extra: extra,
                                 verify: { [self] id in
                                     var candidate = automaton
                                     return table.withBytes(of: id) { bytes in
                                         guard !bytes.isEmpty else { return false }
                                         for byte in bytes {
                                             guard candidate.consume(byte) else { return false }
                                         }
                                         return true
                                     }
                                 })
    }
}

/// Reassembles the grammar-validated byte stream into printable `String`
/// deltas, holding back a trailing UTF-8 sequence a token boundary split.
/// The automaton guarantees the bytes are structurally valid UTF-8, so the
/// only incomplete point is the tail.
public struct UTF8StreamAssembler: Sendable {
    private var pending: [UInt8] = []

    public init() {}

    public mutating func push(_ bytes: [UInt8]) -> String {
        pending.append(contentsOf: bytes)
        let cut = Self.completePrefixLength(pending)
        guard cut > 0 else { return "" }
        let out = String(decoding: pending[..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return out
    }

    /// Truncation by max-new can end mid-codepoint; the incomplete tail is
    /// dropped (mirrors the detokenizer). A COMPLETE document never loses
    /// bytes here — the automaton refuses to close a string mid-sequence.
    public mutating func flush() -> String {
        defer { pending = [] }
        let cut = Self.completePrefixLength(pending)
        return cut > 0 ? String(decoding: pending[..<cut], as: UTF8.self) : ""
    }

    private static func completePrefixLength(_ bytes: [UInt8]) -> Int {
        var i = bytes.count
        var trailing = 0
        while i > 0, trailing < 3, bytes[i - 1] & 0xC0 == 0x80 {
            i -= 1
            trailing += 1
        }
        guard i > 0 else { return bytes.count }
        let needed: Int
        switch bytes[i - 1] {
        case 0xC2...0xDF: needed = 1
        case 0xE0...0xEF: needed = 2
        case 0xF0...0xF4: needed = 3
        default: return bytes.count   // ASCII tail: nothing pending
        }
        return trailing >= needed ? bytes.count : i - 1
    }
}
