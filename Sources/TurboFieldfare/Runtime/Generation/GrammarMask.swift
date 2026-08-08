import Foundation

/// Acceptance masks per grammar state, adapted from xgrammar's adaptive token
/// masks to this automaton.
///
/// The fallback that runs when the GPU-sampled token breaks the grammar used to
/// ask `tryAccept` once per candidate — up to the whole 262 144-token vocabulary
/// with a byte simulation each. A mask answers the same question with one bit
/// test, and one mask serves every future veto that lands on the same state.
///
/// The state a mask is keyed on is NOT the automaton: it is the automaton
/// projected onto what a single token can actually observe (`GrammarStateKey`).
/// Tokens whose bytes read past that projection are `residue` and fall back to
/// exact simulation, so the mask is never allowed to guess.

// MARK: - Windowed stack

/// A container stack that knows only the top `K` entries and a range for the
/// total depth. Every read whose answer is not pinned down by that knowledge
/// sets `trapped`, and the caller then classifies the token as residue.
///
/// This is what makes a bounded state key sound: a token reads `last` only at
/// the current depth and moves the depth by at most one per byte, so a token
/// that never pops more than `K` levels below where it started can be decided
/// from the window alone, whatever sits underneath.
@usableFromInline
struct WindowedContainerStack: JSONContainerStackView {
    /// Known entries, index 0 = deepest known, `known - 1` = top.
    @usableFromInline var bits = JSONContainerBits()
    @usableFromInline var known = 0
    /// Inclusive bounds on the true depth. `lo == hi` means the depth is exact.
    @usableFromInline var lo = 0
    @usableFromInline var hi = 0
    @usableFromInline var trapped = false

    @usableFromInline
    init() {}

    @inline(__always)
    @usableFromInline
    mutating func isEmptyStack() -> Bool {
        if known > 0 { return false }
        if hi == 0 { return true }
        if lo > 0 { return false }
        trapped = true
        return false
    }

    @inline(__always)
    @usableFromInline
    mutating func canPush() -> Bool {
        if hi < JSONByteAutomaton.maxDepth { return true }
        if lo >= JSONByteAutomaton.maxDepth { return false }
        trapped = true
        return false
    }

    @inline(__always)
    @usableFromInline
    mutating func topContainer() -> JSONContainer? {
        if known > 0 { return JSONContainer(rawValue: bits.value(at: known - 1)) }
        if hi == 0 { return nil }
        trapped = true
        return nil
    }

    @inline(__always)
    @usableFromInline
    mutating func push(_ container: JSONContainer) {
        if known < JSONByteAutomaton.maxDepth { bits.set(container.rawValue, at: known) }
        known += 1
        lo += 1
        hi += 1
    }

    @inline(__always)
    @usableFromInline
    mutating func pop() {
        if known > 0 { known -= 1 } else { trapped = true }
        if lo > 0 { lo -= 1 }
        if hi > 0 { hi -= 1 }
    }
}

// MARK: - State key

/// A grammar state compressed to 64 bits: the mode with an exact small payload,
/// the top eight containers, a depth class, and the dialect.
///
/// The depth class is the whole trick. Depths 0...8 and 120...128 are exact.
/// Everything between collapses to one MID class, which is sound because the
/// only two questions the transition asks about depth are `isEmpty` and
/// `count < maxDepth`, and both have a constant answer across MID for any token
/// that stays within eight levels of where it started. A token that does not is
/// residue, by construction — the windowed stack traps instead of answering.
public struct GrammarStateKey: Hashable, Sendable {
    public let raw: UInt64

    static let windowSize = 8
    private static let midClass: UInt64 = 9

    init(raw: UInt64) { self.raw = raw }

    var modeTag: UInt64 { raw & 0x3F }
    var modePayload: UInt64 { (raw >> 6) & 0xF_FFFF }
    var window: UInt64 { (raw >> 26) & 0xFFFF }
    var depthClass: UInt64 { (raw >> 42) & 0x1F }
    var dialect: JSONByteAutomaton.Dialect {
        (raw >> 47) & 1 == 0 ? .strict : .gemmaToolArguments
    }

    static func make(tag: UInt64, payload: UInt64, window: UInt64, depthClass: UInt64,
                     dialect: JSONByteAutomaton.Dialect) -> GrammarStateKey {
        GrammarStateKey(raw: tag
                        | (payload << 6)
                        | (window << 26)
                        | (depthClass << 42)
                        | (UInt64(dialect.rawValue) << 47))
    }

    /// EOS legality is a pure function of the key: `complete`, or a root-level
    /// bare number on a terminal phase.
    var canStop: Bool {
        if modeTag == 15 { return true }
        guard modeTag == 12, depthClass == 0 else { return false }
        return Self.numberPhase(from: modePayload).isTerminal
    }

    /// The state a mask build starts from. The stack is windowed, so a token
    /// that reaches below the window trips `trapped` instead of guessing.
    func initialState() -> (JSONMode, WindowedContainerStack) {
        var stack = WindowedContainerStack()
        let cls = Int(depthClass)
        let known: Int
        switch cls {
        case 0...8:
            known = cls
            stack.lo = cls
            stack.hi = cls
        case 9:
            known = Self.windowSize
            stack.lo = Self.windowSize + 1
            stack.hi = 119
        default:
            let depth = JSONByteAutomaton.maxDepth - (cls - 10)
            known = Self.windowSize
            stack.lo = depth
            stack.hi = depth
        }
        stack.known = known
        for slot in 0..<known {
            let container = UInt8((window >> UInt64(2 * slot)) & 0b11)
            stack.bits.set(container, at: known - 1 - slot)
        }
        return (Self.mode(tag: modeTag, payload: modePayload), stack)
    }

    // MARK: Encoding

    /// nil when the state cannot be represented exactly: a token boundary that
    /// lands inside a `\uXXXX` escape past its second hex digit, or inside a
    /// multi-byte scalar within a `<|"|>` string. Both carry a payload with too
    /// many habitants to key on, both are vanishingly rare, and both simply fall
    /// back to simulation.
    static func encode(mode: JSONMode, stack: ExactContainerStack,
                       dialect: JSONByteAutomaton.Dialect) -> GrammarStateKey? {
        guard let (tag, payload) = encodeMode(mode, dialect: dialect) else { return nil }
        let depth = Int(stack.depth)
        let depthClass: UInt64
        if depth <= windowSize {
            depthClass = UInt64(depth)
        } else if depth < JSONByteAutomaton.maxDepth - windowSize {
            depthClass = midClass
        } else {
            depthClass = UInt64(10 + JSONByteAutomaton.maxDepth - depth)
        }
        var window: UInt64 = 0
        for slot in 0..<min(windowSize, depth) {
            window |= UInt64(stack.bits.value(at: depth - 1 - slot)) << UInt64(2 * slot)
        }
        return make(tag: tag, payload: payload, window: window,
                    depthClass: depthClass, dialect: dialect)
    }

    private static func encodeMode(_ mode: JSONMode,
                                   dialect: JSONByteAutomaton.Dialect) -> (UInt64, UInt64)? {
        switch mode {
        case .expectValue: return (0, 0)
        case .expectValueOrClose: return (1, 0)
        case .expectKeyOrClose: return (2, 0)
        case .expectKey: return (3, 0)
        case .expectColon: return (4, 0)
        case .inString(let kind, let remaining, let first):
            // `first` only matters while a continuation byte is owed.
            let range = remaining == 0 ? JSONFirstRange.any : first
            return (5, UInt64(kind.rawValue)
                    | UInt64(remaining) << 2
                    | UInt64(range.rawValue) << 4)
        case .stringEscape(let kind):
            return (6, UInt64(kind.rawValue))
        case .stringUnicode(let kind, let remaining, let value, let expectLow):
            // Past the second digit the accumulated value no longer fits.
            guard remaining >= 3 else { return nil }
            return (7, UInt64(kind.rawValue)
                    | UInt64(remaining) << 2
                    | (expectLow ? 1 : 0) << 5
                    | UInt64(value) << 6)
        case .stringHighSurrogate(let kind, let sawBackslash):
            return (8, UInt64(kind.rawValue) | (sawBackslash ? 1 : 0) << 2)
        case .inBareKey: return (9, 0)
        case .gemmaOpen(let matched): return (10, UInt64(matched))
        case .inGemmaString(let delimiter, let remaining, _, _, let graphemeGuard):
            // Mid-scalar the accumulated value has up to 2^18 habitants.
            guard remaining == 0 else { return nil }
            return (11, UInt64(delimiter) | UInt64(graphemeGuard.rawValue) << 3)
        case .inNumber(let phase):
            return (12, numberPayload(phase, dialect: dialect))
        case .inLiteral(let word, let matched):
            return (13, UInt64(word.rawValue) | UInt64(matched) << 2)
        case .afterValue: return (14, 0)
        case .complete: return (15, 0)
        }
    }

    /// The digit counter is only ever compared against the dialect's cap, and
    /// the strict dialect has none — so every strict count behaves like one and
    /// collapses to a single key instead of 255.
    private static func numberPayload(_ phase: JSONNumberPhase,
                                      dialect: JSONByteAutomaton.Dialect) -> UInt64 {
        let unbounded = dialect == .strict
        switch phase {
        case .afterMinus: return 0
        case .leadingZero: return 1
        case .intDigits(let digits): return 2 | UInt64(unbounded ? 1 : digits) << 3
        case .afterDot: return 3
        case .fracDigits(let digits): return 4 | UInt64(unbounded ? 1 : digits) << 3
        case .afterExpMark: return 5
        case .afterExpSign: return 6
        case .expDigits: return 7
        }
    }

    private static func numberPhase(from payload: UInt64) -> JSONNumberPhase {
        let digits = UInt8((payload >> 3) & 0xFF)
        switch payload & 0b111 {
        case 0: return .afterMinus
        case 1: return .leadingZero
        case 2: return .intDigits(digits)
        case 3: return .afterDot
        case 4: return .fracDigits(digits)
        case 5: return .afterExpMark
        case 6: return .afterExpSign
        default: return .expDigits
        }
    }

    private static func mode(tag: UInt64, payload: UInt64) -> JSONMode {
        switch tag {
        case 0: return .expectValue
        case 1: return .expectValueOrClose
        case 2: return .expectKeyOrClose
        case 3: return .expectKey
        case 4: return .expectColon
        case 5:
            return .inString(kind: JSONStringKind(rawValue: UInt8(payload & 0b11))!,
                             remaining: UInt8((payload >> 2) & 0b11),
                             first: JSONFirstRange(rawValue: UInt8((payload >> 4) & 0b111))!)
        case 6:
            return .stringEscape(kind: JSONStringKind(rawValue: UInt8(payload & 0b11))!)
        case 7:
            return .stringUnicode(kind: JSONStringKind(rawValue: UInt8(payload & 0b11))!,
                                  remaining: UInt8((payload >> 2) & 0b111),
                                  value: UInt16((payload >> 6) & 0xFFFF),
                                  expectLow: (payload >> 5) & 1 == 1)
        case 8:
            return .stringHighSurrogate(kind: JSONStringKind(rawValue: UInt8(payload & 0b11))!,
                                        sawBackslash: (payload >> 2) & 1 == 1)
        case 9: return .inBareKey
        case 10: return .gemmaOpen(matched: UInt8(payload & 0b111))
        case 11:
            return .inGemmaString(delimiter: UInt8(payload & 0b111), remaining: 0,
                                  first: .any, value: 0,
                                  guard: JSONGraphemeGuard(rawValue: UInt8((payload >> 3) & 0b11))!)
        case 12: return .inNumber(numberPhase(from: payload))
        case 13:
            return .inLiteral(word: JSONLiteralWord(rawValue: UInt8(payload & 0b11))!,
                              matched: UInt8((payload >> 2) & 0b11))
        case 14: return .afterValue
        default: return .complete
        }
    }
}

extension JSONByteAutomaton {
    /// The cacheable projection of this state, or nil where none exists.
    var stateKey: GrammarStateKey? {
        GrammarStateKey.encode(mode: mode, stack: stack, dialect: dialect)
    }
}

// MARK: - Flat vocabulary

/// Every token's bytes, concatenated once per process.
///
/// `TokenByteTable` resolves lazily into a dictionary-shaped cache, which is
/// right for the per-token path but wrong for a mask build, which walks the
/// whole vocabulary in lexicographic order. This holds the same mapping flat:
/// an arena, an offset table, a marker-shape bitmask (so one arena serves both
/// the force-json and tool-call configurations, which disagree only about which
/// markers are blocked), and the byte-sorted id order the mask DFS follows.
public final class GrammarVocabulary: @unchecked Sendable {
    public let count: Int
    let arena: [UInt8]
    /// `count + 1` offsets into `arena`.
    let start: [UInt32]
    let markerShaped: [UInt64]
    /// Ids sorted by their bytes, ties by ascending id.
    let order: [Int32]
    let maxTokenByteLength: Int

    init(count: Int, pieceLookup: TokenByteTable.PieceLookup) {
        self.count = count
        var arena: [UInt8] = []
        arena.reserveCapacity(count * 6)
        var start = [UInt32](repeating: 0, count: count + 1)
        var markerShaped = [UInt64](repeating: 0, count: (count + 63) / 64)
        var longest = 0
        for id in 0..<count {
            start[id] = UInt32(arena.count)
            guard let raw = pieceLookup(Int32(id)), !raw.isEmpty else { continue }
            if let byte = TokenByteTable.byteFallback(raw) {
                arena.append(byte)
                longest = max(longest, 1)
                continue
            }
            if TokenByteTable.looksLikeMarker(raw) {
                markerShaped[id >> 6] |= UInt64(1) << UInt64(id & 63)
            }
            let bytes = Array(raw.replacingOccurrences(of: "\u{2581}", with: " ").utf8)
            arena.append(contentsOf: bytes)
            longest = max(longest, bytes.count)
        }
        start[count] = UInt32(arena.count)
        self.arena = arena
        self.start = start
        self.markerShaped = markerShaped
        self.maxTokenByteLength = max(longest, 1)
        var order = [Int32](repeating: 0, count: count)
        for id in 0..<count { order[id] = Int32(id) }
        arena.withUnsafeBufferPointer { bytes in
            start.withUnsafeBufferPointer { offsets in
                order.sort { lhs, rhs in
                    let ls = Int(offsets[Int(lhs)]), le = Int(offsets[Int(lhs) + 1])
                    let rs = Int(offsets[Int(rhs)]), re = Int(offsets[Int(rhs) + 1])
                    let shared = min(le - ls, re - rs)
                    var i = 0
                    while i < shared {
                        if bytes[ls + i] != bytes[rs + i] { return bytes[ls + i] < bytes[rs + i] }
                        i += 1
                    }
                    if (le - ls) != (re - rs) { return (le - ls) < (re - rs) }
                    return lhs < rhs
                }
            }
        }
        self.order = order
    }

    private struct BlockedMemo {
        let blockedIDs: Set<Int32>
        let allowedMarkerIDs: Set<Int32>
        let words: [UInt64]
    }

    private let blockedLock = NSLock()
    private var blockedMemo: [BlockedMemo] = []

    @inline(__always)
    func isMarkerShaped(_ id: Int) -> Bool {
        markerShaped[id >> 6] & (UInt64(1) << UInt64(id & 63)) != 0
    }

    /// Ids a given configuration can never emit: explicitly blocked, unknown or
    /// empty, or marker-shaped without an opt-in. Exactly the ids for which
    /// `TokenByteTable.resolvedBytes` returns nil.
    ///
    /// Memoised per configuration: a filter is built per generation and there
    /// are two configurations in the whole system (force-json and tool-call), so
    /// this 262 144-iteration sweep belongs to the process, not the request.
    func blockedWords(blockedIDs: Set<Int32>, allowedMarkerIDs: Set<Int32>) -> [UInt64] {
        blockedLock.lock()
        for memo in blockedMemo
        where memo.blockedIDs == blockedIDs && memo.allowedMarkerIDs == allowedMarkerIDs {
            blockedLock.unlock()
            return memo.words
        }
        blockedLock.unlock()
        var words = [UInt64](repeating: 0, count: (count + 63) / 64)
        for id in 0..<count {
            let empty = start[id] == start[id + 1]
            let marker = isMarkerShaped(id) && !allowedMarkerIDs.contains(Int32(id))
            if empty || marker || blockedIDs.contains(Int32(id)) {
                words[id >> 6] |= UInt64(1) << UInt64(id & 63)
            }
        }
        blockedLock.lock()
        blockedMemo.append(BlockedMemo(blockedIDs: blockedIDs,
                                       allowedMarkerIDs: allowedMarkerIDs, words: words))
        blockedLock.unlock()
        return words
    }

    /// The object whose lifetime a shared vocabulary is pinned to — the
    /// tokenizer behind a `GFTokenizer`. Building one costs 262 144 piece
    /// lookups plus a byte-order sort, which must be paid once per process and
    /// not once per request; a filter is constructed per generation.
    public static func owner(of tokenizer: GFTokenizer) -> AnyObject? {
        let underlying = tokenizer.tokenizer
        guard type(of: underlying) is AnyClass else { return nil }
        return underlying as AnyObject
    }

    private struct RegistryKey: Hashable {
        let identity: ObjectIdentifier
        let count: Int
    }

    /// The owner is retained alongside its vocabulary: an `ObjectIdentifier` is
    /// an address, and a recycled address would hand out a vocabulary built
    /// from a different piece table.
    private struct RegistryEntry {
        let owner: AnyObject
        let vocabulary: GrammarVocabulary
    }

    private static let registryLock = NSLock()
    nonisolated(unsafe) private static var registry: [RegistryKey: RegistryEntry] = [:]

    static func shared(owner: AnyObject?, count: Int,
                       pieceLookup: TokenByteTable.PieceLookup) -> GrammarVocabulary {
        guard let owner else { return GrammarVocabulary(count: count, pieceLookup: pieceLookup) }
        let key = RegistryKey(identity: ObjectIdentifier(owner), count: count)
        registryLock.lock()
        if let hit = registry[key] {
            registryLock.unlock()
            return hit.vocabulary
        }
        registryLock.unlock()
        let built = GrammarVocabulary(count: count, pieceLookup: pieceLookup)
        registryLock.lock()
        let stored = registry[key]?.vocabulary ?? built
        registry[key] = RegistryEntry(owner: owner, vocabulary: stored)
        registryLock.unlock()
        return stored
    }
}

// MARK: - Mask cache

final class GrammarMaskEntry {
    let key: GrammarStateKey
    /// Bit `i % 64` of `accept[i / 64]` is set when token `i` is admissible.
    let accept: [UInt64]
    /// Ids the windowed run could not decide; ascending.
    let residue: [Int32]
    var lastUsed: UInt64

    init(key: GrammarStateKey, accept: [UInt64], residue: [Int32], lastUsed: UInt64) {
        self.key = key
        self.accept = accept
        self.residue = residue
        self.lastUsed = lastUsed
    }

    var byteSize: Int { accept.count * 8 + residue.count * 4 + 64 }
}

/// Lazily built, process-wide masks for one (vocabulary, dialect, blocked-set).
///
/// Masks are built on demand and never invalidated: the grammar is fixed, so a
/// mask built for the first request serves every request after it. The budget
/// is a plain LRU over the 32 KiB-per-state bitmasks.
final class GrammarMaskCache: @unchecked Sendable {
    struct Stats: Sendable {
        var entries = 0
        var bytes = 0
        var hits: UInt64 = 0
        var misses: UInt64 = 0
        var builds: UInt64 = 0
        var buildNanos: UInt64 = 0
        var residueMax = 0
        var residueTotal = 0
        var evictions: UInt64 = 0
    }

    let vocabulary: GrammarVocabulary
    let dialect: JSONByteAutomaton.Dialect
    let blocked: [UInt64]
    private let byteBudget: Int
    private let lock = NSLock()
    private var entries: [GrammarStateKey: GrammarMaskEntry] = [:]
    private var bytes = 0
    private var clock: UInt64 = 0
    private var statistics = Stats()

    init(vocabulary: GrammarVocabulary, dialect: JSONByteAutomaton.Dialect,
         blocked: [UInt64], byteBudget: Int = 4 << 20) {
        self.vocabulary = vocabulary
        self.dialect = dialect
        self.blocked = blocked
        self.byteBudget = byteBudget
    }

    var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        var snapshot = statistics
        snapshot.entries = entries.count
        snapshot.bytes = bytes
        return snapshot
    }

    func entry(for key: GrammarStateKey) -> GrammarMaskEntry {
        lock.lock()
        clock += 1
        if let hit = entries[key] {
            hit.lastUsed = clock
            statistics.hits += 1
            lock.unlock()
            return hit
        }
        statistics.misses += 1
        lock.unlock()

        let started = DispatchTime.now().uptimeNanoseconds
        let built = build(key)
        let elapsed = DispatchTime.now().uptimeNanoseconds - started

        lock.lock()
        clock += 1
        built.lastUsed = clock
        statistics.builds += 1
        statistics.buildNanos += elapsed
        statistics.residueMax = max(statistics.residueMax, built.residue.count)
        statistics.residueTotal += built.residue.count
        if entries[key] == nil {
            entries[key] = built
            bytes += built.byteSize
            evictIfNeeded()
        }
        let stored = entries[key] ?? built
        lock.unlock()
        return stored
    }

    private func evictIfNeeded() {
        while bytes > byteBudget, entries.count > 1 {
            guard let victim = entries.min(by: { $0.value.lastUsed < $1.value.lastUsed })
            else { return }
            entries.removeValue(forKey: victim.key)
            bytes -= victim.value.byteSize
            statistics.evictions += 1
        }
    }

    // MARK: Construction

    /// Depth-first walk of the byte trie the vocabulary induces, without ever
    /// materialising the trie: ids in lexicographic byte order share their
    /// longest common prefix with their predecessor, so the automaton states
    /// along that prefix are already computed. A byte the automaton refuses
    /// prunes the whole subtree, because the automaton is deterministic and
    /// tokens sharing a rejected prefix are contiguous in this order.
    private func build(_ key: GrammarStateKey) -> GrammarMaskEntry {
        let count = vocabulary.count
        var accept = [UInt64](repeating: 0, count: (count + 63) / 64)
        var residue: [Int32] = []
        let (rootMode, rootStack) = key.initialState()
        let capacity = vocabulary.maxTokenByteLength + 1
        var modes = [JSONMode](repeating: rootMode, count: capacity)
        var stacks = [WindowedContainerStack](repeating: rootStack, count: capacity)
        let dialect = self.dialect

        vocabulary.arena.withUnsafeBufferPointer { arena in
        vocabulary.start.withUnsafeBufferPointer { offsets in
        vocabulary.order.withUnsafeBufferPointer { order in
        blocked.withUnsafeBufferPointer { blockedWords in
            var previousStart = 0
            var previousLength = 0
            var rejectPrefix = Int.max
            var residuePrefix = Int.max
            for index in 0..<count {
                let id = Int(order[index])
                let begin = Int(offsets[id])
                let length = Int(offsets[id + 1]) - begin
                if length == 0 {
                    previousStart = begin
                    previousLength = 0
                    rejectPrefix = Int.max
                    residuePrefix = Int.max
                    continue
                }
                var shared = 0
                let bound = min(length, previousLength)
                while shared < bound,
                      arena[begin + shared] == arena[previousStart + shared] {
                    shared += 1
                }
                let isBlocked = blockedWords[id >> 6] & (UInt64(1) << UInt64(id & 63)) != 0
                if shared >= rejectPrefix {
                    previousStart = begin
                    previousLength = length
                    continue
                }
                if shared >= residuePrefix {
                    if !isBlocked { residue.append(Int32(id)) }
                    previousStart = begin
                    previousLength = length
                    continue
                }
                rejectPrefix = Int.max
                residuePrefix = Int.max
                var mode = modes[shared]
                var stack = stacks[shared]
                var cursor = shared
                var rejected = false
                var trapped = false
                while cursor < length {
                    if !JSONByteAutomaton.step(arena[begin + cursor], mode: &mode,
                                               stack: &stack, dialect: dialect) {
                        rejected = true
                        trapped = stack.trapped
                        break
                    }
                    if stack.trapped { trapped = true; break }
                    cursor += 1
                    modes[cursor] = mode
                    stacks[cursor] = stack
                }
                if trapped {
                    residuePrefix = cursor + 1
                    if !isBlocked { residue.append(Int32(id)) }
                } else if rejected {
                    rejectPrefix = cursor + 1
                } else if !isBlocked {
                    accept[id >> 6] |= UInt64(1) << UInt64(id & 63)
                }
                previousStart = begin
                previousLength = length
            }
        }}}}
        residue.sort()
        return GrammarMaskEntry(key: key, accept: accept, residue: residue, lastUsed: 0)
    }

    private struct RegistryKey: Hashable {
        let vocabulary: ObjectIdentifier
        let dialect: JSONByteAutomaton.Dialect
    }

    private static let registryLock = NSLock()
    nonisolated(unsafe) private static var registry: [RegistryKey: [GrammarMaskCache]] = [:]

    /// One cache per (vocabulary, dialect, blocked-set). The blocked sets are
    /// compared word by word rather than hashed: there are at most a handful,
    /// and a hash collision here would hand out a mask for the wrong
    /// configuration.
    static func shared(vocabulary: GrammarVocabulary, dialect: JSONByteAutomaton.Dialect,
                       blocked: [UInt64]) -> GrammarMaskCache {
        let key = RegistryKey(vocabulary: ObjectIdentifier(vocabulary), dialect: dialect)
        registryLock.lock()
        defer { registryLock.unlock() }
        if let candidates = registry[key] {
            for candidate in candidates where candidate.blocked == blocked { return candidate }
        }
        let created = GrammarMaskCache(vocabulary: vocabulary, dialect: dialect, blocked: blocked)
        registry[key, default: []].append(created)
        return created
    }
}

// MARK: - Per-filter facade

/// Holds a filter's lazily created vocabulary and mask cache. Nothing is built
/// until a mask is actually asked for, which happens only when the sampled
/// token was vetoed and the probability-ordered fallback needs to know what the
/// grammar still allows.
final class GrammarMaskProvider {
    private let pieceLookup: TokenByteTable.PieceLookup
    private let owner: AnyObject?
    private let dialect: JSONByteAutomaton.Dialect
    private let blockedIDs: Set<Int32>
    private let allowedMarkerIDs: Set<Int32>
    private var cache: GrammarMaskCache?
    private var cachedVocab = -1

    init(pieceLookup: @escaping TokenByteTable.PieceLookup,
         owner: AnyObject?,
         dialect: JSONByteAutomaton.Dialect,
         blockedIDs: Set<Int32>,
         allowedMarkerIDs: Set<Int32>) {
        self.pieceLookup = pieceLookup
        self.owner = owner
        self.dialect = dialect
        self.blockedIDs = blockedIDs
        self.allowedMarkerIDs = allowedMarkerIDs
    }

    func cache(vocab: Int) -> GrammarMaskCache {
        if let cache, cachedVocab == vocab { return cache }
        let vocabulary = GrammarVocabulary.shared(owner: owner, count: vocab,
                                                  pieceLookup: pieceLookup)
        let blocked = vocabulary.blockedWords(blockedIDs: blockedIDs,
                                              allowedMarkerIDs: allowedMarkerIDs)
        let created = GrammarMaskCache.shared(vocabulary: vocabulary, dialect: dialect,
                                              blocked: blocked)
        cache = created
        cachedVocab = vocab
        return created
    }

    /// nil when the automaton sits on a state with no exact key.
    func acceptWords(for automaton: JSONByteAutomaton,
                     vocab: Int) -> (accept: [UInt64], residue: [Int32])? {
        guard vocab > 0, let key = automaton.stateKey else { return nil }
        let entry = cache(vocab: vocab).entry(for: key)
        return (entry.accept, entry.residue)
    }

    var stats: GrammarMaskCache.Stats { cache?.stats ?? GrammarMaskCache.Stats() }
}
