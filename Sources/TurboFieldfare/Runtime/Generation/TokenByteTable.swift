import Foundation

/// Token id → raw UTF-8 bytes with the piece-table quirks both grammar filters
/// need: the SentencePiece space marker `▁` maps to a space, `<0xNN>`
/// byte-fallback pieces carry one raw byte, and whole-piece `<...>` markers are
/// blocked because the detokenizer strips them, which would desync the
/// automaton from the emitted text. `allowedMarkerIDs` opts specific markers
/// back in: the tool-call grammar needs `<|"|>` (the tokenizer's escape token)
/// as a literal five-byte string delimiter.
///
/// Resolved pieces live in one flat arena addressed by a dense id → (offset,
/// length) table, so the hot lookup is two array reads with no hashing and no
/// retain/release of a per-token `[UInt8]`. `bytes(for:)` still materialises an
/// array for callers that want one; `withBytes(of:)` is the allocation-free
/// path the filters use per sampled token.
public final class TokenByteTable {
    public typealias PieceLookup = (Int32) -> String?

    private static let spaceMarker = "\u{2581}"
    private static let unresolved = UInt64.max
    private static let blocked = UInt64.max - 1

    private let piece: PieceLookup
    private let blockedIDs: Set<Int32>
    private let allowedMarkerIDs: Set<Int32>
    /// `offset << 32 | length`, or one of the two sentinels above.
    private var slots: [UInt64] = []
    private var arena: [UInt8] = []
    private var arrays: [[UInt8]?] = []

    public init(pieceLookup: @escaping PieceLookup,
                blockedIDs: Set<Int32>,
                allowedMarkerIDs: Set<Int32> = []) {
        self.piece = pieceLookup
        self.blockedIDs = blockedIDs
        self.allowedMarkerIDs = allowedMarkerIDs
    }

    /// nil when the id is blocked, unknown, empty, or marker-shaped.
    public func bytes(for id: Int32) -> [UInt8]? {
        let bytes = array(for: id)
        return bytes.isEmpty ? nil : bytes
    }

    /// The same bytes as an array, memoised per id. The grammar loop reads the
    /// arena directly; this exists for the one caller that keeps the bytes —
    /// the generation loop emits `lastAcceptedBytes` instead of detokenizer
    /// text — so handing it a shared array is a retain rather than a copy.
    public func array(for id: Int32) -> [UInt8] {
        guard id >= 0 else { return [] }
        let index = Int(id)
        if index < arrays.count, let cached = arrays[index] { return cached }
        let materialised = withBytes(of: id) { Array($0) }
        if index >= arrays.count {
            var capacity = max(arrays.count, 1024)
            while capacity <= index { capacity *= 2 }
            arrays.append(contentsOf: repeatElement(nil, count: capacity - arrays.count))
        }
        arrays[index] = materialised
        return materialised
    }

    /// Runs `body` on the resolved bytes, empty when the id is blocked,
    /// unknown, or marker-shaped. Nothing is allocated on the hot path.
    @inline(__always)
    public func withBytes<R>(of id: Int32, _ body: (UnsafeBufferPointer<UInt8>) -> R) -> R {
        let slot = resolve(id)
        guard slot != Self.blocked else {
            return body(UnsafeBufferPointer(start: nil, count: 0))
        }
        let offset = Int(slot >> 32)
        let length = Int(slot & 0xFFFF_FFFF)
        return arena.withUnsafeBufferPointer { buffer in
            body(UnsafeBufferPointer(rebasing: buffer[offset..<(offset + length)]))
        }
    }

    @inline(__always)
    private func resolve(_ id: Int32) -> UInt64 {
        guard id >= 0 else { return Self.blocked }
        let index = Int(id)
        if index < slots.count, slots[index] != Self.unresolved { return slots[index] }
        return materialise(id)
    }

    private func materialise(_ id: Int32) -> UInt64 {
        let index = Int(id)
        if index >= slots.count {
            var capacity = max(slots.count, 1024)
            while capacity <= index { capacity *= 2 }
            slots.append(contentsOf: repeatElement(Self.unresolved,
                                                   count: capacity - slots.count))
        }
        let resolved = Self.resolvedBytes(id: id, piece: piece, blockedIDs: blockedIDs,
                                          allowedMarkerIDs: allowedMarkerIDs)
        guard let resolved, !resolved.isEmpty else {
            slots[index] = Self.blocked
            return Self.blocked
        }
        let offset = arena.count
        arena.append(contentsOf: resolved)
        let slot = UInt64(offset) << 32 | UInt64(resolved.count)
        slots[index] = slot
        return slot
    }

    /// The piece → bytes mapping, shared with `GrammarVocabulary` so the flat
    /// vocabulary a mask is built from cannot disagree with the per-token path.
    static func resolvedBytes(id: Int32, piece: PieceLookup,
                              blockedIDs: Set<Int32>,
                              allowedMarkerIDs: Set<Int32>) -> [UInt8]? {
        guard !blockedIDs.contains(id), let raw = piece(id), !raw.isEmpty else { return nil }
        if let byte = byteFallback(raw) { return [byte] }
        if looksLikeMarker(raw), !allowedMarkerIDs.contains(id) { return nil }
        return Array(raw.replacingOccurrences(of: spaceMarker, with: " ").utf8)
    }

    static func byteFallback(_ token: String) -> UInt8? {
        guard token.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">") else {
            return nil
        }
        return UInt8(token.dropFirst(3).dropLast(), radix: 16)
    }

    /// Whole-piece `<...>` shapes (e.g. `<unused12>`, `<start_of_image>`) are
    /// added tokens that signal a derailed generation; never let them through
    /// unless the caller opted the id in. This also blocks the vocab's ~97
    /// legitimate single-piece HTML tags (`<td>`, `<div>`) — accepted cost: the
    /// model can still spell them from smaller pieces.
    static func looksLikeMarker(_ token: String) -> Bool {
        guard token.count > 2, token.hasPrefix("<"), token.hasSuffix(">") else {
            return false
        }
        return !token.dropFirst().dropLast().contains { $0 == "<" || $0 == ">" }
    }
}

/// A grammar that can veto sampled tokens inside the raw-completion loop.
public protocol TokenGrammarFilter: AnyObject {
    /// True when the token may be emitted next; state is committed only on
    /// success, so speculative calls during the fallback scan are free.
    func tryAccept(_ id: Int32) -> Bool
    /// Recorded by the loop when the GPU-sampled token was rejected.
    func noteVeto()
    var vetoCount: Int { get }
    /// Everything the grammar admits from the current state, as a bitmask over
    /// `[0, vocab)`. nil means "no mask available here" and the caller must go
    /// back to asking `tryAccept` one id at a time.
    func admissibleMask(vocab: Int) -> GrammarAdmissible?
}

/// An immutable view of what a grammar admits right now.
///
/// `words` is a bitmask over token ids: bit `i` of `words[i / 64]` is set when
/// id `i` is definitely admissible. `residue` lists ids the mask could not
/// decide (they must be checked with `verify`), and `extra` lists admissible
/// ids that live outside the byte grammar entirely — stop tokens, which
/// `tryAccept` gates on `canStop` before it ever looks at bytes. The three sets
/// are disjoint.
public struct GrammarAdmissible {
    public let words: [UInt64]
    public let residue: [Int32]
    public let extra: [Int32]
    public let verify: (Int32) -> Bool

    public init(words: [UInt64], residue: [Int32], extra: [Int32],
                verify: @escaping (Int32) -> Bool) {
        self.words = words
        self.residue = residue
        self.extra = extra
        self.verify = verify
    }

    @inline(__always)
    public func contains(_ id: Int32) -> Bool {
        let index = Int(id)
        let word = index >> 6
        guard word >= 0, word < words.count else { return false }
        return words[word] & (UInt64(1) << UInt64(index & 63)) != 0
    }
}
