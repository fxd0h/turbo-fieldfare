import Foundation
@testable import TurboFieldfare

/// `TokenByteTable` and `JSONTokenFilter` exactly as they stood at 27def3c,
/// plus the fallback selection from the same commit.
///
/// They exist for two reasons: the microbenchmark needs an honest "before"
/// running against the same piece lookup as the "after", and the fallback
/// differential test needs the old selection to compare token ids against.
/// Do not refactor this file.

final class ReferenceTokenByteTable {
    typealias PieceLookup = (Int32) -> String?

    private static let spaceMarker = "\u{2581}"

    private let piece: PieceLookup
    private let blockedIDs: Set<Int32>
    private let allowedMarkerIDs: Set<Int32>
    private var byteCache: [Int32: [UInt8]] = [:]
    private var blockedCache: Set<Int32> = []

    init(pieceLookup: @escaping PieceLookup, blockedIDs: Set<Int32>,
         allowedMarkerIDs: Set<Int32> = []) {
        self.piece = pieceLookup
        self.blockedIDs = blockedIDs
        self.allowedMarkerIDs = allowedMarkerIDs
    }

    func bytes(for id: Int32) -> [UInt8]? {
        if blockedCache.contains(id) { return nil }
        if let cached = byteCache[id] { return cached }
        guard !blockedIDs.contains(id), let raw = piece(id), !raw.isEmpty else {
            blockedCache.insert(id)
            return nil
        }
        let resolved: [UInt8]?
        if let byte = Self.byteFallback(raw) {
            resolved = [byte]
        } else if Self.looksLikeMarker(raw), !allowedMarkerIDs.contains(id) {
            resolved = nil
        } else {
            resolved = Array(raw.replacingOccurrences(of: Self.spaceMarker, with: " ").utf8)
        }
        guard let resolved else {
            blockedCache.insert(id)
            return nil
        }
        byteCache[id] = resolved
        return resolved
    }

    private static func byteFallback(_ token: String) -> UInt8? {
        guard token.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">") else { return nil }
        return UInt8(token.dropFirst(3).dropLast(), radix: 16)
    }

    private static func looksLikeMarker(_ token: String) -> Bool {
        guard token.count > 2, token.hasPrefix("<"), token.hasSuffix(">") else { return false }
        return !token.dropFirst().dropLast().contains { $0 == "<" || $0 == ">" }
    }
}

final class ReferenceJSONTokenFilter {
    private let table: ReferenceTokenByteTable
    private let stopIDs: Set<Int32>
    private var automaton = ReferenceJSONByteAutomaton()

    init(pieceLookup: @escaping ReferenceTokenByteTable.PieceLookup,
         blockedIDs: Set<Int32>, stopIDs: Set<Int32>) {
        self.table = ReferenceTokenByteTable(pieceLookup: pieceLookup,
                                             blockedIDs: blockedIDs.union(stopIDs))
        self.stopIDs = stopIDs
    }

    var isComplete: Bool { automaton.isComplete }
    private(set) var vetoCount = 0
    func noteVeto() { vetoCount += 1 }
    private(set) var lastAcceptedBytes: [UInt8] = []

    func tryAccept(_ id: Int32) -> Bool {
        if stopIDs.contains(id) {
            guard automaton.canStop else { return false }
            lastAcceptedBytes = []
            return true
        }
        guard let bytes = table.bytes(for: id), !bytes.isEmpty else { return false }
        var candidate = automaton
        for byte in bytes {
            guard candidate.consume(byte) else { return false }
        }
        automaton = candidate
        lastAcceptedBytes = bytes
        return true
    }
}

/// `grammarFallbackToken` at 27def3c: the capped candidate set built with an
/// O(n) minimum per insertion, then a full sort of the vocabulary.
func referenceGrammarFallbackToken(probs: UnsafeMutablePointer<Float16>, vocab: Int,
                                   filter: any TokenGrammarFilter) -> Int32? {
    var top: [(id: Int32, p: Float16)] = []
    top.reserveCapacity(257)
    var floor: Float16 = 0
    for id in 0..<vocab {
        let p = probs[id]
        guard p > floor else { continue }
        top.append((Int32(id), p))
        if top.count > 256 {
            let minIndex = top.indices.min { top[$0].p < top[$1].p }!
            top.remove(at: minIndex)
            floor = top.min { $0.p < $1.p }!.p
        }
    }
    top.sort { $0.p > $1.p }
    for candidate in top where filter.tryAccept(candidate.id) {
        return candidate.id
    }

    let remaining = (0..<vocab)
        .map { (id: Int32($0), p: probs[$0]) }
        .sorted { $0.p > $1.p }
    for candidate in remaining where filter.tryAccept(candidate.id) {
        return candidate.id
    }
    return nil
}
