import Foundation
@testable import TurboFieldfare

/// The adversarial synthetic vocabulary the grammar fuzzes share.
///
/// It is the same shape as the one `ToolCallGrammarFuzzTests` builds — every
/// known way the model derails, spelled both as whole pieces and one
/// byte-fallback at a time — laid out over a DENSE id space so it can also
/// stand in for a real vocabulary wherever a mask needs `[0, vocab)`.
enum GrammarFuzzVocabulary {

    /// Ids 0...31 are reserved for markers so a filter's blocked set is not
    /// empty; content pieces start right after.
    enum Marker {
        static let pad: Int32 = 0
        static let eos: Int32 = 1
        static let bos: Int32 = 2
        static let toolCallStart: Int32 = 3
        static let toolCallEnd: Int32 = 4
        static let toolResponse: Int32 = 5
        static let toolResponseEnd: Int32 = 6
        static let channelStart: Int32 = 7
        static let channelEnd: Int32 = 8
        static let endOfTurn: Int32 = 9
        static let escape: Int32 = 10
    }

    static let markerIDs = ToolCallMarkerIDs(
        toolCallStart: Marker.toolCallStart, toolCallEnd: Marker.toolCallEnd,
        toolResponse: Marker.toolResponse, toolResponseEnd: Marker.toolResponseEnd,
        channelStart: Marker.channelStart, channelEnd: Marker.channelEnd,
        escape: Marker.escape, endOfTurn: Marker.endOfTurn,
        eos: Marker.eos, bos: Marker.bos, pad: Marker.pad)

    static let declaredNames: Set<String> = ["get-weather", "get", "get_all", "read", "read-file"]

    static let pieces: [String] = {
        var pieces = [String](repeating: "", count: 32)
        pieces[Int(Marker.pad)] = "<pad>"
        pieces[Int(Marker.eos)] = "<eos>"
        pieces[Int(Marker.bos)] = "<bos>"
        pieces[Int(Marker.toolCallStart)] = "<|tool_call>"
        pieces[Int(Marker.toolCallEnd)] = "<tool_call|>"
        pieces[Int(Marker.toolResponse)] = "<|tool_response>"
        pieces[Int(Marker.toolResponseEnd)] = "<tool_response|>"
        pieces[Int(Marker.channelStart)] = "<|channel>"
        pieces[Int(Marker.channelEnd)] = "<channel|>"
        pieces[Int(Marker.endOfTurn)] = "<turn|>"
        pieces[Int(Marker.escape)] = "<|\"|>"

        // A byte-fallback piece for all 256 bytes, as the real vocabulary has:
        // every name is spellable one byte at a time and no trie node is a
        // false deadlock.
        for byte in 0..<256 { pieces.append(String(format: "<0x%02X>", byte)) }

        // The canonical-JSON drift behind the upstream tool-call failures.
        pieces += ["{\"", "\":", "\", \"", "\"", "\":\"", "\"}", "\", ", "\":[", "\":{"]
        // Grammar symbols, including the delimiter spelled in fragments.
        pieces += ["call", "call:", ":", "{", "}", "[", "]", ",",
                   "<", "<|", "<|\"", "|>", "\"|>", "<|\"|>", "><", "}}", "]]",
                   "}}}}}}}}}}", "]}]}]}]}]}", "}]}]}]}]}]}]"]
        // Numbers and number traps.
        pieces += ["0", "01", "1", "9", ".", "-", "+", "e", "E", "0.0",
                   "1e999", "123456789012345678", "0.5", "1234567890123456", "-0"]
        // Literals and literal traps.
        pieces += ["true", "truex", "false", "null", "nulll", "NaN", "True", "tr", "fal", "nu"]
        // Escapes and escape traps.
        pieces += ["\\", "\\u", "\\n", "d83d", "dc00", "d800", "ffff", "zz",
                   "0600", "u0600", "\\ud83d", "\\ud83d\\ude00", "\\u00e9", "00e9"]
        // Whitespace, including a multi-byte one the parser skips but the
        // dialect does not accept.
        pieces += ["\u{2581}", "\n", "\t", "\u{00A0}", " ", "  "]
        // Declared names and near misses.
        pieces += ["get-weather", "get", "get_all", "read", "read-file",
                   "weather", "getweather", "reader", "file", "-weather",
                   "_all", "city", "path", "units", "urgencia", "score"]
        // Junk markers the detokenizer would strip.
        pieces += ["<unused12>", "<td>", "<|tool>", "<start_of_image>"]
        // Ordinary prose, including scalars that grapheme-merge.
        pieces += ["Hola", " I will call", "\u{1F601}", "ñ", "\u{0600}", "\u{0300}",
                   "\u{0D4E}", " understanding", "_configuration", "日本語"]
        return pieces
    }()

    static let count = pieces.count

    static func piece(_ id: Int32) -> String? {
        guard id >= 0, Int(id) < pieces.count else { return nil }
        let text = pieces[Int(id)]
        return text.isEmpty ? nil : text
    }

    static var lookup: TokenByteTable.PieceLookup { { piece($0) } }

    /// Stop ids for a force-json filter over this vocabulary.
    static let stopIDs: Set<Int32> = [Marker.eos, Marker.endOfTurn]

    /// Blocked ids for a force-json filter over this vocabulary.
    static let jsonBlockedIDs: Set<Int32> = [
        Marker.bos, Marker.pad, Marker.toolCallStart, Marker.toolCallEnd,
        Marker.toolResponse, Marker.toolResponseEnd, Marker.channelStart, Marker.channelEnd,
    ]

    static func jsonFilter() -> JSONTokenFilter {
        JSONTokenFilter(pieceLookup: lookup, blockedIDs: jsonBlockedIDs, stopIDs: stopIDs)
    }

    static func toolFilter() -> ToolCallTokenFilter {
        ToolCallTokenFilter(pieceLookup: lookup, markers: markerIDs, allowedNames: declaredNames)
    }
}
