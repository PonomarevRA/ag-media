import Foundation

/// A reversible projection of a chronological timeline. Never discard source cues on disk.
enum CaptureSpeech {
    private static let events: Set<String> = [
        "music", "upbeat music", "background music", "instrumental music", "music playing",
        "музыка", "играет музыка", "фоновая музыка", "шум", "тишина", "смех", "аплодисменты",
        "noise", "background noise", "silence", "laughter", "applause", "inaudible", "неразборчиво"
    ]

    /// Check only marked sound descriptions. Ordinary references to music are dialogue.
    static func isSpeech(_ cue: CaptureCue) -> Bool {
        guard cue.source == "microphone" || cue.source == "system" else { return false }
        let text = cue.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.contains(where: { $0.isLetter || $0.isNumber }) else { return false }
        if text.hasPrefix("(") || text.hasPrefix("[") || text.hasSuffix(")") || text.hasSuffix("]") {
            let tag = text.lowercased().trimmingCharacters(in: .punctuationCharacters.union(.whitespaces))
            // The word-timed decoder can split a caption into "(upbeat" and "music)".
            return !events.contains(tag) && !["(upbeat", "[upbeat", "(background", "[background"].contains(text.lowercased())
        }
        return true
    }

    /// Keep a single occurrence of near-synchronous cross-input echoes, including punctuation changes.
    static func visible(_ timeline: [CaptureCue]) -> [CaptureCue] {
        var result: [CaptureCue] = []
        var paired = Set<Int>()
        for cue in timeline where isSpeech(cue) {
            var echo = false
            for index in result.indices.reversed() {
                let prior = result[index]
                if cue.startMs - prior.startMs > 250 { break }
                guard prior.source != cue.source, !paired.contains(index),
                      let end = cue.endMs, let previousEnd = prior.endMs,
                      abs(end - previousEnd) <= 350,
                      min(end, previousEnd) - cue.startMs >= max(end - cue.startMs, previousEnd - prior.startMs) / 2,
                      matchingWords(prior.text, cue.text) else { continue }
                paired.insert(index)
                echo = true
                break
            }
            if !echo { result.append(cue) }
        }
        return result
    }

    /// Allow small ASR differences only on long, similarly worded sentences with identical numbers.
    private static func matchingWords(_ left: String, _ right: String) -> Bool {
        let a = left.lowercased().split { !$0.isLetter && !$0.isNumber }
        let b = right.lowercased().split { !$0.isLetter && !$0.isNumber }
        if a == b { return true }
        guard min(a.count, b.count) >= 7, abs(a.count - b.count) <= 1,
              left.filter(\.isNumber) == right.filter(\.isNumber) else { return false }
        var matched = 0
        for (x, y) in zip(a, b) where x == y || (min(x.count, y.count) >= 5 && x.prefix(4) == y.prefix(4)) {
            matched += 1
        }
        return matched * 5 >= max(a.count, b.count) * 4
    }

    /// Use a byte-bounded, single path component even for multilingual or untrusted ASR text.
    static func snippet(_ text: String) -> String {
        let forbidden = CharacterSet.controlCharacters.union(.illegalCharacters)
            .union(.whitespacesAndNewlines).union(CharacterSet(charactersIn: "/\\:[]"))
        let clean = text.components(separatedBy: forbidden).filter { !$0.isEmpty }.joined(separator: " ")
        var result = ""
        for character in clean.prefix(48) {
            guard result.utf8.count + character.utf8.count <= 86 else { break }
            result.append(character)
        }
        return result.trimmingCharacters(in: .whitespaces)
    }
}
