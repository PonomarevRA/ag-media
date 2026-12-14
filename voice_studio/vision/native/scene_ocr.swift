import Foundation
import Vision

struct TextLine: Encodable {
    let text: String
    let score: Double
    let box: [Double]
}

// One Vision request is reused for a batch of full frames and sector crops.
func recognize(_ paths: [String]) throws -> [[TextLine]?] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    let supported = try request.supportedRecognitionLanguages()
    request.recognitionLanguages = ["ru-RU", "en-US"].filter(supported.contains)
    return try paths.map { path in
        let image = VNImageRequestHandler(url: URL(fileURLWithPath: path))
        do {
            try image.perform([request])
        } catch {
            return nil
        }
        return (request.results ?? []).compactMap { observation in
            guard let candidate = observation.topCandidates(1).first else { return nil }
            let box = observation.boundingBox
            return TextLine(text: candidate.string, score: Double(candidate.confidence),
                            box: [box.minX, 1 - box.maxY, box.width, box.height])
        }
    }
}

// Each JSON line is an independent ordered batch from the same scene.
func respond(_ data: Data) throws {
    let paths = try JSONDecoder().decode([String].self, from: data)
    var result = try JSONEncoder().encode(recognize(paths))
    result.append(10)
    FileHandle.standardOutput.write(result)
}

do {
    if CommandLine.arguments.dropFirst().first == "--stream" {
        while let line = readLine() {
            try autoreleasepool { try respond(Data(line.utf8)) }
        }
    } else {
        try respond(FileHandle.standardInput.readDataToEndOfFile())
    }
} catch {
    FileHandle.standardError.write(Data("Vision OCR unavailable: \(error)\n".utf8))
    exit(1)
}
