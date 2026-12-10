import CoreImage
import CoreText
import Vision

struct ScreenOCRLine {
    let text: String
    let box: CGRect
}

struct ScreenOCRReading {
    let updates: [String]
    let visible: [ScreenOCRLine]
    let requests: Int
    let area: Int
}

/// Run a local read only where the screen changed and retain the rest of the previous reading.
final class ScreenOCR {
    private enum PreparationError: Error { case imageCreation }

    private struct Crop {
        var dirty: CGRect
        var area: CGRect
    }

    private let mode: ScreenOCRMode
    private let changes = ScreenOCRChanges()
    private let request = VNRecognizeTextRequest()
    private var visible: [ScreenOCRLine] = []
    private var lastFull = -6000

    init(language: String, mode: ScreenOCRMode = .flatPanels) {
        self.mode = mode
        let languages = language == "en" ? ["en-US"] : language == "ru" ? ["ru-RU"] : ["ru-RU", "en-US"]
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        let available = (try? request.supportedRecognitionLanguages()) ?? []
        let selected = languages.filter { available.contains($0) }
        if !selected.isEmpty { request.recognitionLanguages = selected }
    }

    /// Load Vision on a small synthetic card without opening the display or retaining a capture frame.
    static func warmup() throws {
        let width = 400, height = 104
        let space = CGColorSpaceCreateDeviceRGB()
        guard let drawing = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw PreparationError.imageCreation
        }
        drawing.setFillColor(CGColor(gray: 1, alpha: 1))
        drawing.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let text = NSAttributedString(string: "AG MEDIA · ТЕКСТ 10:00", attributes: [
            NSAttributedString.Key(rawValue: kCTFontAttributeName as String): CTFontCreateWithName("Helvetica" as CFString, 24, nil),
            NSAttributedString.Key(rawValue: kCTForegroundColorAttributeName as String): CGColor(gray: 0, alpha: 1)
        ])
        drawing.textPosition = CGPoint(x: 22, y: 45)
        CTLineDraw(CTLineCreateWithAttributedString(text), drawing)
        guard let image = drawing.makeImage() else { throw PreparationError.imageCreation }
        let ocr = ScreenOCR(language: "auto")
        let bounds = CGRect(x: 0, y: 0, width: width, height: height)
        _ = try ocr.recognize(CIImage(cgImage: image), in: bounds)
    }

    /// Read changed blocks, or periodically refresh the whole screen on the next changed frame.
    func process(_ frame: CVPixelBuffer, at stamp: Int) throws -> ScreenOCRReading {
        let bounds = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame))
        let refresh = stamp - lastFull >= 6000
        let dirty = changes.regions(in: frame, mode: mode, refresh: refresh)
        if dirty.isEmpty { return ScreenOCRReading(updates: [], visible: visible, requests: 0, area: 0) }
        let regions = crops(dirty, bounds: bounds, frame: frame)
        if regions.isEmpty { return ScreenOCRReading(updates: [], visible: visible, requests: 0, area: 0) }
        let image = CIImage(cvPixelBuffer: frame)
        do {
            var hits: [ScreenOCRLine] = []
            var area = 0
            for region in regions {
                let roi = CGRect(x: region.minX, y: bounds.height - region.maxY,
                                 width: region.width, height: region.height)
                let cropped = image.cropped(to: roi).transformed(
                    by: CGAffineTransform(translationX: -roi.minX, y: -roi.minY))
                area += Int(region.width * region.height)
                hits.append(contentsOf: try recognize(cropped, in: region))
            }
            if regions == [bounds] { lastFull = stamp }
            let updates = replace(regions, with: hits)
            return ScreenOCRReading(updates: updates, visible: visible, requests: regions.count, area: area)
        } catch {
            changes.invalidate()
            throw error
        }
    }

    /// Pad around changed glyphs, expand to prior lines, and merge overlapping search regions.
    private func crops(_ dirty: [CGRect], bounds: CGRect, frame: CVPixelBuffer) -> [CGRect] {
        guard dirty != [bounds] else { return dirty }
        var crops: [Crop] = []
        for changed in dirty {
            var padded = changed.insetBy(dx: -65, dy: -32)
            for line in visible where line.box.intersects(changed) {
                padded = padded.union(line.box.insetBy(dx: -20, dy: -12))
            }
            let crop = Crop(dirty: changed, area: padded.integral.intersection(bounds))
            if mode.merges { merge(crop, into: &crops) }
            else { crops.append(crop) }
        }
        if mode == .flatPanels {
            crops.removeAll { crop in
                !visible.contains { $0.box.intersects(crop.area) } && changes.isFlatPanel(crop.dirty, in: frame)
            }
        }
        let areas = crops.map(\.area)
        if mode.merges && (areas.count > 8 || areas.reduce(0, { $0 + $1.width * $1.height }) > bounds.width * bounds.height * 0.65) {
            return [bounds]
        }
        return areas
    }

    private func merge(_ crop: Crop, into crops: inout [Crop]) {
        var region = crop
        var index = 0
        while index < crops.count {
            if region.area.intersects(crops[index].area) {
                let touched = crops.remove(at: index)
                region.area = region.area.union(touched.area)
                region.dirty = region.dirty.union(touched.dirty)
                index = 0
            } else {
                index += 1
            }
        }
        crops.append(region)
    }

    private func recognize(_ image: CIImage, in region: CGRect) throws -> [ScreenOCRLine] {
        try VNImageRequestHandler(ciImage: image, orientation: .up).perform([request])
        return (request.results ?? []).compactMap { observation in
            guard let text = observation.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines),
                  !text.isEmpty else { return nil }
            let normalized = observation.boundingBox
            let box = CGRect(x: region.minX + normalized.minX * region.width,
                             y: region.minY + (1 - normalized.maxY) * region.height,
                             width: normalized.width * region.width, height: normalized.height * region.height)
            return ScreenOCRLine(text: text, box: box)
        }
    }

    private func contains(_ line: ScreenOCRLine, in area: CGRect) -> Bool {
        area.contains(CGPoint(x: line.box.midX, y: line.box.midY))
    }

    /// Emit a line only when it is new or changed at its position.
    private func replace(_ regions: [CGRect], with hits: [ScreenOCRLine]) -> [String] {
        let old = visible.filter { line in regions.contains { contains(line, in: $0) } }
        visible.removeAll { line in regions.contains { contains(line, in: $0) } }
        var admitted: [ScreenOCRLine] = []
        for hit in hits where !admitted.contains(where: { sameLine($0, hit) }) {
            if !visible.contains(where: { sameLine($0, hit) }) { admitted.append(hit) }
        }
        visible.append(contentsOf: admitted)
        return admitted.filter { hit in !old.contains { sameLine($0, hit) } }.map(\.text)
    }

    private func sameLine(_ a: ScreenOCRLine, _ b: ScreenOCRLine) -> Bool {
        a.text == b.text && a.box.intersects(b.box)
    }
}
