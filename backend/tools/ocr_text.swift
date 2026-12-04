// Read text in images with Apple's on-device Vision OCR (macOS only, no download).
//
//   tools/build_ocr.sh      (swiftc -O tools/ocr_text.swift -o data/bin/ocr_text, with an SDK fallback)
//   printf '%s\n' a.jpg b.jpg | data/bin/ocr_text > out.jsonl
//
// Reads image paths from stdin, one per line. Writes one JSON object per image:
// {"path": ..., "texts": [{"text": ..., "conf": 0.0-1.0, "box": [x, y, w, h]}]}
// with the box in image fractions, origin top-left. Used to find house numbers
// shown in advert photos (scripts/harvest_door_numbers.py).

import Foundation
import Vision
import AppKit

func recognise(_ path: String) -> [[String: Any]] {
    guard let image = NSImage(contentsOfFile: path),
          let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return [] }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false  // house numbers aren't words
    request.minimumTextHeight = 0.01
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    do { try handler.perform([request]) } catch { return [] }
    var out: [[String: Any]] = []
    for obs in request.results ?? [] {
        guard let top = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox  // normalised, origin bottom-left
        out.append([
            "text": top.string,
            "conf": Double(top.confidence),
            "box": [Double(b.minX), Double(1.0 - b.maxY), Double(b.width), Double(b.height)],
        ])
    }
    return out
}

while let line = readLine() {
    let path = line.trimmingCharacters(in: .whitespaces)
    if path.isEmpty { continue }
    let obj: [String: Any] = ["path": path, "texts": recognise(path)]
    if let data = try? JSONSerialization.data(withJSONObject: obj),
       let s = String(data: data, encoding: .utf8) {
        print(s)
        fflush(stdout)
    }
}
