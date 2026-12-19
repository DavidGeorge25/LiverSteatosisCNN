import Foundation
import Vision
import AppKit
let args = CommandLine.arguments.dropFirst()
for p in args {
    guard let img = NSImage(contentsOfFile: p), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { print("\(p)\tERR"); continue }
    var out: [String] = []
    for deg in [0, 90, 270] {
        let ci = CIImage(cgImage: cg).oriented(deg == 0 ? .up : (deg == 90 ? .right : .left))
        let ctx = CIContext()
        guard let c2 = ctx.createCGImage(ci, from: ci.extent) else { continue }
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        try? VNImageRequestHandler(cgImage: c2, options: [:]).perform([req])
        let t = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        if t.joined().count > out.joined().count { out = t }
    }
    print("\(p)\t\(out.joined(separator: " | "))")
}
