import Foundation
import Vision
let data = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["ru-RU", "en-US"]
request.usesLanguageCorrection = true
request.minimumTextHeight = 0.003
do {
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    for result in request.results ?? [] {
        guard let line = result.topCandidates(1).first else { continue }
        print(line.string)
    }
} catch {
    exit(1)
}
