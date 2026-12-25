import CoreML
import UIKit
import Vision

struct Finding: Identifiable {
    let id: String
    let name: String
    let prob: Double
    let threshold: Double
    var flagged: Bool { prob >= threshold }
    var ratio: Double { prob / threshold }
}

struct Reading {
    let abnormal: Double
    let findings: [Finding]
    let seconds: Double
    let loadSeconds: Double
    var notNormal: Bool { abnormal >= Classifier.abnormalThreshold }
}

enum ClassifierError: Error, LocalizedError {
    case missingModel, badImage, badOutput
    var errorDescription: String? {
        switch self {
        case .missingModel: return "The model file is not in the app."
        case .badImage: return "This image could not be read."
        case .badOutput: return "The model returned no result."
        }
    }
}

/// Runs the MedscanAI research model on the device. Thresholds are the validation balanced points of experiment 15 (provisional).
actor Classifier {
    static let shared = Classifier()
    static let modelName = "medscan_exp015_728_heat"
    static let abnormalThreshold = 0.282
    static let labels = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis", "Infiltration", "Mass", "Nodule",
                         "Pleural_Thickening", "Pneumonia", "Pneumothorax", "Hernia", "Tuberculosis", "Nodule_or_Mass", "Abnormal"]
    static let thresholds: [String: Double] = [
        "Atelectasis": 0.097, "Cardiomegaly": 0.107, "Consolidation": 0.103, "Edema": 0.196, "Effusion": 0.049, "Emphysema": 0.165,
        "Fibrosis": 0.059, "Infiltration": 0.081, "Pleural_Thickening": 0.149, "Pneumonia": 0.148, "Pneumothorax": 0.194, "Hernia": 0.072,
        "Tuberculosis": 0.383, "Nodule_or_Mass": 0.073
    ]
    static let names: [String: String] = [
        "Effusion": "Pleural effusion", "Pleural_Thickening": "Pleural thickening", "Nodule_or_Mass": "Nodule or mass"
    ]

    private var model: MLModel?
    private var loadSeconds = 0.0

    private func load() async throws -> MLModel {
        if let m = model { return m }
        let t0 = Date()
        // The model ships as Resources/Model/<name>.mlpkg (renamed so Xcode copies it untouched); Core ML gets it under its real extension through a link.
        guard let pkg = Bundle.main.url(forResource: Classifier.modelName, withExtension: "mlpkg", subdirectory: "Model") else { throw ClassifierError.missingModel }
        let fm = FileManager.default
        let src = fm.temporaryDirectory.appendingPathComponent(Classifier.modelName + ".mlpackage")
        try? fm.removeItem(at: src)
        try fm.createSymbolicLink(at: src, withDestinationURL: pkg)
        let caches = try fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let dst = caches.appendingPathComponent(Classifier.modelName + ".mlmodelc")
        if !fm.fileExists(atPath: dst.path) {
            let tmp = try await MLModel.compileModel(at: src)
            try? fm.removeItem(at: dst)
            try fm.moveItem(at: tmp, to: dst)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let m = try MLModel(contentsOf: dst, configuration: cfg)
        model = m
        loadSeconds = Date().timeIntervalSince(t0)
        return m
    }

    func read(_ image: UIImage) async throws -> Reading {
        let m = try await load()
        guard let cg = Classifier.upright(image).cgImage,
              let constraint = m.modelDescription.inputDescriptionsByName["image"]?.imageConstraint else { throw ClassifierError.badImage }
        let value = try MLFeatureValue(cgImage: cg, constraint: constraint,
                                       options: [.cropAndScale: VNImageCropAndScaleOption.scaleFill.rawValue])
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": value])
        let t0 = Date()
        let out = try await m.prediction(from: input)
        let dt = Date().timeIntervalSince(t0)
        guard let arr = out.featureValue(for: "probs")?.multiArrayValue, arr.count == Classifier.labels.count else { throw ClassifierError.badOutput }
        var probs: [String: Double] = [:]
        for (i, label) in Classifier.labels.enumerated() { probs[label] = arr[i].doubleValue }
        let findings = Classifier.thresholds.map { key, thr in
            Finding(id: key, name: Classifier.names[key] ?? key, prob: probs[key] ?? 0, threshold: thr)
        }.sorted { $0.ratio > $1.ratio }
        return Reading(abnormal: probs["Abnormal"] ?? 0, findings: findings, seconds: dt, loadSeconds: loadSeconds)
    }

    /// The 17 raw outputs in the order of `labels` (used by the phone-versus-server check).
    func probabilities(_ image: UIImage) async throws -> [Double] {
        let m = try await load()
        guard let cg = Classifier.upright(image).cgImage,
              let constraint = m.modelDescription.inputDescriptionsByName["image"]?.imageConstraint else { throw ClassifierError.badImage }
        let value = try MLFeatureValue(cgImage: cg, constraint: constraint,
                                       options: [.cropAndScale: VNImageCropAndScaleOption.scaleFill.rawValue])
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": value])
        let out = try await m.prediction(from: input)
        guard let arr = out.featureValue(for: "probs")?.multiArrayValue, arr.count == Classifier.labels.count else { throw ClassifierError.badOutput }
        return (0..<arr.count).map { arr[$0].doubleValue }
    }

    private static func upright(_ image: UIImage) -> UIImage {
        if image.imageOrientation == .up { return image }
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        return UIGraphicsImageRenderer(size: image.size, format: format).image { _ in image.draw(in: CGRect(origin: .zero, size: image.size)) }
    }
}
