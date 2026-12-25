import SwiftUI

struct CheckRow: Identifiable {
    let id: String
    let title: String
    let maxDiff: Double
    let meanDiff: Double
    let phone: Double
    let server: Double
    let sameVerdict: Bool
    let flagsDiffer: Int
}

/// Runs every bundled sample through the on-device model and compares the 17 outputs with the server model's stored outputs.
struct SelfCheckView: View {
    let samples: [Sample]
    @Environment(\.dismiss) private var dismiss
    @State private var rows: [CheckRow] = []
    @State private var done = false
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                if let errorText { Text(errorText).foregroundStyle(.red) }
                if done {
                    Section("All samples") {
                        Text(summary).font(.system(.footnote, design: .monospaced)).textSelection(.enabled)
                    }
                } else if errorText == nil {
                    HStack(spacing: 12) { ProgressView(); Text("Reading \(min(rows.count + 1, samples.count)) of \(samples.count)…") }
                }
                Section("Per image") {
                    ForEach(rows) { r in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(r.title).fontWeight(.semibold)
                            Text(String(format: "Abnormal: phone %.3f, server %.3f", r.phone, r.server))
                            Text(String(format: "Largest difference %.4f, mean %.4f, flags differing %d", r.maxDiff, r.meanDiff, r.flagsDiffer))
                            Text(r.sameVerdict ? "Same verdict" : "Different verdict").foregroundStyle(r.sameVerdict ? Color.green : Color.red)
                        }
                        .font(.footnote)
                    }
                }
            }
            .navigationTitle("Phone vs server")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
        }
        .task { await runAll() }
    }

    private var summary: String {
        let n = rows.count
        let maxD = rows.map(\.maxDiff).max() ?? 0
        let meanD = rows.map(\.meanDiff).reduce(0, +) / Double(max(1, n))
        let same = rows.filter(\.sameVerdict).count
        let flags = rows.map(\.flagsDiffer).reduce(0, +)
        return String(format: "CHECK images=%d outputs=%d\nmax=%.4f mean=%.4f\nverdicts=%d/%d\nflags differing=%d/%d",
                      n, n * Classifier.labels.count, maxD, meanD, same, n, flags, n * Classifier.thresholds.count)
    }

    private func runAll() async {
        guard rows.isEmpty else { return }
        for s in samples {
            guard let ref = Reference.values[s.id], let ui = UIImage(contentsOfFile: s.url.path) else { continue }
            do {
                let p = try await Classifier.shared.probabilities(ui)
                guard p.count == ref.count else { continue }
                let d = zip(p, ref).map { abs($0 - $1) }
                let a = Classifier.labels.firstIndex(of: "Abnormal") ?? (p.count - 1)
                var flags = 0
                for (key, thr) in Classifier.thresholds {
                    if let i = Classifier.labels.firstIndex(of: key), (p[i] >= thr) != (ref[i] >= thr) { flags += 1 }
                }
                rows.append(CheckRow(id: s.id, title: s.title, maxDiff: d.max() ?? 0, meanDiff: d.reduce(0, +) / Double(d.count),
                                     phone: p[a], server: ref[a],
                                     sameVerdict: (p[a] >= Classifier.abnormalThreshold) == (ref[a] >= Classifier.abnormalThreshold),
                                     flagsDiffer: flags))
            } catch {
                errorText = error.localizedDescription
                return
            }
        }
        done = true
    }
}
