import SwiftUI
import PhotosUI
import UniformTypeIdentifiers

struct Sample: Identifiable {
    let id: String
    let url: URL
    var title: String {
        let p = id.split(separator: "_")
        let source = p.first == "tb" ? "TB set" : "VinDr"
        let truth = p.count > 3 ? p[3...].joined(separator: " ").replacingOccurrences(of: "-", with: ", ") : ""
        return truth == "none" || truth.isEmpty ? "\(source) · read as normal" : "\(source) · \(truth)"
    }
}

struct ContentView: View {
    @State private var image: UIImage?
    @State private var title = ""
    @State private var reading: Reading?
    @State private var busy = false
    @State private var errorText: String?
    @State private var photo: PhotosPickerItem?
    @State private var importing = false
    @State private var checking = false
    @Environment(\.horizontalSizeClass) private var sizeClass

    private let samples: [Sample] = (Bundle.main.urls(forResourcesWithExtension: "jpg", subdirectory: "Samples") ?? [])
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        .map { Sample(id: $0.deletingPathExtension().lastPathComponent, url: $0) }

    var body: some View {
        NavigationStack {
            Group {
                if let image {
                    result(image)
                } else {
                    start
                }
            }
            .navigationTitle("MedscanAI")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if image != nil {
                    ToolbarItem(placement: .topBarLeading) {
                        Button("Back") { image = nil; reading = nil; errorText = nil }
                    }
                }
            }
        }
        .onChange(of: photo) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self), let ui = UIImage(data: data) {
                    await run(ui, "Photo library")
                } else {
                    errorText = "This image could not be read."
                }
                photo = nil
            }
        }
        .sheet(isPresented: $checking) { SelfCheckView(samples: samples) }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.image]) { res in
            guard case .success(let url) = res else { return }
            let ok = url.startAccessingSecurityScopedResource()
            defer { if ok { url.stopAccessingSecurityScopedResource() } }
            if let data = try? Data(contentsOf: url), let ui = UIImage(data: data) {
                Task { await run(ui, url.lastPathComponent) }
            } else {
                errorText = "This image could not be read."
            }
        }
    }

    private var start: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text("Chest X-ray pre-check").font(.largeTitle.bold())
                Text("Choose a chest X-ray. The model reads it on this device and says whether it looks normal or should be referred.")
                    .foregroundStyle(.secondary)
                PhotosPicker(selection: $photo, matching: .images) {
                    Label("Choose X-ray", systemImage: "photo").frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                Button { importing = true } label: {
                    Label("Open from Files", systemImage: "folder").frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.bordered)
                if let errorText { Text(errorText).foregroundStyle(.red) }
                Text("Samples").font(.headline).padding(.top, 8)
                ForEach(samples) { s in
                    Button {
                        if let ui = UIImage(contentsOfFile: s.url.path) { Task { await run(ui, s.title) } }
                    } label: {
                        HStack(spacing: 12) {
                            if let ui = UIImage(contentsOfFile: s.url.path) {
                                Image(uiImage: ui).resizable().scaledToFill().frame(width: 56, height: 56).clipShape(RoundedRectangle(cornerRadius: 8))
                            }
                            Text(s.title).foregroundStyle(.primary)
                            Spacer()
                            Image(systemName: "chevron.right").foregroundStyle(.secondary)
                        }
                        .padding(10)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                    }
                }
                Button { checking = true } label: {
                    Label("Compare with server model", systemImage: "checkmark.seal").frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.bordered)
                Text("Works offline. Research demo, not a medical device.").font(.footnote).foregroundStyle(.secondary)
            }
            .padding(20)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
        }
    }

    @ViewBuilder
    private func result(_ image: UIImage) -> some View {
        if sizeClass == .regular {
            HStack(alignment: .top, spacing: 24) {
                xray(image).frame(maxWidth: .infinity, maxHeight: .infinity)
                ScrollView { panel }.frame(width: 400)
            }
            .padding(24)
        } else {
            ScrollView {
                VStack(spacing: 16) {
                    xray(image).frame(maxHeight: 320)
                    panel
                }
                .padding(16)
            }
        }
    }

    private func xray(_ image: UIImage) -> some View {
        Image(uiImage: image).resizable().scaledToFit()
            .frame(maxWidth: .infinity)
            .background(Color.black, in: RoundedRectangle(cornerRadius: 16))
            .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private var panel: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(title).font(.subheadline).foregroundStyle(.secondary)
            if busy {
                HStack(spacing: 12) { ProgressView(); Text("Reading on this device…") }
            } else if let errorText {
                Text(errorText).foregroundStyle(.red)
            } else if let r = reading {
                verdict(r)
                Text("Findings, strongest first").font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(r.findings) { f in row(f) }
                Text(String(format: "Read on this device in %.2f s, offline. First start of the model took %.1f s. Research demo, not a medical device. Thresholds are provisional.", r.seconds, r.loadSeconds))
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
    }

    private func verdict(_ r: Reading) -> some View {
        let color: Color = r.notNormal ? .red : .green
        return VStack(alignment: .leading, spacing: 4) {
            Text("Result").font(.footnote.weight(.semibold))
            Text(r.notNormal ? "Not normal" : "Normal").font(.title.bold())
            Text(r.notNormal ? "Refer to hospital" : "No referral needed from this X-ray")
            Text(String(format: "Abnormality score %.0f%% (threshold %.0f%%)", r.abnormal * 100, Classifier.abnormalThreshold * 100))
                .font(.footnote).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(color.opacity(0.18), in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(color.opacity(0.6)))
    }

    private func row(_ f: Finding) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(f.name).fontWeight(f.flagged ? .semibold : .regular)
                Spacer()
                Text(String(format: "%.0f%%", f.prob * 100)).foregroundStyle(.secondary)
            }
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(.tertiarySystemFill))
                    Capsule().fill(f.flagged ? Color.red : Color.gray).frame(width: g.size.width * min(1, f.ratio / 2))
                    Rectangle().fill(Color.primary.opacity(0.5)).frame(width: 1).offset(x: g.size.width / 2)
                }
            }
            .frame(height: 8)
        }
    }

    private func run(_ ui: UIImage, _ name: String) async {
        image = ui; title = name; reading = nil; errorText = nil; busy = true
        do { reading = try await Classifier.shared.read(ui) } catch { errorText = error.localizedDescription }
        busy = false
    }
}
