import AppKit
import AVFoundation
import Foundation
import WebKit

final class SpesDawDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var baseDir: String = ""
    private var vmPlayer: AVAudioPlayer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let bundleURL = Bundle.main.bundleURL
        if bundleURL.pathExtension == "app" {
            baseDir = bundleURL.deletingLastPathComponent().path
        } else {
            baseDir = FileManager.default.currentDirectoryPath
        }

        buildMenu()
        buildWindow()
        loadDawPage()

        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    private func buildMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit SPES Music", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        // Edit Menu (enables Cmd+C/V/X/A/Z in assembly textarea)
        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu

        NSApp.mainMenu = mainMenu
    }

    private func buildWindow() {
        let frame = NSRect(x: 0, y: 0, width: 1320, height: 840)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "SPES-32 DAW — 組合語言音樂工作站"
        window.minSize = NSSize(width: 980, height: 620)
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(srgbRed: 0.043, green: 0.063, blue: 0.125, alpha: 1.0)
        window.tabbingMode = .disallowed
        if !window.setFrameUsingName("SpesDawMainWindow") {
            window.center()
        }
        window.setFrameAutosaveName("SpesDawMainWindow")

        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .default()
        cfg.userContentController.add(self, name: "spes")

        webView = WKWebView(frame: .zero, configuration: cfg)
        webView.translatesAutoresizingMaskIntoConstraints = false
        webView.navigationDelegate = self
        webView.allowsBackForwardNavigationGestures = false
        webView.allowsMagnification = false
        webView.setValue(false, forKey: "drawsBackground")
        if #available(macOS 13.3, *) {
            webView.isInspectable = true
        }

        if let content = window.contentView {
            content.addSubview(webView)
            NSLayoutConstraint.activate([
                webView.leadingAnchor.constraint(equalTo: content.leadingAnchor),
                webView.trailingAnchor.constraint(equalTo: content.trailingAnchor),
                webView.topAnchor.constraint(equalTo: content.topAnchor),
                webView.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            ])
        }
    }

    private func loadDawPage() {
        let workspaceHTML = URL(fileURLWithPath: (baseDir as NSString).appendingPathComponent("spes_daw.html"))
        if FileManager.default.fileExists(atPath: workspaceHTML.path) {
            webView.loadFileURL(workspaceHTML, allowingReadAccessTo: URL(fileURLWithPath: baseDir))
        } else if let bundled = Bundle.main.url(forResource: "spes_daw", withExtension: "html") {
            webView.loadFileURL(bundled, allowingReadAccessTo: bundled.deletingLastPathComponent())
        }
    }

    // MARK: - JS Bridge

    private func resolveJS(id: Int, result: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: result),
              let json = String(data: data, encoding: .utf8) else { return }
        DispatchQueue.main.async {
            self.webView.evaluateJavaScript("window.__spesResolve(\(id), \(json));", completionHandler: nil)
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let id = body["id"] as? Int,
              let action = body["action"] as? String else { return }
        let payload = body["payload"] as? [String: Any] ?? [:]

        switch action {
        case "initLoad":
            let songs = scanSongs()
            let ideaPath = (baseDir as NSString).appendingPathComponent("songs/idea_22.spes")
            let fallbackPath = (baseDir as NSString).appendingPathComponent("music.spes")
            let target = FileManager.default.fileExists(atPath: ideaPath) ? ideaPath : fallbackPath
            if let text = try? String(contentsOfFile: target, encoding: .utf8) {
                resolveJS(id: id, result: [
                    "ok": true,
                    "path": target,
                    "name": (target as NSString).lastPathComponent,
                    "content": text,
                    "songs": songs,
                ])
            } else {
                resolveJS(id: id, result: ["ok": false, "error": "找不到音樂檔案", "songs": songs])
            }

        case "listSongs":
            resolveJS(id: id, result: ["ok": true, "songs": scanSongs()])

        case "loadSong":
            var targetPath = payload["path"] as? String ?? ""
            if !targetPath.hasPrefix("/") {
                targetPath = (baseDir as NSString).appendingPathComponent(targetPath)
            }
            if let text = try? String(contentsOfFile: targetPath, encoding: .utf8) {
                resolveJS(id: id, result: [
                    "ok": true,
                    "path": targetPath,
                    "name": (targetPath as NSString).lastPathComponent,
                    "content": text,
                ])
            } else {
                resolveJS(id: id, result: ["ok": false, "error": "無法讀取 \(targetPath)"])
            }

        case "openSpes":
            let panel = NSOpenPanel()
            panel.directoryURL = URL(fileURLWithPath: baseDir)
            panel.canChooseFiles = true
            panel.canChooseDirectories = false
            panel.allowsMultipleSelection = false
            panel.title = "開啟 SPES-32 音樂組合語言檔案 (.spes)"
            if panel.runModal() == .OK, let url = panel.url,
               let text = try? String(contentsOf: url, encoding: .utf8) {
                resolveJS(id: id, result: [
                    "ok": true,
                    "path": url.path,
                    "name": url.lastPathComponent,
                    "content": text,
                ])
            } else {
                resolveJS(id: id, result: ["ok": false, "error": "cancelled"])
            }

        case "saveSpes":
            let content = payload["content"] as? String ?? ""
            var targetPath = payload["path"] as? String ?? (baseDir as NSString).appendingPathComponent("music.spes")
            if !targetPath.hasPrefix("/") {
                targetPath = (baseDir as NSString).appendingPathComponent(targetPath)
            }
            do {
                try content.write(toFile: targetPath, atomically: true, encoding: .utf8)
                resolveJS(id: id, result: [
                    "ok": true,
                    "path": targetPath,
                    "name": (targetPath as NSString).lastPathComponent,
                ])
            } catch {
                resolveJS(id: id, result: ["ok": false, "error": error.localizedDescription])
            }

        case "stopVmAudio":
            vmPlayer?.stop()
            vmPlayer = nil
            resolveJS(id: id, result: ["ok": true])

        case "compileAndPlay":
            let content = payload["content"] as? String ?? ""
            let vol = Float((payload["volume"] as? Double) ?? 0.8)
            var spesPath = payload["path"] as? String ?? (baseDir as NSString).appendingPathComponent("music.spes")
            if !spesPath.hasPrefix("/") {
                spesPath = (baseDir as NSString).appendingPathComponent(spesPath)
            }
            compileSpes(spesPath: spesPath, content: content) { [weak self] res in
                guard let self = self else { return }
                if let wavPath = res["wavPath"] as? String, (res["ok"] as? Bool) == true {
                    DispatchQueue.main.async {
                        self.vmPlayer?.stop()
                        do {
                            let p = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: wavPath))
                            p.volume = vol
                            p.prepareToPlay()
                            p.play()
                            self.vmPlayer = p
                            var out = res
                            out["duration"] = p.duration
                            self.resolveJS(id: id, result: out)
                        } catch {
                            self.resolveJS(id: id, result: ["ok": false, "error": error.localizedDescription])
                        }
                    }
                } else {
                    self.resolveJS(id: id, result: res)
                }
            }

        case "exportWav":
            let content = payload["content"] as? String ?? ""
            var spesPath = payload["path"] as? String ?? (baseDir as NSString).appendingPathComponent("music.spes")
            if !spesPath.hasPrefix("/") {
                spesPath = (baseDir as NSString).appendingPathComponent(spesPath)
            }
            compileSpes(spesPath: spesPath, content: content) { [weak self] res in
                guard let self = self else { return }
                guard (res["ok"] as? Bool) == true, let wavPath = res["wavPath"] as? String else {
                    self.resolveJS(id: id, result: res)
                    return
                }
                DispatchQueue.main.async {
                    let panel = NSSavePanel()
                    panel.directoryURL = URL(fileURLWithPath: self.baseDir)
                    panel.nameFieldStringValue = ((spesPath as NSString).lastPathComponent as NSString).deletingPathExtension + ".wav"
                    panel.title = "匯出 SPES-32 VM 渲染 WAV"
                    if panel.runModal() == .OK, let dst = panel.url {
                        do {
                            if FileManager.default.fileExists(atPath: dst.path) {
                                try FileManager.default.removeItem(at: dst)
                            }
                            try FileManager.default.copyItem(at: URL(fileURLWithPath: wavPath), to: dst)
                            self.resolveJS(id: id, result: ["ok": true, "path": dst.path, "name": dst.lastPathComponent])
                        } catch {
                            self.resolveJS(id: id, result: ["ok": false, "error": error.localizedDescription])
                        }
                    } else {
                        self.resolveJS(id: id, result: ["ok": false, "error": "cancelled"])
                    }
                }
            }

        default:
            resolveJS(id: id, result: ["ok": false, "error": "Unknown action: \(action)"])
        }
    }

    private func parseMeta(filePath: String) -> (title: String, subtitle: String, instrument: String) {
        let fname = (filePath as NSString).lastPathComponent
        var title = (fname as NSString).deletingPathExtension
        var subtitle = ""
        var instrument = "chiptune"
        if let text = try? String(contentsOfFile: filePath, encoding: .utf8) {
            for line in text.split(separator: "\n").prefix(20) {
                let s = line.trimmingCharacters(in: .whitespaces)
                if let r = s.range(of: "@title:") {
                    title = String(s[r.upperBound...]).trimmingCharacters(in: .whitespaces)
                } else if let r = s.range(of: "@subtitle:") {
                    subtitle = String(s[r.upperBound...]).trimmingCharacters(in: .whitespaces)
                } else if let r = s.range(of: "@instrument:") {
                    instrument = String(s[r.upperBound...]).trimmingCharacters(in: .whitespaces).lowercased()
                }
            }
            if fname == "music.spes" && title == "music" {
                title = "Korobeiniki (俄羅斯方塊)"
                subtitle = "A Minor • 8-Bit Chiptune • 150 BPM"
            }
        }
        return (title, subtitle, instrument)
    }

    private func scanSongs() -> [[String: String]] {
        var items: [[String: String]] = []
        let fm = FileManager.default
        let songsDir = (baseDir as NSString).appendingPathComponent("songs")
        if let files = try? fm.contentsOfDirectory(atPath: songsDir) {
            let preferred = ["idea_22.spes", "river_flows_in_you.spes", "canon_in_d.spes", "fur_elise.spes", "gymnopedie_no1.spes"]
            let sorted = files.filter { $0.hasSuffix(".spes") }.sorted { a, b in
                let ia = preferred.firstIndex(of: a) ?? 999
                let ib = preferred.firstIndex(of: b) ?? 999
                if ia != ib { return ia < ib }
                return a < b
            }
            for f in sorted {
                let full = (songsDir as NSString).appendingPathComponent(f)
                let meta = parseMeta(filePath: full)
                items.append([
                    "path": full,
                    "name": f,
                    "title": meta.title,
                    "subtitle": meta.subtitle,
                    "instrument": meta.instrument,
                ])
            }
        }
        let mainMusic = (baseDir as NSString).appendingPathComponent("music.spes")
        if fm.fileExists(atPath: mainMusic) {
            let meta = parseMeta(filePath: mainMusic)
            items.append([
                "path": mainMusic,
                "name": "music.spes",
                "title": meta.title,
                "subtitle": meta.subtitle,
                "instrument": meta.instrument,
            ])
        }
        return items
    }

    private func compileSpes(spesPath: String, content: String, completion: @escaping ([String: Any]) -> Void) {
        let bDir = baseDir
        DispatchQueue.global(qos: .userInitiated).async {
            let t0 = Date()
            do {
                try content.write(toFile: spesPath, atomically: true, encoding: .utf8)

                let stem = ((spesPath as NSString).lastPathComponent as NSString).deletingPathExtension
                let tmpDir = NSTemporaryDirectory()
                let binPath = (tmpDir as NSString).appendingPathComponent("spes_\(stem).bin")
                let wavPath = (tmpDir as NSString).appendingPathComponent("spes_\(stem).wav")
                let asmPy   = (bDir as NSString).appendingPathComponent("asm.py")
                let vmBin   = (bDir as NSString).appendingPathComponent("vm")

                if !FileManager.default.fileExists(atPath: vmBin) {
                    let mk = Process()
                    mk.executableURL = URL(fileURLWithPath: "/usr/bin/make")
                    mk.arguments = ["vm"]
                    mk.currentDirectoryURL = URL(fileURLWithPath: bDir)
                    try mk.run()
                    mk.waitUntilExit()
                }

                let asm = Process()
                asm.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
                asm.arguments = [asmPy, spesPath, binPath]
                asm.currentDirectoryURL = URL(fileURLWithPath: bDir)
                let asmOutPipe = Pipe()
                let asmErrPipe = Pipe()
                asm.standardOutput = asmOutPipe
                asm.standardError = asmErrPipe
                try asm.run()
                asm.waitUntilExit()

                let asmOut = String(data: asmOutPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let asmErr = String(data: asmErrPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

                if asm.terminationStatus != 0 {
                    completion(["ok": false, "error": asmErr.isEmpty ? asmOut : asmErr])
                    return
                }

                FileManager.default.createFile(atPath: wavPath, contents: nil)
                let outHandle = try FileHandle(forWritingTo: URL(fileURLWithPath: wavPath))
                let vm = Process()
                vm.executableURL = URL(fileURLWithPath: vmBin)
                vm.arguments = [binPath]
                vm.currentDirectoryURL = URL(fileURLWithPath: bDir)
                let vmErrPipe = Pipe()
                vm.standardOutput = outHandle
                vm.standardError = vmErrPipe
                try vm.run()
                vm.waitUntilExit()
                try outHandle.close()

                if vm.terminationStatus != 0 {
                    let vmErr = String(data: vmErrPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "VM fault"
                    completion(["ok": false, "error": vmErr])
                    return
                }

                let attrs = try FileManager.default.attributesOfItem(atPath: wavPath)
                let wavBytes = (attrs[.size] as? Int) ?? 0
                let elapsedMs = Int(Date().timeIntervalSince(t0) * 1000)

                completion([
                    "ok": true,
                    "spesName": (spesPath as NSString).lastPathComponent,
                    "asmOut": asmOut,
                    "wavPath": wavPath,
                    "wavBytes": wavBytes,
                    "elapsedMs": elapsedMs,
                ])
            } catch {
                completion(["ok": false, "error": error.localizedDescription])
            }
        }
    }
}

let app = NSApplication.shared
let delegate = SpesDawDelegate()
app.delegate = delegate
app.run()
