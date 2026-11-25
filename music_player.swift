import AppKit
import AVFoundation
import Foundation

// MARK: - Color Helpers

extension NSColor {
    static func hex(_ v: UInt32, alpha: CGFloat = 1.0) -> NSColor {
        let r = CGFloat((v >> 16) & 0xFF) / 255.0
        let g = CGFloat((v >> 8) & 0xFF) / 255.0
        let b = CGFloat(v & 0xFF) / 255.0
        return NSColor(srgbRed: r, green: g, blue: b, alpha: alpha)
    }

    static let bgDark    = NSColor.hex(0x0B1020)
    static let panelBg   = NSColor.hex(0x131B31)
    static let panelAlt  = NSColor.hex(0x192340)
    static let borderCol = NSColor.hex(0x263459)
    static let textMain  = NSColor.hex(0xE6EDF7)
    static let textMuted = NSColor.hex(0x8B9BB4)
    static let neonCyan  = NSColor.hex(0x38BDF8)
    static let neonGreen = NSColor.hex(0x34D399)
    static let neonAmber = NSColor.hex(0xFBBF24)
    static let neonPink  = NSColor.hex(0xF472B6)
    static let neonPurp  = NSColor.hex(0xA78BFA)
    static let neonRed   = NSColor.hex(0xF87171)
}

// MARK: - SPES Score Parser

struct ScoreStep {
    let section: String
    let bar: Int
    let lead: String
    let leadTrig: Bool
    let harm: String
    let harmTrig: Bool
    let bass: String
    let bassTrig: Bool
    let drum: String
    let drumMask: UInt8
}

let NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

func noteName(_ idx: UInt8) -> String {
    if idx == 0 { return "---" }
    if idx == 0xFF { return "..." }
    if idx >= 1 && idx <= 49 {
        let midi = 35 + Int(idx)
        return "\(NOTE_NAMES[midi % 12])\((midi / 12) - 1)"
    }
    return String(format: "#%02X", idx)
}

func drumText(_ mask: UInt8) -> String {
    var parts: [String] = []
    if (mask & 0x01) != 0 { parts.append("KICK") }
    if (mask & 0x02) != 0 { parts.append("SNARE") }
    if (mask & 0x08) != 0 {
        parts.append("OPEN-HH")
    } else if (mask & 0x04) != 0 {
        parts.append("HI-HAT")
    }
    if (mask & 0x10) != 0 { parts.append("FADE") }
    return parts.isEmpty ? "---" : parts.joined(separator: " + ")
}

func parseSpesScore(path: String) -> [ScoreStep] {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
    var patterns: [String: [UInt32]] = [:]
    var order: [String] = []
    var curLabel: String? = nil
    var inOrder = false

    for rawLine in text.components(separatedBy: .newlines) {
        let noComment = rawLine.components(separatedBy: ";").first ?? ""
        let line = noComment.trimmingCharacters(in: .whitespacesAndNewlines)
        if line.isEmpty { continue }

        if line.hasSuffix(":") {
            let lbl = String(line.dropLast()).trimmingCharacters(in: .whitespaces)
            inOrder = (lbl == "song_order")
            if lbl.hasPrefix("pat_") {
                curLabel = lbl
                patterns[lbl] = []
            } else {
                curLabel = nil
            }
            continue
        }

        if line.hasPrefix(".word") {
            let toks = line.split(whereSeparator: { $0.isWhitespace })
            if toks.count >= 2 {
                let tok = String(toks[1])
                if inOrder {
                    if tok != "0" { order.append(tok) }
                } else if let lbl = curLabel {
                    let val: UInt32?
                    if tok.lowercased().hasPrefix("0x") {
                        val = UInt32(tok.dropFirst(2), radix: 16)
                    } else {
                        val = UInt32(tok)
                    }
                    if let v = val, v != 0xFFFF_FFFF {
                        patterns[lbl, default: []].append(v)
                    }
                }
            }
        }
    }

    let sectionTitles: [String: String] = [
        "pat_a_intro": "Section A — Intro Groove",
        "pat_b":       "Section B — Soaring Bridge",
        "pat_a_full":  "Section A — Full Arcade Drive",
        "pat_end":     "Finale — A Minor Cadence",
    ]

    var steps: [ScoreStep] = []
    var lastL = "---"
    var lastH = "---"
    var lastB = "---"

    for patName in order {
        let title = sectionTitles[patName] ?? patName
        let words = patterns[patName] ?? []
        for (i, w) in words.enumerated() {
            let ll = UInt8(w & 0xFF)
            let hh = UInt8((w >> 8) & 0xFF)
            let bb = UInt8((w >> 16) & 0xFF)
            let dd = UInt8((w >> 24) & 0xFF)

            let lTxt = (ll == 0xFF) ? lastL : noteName(ll)
            let hTxt = (hh == 0xFF) ? lastH : noteName(hh)
            let bTxt = (bb == 0xFF) ? lastB : noteName(bb)
            lastL = lTxt; lastH = hTxt; lastB = bTxt

            steps.append(ScoreStep(
                section: title,
                bar: (i / 8) + 1,
                lead: lTxt,
                leadTrig: ll != 0 && ll != 0xFF,
                harm: hTxt,
                harmTrig: hh != 0 && hh != 0xFF,
                bass: bTxt,
                bassTrig: bb != 0 && bb != 0xFF,
                drum: drumText(dd),
                drumMask: dd
            ))
        }
    }
    return steps
}

// MARK: - PCM Waveform Oscilloscope View

final class ScopeView: NSView {
    var samples: [Int16] = []
    var sampleRate: Double = 22050.0
    var positionSec: Double = 0.0

    override func draw(_ dirtyRect: NSRect) {
        let b = bounds
        NSColor.hex(0x070B16).setFill()
        b.fill()

        // Border
        NSColor.borderCol.setStroke()
        let borderPath = NSBezierPath(rect: b.insetBy(dx: 0.5, dy: 0.5))
        borderPath.lineWidth = 1.0
        borderPath.stroke()

        // Subtle grid
        NSColor.hex(0x111A30).setStroke()
        let grid = NSBezierPath()
        grid.lineWidth = 1.0
        for frac in [0.25, 0.5, 0.75] {
            let y = b.height * CGFloat(frac)
            grid.move(to: NSPoint(x: 0, y: y))
            grid.line(to: NSPoint(x: b.width, y: y))
        }
        var gx: CGFloat = 66
        while gx < b.width {
            grid.move(to: NSPoint(x: gx, y: 0))
            grid.line(to: NSPoint(x: gx, y: b.height))
            gx += 66
        }
        grid.stroke()

        guard !samples.isEmpty else {
            let attrs: [NSAttributedString.Key: Any] = [
                .foregroundColor: NSColor.textMuted,
                .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
            ]
            let s = NSAttributedString(string: "NO WAVEFORM LOADED", attributes: attrs)
            let sz = s.size()
            s.draw(at: NSPoint(x: (b.width - sz.width) / 2, y: (b.height - sz.height) / 2))
            return
        }

        let win = 735 // ~33ms window at 22050 Hz
        let n = samples.count
        var start = Int(positionSec * sampleRate)
        if start + win >= n { start = max(0, n - win) }

        let wavePath = NSBezierPath()
        let cy = b.height * 0.5
        let scale = (b.height * 0.44) / 32768.0
        let w = Int(b.width)
        let step = Double(win) / Double(max(1, w))

        for x in stride(from: 0, through: w, by: 2) {
            let idx = start + Int(Double(x) * step)
            let val = (idx < n) ? CGFloat(samples[idx]) : 0
            let pt = NSPoint(x: CGFloat(x), y: cy + val * scale)
            if x == 0 {
                wavePath.move(to: pt)
            } else {
                wavePath.line(to: pt)
            }
        }

        // Glow stroke
        NSColor.neonCyan.withAlphaComponent(0.28).setStroke()
        wavePath.lineWidth = 4.5
        wavePath.lineJoinStyle = .round
        wavePath.stroke()

        // Crisp main trace
        NSColor.neonCyan.setStroke()
        wavePath.lineWidth = 1.8
        wavePath.stroke()
    }
}

// MARK: - Channel Tracker Card

final class ChannelCard: NSView {
    private let valLabel = NSTextField(labelWithString: "---")
    private let barFill = NSView()
    private let barTrack = NSView()
    private let accent: NSColor
    private var level: CGFloat = 0.0

    init(title: String, subtitle: String, color: NSColor) {
        self.accent = color
        super.init(frame: .zero)
        wantsLayer = true
        layer?.backgroundColor = NSColor.panelBg.cgColor
        layer?.borderColor = NSColor.borderCol.cgColor
        layer?.borderWidth = 1.0
        layer?.cornerRadius = 8.0

        let titleLbl = NSTextField(labelWithString: title)
        titleLbl.font = .monospacedSystemFont(ofSize: 10, weight: .bold)
        titleLbl.textColor = color
        titleLbl.frame = NSRect(x: 10, y: 66, width: 140, height: 14)
        addSubview(titleLbl)

        valLabel.font = .monospacedSystemFont(ofSize: 16, weight: .bold)
        valLabel.textColor = .textMain
        valLabel.frame = NSRect(x: 10, y: 40, width: 140, height: 22)
        addSubview(valLabel)

        let subLbl = NSTextField(labelWithString: subtitle)
        subLbl.font = .monospacedSystemFont(ofSize: 10, weight: .regular)
        subLbl.textColor = .textMuted
        subLbl.frame = NSRect(x: 10, y: 22, width: 140, height: 14)
        addSubview(subLbl)

        barTrack.wantsLayer = true
        barTrack.layer?.backgroundColor = NSColor.bgDark.cgColor
        barTrack.layer?.cornerRadius = 3.0
        barTrack.frame = NSRect(x: 10, y: 10, width: 140, height: 6)
        addSubview(barTrack)

        barFill.wantsLayer = true
        barFill.layer?.backgroundColor = color.cgColor
        barFill.layer?.cornerRadius = 3.0
        barFill.frame = NSRect(x: 0, y: 0, width: 0, height: 6)
        barTrack.addSubview(barFill)
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layout() {
        super.layout()
        let w = max(20, bounds.width - 20)
        barTrack.frame = NSRect(x: 10, y: 10, width: w, height: 6)
        barFill.frame = NSRect(x: 0, y: 0, width: w * level, height: 6)
    }

    func update(text: String, level: CGFloat) {
        valLabel.stringValue = text
        self.level = max(0, min(1, level))
        let w = max(20, bounds.width - 20)
        barFill.frame = NSRect(x: 0, y: 0, width: w * self.level, height: 6)
    }
}

// MARK: - Main Application Delegate

final class AppDelegate: NSObject, NSApplicationDelegate, AVAudioPlayerDelegate {
    var window: NSWindow!
    var baseDir: String = ""
    var spesPath: String = ""
    var binPath: String = ""
    var wavPath: String = ""

    var audioPlayer: AVAudioPlayer?
    var steps: [ScoreStep] = []
    var sampleRate: Double = 22050.0
    var loopEnabled: Bool = true
    var isCompiling: Bool = false
    var timer: Timer?

    // UI Elements
    let scopeView = ScopeView()
    let lblTrack = NSTextField(labelWithString: "music.spes  •  Korobeiniki (4-Ch Assembly Synth)")
    let lblBadge = NSTextField(labelWithString: "22050 Hz • 16-bit PCM")
    let lblSection = NSTextField(labelWithString: "READY — 按播放鍵或空白鍵開始")
    let lblBar = NSTextField(labelWithString: "BAR --")
    let lblCurTime = NSTextField(labelWithString: "00:00")
    let lblTotTime = NSTextField(labelWithString: "00:00")
    let seekSlider = NSSlider(value: 0, minValue: 0, maxValue: 1, target: nil, action: nil)
    let btnPlay = NSButton(title: "▶  播放", target: nil, action: nil)
    let btnStop = NSButton(title: "⏹  停止", target: nil, action: nil)
    let btnLoop = NSButton(title: "🔁 循環：開", target: nil, action: nil)
    let lblVol = NSTextField(labelWithString: "🔊 85%")
    let volSlider = NSSlider(value: 85, minValue: 0, maxValue: 100, target: nil, action: nil)
    let btnCompile = NSButton(title: "⚡ 重新組譯並渲染 (.spes → .wav)", target: nil, action: nil)
    let btnOpen = NSButton(title: "📂 開啟其他 .spes", target: nil, action: nil)
    let lblStatus = NSTextField(labelWithString: "就緒")

    var cardLead: ChannelCard!
    var cardHarm: ChannelCard!
    var cardBass: ChannelCard!
    var cardDrum: ChannelCard!

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Resolve SPES workspace directory
        let bundleURL = Bundle.main.bundleURL
        if bundleURL.pathExtension == "app" {
            baseDir = bundleURL.deletingLastPathComponent().path
        } else {
            baseDir = FileManager.default.currentDirectoryPath
        }
        spesPath = (baseDir as NSString).appendingPathComponent("music.spes")
        binPath  = (baseDir as NSString).appendingPathComponent("music.bin")
        wavPath  = (baseDir as NSString).appendingPathComponent("music.wav")

        setupMenu()
        buildWindow()

        // Keyboard shortcuts (Space = Play/Pause, Esc = Stop)
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self = self else { return event }
            if event.keyCode == 49 { // Space
                self.togglePlay()
                return nil
            } else if event.keyCode == 53 { // Escape
                self.stopPlayback()
                return nil
            }
            return event
        }

        if FileManager.default.fileExists(atPath: wavPath) {
            loadAudioAndScore()
        } else {
            recompileAsync()
        }

        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            self?.tickUI()
        }

        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    private func setupMenu() {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit SPES Music", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        NSApp.mainMenu = mainMenu
    }

    private func styleButton(_ btn: NSButton, bg: NSColor, fg: NSColor, fontSize: CGFloat = 12) {
        btn.isBordered = false
        btn.wantsLayer = true
        btn.layer?.backgroundColor = bg.cgColor
        btn.layer?.cornerRadius = 6.0
        btn.attributedTitle = NSAttributedString(
            string: btn.title,
            attributes: [
                .foregroundColor: fg,
                .font: NSFont.monospacedSystemFont(ofSize: fontSize, weight: .bold)
            ]
        )
    }

    private func buildWindow() {
        let W: CGFloat = 700
        let H: CGFloat = 530
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: W, height: H),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = "SPES-32 Chiptune Player"
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = .bgDark
        window.center()

        guard let root = window.contentView else { return }
        root.wantsLayer = true
        root.layer?.backgroundColor = NSColor.bgDark.cgColor

        // Header
        let lblTitle = NSTextField(labelWithString: "SPES-32 CHIPTUNE PLAYER")
        lblTitle.font = .monospacedSystemFont(ofSize: 16, weight: .bold)
        lblTitle.textColor = .neonCyan
        lblTitle.frame = NSRect(x: 18, y: H - 40, width: 380, height: 22)
        root.addSubview(lblTitle)

        lblTrack.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblTrack.textColor = .textMuted
        lblTrack.frame = NSRect(x: 18, y: H - 60, width: 460, height: 16)
        root.addSubview(lblTrack)

        lblBadge.font = .monospacedSystemFont(ofSize: 10, weight: .bold)
        lblBadge.textColor = .neonGreen
        lblBadge.alignment = .center
        lblBadge.wantsLayer = true
        lblBadge.layer?.backgroundColor = NSColor.panelBg.cgColor
        lblBadge.layer?.cornerRadius = 6.0
        lblBadge.frame = NSRect(x: W - 188, y: H - 46, width: 170, height: 24)
        root.addSubview(lblBadge)

        // Oscilloscope
        scopeView.frame = NSRect(x: 18, y: H - 234, width: W - 36, height: 162)
        root.addSubview(scopeView)

        // Section & Bar
        lblSection.font = .monospacedSystemFont(ofSize: 12, weight: .bold)
        lblSection.textColor = .neonAmber
        lblSection.frame = NSRect(x: 18, y: H - 262, width: 430, height: 18)
        root.addSubview(lblSection)

        lblBar.font = .monospacedSystemFont(ofSize: 11, weight: .bold)
        lblBar.textColor = .textMuted
        lblBar.alignment = .right
        lblBar.frame = NSRect(x: W - 238, y: H - 262, width: 220, height: 18)
        root.addSubview(lblBar)

        // 4 Channel Cards
        cardLead = ChannelCard(title: "CH1 LEAD", subtitle: "25% Pulse", color: .neonCyan)
        cardHarm = ChannelCard(title: "CH2 HARM", subtitle: "12.5% Pulse", color: .neonPurp)
        cardBass = ChannelCard(title: "CH3 BASS", subtitle: "Triangle", color: .neonGreen)
        cardDrum = ChannelCard(title: "CH4 DRUM", subtitle: "Kick / LFSR", color: .neonPink)

        let cardW = (W - 36 - 24) / 4.0
        let cards = [cardLead!, cardHarm!, cardBass!, cardDrum!]
        for (i, card) in cards.enumerated() {
            card.frame = NSRect(x: 18 + CGFloat(i) * (cardW + 8), y: H - 362, width: cardW, height: 90)
            root.addSubview(card)
        }

        // Seek Row
        lblCurTime.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblCurTime.textColor = .textMain
        lblCurTime.frame = NSRect(x: 18, y: H - 398, width: 46, height: 16)
        root.addSubview(lblCurTime)

        seekSlider.target = self
        seekSlider.action = #selector(onSeek(_:))
        seekSlider.isContinuous = true
        seekSlider.frame = NSRect(x: 70, y: H - 401, width: W - 140, height: 22)
        root.addSubview(seekSlider)

        lblTotTime.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblTotTime.textColor = .textMuted
        lblTotTime.alignment = .right
        lblTotTime.frame = NSRect(x: W - 64, y: H - 398, width: 46, height: 16)
        root.addSubview(lblTotTime)

        // Transport Panel
        let panel = NSView(frame: NSRect(x: 18, y: H - 468, width: W - 36, height: 58))
        panel.wantsLayer = true
        panel.layer?.backgroundColor = NSColor.panelBg.cgColor
        panel.layer?.borderColor = NSColor.borderCol.cgColor
        panel.layer?.borderWidth = 1.0
        panel.layer?.cornerRadius = 8.0
        root.addSubview(panel)

        btnPlay.target = self
        btnPlay.action = #selector(togglePlay)
        btnPlay.frame = NSRect(x: 14, y: 12, width: 108, height: 34)
        styleButton(btnPlay, bg: .neonCyan, fg: .hex(0x07101F), fontSize: 13)
        panel.addSubview(btnPlay)

        btnStop.target = self
        btnStop.action = #selector(stopPlayback)
        btnStop.frame = NSRect(x: 130, y: 12, width: 92, height: 34)
        styleButton(btnStop, bg: .panelAlt, fg: .textMain, fontSize: 12)
        panel.addSubview(btnStop)

        btnLoop.target = self
        btnLoop.action = #selector(toggleLoop)
        btnLoop.frame = NSRect(x: 230, y: 12, width: 112, height: 34)
        styleButton(btnLoop, bg: .hex(0x16352E), fg: .neonGreen, fontSize: 12)
        panel.addSubview(btnLoop)

        lblVol.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblVol.textColor = .textMain
        lblVol.alignment = .right
        lblVol.frame = NSRect(x: panel.bounds.width - 210, y: 20, width: 64, height: 16)
        panel.addSubview(lblVol)

        volSlider.target = self
        volSlider.action = #selector(onVolume(_:))
        volSlider.isContinuous = true
        volSlider.frame = NSRect(x: panel.bounds.width - 140, y: 17, width: 126, height: 22)
        panel.addSubview(volSlider)

        // Bottom Actions
        btnCompile.target = self
        btnCompile.action = #selector(recompileAsync)
        btnCompile.frame = NSRect(x: 18, y: 16, width: 254, height: 30)
        styleButton(btnCompile, bg: .panelAlt, fg: .neonAmber, fontSize: 11)
        root.addSubview(btnCompile)

        btnOpen.target = self
        btnOpen.action = #selector(chooseSpesFile)
        btnOpen.frame = NSRect(x: 280, y: 16, width: 148, height: 30)
        styleButton(btnOpen, bg: .panelAlt, fg: .textMain, fontSize: 11)
        root.addSubview(btnOpen)

        lblStatus.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblStatus.textColor = .textMuted
        lblStatus.alignment = .right
        lblStatus.frame = NSRect(x: W - 258, y: 22, width: 240, height: 18)
        root.addSubview(lblStatus)
    }

    // MARK: - Audio & Score Loading

    private func loadWavPCM(path: String) -> ([Int16], Double) {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)), data.count > 44 else {
            return ([], 22050.0)
        }
        let sr: UInt32 = data.withUnsafeBytes { raw in
            raw.load(fromByteOffset: 24, as: UInt32.self)
        }
        let pcmCount = (data.count - 44) / 2
        var samples = [Int16](repeating: 0, count: pcmCount)
        samples.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, from: 44..<(44 + pcmCount * 2))
        }
        return (samples, Double(sr > 0 ? sr : 22050))
    }

    func loadAudioAndScore() {
        steps = parseSpesScore(path: spesPath)
        let (pcm, sr) = loadWavPCM(path: wavPath)
        sampleRate = sr
        scopeView.samples = pcm
        scopeView.sampleRate = sr
        scopeView.positionSec = 0.0
        scopeView.needsDisplay = true

        do {
            let p = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: wavPath))
            p.delegate = self
            p.volume = Float(volSlider.doubleValue / 100.0)
            p.numberOfLoops = loopEnabled ? -1 : 0
            p.prepareToPlay()
            audioPlayer = p

            seekSlider.minValue = 0
            seekSlider.maxValue = max(0.1, p.duration)
            seekSlider.doubleValue = 0
            lblCurTime.stringValue = "00:00"
            lblTotTime.stringValue = fmtTime(p.duration)
            lblBadge.stringValue = "\(Int(sr)) Hz • 16-bit PCM"
            let name = (spesPath as NSString).lastPathComponent
            lblTrack.stringValue = "\(name)  •  \(steps.count) steps (\(String(format: "%.1f", p.duration))s)"
            lblStatus.stringValue = "已載入 WAV"
            lblStatus.textColor = .neonGreen
        } catch {
            lblStatus.stringValue = "載入失敗: \(error.localizedDescription)"
            lblStatus.textColor = .neonRed
        }
    }

    // MARK: - Actions

    @objc func togglePlay() {
        guard !isCompiling, let p = audioPlayer else { return }
        if p.isPlaying {
            p.pause()
            btnPlay.title = "▶  繼續"
            styleButton(btnPlay, bg: .neonCyan, fg: .hex(0x07101F), fontSize: 13)
            lblStatus.stringValue = "已暫停"
            lblStatus.textColor = .neonAmber
        } else {
            p.play()
            btnPlay.title = "⏸  暫停"
            styleButton(btnPlay, bg: .neonAmber, fg: .hex(0x07101F), fontSize: 13)
            lblStatus.stringValue = "播放中"
            lblStatus.textColor = .neonCyan
        }
    }

    @objc func stopPlayback() {
        audioPlayer?.stop()
        audioPlayer?.currentTime = 0
        seekSlider.doubleValue = 0
        lblCurTime.stringValue = "00:00"
        btnPlay.title = "▶  播放"
        styleButton(btnPlay, bg: .neonCyan, fg: .hex(0x07101F), fontSize: 13)
        lblStatus.stringValue = "已停止"
        lblStatus.textColor = .textMuted
        lblSection.stringValue = "READY — 按播放鍵或空白鍵開始"
        lblBar.stringValue = "BAR --"
        cardLead.update(text: "---", level: 0)
        cardHarm.update(text: "---", level: 0)
        cardBass.update(text: "---", level: 0)
        cardDrum.update(text: "---", level: 0)
        scopeView.positionSec = 0
        scopeView.needsDisplay = true
    }

    @objc func toggleLoop() {
        loopEnabled.toggle()
        audioPlayer?.numberOfLoops = loopEnabled ? -1 : 0
        if loopEnabled {
            btnLoop.title = "🔁 循環：開"
            styleButton(btnLoop, bg: .hex(0x16352E), fg: .neonGreen, fontSize: 12)
        } else {
            btnLoop.title = "🔁 循環：關"
            styleButton(btnLoop, bg: .panelAlt, fg: .textMuted, fontSize: 12)
        }
    }

    @objc func onSeek(_ sender: NSSlider) {
        guard let p = audioPlayer else { return }
        p.currentTime = sender.doubleValue
        lblCurTime.stringValue = fmtTime(p.currentTime)
        scopeView.positionSec = p.currentTime
        scopeView.needsDisplay = true
        updateTracker(posSec: p.currentTime)
    }

    @objc func onVolume(_ sender: NSSlider) {
        let v = Int(sender.doubleValue.rounded())
        lblVol.stringValue = "🔊 \(v)%"
        audioPlayer?.volume = Float(v) / 100.0
    }

    @objc func chooseSpesFile() {
        let panel = NSOpenPanel()
        panel.directoryURL = URL(fileURLWithPath: baseDir)
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.title = "選擇 SPES-32 音樂組合語言檔案 (.spes)"
        if panel.runModal() == .OK, let url = panel.url {
            stopPlayback()
            spesPath = url.path
            let stem = url.deletingPathExtension().lastPathComponent
            binPath = (baseDir as NSString).appendingPathComponent("\(stem).bin")
            wavPath = (baseDir as NSString).appendingPathComponent("\(stem).wav")
            recompileAsync()
        }
    }

    @objc func recompileAsync() {
        if isCompiling { return }
        stopPlayback()
        isCompiling = true
        btnCompile.isEnabled = false
        btnPlay.isEnabled = false
        lblStatus.stringValue = "組譯 & 渲染中..."
        lblStatus.textColor = .neonAmber

        let bDir = baseDir
        let sPath = spesPath
        let bPath = binPath
        let wPath = wavPath

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let t0 = Date()
            var errMsg: String? = nil
            do {
                let asmPy = (bDir as NSString).appendingPathComponent("asm.py")
                let vmBin = (bDir as NSString).appendingPathComponent("vm")

                if !FileManager.default.fileExists(atPath: vmBin) {
                    let mk = Process()
                    mk.executableURL = URL(fileURLWithPath: "/usr/bin/make")
                    mk.arguments = ["vm"]
                    mk.currentDirectoryURL = URL(fileURLWithPath: bDir)
                    try mk.run()
                    mk.waitUntilExit()
                    if mk.terminationStatus != 0 { throw NSError(domain: "SPES", code: 1) }
                }

                let asm = Process()
                asm.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
                asm.arguments = [asmPy, sPath, bPath]
                asm.currentDirectoryURL = URL(fileURLWithPath: bDir)
                let asmErr = Pipe()
                asm.standardError = asmErr
                try asm.run()
                asm.waitUntilExit()
                if asm.terminationStatus != 0 {
                    let msg = String(data: asmErr.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "asm error"
                    throw NSError(domain: "SPES", code: 2, userInfo: [NSLocalizedDescriptionKey: msg])
                }

                FileManager.default.createFile(atPath: wPath, contents: nil)
                let outHandle = try FileHandle(forWritingTo: URL(fileURLWithPath: wPath))
                let vm = Process()
                vm.executableURL = URL(fileURLWithPath: vmBin)
                vm.arguments = [bPath]
                vm.currentDirectoryURL = URL(fileURLWithPath: bDir)
                vm.standardOutput = outHandle
                try vm.run()
                vm.waitUntilExit()
                try outHandle.close()
                if vm.terminationStatus != 0 {
                    throw NSError(domain: "SPES", code: 3, userInfo: [NSLocalizedDescriptionKey: "VM fault"])
                }
            } catch {
                errMsg = error.localizedDescription
            }

            let dt = Date().timeIntervalSince(t0)
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.isCompiling = false
                self.btnCompile.isEnabled = true
                self.btnPlay.isEnabled = true
                if let e = errMsg {
                    self.lblStatus.stringValue = "失敗: \(e.prefix(36))"
                    self.lblStatus.textColor = .neonRed
                } else {
                    self.loadAudioAndScore()
                    self.lblStatus.stringValue = String(format: "組譯完成 (%.2fs)", dt)
                    self.lblStatus.textColor = .neonGreen
                }
            }
        }
    }

    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        if !loopEnabled {
            stopPlayback()
        }
    }

    // MARK: - 60 FPS UI Tick

    private func fmtTime(_ sec: Double) -> String {
        let s = max(0, Int(sec))
        return String(format: "%02d:%02d", s / 60, s % 60)
    }

    private func updateTracker(posSec: Double) {
        guard !steps.isEmpty else { return }
        let stepDur = 4410.0 / sampleRate
        let idx = Int(posSec / stepDur)
        guard idx >= 0 && idx < steps.count else { return }

        let st = steps[idx]
        let phase = posSec.truncatingRemainder(dividingBy: stepDur) / stepDur
        let decay = CGFloat(max(0.18, 1.0 - phase * 0.75))

        lblSection.stringValue = st.section
        lblBar.stringValue = String(format: "BAR %02d  •  STEP %03d/%d", st.bar, idx + 1, steps.count)

        cardLead.update(text: st.lead, level: st.lead == "---" ? 0 : (st.leadTrig ? decay : 0.45))
        cardHarm.update(text: st.harm, level: st.harm == "---" ? 0 : (st.harmTrig ? decay * 0.85 : 0.35))
        cardBass.update(text: st.bass, level: st.bass == "---" ? 0 : (st.bassTrig ? decay * 0.90 : 0.40))
        let drumLvl: CGFloat = (st.drumMask != 0) ? CGFloat(max(0.0, 1.0 - phase * 1.8)) : 0
        cardDrum.update(text: st.drum, level: drumLvl)
    }

    private func tickUI() {
        guard let p = audioPlayer, p.isPlaying else { return }
        let pos = p.currentTime
        seekSlider.doubleValue = pos
        lblCurTime.stringValue = fmtTime(pos)
        scopeView.positionSec = pos
        scopeView.needsDisplay = true
        updateTracker(posSec: pos)
    }
}

// MARK: - Entry Point

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
