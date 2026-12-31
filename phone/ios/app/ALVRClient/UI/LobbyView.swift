//
//  LobbyView.swift
//  ALVRClient
//
//  Created by Viktor Varenik on 26.02.2024.
//

import SwiftUI

/// Lens and screen geometry for the lens pass, saved on the phone.
/// Defaults come from phone/ios/README.md; tune k1 by eye in test mode.
/// Lenses: two Carson TriView TV-26, all 3 lenses stacked per eye, in the
/// headset's sliding focus tubes (headset/headset.scad on branch lens-tubes).
struct VRSettings {
    var k1: Float = 0.24
    var k2: Float = 0.30
    var ipdMm: Float = 63
    var screenToLensMm: Float = 30.5   // stack's middle to the screen, tubes at nominal: ~20 behind the back glass
                                       // + half the 21.1 mm stack (= headset.scad lens_f 33 - focus_back_off 2.5)
    var lensYOffsetMm: Float = 0       // lens centers above (+) or below (-) the screen center
    var fovLimitDeg: Float = 45        // widest angle seen through a lens, per side: the 25.75 mm glass from ~13 mm
                                       // away. Caps the FOV ALVR renders so pixels aren't spent outside the lens
    var eyeHeightM: Float = 1.65       // head height above the floor after a recenter
    var latencyMs: Float = 0           // test mode only: render the room this late, like the stream
    var reprojection: Float = 1        // 1 on, 0 off
    var highRefresh: Float = 1         // 1: 120 Hz display, 0: 60 Hz (cooler)
    var prediction: Float = 1          // 1: predict the head ahead in time, 0: send/show the current pose
    var passthrough: Float = 0         // 1: rear camera behind the frame (AR mode)
    var keyMode: Float = 1             // stream pixels that become see-through: 0 none, 1 near-black, 2 magenta
    var keyTolerance: Float = 0.04     // how close to the key color counts as key (linear RGB)
    var lidarDepth: Float = 1          // passthrough depth: 0 fixed 1.5 m, 1 LiDAR scene average (steady), 2 LiDAR smoothed grid (stereo)
    var occlusion: Float = 1           // real things in front hide virtual content: 0 off, 1 people & hands (sharp), 2 LiDAR (everything, fuzzy)
    var handDistanceM: Float = 0.7     // stream only (no virtual depth): real things closer than this cut through

    var handTracking: Float = 1        // 1: find hands with the camera and send them to SteamVR

    // Experimental tab.
    var showHands: Float = 1           // test mode: draw the tracked hands and controllers
    var handPredictionMs: Float = 30   // extrapolate hands this far past "now"; 0: off
    var handSmoothing: Float = 0.5     // 0 quick and shaky ... 1 steady and slower
    var handScale: Float = 1           // distance calibration (bigger hands: above 1)
    var ctrlTracker: Float = 0         // 1: send a paired game controller as a VR controller
    var ctrlMode: Float = 0            // one controller: 0 both hands, 1 left hand, 2 right hand
    var ctrlLevel: Float = 1           // 1: the accelerometer corrects the controller's tilt
    var ctrlMethod: Float = 0          // index into ControllerTracker.methods
    var ctrlFlipX: Float = 0           // 1: that gyro axis is reversed
    var ctrlFlipY: Float = 0
    var ctrlFlipZ: Float = 0
    var lightThreshold: Float = 45     // how strongly colored a light bar must look

    var displayHz: Int { highRefresh > 0.5 ? 120 : 60 }

    static let screenWidthMm: Float = 144.8   // iPhone 16 Pro: 2622 x 1206 px at 460 ppi
    static let screenHeightMm: Float = 66.6
    static var current = VRSettings.load()

    private static let keys = ["k1", "k2", "ipdMm", "screenToLensMm", "lensYOffsetMm", "fovLimitDeg", "eyeHeightM", "latencyMs", "reprojection", "highRefresh",
                               "prediction", "passthrough", "keyMode", "keyTolerance", "lidarDepth", "occlusion", "handDistanceM", "handTracking",
                               "showHands", "handPredictionMs", "handSmoothing", "handScale", "ctrlTracker", "ctrlMode", "ctrlLevel",
                               "ctrlMethod", "ctrlFlipX", "ctrlFlipY", "ctrlFlipZ", "lightThreshold"]
    private static let paths: [WritableKeyPath<VRSettings, Float>] = [\.k1, \.k2, \.ipdMm, \.screenToLensMm, \.lensYOffsetMm, \.fovLimitDeg, \.eyeHeightM, \.latencyMs, \.reprojection, \.highRefresh,
                                                                      \.prediction, \.passthrough, \.keyMode, \.keyTolerance, \.lidarDepth, \.occlusion, \.handDistanceM, \.handTracking,
                                                                      \.showHands, \.handPredictionMs, \.handSmoothing, \.handScale, \.ctrlTracker, \.ctrlMode, \.ctrlLevel,
                                                                      \.ctrlMethod, \.ctrlFlipX, \.ctrlFlipY, \.ctrlFlipZ, \.lightThreshold]

    /// Bump when the lens defaults change for new lenses: phones that saved the old
    /// lens settings start from the new defaults once (the other settings are kept).
    private static let lensDefaultsVersion = 2   // 1: 45 mm placeholder lens; 2: Carson TriView 3-stack
    private static let lensKeys: Set<String> = ["k1", "k2", "screenToLensMm", "fovLimitDeg"]

    static func load() -> VRSettings {
        var s = VRSettings()
        let oldLenses = UserDefaults.standard.integer(forKey: "vr.lensDefaultsVersion") < lensDefaultsVersion
        for (key, path) in zip(keys, paths) {
            if oldLenses && lensKeys.contains(key) { continue }
            if let v = UserDefaults.standard.object(forKey: "vr." + key) as? Float { s[keyPath: path] = v }
        }
        return s
    }

    func save() {
        for (key, path) in zip(VRSettings.keys, VRSettings.paths) {
            UserDefaults.standard.set(self[keyPath: path], forKey: "vr." + key)
        }
        UserDefaults.standard.set(VRSettings.lensDefaultsVersion, forKey: "vr.lensDefaultsVersion")
        VRSettings.current = self
    }

    /// Per eye (left, right): tangents of the left, right, up and down edges of what
    /// the eye sees through its lens, with the same lens model as the shader (left
    /// and down negative), no wider than fovLimitDeg. ALVR renders each eye with this FOV.
    func eyeFovTangents() -> [SIMD4<Float>] {
        let limit = min(2.5, tan(fovLimitDeg * .pi / 180))
        func seen(_ d: Float) -> Float {
            let r2 = d * d
            return max(-limit, min(limit, d * (1 + k1 * r2 + k2 * r2 * r2)))
        }
        let halfW = VRSettings.screenWidthMm / 2, halfH = VRSettings.screenHeightMm / 2
        let up = seen((halfH - lensYOffsetMm) / screenToLensMm)
        let down = seen((-halfH - lensYOffsetMm) / screenToLensMm)
        let outer = seen((halfW - ipdMm / 2) / screenToLensMm)
        let inner = seen((ipdMm / 2) / screenToLensMm)
        return [SIMD4(-outer, inner, up, down), SIMD4(-inner, outer, up, down)]
    }
}

struct SettingSlider: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    let step: Float
    let format: String

    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: format, value)).monospacedDigit()
            }
            Slider(value: $value, in: range, step: step)
        }
    }
}

class LobbyViewModel: ObservableObject {
    @Published var version: String = ""
    @Published var hostName: String = ""
    @Published var ipAddr: String = ""
    
    @Published var isDontTrackOrientation: Bool = true
    @Published var isDontTrackPosition: Bool = true
    
    func loadSettings() {
        isDontTrackOrientation = UserDefaults.standard.bool(forKey: "isDontTrackOrientation")
        isDontTrackPosition = UserDefaults.standard.bool(forKey: "isDontTrackPosition")
    }
    
    func saveSettings() {
        UserDefaults.standard.setValue(isDontTrackOrientation, forKey: "isDontTrackOrientation")
        UserDefaults.standard.setValue(isDontTrackPosition, forKey: "isDontTrackPosition")
    }
}

/// The phone's IPv4 addresses, for adding it by hand in the ALVR dashboard (iOS blocks
/// ALVR's mDNS discovery without the multicast entitlement). Over USB, Personal Hotspot
/// puts the phone on a `bridge` interface, usually 172.20.10.1.
struct PhoneAddress: Identifiable, Equatable {
    let name: String
    let address: String
    var id: String { name + address }
    var label: String {
        if name.hasPrefix("bridge") { return "USB / Personal Hotspot" }
        if name == "en0" { return "Wi-Fi" }
        return name
    }

    static func current() -> [PhoneAddress] {
        var list: [PhoneAddress] = []
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return [] }
        defer { freeifaddrs(ifaddr) }
        for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let flags = Int32(ptr.pointee.ifa_flags)
            guard flags & (IFF_UP | IFF_RUNNING) == (IFF_UP | IFF_RUNNING), flags & IFF_LOOPBACK == 0,
                  let sa = ptr.pointee.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET) else { continue }
            let name = String(cString: ptr.pointee.ifa_name)
            // Cellular and VPN tunnels can't be reached from the laptop.
            if name.hasPrefix("pdp_ip") || name.hasPrefix("utun") || name.hasPrefix("ipsec") { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 else { continue }
            list.append(PhoneAddress(name: name, address: String(cString: host)))
        }
        // USB hotspot first: it's the one to use when it's there.
        return list.sorted { ($0.name.hasPrefix("bridge") ? 0 : 1) < ($1.name.hasPrefix("bridge") ? 0 : 1) }
    }
}

struct ListItem: View {
    let title: String
    let content: String
    
    var body: some View {
        HStack {
            Text(title)
                //.bold()
            Spacer()
            Text(content)
        }
    }
}

struct LobbyView: View {
    @State var isPresentedLobby: Binding<Bool>
    
    @ObservedObject private var viewModel = LobbyViewModel()
    @ObservedObject private var eventHandler = EventHandler.shared
    @State private var vr = VRSettings.current
    @State private var addresses: [PhoneAddress] = []
    @State private var sceneChoice = UserDefaults.standard.integer(forKey: "vrScene")
    static let sceneChoices: [(Int, String)] = [(0, "Sword game (neon grid)"), (1, "Forest"), (2, "Space"), (3, "Moon (Apollo 17)"),
                                                (4, "Volcano (Kīlauea)"), (6, "Tightrope over the city"), (7, "Mars (Jezero crater)"),
                                                (8, "Blue Grotto (cave waterfall)"), (9, "Valley of Desolation"), (10, "Night sky over the telescopes"), (11, "Apollo 11 cockpit (Smithsonian scan)")]

    var body: some View {
        TabView {
            mainList
                .tabItem { Label("Main", systemImage: "play.circle") }
            ExperimentalView(vr: $vr, startTestMode: startTestMode)
                .tabItem { Label("Experimental", systemImage: "flask") }
        }
    }

    private func startTestMode() {
        UIApplication.shared.isIdleTimerDisabled = true
        vr.save()
        Renderer.shared?.saberMode = false
        Renderer.shared?.testMode = true
        EventHandler.shared.setWorldTrackingParams(isTrackOrientation: true, isTrackPosition: true)
        isPresentedLobby.wrappedValue = false
        isPresentedLobby.update()
    }

    private var mainList: some View {
        List {
            Section {
                Button("Start") {
                    // Prevent locking screen
                    UIApplication.shared.isIdleTimerDisabled = true

                    isPresentedLobby.wrappedValue = false
                    isPresentedLobby.update()

                    viewModel.saveSettings()
                    vr.save()
                    Renderer.shared?.testMode = false
                    Renderer.shared?.saberMode = false
                    EventHandler.shared.setWorldTrackingParams(isTrackOrientation: !viewModel.isDontTrackOrientation, isTrackPosition: !viewModel.isDontTrackPosition)
                    EventHandler.shared.start()
                }

                Text("Connects to ALVR v21.0.0-dev14 on the laptop (the same server as the Pixel). Put the headset on facing forward; tap to recenter, hold 1 s to come back here.")
                    .fontWeight(.light)

                Button("Test mode (no server)") { startTestMode() }

                Text("A test room through the lens pass, tracked by ARKit. Tap to recenter; hold 1 s to come back here.")
                    .fontWeight(.light)

                Picker("Scene", selection: $sceneChoice) {
                    ForEach(LobbyView.sceneChoices, id: \.0) { Text($0.1).tag($0.0) }
                }
                Button("Start scene (no SteamVR)") {
                    UIApplication.shared.isIdleTimerDisabled = true
                    vr.save()
                    HandReceiver.shared.start()
                    Renderer.shared?.saberGame.reset()
                    Renderer.shared?.saberGame.setScene(sceneChoice)
                    Renderer.shared?.saberMode = true
                    Renderer.shared?.testMode = true
                    EventHandler.shared.setWorldTrackingParams(isTrackOrientation: true, isTrackPosition: true)
                    isPresentedLobby.wrappedValue = false
                    isPresentedLobby.update()
                }

                Text("The phone runs the sword game itself. On the laptop: python -m myphonevision_bridge --no-hmd --phone 172.20.10.1. Blades line up with where you look at the start. In the headset: point a controller where you're looking and triple-click A to line that blade up again (or Realign on the laptop's tuner page). Tap to line up everything; hold the screen 1 s to come back here.")
                    .fontWeight(.light)
            }

            Section("Credits") {
                Text("Forest, Blue Grotto, Valley of Desolation: Poly Haven (CC0). Space: NASA/Goddard Space Flight Center Scientific Visualization Studio; Gaia DR2: ESA/Gaia/DPAC. Moon: NASA, Apollo 17. Mars: NASA/JPL-Caltech/ASU/MSSS, layout by Peter Wieden. Volcano: USGS photo by M. Patrick. Night sky: CTIO/NOIRLab/NSF/AURA/T. Slovinský (CC BY 4.0). Jumpscare creature: \"3D Horror Game Monster\" by HorrorGameMaker.com (CC0). Apollo 11 Command Module interior: Smithsonian National Air and Space Museum (CC0).")
                    .font(.footnote)
            }

            Section("Lenses") {
                SettingSlider(title: "k1", value: $vr.k1, range: 0...1, step: 0.01, format: "%.2f")
                SettingSlider(title: "k2", value: $vr.k2, range: 0...1, step: 0.01, format: "%.2f")
                SettingSlider(title: "Screen to lens (mm)", value: $vr.screenToLensMm, range: 20...70, step: 0.5, format: "%.1f")
                SettingSlider(title: "FOV limit per side (°)", value: $vr.fovLimitDeg, range: 30...70, step: 1, format: "%.0f")
                SettingSlider(title: "IPD (mm)", value: $vr.ipdMm, range: 54...74, step: 0.5, format: "%.1f")
                SettingSlider(title: "Lens height offset (mm)", value: $vr.lensYOffsetMm, range: -10...10, step: 0.5, format: "%.1f")
                Button("Reset to defaults") { vr = VRSettings() }
            }

            Section("Head") {
                SettingSlider(title: "Eye height (m)", value: $vr.eyeHeightM, range: 1.0...2.0, step: 0.05, format: "%.2f")
                Toggle("Reprojection", isOn: Binding(get: { vr.reprojection > 0.5 }, set: { vr.reprojection = $0 ? 1 : 0 }))
                Toggle("Head prediction (off: current pose)", isOn: Binding(get: { vr.prediction > 0.5 }, set: { vr.prediction = $0 ? 1 : 0 }))
                Toggle("120 Hz display (off: 60 Hz, cooler)", isOn: Binding(get: { vr.highRefresh > 0.5 }, set: { vr.highRefresh = $0 ? 1 : 0 }))
                Toggle("Hand tracking (camera)", isOn: Binding(get: { vr.handTracking > 0.5 }, set: { vr.handTracking = $0 ? 1 : 0 }))
                SettingSlider(title: "Test mode: simulated latency (ms)", value: $vr.latencyMs, range: 0...200, step: 10, format: "%.0f")
            }

            Section("AR passthrough") {
                Toggle("Camera behind the image", isOn: Binding(get: { vr.passthrough > 0.5 }, set: { vr.passthrough = $0 ? 1 : 0 }))
                Picker("Depth", selection: Binding(get: { Int(vr.lidarDepth) }, set: { vr.lidarDepth = Float($0) })) {
                    Text("Fixed 1.5 m").tag(0)
                    Text("LiDAR average").tag(1)
                    Text("LiDAR stereo").tag(2)
                }
                Picker("In front of virtual", selection: Binding(get: { Int(vr.occlusion) }, set: { vr.occlusion = Float($0) })) {
                    Text("Nothing").tag(0)
                    Text("People & hands").tag(1)
                    Text("LiDAR (fuzzy)").tag(2)
                }
                SettingSlider(title: "Stream: hands closer than (m) cut through", value: $vr.handDistanceM, range: 0.3...1.5, step: 0.05, format: "%.2f")
                Picker("See-through color (stream)", selection: Binding(get: { Int(vr.keyMode) }, set: { vr.keyMode = Float($0) })) {
                    Text("None").tag(0)
                    Text("Black").tag(1)
                    Text("Magenta").tag(2)
                }
                SettingSlider(title: "Key tolerance", value: $vr.keyTolerance, range: 0...0.3, step: 0.01, format: "%.2f")
                Text("Test mode shows a floating panel and two balls over the camera. With the stream, pixels in the see-through color show the room (issue #5).")
                    .fontWeight(.light)
            }
            
            Section {
                ListItem(title: "Hostname", content: "\(eventHandler.hostname)")
                ForEach(addresses) { a in
                    ListItem(title: a.label, content: a.address)
                }
                if addresses.isEmpty {
                    Text("No network. Plug in USB with Personal Hotspot on, or join Wi-Fi.").fontWeight(.light)
                }
            } header: {
                Text("Add this phone in the ALVR dashboard")
            } footer: {
                Text("ALVR dashboard → Add device manually: the hostname and one IP. Over USB, use the USB / Personal Hotspot IP (Settings → Personal Hotspot → Allow Others to Join; Wi-Fi off on both ends).")
            }
            
            Section("Tracking") {
                Toggle("Orientation", isOn: !$viewModel.isDontTrackOrientation)
                Toggle("Position", isOn: !$viewModel.isDontTrackPosition)
            }
        }
        .onAppear {
            viewModel.loadSettings()
            addresses = PhoneAddress.current()
        }
        // Interfaces come and go (USB cable, hotspot, Wi-Fi), so keep the list fresh.
        .onReceive(Timer.publish(every: 2, on: .main, in: .common).autoconnect()) { _ in
            let now = PhoneAddress.current()
            if now != addresses { addresses = now }
        }
    }
}

/// Things still being tried out, in Portuguese. Changes apply and are saved at once.
struct ExperimentalView: View {
    @Binding var vr: VRSettings
    let startTestMode: () -> Void

    @State private var hands = HandTracker.shared.stats()
    @State private var controllers = ControllerTracker.shared.status()
    @State private var preview: CGImage?
    private let refresh = Timer.publish(every: 0.25, on: .main, in: .common).autoconnect()

    private var saved: Binding<VRSettings> {
        Binding(get: { vr }, set: { vr = $0; $0.save() })
    }

    private func toggle(_ title: String, _ path: WritableKeyPath<VRSettings, Float>) -> some View {
        Toggle(title, isOn: Binding(get: { vr[keyPath: path] > 0.5 },
                                    set: { saved.wrappedValue[keyPath: path] = $0 ? 1 : 0 }))
    }

    private func slider(_ title: String, _ path: WritableKeyPath<VRSettings, Float>,
                        _ range: ClosedRange<Float>, _ step: Float, _ format: String) -> some View {
        SettingSlider(title: title,
                      value: Binding(get: { vr[keyPath: path] }, set: { saved.wrappedValue[keyPath: path] = $0 }),
                      range: range, step: step, format: format)
    }

    private func meters(_ d: Float?) -> String {
        guard let d else { return "não vista" }
        return String(format: "%.2f m", d)
    }

    var body: some View {
        List {
            testSection
            handsSection
            controllerSection
            oneControllerSection
            debugSection
            cameraSection
        }
        .onAppear {
            ControllerTracker.shared.start()
            ControllerTracker.shared.previewing = true
        }
        .onDisappear { ControllerTracker.shared.previewing = false }
        .onReceive(refresh) { _ in update() }
    }

    private var testSection: some View {
            Section("Testar") {
                Button("Abrir o modo de teste") { startTestMode() }
                toggle("Mostrar mãos e controles no modo de teste", \.showHands)
                Text("Toque na tela para recentralizar; segure 1 s para voltar aqui.").fontWeight(.light)
            }
    }

    private var handsSection: some View {
            Section("Mãos") {
                toggle("Rastrear mãos pela câmera", \.handTracking)
                slider("Previsão (ms)", \.handPredictionMs, 0...150, 5, "%.0f")
                slider("Estabilidade", \.handSmoothing, 0...1, 0.05, "%.2f")
                slider("Calibrar distância", \.handScale, 0.7...1.4, 0.02, "%.2f")
                ListItem(title: "Análises por segundo", content: "\(hands.fps)  (\(Int(hands.processMs)) ms cada)")
                ListItem(title: "Mão esquerda", content: "\(meters(hands.distance[0]))  \(hands.found[0])/s")
                ListItem(title: "Mão direita", content: "\(meters(hands.distance[1]))  \(hands.found[1])/s")
                Text("Mais previsão: a mão atrasa menos, mas passa do ponto. Mais estabilidade: treme menos, mas responde mais devagar.")
                    .fontWeight(.light)
            }
    }

    private var controllerSection: some View {
            Section("Rastreador de controle") {
                toggle("Usar controles como controles de VR", \.ctrlTracker)
                Picker("Como achar a posição", selection: Binding(get: { Int(vr.ctrlMethod) },
                                                                 set: { saved.wrappedValue.ctrlMethod = Float($0) })) {
                    ForEach(ControllerTracker.methods.indices, id: \.self) { Text(ControllerTracker.methods[$0]).tag($0) }
                }
                ListItem(title: "Controles pareados", content: "\(controllers.connected)")
                ListItem(title: "Posição esquerda vem de", content: controllers.source[0])
                ListItem(title: "Posição direita vem de", content: controllers.source[1])
                Button("Trocar esquerda e direita") { ControllerTracker.shared.swapSides() }
                Picker("Se houver só um controle", selection: Binding(get: { Int(vr.ctrlMode) },
                                                                      set: { saved.wrappedValue.ctrlMode = Float($0) })) {
                    Text("As duas mãos").tag(0)
                    Text("Só a esquerda").tag(1)
                    Text("Só a direita").tag(2)
                }
                Text("Controle 1 (o primeiro a conectar, luz azul) é a mão esquerda: analógico esquerdo, L1, L2, seta para baixo = X, seta para cima = Y, Share = menu. Controle 2 (luz vermelha) é a direita: analógico direito, R1, R2, ✕ = A, ○ = B, Options = sistema. Parear: Ajustes → Bluetooth, segurando Share + PS.")
                    .fontWeight(.light)
            }
    }

    private var oneControllerSection: some View {
            Section("Um controle para as duas mãos") {
                ListItem(title: "Touchpad, cada metade", content: "girar o controle daquele lado")
                ListItem(title: "L3 + R3 juntos", content: "modo de mover (luz verde)")
                ListItem(title: "No modo de mover", content: "cada metade move o seu lado")
                ListItem(title: "Segurando L3 + metade direita", content: "esquerdo sobe/desce")
                ListItem(title: "Segurando R3 + metade esquerda", content: "direito sobe/desce")
                ListItem(title: "Clique no touchpad", content: "no modo de mover: zerar; fora: apontar")
                ListItem(title: "L3 + ✕", content: "liga/desliga o giroscópio do direito")
                ListItem(title: "R3 + seta baixo", content: "liga/desliga o giroscópio do esquerdo")
            }
    }

    private var debugSection: some View {
            Section("Calibração (a metade que você não segura)") {
                ListItem(title: "✕  /  seta baixo", content: "apontar para onde olha")
                ListItem(title: "○  /  seta direita", content: "zerar posição")
                ListItem(title: "△  /  seta cima", content: "calibrar giroscópio (2 s parado)")
                ListItem(title: "□  /  seta esquerda", content: "trocar o método")
                ListItem(title: "Touchpad, 1 dedo", content: "girar o controle")
                ListItem(title: "Touchpad, 2 dedos de lado", content: "torcer o controle")
                ListItem(title: "Clique no touchpad", content: "apontar para onde olha")
                ListItem(title: "analógico livre", content: "mover para os lados e cima/baixo")
                ListItem(title: "com o analógico clicado", content: "mover para frente/trás")
                ListItem(title: "R2 / L2", content: "trocar os controles de lado")
                ListItem(title: "Options / Share", content: "recentralizar a cabeça")
                Text("Na frente do / vale o controle 1, depois o controle 2. No modo de teste, os pontinhos acima de cada controle mostram o método: 1 automático, 2 mão, 3 luz, 4 giroscópio.")
                    .fontWeight(.light)
                Button("Calibrar giroscópios (deixe parados)") { ControllerTracker.shared.calibrateAll() }
                Button("Zerar posições") {
                    ControllerTracker.shared.resetOffset(0)
                    ControllerTracker.shared.resetOffset(1)
                }
                Button("Recentralizar rotação (aponte para a frente)") {
                    ControllerTracker.shared.recenter(toForward: false)
                }
                toggle("Nivelar com o acelerômetro", \.ctrlLevel)
                toggle("Inverter cima/baixo", \.ctrlFlipX)
                toggle("Inverter esquerda/direita", \.ctrlFlipY)
                toggle("Inverter a torção", \.ctrlFlipZ)
            }
    }

    private var cameraSection: some View {
            Section("O que a câmera vê") {
                ListItem(title: "Luz esquerda", content: controllers.light[0] ? "vista" : "não vista")
                ListItem(title: "Luz direita", content: controllers.light[1] ? "vista" : "não vista")
                slider("Exigência de cor da luz", \.lightThreshold, 25...90, 5, "%.0f")
                if let preview {
                    Image(decorative: preview, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxHeight: 220)
                }
                Text("Pontos azuis e laranja são as mãos. Áreas pintadas de azul ou vermelho são o que conta como luz do controle: se o fundo pintar, aumente a exigência.")
                    .fontWeight(.light)
            }
    }

    private func update() {
        hands = HandTracker.shared.stats()
        controllers = ControllerTracker.shared.status()
        preview = ControllerTracker.shared.preview()
        // The controllers' buttons change the method; pick it up.
        vr.ctrlMethod = VRSettings.current.ctrlMethod
    }
}
