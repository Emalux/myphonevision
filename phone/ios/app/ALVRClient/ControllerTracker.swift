//
//  ControllerTracker.swift
//  ALVRClient
//
//  Experimental: a game controller paired to the phone (DualShock 4) becomes a VR
//  controller. Rotation comes from its gyro, buttons from the controller, and
//  position from the camera, which looks for a colored ball of known size stuck
//  to it (its distance comes from how big the ball looks).
//

import ARKit
import GameController

final class ControllerTracker {
    static let shared = ControllerTracker()

    static let colors: [(name: String, rgb: SIMD3<Float>)] = [
        ("Verde", SIMD3(40, 220, 70)), ("Rosa", SIMD3(255, 40, 150)), ("Azul", SIMD3(30, 100, 255)),
        ("Laranja", SIMD3(255, 120, 20)), ("Amarelo", SIMD3(240, 225, 30)),
    ]

    /// A virtual controller to send: side 0 left, 1 right.
    struct State {
        let side: Int
        let position: SIMD3<Float>
        let rotation: simd_quatf
        let ballSeen: Bool
        let motion: AlvrDeviceMotion
    }

    struct Button {
        let path: UInt64
        let value: AlvrButtonValue
    }

    struct Status {
        var connected: Int
        var distance: [Float?]          // to each side's ball
    }

    /// One paired controller: its rotation and the latest state of its buttons.
    private final class Pad {
        let controller: GCController
        var rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)   // controller -> world
        var rate = SIMD3<Float>(repeating: 0)                  // rad/s, controller axes
        var motionTime = 0.0
        var values: [String: Float] = [:]                      // input name -> value
        init(_ controller: GCController) { self.controller = controller }
    }

    private struct Ball {
        var filter = OneEuro3()
        var time = -100.0
        var depth: Float = 0
    }

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "Controller tracking", qos: .userInitiated)
    private let inputQueue = DispatchQueue(label: "Controller input", qos: .userInteractive)
    private var started = false
    private var pads: [Pad] = []
    private var balls = [Ball(), Ball()]            // left, right
    private var head = matrix_identity_float4x4
    private var busy = false
    private var lastSubmit = 0.0
    private var captureSide: Int?
    private var previewImage: CGImage?
    private var sent: [String: (value: Float, scalar: Bool)] = [:]   // button path -> last value sent

    /// Set while the Experimental tab is open: the camera is then searched and a
    /// picture of what matches is kept, even with the tracker off.
    var previewing = false

    // ---- Controllers ----------------------------------------------------------

    /// Call on the main thread; safe to call again.
    func start() {
        if started { return }
        started = true
        let center = NotificationCenter.default
        center.addObserver(forName: .GCControllerDidConnect, object: nil, queue: .main) { [weak self] _ in self?.refresh() }
        center.addObserver(forName: .GCControllerDidDisconnect, object: nil, queue: .main) { [weak self] _ in self?.refresh() }
        refresh()
    }

    private func refresh() {
        let found = GCController.controllers().filter { $0.extendedGamepad != nil }
        lock.lock()
        let old = pads
        pads = found.map { controller in old.first { $0.controller === controller } ?? Pad(controller) }
        let current = pads
        lock.unlock()
        for pad in current { attach(pad) }
    }

    private func attach(_ pad: Pad) {
        let controller = pad.controller
        controller.handlerQueue = inputQueue
        controller.extendedGamepad?.valueChangedHandler = { [weak self] gamepad, _ in
            self?.read(gamepad, into: pad)
        }
        if let dualShock = controller.extendedGamepad as? GCDualShockGamepad {
            dualShock.touchpadButton.pressedChangedHandler = { [weak self] _, _, pressed in
                if pressed { self?.recenter(toForward: false) }
            }
        }
        if let motion = controller.motion {
            if motion.sensorsRequireManualActivation { motion.sensorsActive = true }
            motion.valueChangedHandler = { [weak self] motion in
                self?.integrate(motion, into: pad)
            }
        }
    }

    private func read(_ g: GCExtendedGamepad, into pad: Pad) {
        var v: [String: Float] = [:]
        v["lx"] = g.leftThumbstick.xAxis.value
        v["ly"] = g.leftThumbstick.yAxis.value
        v["rx"] = g.rightThumbstick.xAxis.value
        v["ry"] = g.rightThumbstick.yAxis.value
        v["l3"] = g.leftThumbstickButton?.isPressed == true ? 1 : 0
        v["r3"] = g.rightThumbstickButton?.isPressed == true ? 1 : 0
        v["l1"] = g.leftShoulder.value
        v["r1"] = g.rightShoulder.value
        v["l2"] = g.leftTrigger.value
        v["r2"] = g.rightTrigger.value
        v["cross"] = g.buttonA.isPressed ? 1 : 0
        v["circle"] = g.buttonB.isPressed ? 1 : 0
        v["up"] = g.dpad.up.isPressed ? 1 : 0
        v["down"] = g.dpad.down.isPressed ? 1 : 0
        v["share"] = g.buttonOptions?.isPressed == true ? 1 : 0
        v["options"] = g.buttonMenu.isPressed ? 1 : 0
        lock.lock()
        pad.values = v
        lock.unlock()
    }

    /// Turn with the gyro; let the accelerometer slowly correct the tilt. The axis
    /// swap is the one SDL uses for these sensors on Apple systems.
    private func integrate(_ motion: GCMotion, into pad: Pad) {
        let now = CACurrentMediaTime()
        let r = motion.rotationRate
        let rate = SIMD3<Float>(Float(r.x), Float(r.z), Float(-r.y))
        let a = motion.acceleration
        let up = SIMD3<Float>(Float(-a.x), Float(-a.y), Float(-a.z))
        let level = VRSettings.current.ctrlLevel > 0.5
        lock.lock()
        defer { lock.unlock() }
        let dt = Float(min(max(now - pad.motionTime, 0), 0.05))
        pad.motionTime = now
        pad.rate = rate
        let speed = simd_length(rate)
        if speed > 1e-4 {
            pad.rotation = pad.rotation * simd_quatf(angle: speed * dt, axis: rate / speed)
        }
        let g = simd_length(up)
        if level && g > 0.85 && g < 1.15 {              // only when not being swung
            let measured = pad.rotation.act(up / g)
            let axis = simd_cross(measured, SIMD3<Float>(0, 1, 0))
            let s = simd_length(axis)
            if s > 1e-4 {
                let angle = atan2(s, measured.y) * min(dt, 1)
                pad.rotation = simd_quatf(angle: angle, axis: axis / s) * pad.rotation
            }
        }
        pad.rotation = simd_normalize(pad.rotation)
    }

    private static func yaw(_ forward: SIMD3<Float>) -> Float {
        return atan2(-forward.x, -forward.z)
    }

    private func headYaw() -> Float {
        return ControllerTracker.yaw(-SIMD3(head.columns.2.x, head.columns.2.y, head.columns.2.z))
    }

    /// Point every controller where the user is looking (or straight ahead, right
    /// after the head was recentered). The gyro drifts in this direction, so this
    /// is needed now and then.
    func recenter(toForward: Bool) {
        lock.lock()
        defer { lock.unlock() }
        let target = toForward ? 0 : headYaw()
        for pad in pads {
            let current = ControllerTracker.yaw(pad.rotation.act(SIMD3(0, 0, -1)))
            pad.rotation = simd_normalize(simd_quatf(angle: target - current, axis: SIMD3(0, 1, 0)) * pad.rotation)
        }
    }

    // ---- What is sent ---------------------------------------------------------

    /// Which pad drives each side (left, right). Two controllers: the first is the
    /// right hand. One: as chosen in the Experimental tab.
    private func assignment(_ mode: Int) -> [Pad?] {
        if pads.count >= 2 { return [pads[1], pads[0]] }
        guard let pad = pads.first else { return [nil, nil] }
        switch mode {
        case 1: return [pad, nil]
        case 2: return [pad, pad]
        default: return [nil, pad]
        }
    }

    private static let devices: [UInt64] = [alvr_path_string_to_id("/user/hand/left"),
                                            alvr_path_string_to_id("/user/hand/right")]

    /// The controllers to show and send now; empty when the tracker is off.
    func states() -> [State] {
        let settings = VRSettings.current
        guard settings.ctrlTracker > 0.5 else { return [] }
        let mode = Int(settings.ctrlMode)
        let now = CACurrentMediaTime()
        lock.lock()
        defer { lock.unlock() }
        let sides = assignment(mode)
        let split = pads.count == 1 && mode == 2
        let headPosition = SIMD3(head.columns.3.x, head.columns.3.y, head.columns.3.z)
        let turn = simd_quatf(angle: headYaw(), axis: SIMD3(0, 1, 0))
        var out: [State] = []
        for side in 0..<2 {
            guard let pad = sides[side] else { continue }
            let sign: Float = side == 0 ? -1 : 1
            // Split: one physical controller and one ball, the hands either side of it.
            let ball = split ? balls[1] : balls[side]
            let age = now - ball.time
            let seen = age < 0.15
            var position: SIMD3<Float>
            var velocity = SIMD3<Float>(repeating: 0)
            if age < 1.5 {
                position = ball.filter.value
                if seen {
                    velocity = ball.filter.velocity
                    if settings.handPredictionMs > 0 {
                        let ahead = min(max(age + Double(settings.handPredictionMs) / 1000, 0), 0.15)
                        position += ball.filter.displacement(ahead: Float(ahead))
                    }
                }
                if split { position += turn.act(SIMD3(sign * 0.08, 0, 0)) }
            } else {
                // No ball: rest in front of the body.
                position = headPosition + turn.act(SIMD3(sign * (split ? 0.1 : 0.2), -0.3, -0.35))
            }
            let q = pad.rotation
            let w = q.act(pad.rate)
            let motion = AlvrDeviceMotion(
                device_id: ControllerTracker.devices[side],
                pose: AlvrPose(orientation: AlvrQuat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real),
                               position: (position.x, position.y, position.z)),
                linear_velocity: (velocity.x, velocity.y, velocity.z),
                angular_velocity: (w.x, w.y, w.z))
            out.append(State(side: side, position: position, rotation: q, ballSeen: seen, motion: motion))
        }
        return out
    }

    /// AlvrButtonValue is a C tagged union: a 32-bit tag (0 binary, 1 scalar) and
    /// 4 bytes of value. Built from its bytes so it doesn't depend on the names
    /// the header generator gives the fields.
    private static func buttonValue(_ value: Float, scalar: Bool) -> AlvrButtonValue {
        var raw: (UInt32, UInt32) = scalar ? (1, value.bitPattern) : (0, value > 0.5 ? 1 : 0)
        return withUnsafeBytes(of: &raw) { $0.load(as: AlvrButtonValue.self) }
    }

    /// The inputs of one virtual controller, from a pad's buttons. Split: only the
    /// pad's own half.
    private static func inputs(_ v: [String: Float], side: Int, split: Bool) -> [String: (value: Float, scalar: Bool)] {
        func value(_ name: String) -> Float { v[name] ?? 0 }
        // The whole controller drives one hand, or its own half when split.
        func pick(_ left: String, _ right: String) -> Float {
            if split { return value(side == 0 ? left : right) }
            return abs(value(left)) > abs(value(right)) ? value(left) : value(right)
        }
        let hand = side == 0 ? "/user/hand/left/input/" : "/user/hand/right/input/"
        var out: [String: (value: Float, scalar: Bool)] = [:]
        func binary(_ path: String, _ x: Float) { out[hand + path] = (x > 0.5 ? 1 : 0, false) }
        func scalar(_ path: String, _ x: Float) { out[hand + path] = ((x * 100).rounded() / 100, true) }

        let trigger = pick("l2", "r2")
        let x = pick("lx", "rx"), y = pick("ly", "ry")
        let click = pick("l3", "r3")
        scalar("trigger/value", trigger)
        binary("trigger/touch", trigger > 0.02 ? 1 : 0)
        scalar("squeeze/value", pick("l1", "r1"))
        scalar("thumbstick/x", x)
        scalar("thumbstick/y", y)
        binary("thumbstick/click", click)
        binary("thumbstick/touch", abs(x) + abs(y) > 0.2 ? 1 : click)
        let low = split && side == 0 ? value("down") : value("cross")
        let high = split && side == 0 ? value("up") : value("circle")
        if side == 0 {
            binary("x/click", low)
            binary("x/touch", low)
            binary("y/click", high)
            binary("y/touch", high)
            binary("menu/click", split ? value("share") : max(value("share"), value("options")))
        } else {
            binary("a/click", low)
            binary("a/touch", low)
            binary("b/click", high)
            binary("b/touch", high)
            binary("system/click", split ? value("options") : max(value("share"), value("options")))
        }
        return out
    }

    /// The buttons that changed since the last call. Turning the tracker off or
    /// losing the controller releases whatever was held.
    func changedButtons() -> [Button] {
        let settings = VRSettings.current
        let mode = Int(settings.ctrlMode)
        var wanted: [String: (value: Float, scalar: Bool)] = [:]
        lock.lock()
        if settings.ctrlTracker > 0.5 {
            let sides = assignment(mode)
            let split = pads.count == 1 && mode == 2
            for side in 0..<2 {
                guard let pad = sides[side] else { continue }
                wanted.merge(ControllerTracker.inputs(pad.values, side: side, split: split)) { _, new in new }
            }
        }
        lock.unlock()

        var out: [Button] = []
        func send(_ path: String, _ value: Float, _ scalar: Bool) {
            out.append(Button(path: alvr_path_string_to_id(path),
                              value: ControllerTracker.buttonValue(value, scalar: scalar)))
        }
        for (path, button) in wanted where (sent[path]?.value ?? 0) != button.value {
            sent[path] = button
            send(path, button.value, button.scalar)
        }
        for (path, old) in sent where wanted[path] == nil {
            if old.value != 0 { send(path, 0, old.scalar) }
            sent[path] = nil
        }
        return out
    }

    // ---- The ball -------------------------------------------------------------

    func status() -> Status {
        let now = CACurrentMediaTime()
        lock.lock()
        defer { lock.unlock() }
        return Status(connected: pads.count, distance: balls.map { now - $0.time < 0.3 ? $0.depth : nil })
    }

    func preview() -> CGImage? {
        lock.lock()
        defer { lock.unlock() }
        return previewImage
    }

    /// Take the next frame's center color as this side's ball color.
    func captureColor(side: Int) {
        lock.lock()
        captureSide = side
        lock.unlock()
    }

    /// Search a camera frame for the balls (~30 times a second, skipping while busy).
    func submit(image: CVPixelBuffer, capturedAt: Double, intrinsics: simd_float3x3,
                cameraToWorld: simd_float4x4, head: simd_float4x4) {
        let now = CACurrentMediaTime()
        let enabled = VRSettings.current.ctrlTracker > 0.5
        lock.lock()
        self.head = head
        if !(previewing || enabled) || busy || now - lastSubmit < 0.030 { lock.unlock(); return }
        busy = true
        lastSubmit = now
        lock.unlock()
        queue.async { [self] in
            process(image: image, capturedAt: capturedAt, intrinsics: intrinsics, cameraToWorld: cameraToWorld)
            lock.lock()
            busy = false
            lock.unlock()
        }
    }

    /// Cb and Cr (full range) of an RGB color.
    private static func chroma(_ rgb: SIMD3<Float>) -> SIMD2<Float> {
        let cb: Float = 128 - 0.168736 * rgb.x - 0.331264 * rgb.y + 0.5 * rgb.z
        let cr: Float = 128 + 0.5 * rgb.x - 0.418688 * rgb.y - 0.081312 * rgb.z
        return SIMD2(cb, cr)
    }

    private static func target(_ s: VRSettings, side: Int) -> SIMD2<Float> {
        let index = Int(side == 0 ? s.ballColorL : s.ballColorR)
        if index >= 0 && index < colors.count { return chroma(colors[index].rgb) }
        return side == 0 ? SIMD2(s.ballCbL, s.ballCrL) : SIMD2(s.ballCbR, s.ballCrR)
    }

    private func process(image: CVPixelBuffer, capturedAt: Double, intrinsics: simd_float3x3, cameraToWorld: simd_float4x4) {
        guard CVPixelBufferGetPlaneCount(image) >= 2 else { return }
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let lumaBase = CVPixelBufferGetBaseAddressOfPlane(image, 0),
              let chromaBase = CVPixelBufferGetBaseAddressOfPlane(image, 1) else { return }
        let luma = lumaBase.assumingMemoryBound(to: UInt8.self)
        let cbcr = chromaBase.assumingMemoryBound(to: UInt8.self)
        let lumaRow = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let chromaRow = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
        let chromaW = CVPixelBufferGetWidthOfPlane(image, 1)
        let chromaH = CVPixelBufferGetHeightOfPlane(image, 1)

        // A color capture: the average of a small square in the middle.
        lock.lock()
        let capture = captureSide
        captureSide = nil
        let padCount = pads.count
        lock.unlock()
        if let side = capture {
            var sum = SIMD2<Float>(0, 0)
            var count: Float = 0
            for y in (chromaH / 2 - 6)...(chromaH / 2 + 6) {
                for x in (chromaW / 2 - 6)...(chromaW / 2 + 6) {
                    sum += SIMD2(Float(cbcr[y * chromaRow + x * 2]), Float(cbcr[y * chromaRow + x * 2 + 1]))
                    count += 1
                }
            }
            let color = sum / count
            DispatchQueue.main.async {
                var s = VRSettings.current
                if side == 0 { s.ballColorL = -1; s.ballCbL = color.x; s.ballCrL = color.y }
                else { s.ballColorR = -1; s.ballCbR = color.x; s.ballCrR = color.y }
                s.save()
            }
        }

        // Every 2nd chroma sample: one cell per 4 x 4 image pixels.
        let settings = VRSettings.current
        let w = chromaW / 2, h = chromaH / 2
        let tolerance = settings.ballTolerance * settings.ballTolerance
        let left = ControllerTracker.target(settings, side: 0)
        let right = ControllerTracker.target(settings, side: 1)
        var mask = [UInt8](repeating: 0, count: w * h)     // bit 0 left color, bit 1 right
        for y in 0..<h {
            let cRow = cbcr + y * 2 * chromaRow
            let yRow = luma + y * 4 * lumaRow
            for x in 0..<w {
                let brightness = yRow[x * 4]
                if brightness < 40 || brightness > 250 { continue }
                let cb = Float(cRow[x * 4]), cr = Float(cRow[x * 4 + 1])
                var bits: UInt8 = 0
                let lb = cb - left.x, lr = cr - left.y
                if lb * lb + lr * lr < tolerance { bits |= 1 }
                let rb = cb - right.x, rr = cr - right.y
                if rb * rb + rr * rr < tolerance { bits |= 2 }
                mask[y * w + x] = bits
            }
        }

        if previewing { makePreview(mask: mask, w: w, h: h, luma: luma, lumaRow: lumaRow) }

        let mode = Int(settings.ctrlMode)
        for side in 0..<2 {
            // One controller only needs its hand's ball (split uses the right one).
            if padCount == 1 && side != (mode == 1 ? 0 : 1) { continue }
            guard let blob = ControllerTracker.largestRound(mask, w: w, h: h, bit: UInt8(1 << side)) else { continue }
            let pixel = blob.center * 4
            let diameter = 2 * (blob.area / Float.pi).squareRoot() * 4
            let fx = intrinsics.columns.0.x, fy = intrinsics.columns.1.y
            let depth = fx * settings.ballCm / 100 / diameter
            guard depth > 0.08, depth < 1.5 else { continue }
            let c = SIMD4<Float>((pixel.x - intrinsics.columns.2.x) / fx * depth,
                                 -(pixel.y - intrinsics.columns.2.y) / fy * depth, -depth, 1)
            let p = cameraToWorld * c
            let smoothing = min(max(settings.handSmoothing, 0), 1)
            lock.lock()
            balls[side].filter.update(SIMD3(p.x, p.y, p.z), at: capturedAt, minCutoff: 4 * pow(0.1, smoothing), beta: 8)
            balls[side].time = capturedAt
            balls[side].depth = depth
            lock.unlock()
        }
    }

    /// The largest connected patch of a color that is roughly as round as a ball.
    private static func largestRound(_ mask: [UInt8], w: Int, h: Int, bit: UInt8) -> (center: SIMD2<Float>, area: Float)? {
        var visited = [Bool](repeating: false, count: mask.count)
        var best: (center: SIMD2<Float>, area: Float)? = nil
        var stack: [Int] = []
        for start in 0..<mask.count {
            if mask[start] & bit == 0 || visited[start] { continue }
            visited[start] = true
            stack.append(start)
            var area = 0, sumX = 0, sumY = 0
            var minX = w, maxX = 0, minY = h, maxY = 0
            func visit(_ i: Int) {
                if mask[i] & bit != 0 && !visited[i] {
                    visited[i] = true
                    stack.append(i)
                }
            }
            while let i = stack.popLast() {
                let x = i % w, y = i / w
                area += 1
                sumX += x
                sumY += y
                minX = min(minX, x)
                maxX = max(maxX, x)
                minY = min(minY, y)
                maxY = max(maxY, y)
                if x > 0 { visit(i - 1) }
                if x < w - 1 { visit(i + 1) }
                if y > 0 { visit(i - w) }
                if y < h - 1 { visit(i + w) }
            }
            let bw = maxX - minX + 1, bh = maxY - minY + 1
            let round = area >= 12 && bw * 5 >= bh * 3 && bh * 5 >= bw * 3 && area * 100 >= bw * bh * 55
            if round && Float(area) > (best?.area ?? 0) {
                best = (SIMD2(Float(sumX) / Float(area) + 0.5, Float(sumY) / Float(area) + 0.5), Float(area))
            }
        }
        return best
    }

    /// A small grayscale picture with the matching pixels painted and a square in
    /// the middle where colors are captured.
    private func makePreview(mask: [UInt8], w: Int, h: Int, luma: UnsafeMutablePointer<UInt8>, lumaRow: Int) {
        let pw = w / 2, ph = h / 2
        var rgba = [UInt8](repeating: 255, count: pw * ph * 4)
        for y in 0..<ph {
            for x in 0..<pw {
                let gray = luma[y * 8 * lumaRow + x * 8]
                var color: (UInt8, UInt8, UInt8) = (gray, gray, gray)
                let bits = mask[y * 2 * w + x * 2]
                if bits & 2 != 0 { color = (30, 255, 60) }
                else if bits & 1 != 0 { color = (255, 30, 180) }
                let dx = abs(x - pw / 2), dy = abs(y - ph / 2)
                if max(dx, dy) == 4 { color = (255, 255, 255) }
                let i = (y * pw + x) * 4
                rgba[i] = color.0
                rgba[i + 1] = color.1
                rgba[i + 2] = color.2
            }
        }
        // The hand points Vision found: left blue, right orange.
        for (side, points) in HandTracker.shared.imagePoints().enumerated() {
            let color: (UInt8, UInt8, UInt8) = side == 0 ? (30, 200, 255) : (255, 140, 20)
            for point in points {
                let px = Int(point.x / 8), py = Int(point.y / 8)
                for y in (py - 1)...(py + 1) where y >= 0 && y < ph {
                    for x in (px - 1)...(px + 1) where x >= 0 && x < pw {
                        let i = (y * pw + x) * 4
                        rgba[i] = color.0
                        rgba[i + 1] = color.1
                        rgba[i + 2] = color.2
                    }
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: pw, height: ph, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: pw * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return }
        lock.lock()
        previewImage = image
        lock.unlock()
    }
}
