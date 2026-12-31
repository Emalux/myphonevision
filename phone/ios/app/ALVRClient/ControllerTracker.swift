//
//  ControllerTracker.swift
//  ALVRClient
//
//  Experimental: game controllers paired to the phone (DualShock 4) become VR
//  controllers. Controller 1 is the left hand and uses its left half; controller 2
//  is the right hand and uses its right half. The half that isn't held is for
//  calibration (see debugNames).
//
//  Rotation comes from the gyro. There is no positional sensor, so the position
//  is taken, depending on the method chosen, from
//    - the hand holding the controller, as seen by the camera (HandTracker);
//    - the controller's light bar, if it faces the camera;
//    - an arm model: the hand swings around an elbow as the controller turns.
//

import ARKit
import GameController

final class ControllerTracker {
    static let shared = ControllerTracker()

    static let methods = ["Automático", "Pela mão", "Pela luz", "Só giroscópio"]

    /// A virtual controller to send: side 0 left, 1 right.
    struct State {
        let side: Int
        let position: SIMD3<Float>
        let rotation: simd_quatf
        let cameraSeen: Bool
        let motion: AlvrDeviceMotion
    }

    struct Button {
        let path: UInt64
        let value: AlvrButtonValue
    }

    struct Status {
        var connected: Int
        var source: [String]            // where each side's position comes from
        var light: [Bool]               // each side's light bar seen
    }

    /// One paired controller: its rotation and the latest state of its buttons.
    private final class Pad {
        let controller: GCController
        var side: Int                                          // 0 left, 1 right
        var rotations = [simd_quatf](repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: 2)   // per hand, controller -> world
        var gyro = [false, false]                              // one controller: hands the gyro turns
        var clickUsed = [false, false]                         // left/right stick click taken by a combo
        var clickUntil = [0.0, 0.0]                            // a short click still to be sent
        var eaten: Set<String> = []                            // combo buttons, hidden until released
        var rate = SIMD3<Float>(repeating: 0)                  // rad/s, controller axes
        var bias = SIMD3<Float>(repeating: 0)                  // gyro reading when still
        var stillSince = 0.0
        var mean = SIMD3<Float>(repeating: 0)                  // recent gyro readings, to tell if still
        var touch = [SIMD2<Float>](repeating: .zero, count: 2) // fingers on the touchpad, zero: none
        var calibrateUntil = 0.0
        var motionTime = 0.0
        var values: [String: Float] = [:]                      // input name -> value
        var trims = [SIMD3<Float>](repeating: .zero, count: 2) // per hand: yaw, pitch, roll set on the touchpad
        var half = [0, 0]                                      // per finger: hand whose half it started on
        var moving = false                                     // one controller: L3 + R3 move mode

        /// The rotation sent: the gyro's, turned by what was set on the touchpad. Kept
        /// apart so the accelerometer's levelling doesn't undo it.
        func aimed(_ side: Int) -> simd_quatf {
            let trim = trims[side]
            return simd_quatf(angle: trim.x, axis: SIMD3(0, 1, 0)) * rotations[side]
                * simd_quatf(angle: trim.y, axis: SIMD3(1, 0, 0)) * simd_quatf(angle: trim.z, axis: SIMD3(0, 0, 1))
        }
        init(_ controller: GCController, side: Int) { self.controller = controller; self.side = side }
    }

    private struct Light {
        var position = SIMD3<Float>(repeating: 0)
        var time = -100.0
    }

    /// Where one virtual controller is.
    private struct Track {
        var shown: SIMD3<Float>?
        var time = 0.0
        var velocity = SIMD3<Float>(repeating: 0)
        var correction = SIMD3<Float>(repeating: 0)   // camera position minus arm model, when last seen
        var seenTime = -100.0
        var lastSeen = SIMD3<Float>(repeating: 0)
        var source = "-"
    }

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "Controller tracking", qos: .userInitiated)
    private let inputQueue = DispatchQueue(label: "Controller input", qos: .userInteractive)
    private var started = false
    private var pads: [Pad] = []
    private var lights = [Light(), Light()]         // left, right
    private var tracks = [Track(), Track()]
    private var offsets: [SIMD3<Float>] = [ControllerTracker.loadOffset(0), ControllerTracker.loadOffset(1)]
    private var head = matrix_identity_float4x4
    private var busy = false
    private var lastSubmit = 0.0
    private var previewImage: CGImage?
    private var sent: [String: (value: Float, scalar: Bool)] = [:]   // button path -> last value sent

    /// Set while the Experimental tab is open: the camera is then searched and a
    /// picture of what is found is kept, even with the tracker off.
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

    /// Controller 1 is the first connected (left hand), controller 2 the second.
    private func refresh() {
        let found = GCController.controllers().filter { $0.extendedGamepad != nil }
        lock.lock()
        var kept = pads.filter { pad in found.contains { $0 === pad.controller } }
        for controller in found where !kept.contains(where: { $0.controller === controller }) {
            let side = kept.contains { $0.side == 0 } ? 1 : 0
            kept.append(Pad(controller, side: side))
        }
        pads = kept
        lock.unlock()
        for pad in kept { attach(pad) }
        mark()
    }

    /// Show on each controller which one it is: 1 blue (left), 2 red (right).
    private func mark() {
        lock.lock()
        let current = pads.map { ($0.controller, $0.side) }
        lock.unlock()
        for (controller, side) in current {
            controller.playerIndex = side == 0 ? .index1 : .index2
            controller.light?.color = side == 0 ? GCColor(red: 0, green: 0, blue: 1) : GCColor(red: 1, green: 0, blue: 0)
        }
    }

    /// Exchange which controller is the left one.
    func swapSides() {
        lock.lock()
        for pad in pads { pad.side = 1 - pad.side }
        lock.unlock()
        DispatchQueue.main.async { self.mark() }
    }

    private func attach(_ pad: Pad) {
        let controller = pad.controller
        controller.handlerQueue = inputQueue
        // Otherwise iOS takes Share and Options for screenshots and its own menus.
        controller.extendedGamepad?.buttonOptions?.preferredSystemGestureState = .disabled
        controller.extendedGamepad?.buttonMenu.preferredSystemGestureState = .disabled
        controller.extendedGamepad?.valueChangedHandler = { [weak self] gamepad, _ in
            self?.read(gamepad, into: pad)
        }
        if let dualShock = controller.extendedGamepad as? GCDualShockGamepad {
            dualShock.touchpadButton.pressedChangedHandler = { [weak self] _, _, pressed in
                if pressed { self?.touchpadClicked(pad) }
            }
            dualShock.touchpadPrimary.valueChangedHandler = { [weak self] _, x, y in
                self?.drag(pad, finger: 0, to: SIMD2(x, y))
            }
            dualShock.touchpadSecondary.valueChangedHandler = { [weak self] _, x, y in
                self?.drag(pad, finger: 1, to: SIMD2(x, y))
            }
        }
        if let motion = controller.motion {
            if motion.sensorsRequireManualActivation { motion.sensorsActive = true }
            motion.valueChangedHandler = { [weak self] motion in
                self?.integrate(motion, into: pad)
            }
        }
    }

    private func touchpadClicked(_ pad: Pad) {
        lock.lock()
        let moving = pad.moving
        lock.unlock()
        if moving {
            resetOffset(0)
            resetOffset(1)
        } else {
            recenter(toForward: false)
        }
    }

    /// Whether one controller is playing both hands. Call with the lock held.
    private func isSplit(_ mode: Int) -> Bool {
        return pads.count == 1 && mode == 0
    }

    /// Sliding a finger on the touchpad turns the virtual controller (two controllers:
    /// two fingers twist it). With one controller for both hands, each half of the pad
    /// works its own hand, and in move mode (L3 + R3) moves it: sideways and
    /// forward/back, or up/down while the other hand's stick is held clicked.
    private func drag(_ pad: Pad, finger: Int, to point: SIMD2<Float>) {
        let mode = Int(VRSettings.current.ctrlMode)
        lock.lock()
        defer { lock.unlock() }
        let old = pad.touch[finger]
        pad.touch[finger] = point
        // Zero means no finger; a long jump is another finger, not a slide.
        if point == .zero { return }
        if old == .zero || simd_length(point - old) > 0.8 {
            pad.half[finger] = point.x < 0 ? 0 : 1
            return
        }
        if isSplit(mode) {
            let side = pad.half[finger]
            if pad.moving {
                let d = (point - old) * Float(0.5)         // half the pad is about 50 cm
                // The stick click under one thumb leaves the other half for that hand.
                let lift = (pad.values[side == 0 ? "r3" : "l3"] ?? 0) > 0.5
                let target = lift ? 1 - side : side
                if lift { pad.clickUsed[target] = true }
                let move = lift ? SIMD3<Float>(d.x, d.y, 0) : SIMD3<Float>(d.x, 0, -d.y)
                offsets[target] = simd_clamp(offsets[target] + move, SIMD3(repeating: -0.8), SIMD3(repeating: 0.8))
                saveOffset(target)
            } else {
                turn(pad, side: side, by: (point - old) * Float.pi)
            }
        } else if finger == 0 {
            let d = (point - old) * (Float.pi / 2)         // across the whole pad: half a turn
            if pad.touch[1] == .zero {
                turn(pad, side: pad.side, by: d)
            } else {
                pad.trims[pad.side].z -= d.x
            }
        }
    }

    private func turn(_ pad: Pad, side: Int, by d: SIMD2<Float>) {
        pad.trims[side].x -= d.x
        pad.trims[side].y = min(max(pad.trims[side].y + d.y, -2), 2)
    }

    /// Green light while one controller is in move mode, else its usual color.
    private func showMoving(_ controller: GCController, _ moving: Bool, side: Int) {
        DispatchQueue.main.async {
            if moving { controller.light?.color = GCColor(red: 0, green: 1, blue: 0) }
            else { controller.light?.color = side == 0 ? GCColor(red: 0, green: 0, blue: 1) : GCColor(red: 1, green: 0, blue: 0) }
        }
    }

    /// The buttons of the half that isn't held. Controller 1 (left) has them on its
    /// right half, controller 2 on its left half.
    private static func debugNames(_ side: Int) -> (recenter: String, reset: String, calibrate: String, method: String,
                                                    stickX: String, stickY: String, depth: String, swap: String, head: String) {
        if side == 0 {
            return ("cross", "circle", "triangle", "square", "rx", "ry", "r3", "r2", "options")
        }
        return ("down", "right", "up", "left", "lx", "ly", "l3", "l2", "share")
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
        v["square"] = g.buttonX.isPressed ? 1 : 0
        v["triangle"] = g.buttonY.isPressed ? 1 : 0
        v["up"] = g.dpad.up.isPressed ? 1 : 0
        v["down"] = g.dpad.down.isPressed ? 1 : 0
        v["left"] = g.dpad.left.isPressed ? 1 : 0
        v["right"] = g.dpad.right.isPressed ? 1 : 0
        v["share"] = g.buttonOptions?.isPressed == true ? 1 : 0
        v["options"] = g.buttonMenu.isPressed ? 1 : 0
        let mode = Int(VRSettings.current.ctrlMode)
        lock.lock()
        let old = pad.values
        pad.values = v
        let side = pad.side
        let whole = isSplit(mode)                     // both halves are in use: no debug
        func both(_ x: [String: Float]) -> Bool { (x["l3"] ?? 0) > 0.5 && (x["r3"] ?? 0) > 0.5 }
        let toggled = whole && both(v) && !both(old)
        if toggled { pad.moving.toggle() }
        if !whole { pad.moving = false }
        let moving = pad.moving
        if whole {
            func held(_ x: [String: Float], _ name: String) -> Bool { (x[name] ?? 0) > 0.5 }
            let clicks = ["l3", "r3"]
            for i in 0..<2 {
                if held(v, clicks[i]) && !held(old, clicks[i]) { pad.clickUsed[i] = false }
                if both(v) { pad.clickUsed[i] = true }
            }
            // One stick held + the other thumb's low button: that other hand's gyro.
            for (click, button, hand) in [(0, "cross", 1), (1, "down", 0)]
            where held(v, clicks[click]) && held(v, button) && !held(old, button) {
                pad.gyro[hand].toggle()
                pad.clickUsed[click] = true
                pad.eaten.insert(button)
            }
            pad.eaten = pad.eaten.filter { held(v, $0) }
            // A stick clicked and let go on its own reaches the game as a short click.
            for i in 0..<2 where !held(v, clicks[i]) && held(old, clicks[i]) && !pad.clickUsed[i] && !moving {
                pad.clickUntil[i] = CACurrentMediaTime() + 0.15
            }
        }
        lock.unlock()
        if toggled { showMoving(pad.controller, moving, side: side) }
        if whole { return }

        let names = ControllerTracker.debugNames(side)
        func pressed(_ name: String) -> Bool { (v[name] ?? 0) > 0.7 && (old[name] ?? 0) <= 0.7 }
        if pressed(names.recenter) { recenter(toForward: false) }
        if pressed(names.reset) { resetOffset(side) }
        if pressed(names.calibrate) { calibrate(pad) }
        if pressed(names.method) { nextMethod() }
        if pressed(names.swap) { swapSides() }
        if pressed(names.head) {
            DispatchQueue.main.async {
                EventHandler.shared.recenter()
                self.recenter(toForward: true)
            }
        }
    }

    private func nextMethod() {
        DispatchQueue.main.async {
            var settings = VRSettings.current
            settings.ctrlMethod = Float((Int(settings.ctrlMethod) + 1) % ControllerTracker.methods.count)
            settings.save()
        }
    }

    private static func loadOffset(_ side: Int) -> SIMD3<Float> {
        let a = UserDefaults.standard.array(forKey: "ctrlOffset\(side)") as? [Double] ?? []
        return a.count == 3 ? SIMD3(Float(a[0]), Float(a[1]), Float(a[2])) : SIMD3(repeating: 0)
    }

    private func saveOffset(_ side: Int) {
        let o = offsets[side]
        UserDefaults.standard.set([Double(o.x), Double(o.y), Double(o.z)], forKey: "ctrlOffset\(side)")
    }

    /// Forget where the stick moved this controller and what the camera corrected.
    func resetOffset(_ side: Int) {
        lock.lock()
        offsets[side] = SIMD3(repeating: 0)
        tracks[side] = Track()
        for pad in pads { pad.trims[side] = .zero }
        saveOffset(side)
        lock.unlock()
    }

    /// Leave the controller still for two seconds: measures the gyro's drift.
    private func calibrate(_ pad: Pad) {
        lock.lock()
        pad.calibrateUntil = CACurrentMediaTime() + 2
        pad.bias = SIMD3(repeating: 0)
        lock.unlock()
    }

    func calibrateAll() {
        lock.lock()
        let current = pads
        lock.unlock()
        for pad in current { calibrate(pad) }
    }

    /// Turn with the gyro; let the accelerometer slowly correct the tilt. The axis
    /// swap is the one SDL uses for these sensors on Apple systems.
    private func integrate(_ motion: GCMotion, into pad: Pad) {
        let now = CACurrentMediaTime()
        let settings = VRSettings.current
        let flip = SIMD3<Float>(settings.ctrlFlipX > 0.5 ? -1 : 1,
                                settings.ctrlFlipY > 0.5 ? -1 : 1,
                                settings.ctrlFlipZ > 0.5 ? -1 : 1)
        let r = motion.rotationRate
        let reading = SIMD3<Float>(Float(r.x), Float(r.z), Float(-r.y)) * flip
        let a = motion.acceleration
        let up = SIMD3<Float>(Float(-a.x), Float(-a.y), Float(-a.z))
        let g = simd_length(up)
        lock.lock()
        defer { lock.unlock() }
        let dt = Float(min(max(now - pad.motionTime, 0), 0.05))
        pad.motionTime = now

        // The gyro reads a little even when still; learn that while it is still.
        let calibrating = now < pad.calibrateUntil
        if calibrating {
            pad.bias += (reading - pad.bias) * min(dt * 3, 1)
        } else if simd_length(reading - pad.mean) > 0.05 || abs(g - 1) > 0.08 {
            pad.mean = reading                  // moving
            pad.stillSince = now
        } else {
            // Still means the reading doesn't change, however far from zero it is.
            pad.mean += (reading - pad.mean) * min(dt * 4, 1)
            if now - pad.stillSince > 1 && simd_length(pad.mean) < 1 {
                pad.bias += (pad.mean - pad.bias) * min(dt * 2, 1)
            }
        }
        var rate = calibrating ? SIMD3<Float>(repeating: 0) : reading - pad.bias
        if simd_length(rate) < 0.015 { rate = SIMD3<Float>(repeating: 0) }     // noise
        pad.rate = rate
        let speed = simd_length(rate)
        let split = isSplit(Int(settings.ctrlMode))
        for side in 0..<2 where !split || pad.gyro[side] {
            var rotation = pad.rotations[side]
            if speed > 1e-4 {
                rotation = rotation * simd_quatf(angle: speed * dt, axis: rate / speed)
            }
            if settings.ctrlLevel > 0.5 && g > 0.85 && g < 1.15 {      // only when not being swung
                let measured = rotation.act(up / g)
                let axis = simd_cross(measured, SIMD3<Float>(0, 1, 0))
                let n = simd_length(axis)
                if n > 1e-4 {
                    let angle = atan2(n, measured.y) * min(dt * (calibrating ? 4 : 1), 1)
                    rotation = simd_quatf(angle: angle, axis: axis / n) * rotation
                }
            }
            pad.rotations[side] = simd_normalize(rotation)
        }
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
            for side in 0..<2 {
                let current = ControllerTracker.yaw(pad.aimed(side).act(SIMD3(0, 0, -1)))
                pad.rotations[side] = simd_normalize(simd_quatf(angle: target - current, axis: SIMD3(0, 1, 0)) * pad.rotations[side])
            }
        }
        tracks = [Track(), Track()]
    }

    // ---- Where the controllers are --------------------------------------------

    /// Which pad drives each side (left, right). One controller alone: as chosen in
    /// the Experimental tab.
    private func assignment(_ mode: Int) -> [Pad?] {
        if pads.count >= 2 {
            return [pads.first { $0.side == 0 }, pads.first { $0.side == 1 }]
        }
        guard let pad = pads.first else { return [nil, nil] }
        switch mode {
        case 1: pad.side = 0; return [pad, nil]
        case 2: pad.side = 1; return [nil, pad]
        default: return [pad, pad]
        }
    }

    private static let devices: [UInt64] = [alvr_path_string_to_id("/user/hand/left"),
                                            alvr_path_string_to_id("/user/hand/right")]

    /// Where the hand would be for this rotation: the upper arm hangs from the
    /// shoulder and the forearm and hand turn with the controller.
    private func armPosition(side: Int, rotation: simd_quatf) -> SIMD3<Float> {
        let sign: Float = side == 0 ? -1 : 1
        let turn = simd_quatf(angle: headYaw(), axis: SIMD3(0, 1, 0))
        let headPosition = SIMD3(head.columns.3.x, head.columns.3.y, head.columns.3.z)
        let elbow = headPosition + turn.act(SIMD3(sign * 0.2, -0.45, -0.02))
        // The forearm follows most of the turn, the wrist the rest.
        let forearm = simd_slerp(turn, rotation, 0.8)
        return elbow + forearm.act(SIMD3(0, 0, -0.28)) + rotation.act(SIMD3(0, 0, -0.07))
    }

    /// Update and return one side's position. Call with the lock held.
    private func place(side: Int, pad: Pad, method: Int, hand: SIMD3<Float>?, now: Double) -> (SIMD3<Float>, Bool) {
        var track = tracks[side]
        let arm = armPosition(side: side, rotation: pad.aimed(side))
        var camera: SIMD3<Float>?
        var source = "giroscópio"
        if method == 0 || method == 1, let hand {
            camera = hand
            source = "mão"
        }
        if camera == nil && (method == 0 || method == 2) && now - lights[side].time < 0.2 {
            camera = lights[side].position
            source = "luz"
        }

        var goal = arm
        let dt = Float(min(max(now - track.time, 0), 0.1))
        if let camera {
            goal = camera
            track.correction = camera - arm
            track.seenTime = now
            track.lastSeen = camera
        } else if method == 0 && now - track.seenTime < 30 {
            // Carry on from where the camera last had it, sliding back to the
            // plain arm model over a while.
            track.correction *= exp(-dt / 8)
            goal = arm + track.correction
            source = "giroscópio (depois da câmera)"
        } else if (method == 1 || method == 2) && now - track.seenTime < 1.5 {
            goal = track.lastSeen
            source = "última posição"
        }

        // Stick of the unheld half: move it sideways and up/down (held clicked:
        // sideways and forward/back).
        let names = ControllerTracker.debugNames(side)
        let split = isSplit(Int(VRSettings.current.ctrlMode))
        if !split {
            var x = pad.values[names.stickX] ?? 0, y = pad.values[names.stickY] ?? 0
            if abs(x) < 0.15 { x = 0 }
            if abs(y) < 0.15 { y = 0 }
            if x != 0 || y != 0 {
                let depth = (pad.values[names.depth] ?? 0) > 0.5
                offsets[side] += SIMD3(x, depth ? 0 : y, depth ? -y : 0) * (0.4 * dt)
                offsets[side] = simd_clamp(offsets[side], SIMD3(repeating: -0.8), SIMD3(repeating: 0.8))
                saveOffset(side)
            }
        }
        let turn = simd_quatf(angle: headYaw(), axis: SIMD3(0, 1, 0))
        goal += turn.act(offsets[side])
        if split { goal += turn.act(SIMD3(side == 0 ? -0.08 : 0.08, 0, 0)) }

        // Ease toward it, so changing source doesn't make it jump.
        if let last = track.shown, now - track.time < 0.3 {
            if dt > 0.002 {
                let next = last + (goal - last) * (1 - exp(-dt / 0.035))
                track.velocity += ((next - last) / dt - track.velocity) * min(dt / 0.05, 1)
                track.shown = next
                track.time = now
            }
        } else {
            track.shown = goal
            track.velocity = SIMD3(repeating: 0)
            track.time = now
        }
        track.source = source
        tracks[side] = track
        return (track.shown ?? goal, camera != nil)
    }

    /// The controllers to show and send now; empty when the tracker is off.
    func states() -> [State] {
        let settings = VRSettings.current
        guard settings.ctrlTracker > 0.5 else { return [] }
        let mode = Int(settings.ctrlMode)
        let method = Int(settings.ctrlMethod)
        // The middle of each hand's palm (asked before taking our lock).
        let hands: [SIMD3<Float>?] = HandTracker.shared.points().map { points in
            guard let points, points.count == 21 else { return nil }
            var sum = points[0]
            for i in [5, 9, 13, 17] { sum += points[i] }
            return sum / 5
        }
        let now = CACurrentMediaTime()
        lock.lock()
        defer { lock.unlock() }
        let sides = assignment(mode)
        var out: [State] = []
        for side in 0..<2 {
            guard let pad = sides[side] else { continue }
            let (position, seen) = place(side: side, pad: pad, method: method, hand: hands[side], now: now)
            let q = pad.aimed(side)
            let turning = !isSplit(mode) || pad.gyro[side]
            let w = turning ? q.act(pad.rate) : SIMD3<Float>(repeating: 0)
            let v = tracks[side].velocity
            let motion = AlvrDeviceMotion(
                device_id: ControllerTracker.devices[side],
                pose: AlvrPose(orientation: AlvrQuat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real),
                               position: (position.x, position.y, position.z)),
                linear_velocity: (v.x, v.y, v.z),
                angular_velocity: (w.x, w.y, w.z))
            out.append(State(side: side, position: position, rotation: q, cameraSeen: seen, motion: motion))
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

    /// The inputs of one virtual controller, from the half of the pad its hand holds.
    private static func inputs(_ v: [String: Float], side: Int) -> [String: (value: Float, scalar: Bool)] {
        func value(_ name: String) -> Float { v[name] ?? 0 }
        // Only the half the hand holds.
        func pick(_ left: String, _ right: String) -> Float {
            return value(side == 0 ? left : right)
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
        let low = side == 0 ? value("down") : value("cross")
        let high = side == 0 ? value("up") : value("circle")
        if side == 0 {
            binary("x/click", low)
            binary("x/touch", low)
            binary("y/click", high)
            binary("y/touch", high)
            binary("menu/click", value("share"))
        } else {
            binary("a/click", low)
            binary("a/touch", low)
            binary("b/click", high)
            binary("b/touch", high)
            binary("system/click", value("options"))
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
            for side in 0..<2 {
                guard let pad = sides[side] else { continue }
                var values = pad.values
                let chord = (values["l3"] ?? 0) > 0.5 && (values["r3"] ?? 0) > 0.5
                if isSplit(mode) {
                    // Stick clicks are sent only when let go without a combo.
                    let now = CACurrentMediaTime()
                    if (values["l3"] ?? 0) > 0.5 { values["cross"] = 0 }
                    if (values["r3"] ?? 0) > 0.5 { values["down"] = 0 }
                    for name in pad.eaten { values[name] = 0 }
                    values["l3"] = !chord && now < pad.clickUntil[0] ? 1 : 0
                    values["r3"] = !chord && now < pad.clickUntil[1] ? 1 : 0
                }
                wanted.merge(ControllerTracker.inputs(values, side: side)) { _, new in new }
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

    // ---- The camera -----------------------------------------------------------

    func status() -> Status {
        let now = CACurrentMediaTime()
        lock.lock()
        defer { lock.unlock() }
        return Status(connected: pads.count,
                      source: tracks.map { now - $0.time < 0.5 ? $0.source : "-" },
                      light: lights.map { now - $0.time < 0.3 })
    }

    func preview() -> CGImage? {
        lock.lock()
        defer { lock.unlock() }
        return previewImage
    }

    /// Search a camera frame for the light bars (~30 times a second, skipping while busy).
    func submit(image: CVPixelBuffer, capturedAt: Double, intrinsics: simd_float3x3,
                cameraToWorld: simd_float4x4, head: simd_float4x4) {
        let now = CACurrentMediaTime()
        let settings = VRSettings.current
        let enabled = settings.ctrlTracker > 0.5 && (Int(settings.ctrlMethod) == 0 || Int(settings.ctrlMethod) == 2)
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

        // Every 2nd chroma sample: one cell per 4 x 4 image pixels. A light bar is a
        // strongly colored patch: blue (left) or red (right).
        let strength = VRSettings.current.lightThreshold
        let w = CVPixelBufferGetWidthOfPlane(image, 1) / 2, h = CVPixelBufferGetHeightOfPlane(image, 1) / 2
        var mask = [UInt8](repeating: 0, count: w * h)     // bit 0 left color, bit 1 right
        for y in 0..<h {
            let cRow = cbcr + y * 2 * chromaRow
            let yRow = luma + y * 4 * lumaRow
            for x in 0..<w {
                if yRow[x * 4] < 30 { continue }
                let cb = Float(cRow[x * 4]) - 128, cr = Float(cRow[x * 4 + 1]) - 128
                if cb > strength && cr < 20 { mask[y * w + x] = 1 }
                else if cr > strength && cb < 10 { mask[y * w + x] = 2 }
            }
        }

        if previewing { makePreview(mask: mask, w: w, h: h, luma: luma, lumaRow: lumaRow) }

        let handDistance = HandTracker.shared.stats().distance
        for side in 0..<2 {
            guard let blob = ControllerTracker.largest(mask, w: w, h: h, bit: UInt8(1 << side)) else { continue }
            let pixel = blob.center * 4
            let fx = intrinsics.columns.0.x, fy = intrinsics.columns.1.y
            // The bar is thin and seen at an angle, so its size says little about
            // the distance: use the hand's if it is seen, else about 5 cm across.
            let depth = handDistance[side] ?? min(max(fx * 0.05 / max(blob.length * 4, 1), 0.15), 0.8)
            let c = SIMD4<Float>((pixel.x - intrinsics.columns.2.x) / fx * depth,
                                 -(pixel.y - intrinsics.columns.2.y) / fy * depth, -depth, 1)
            let p = cameraToWorld * c
            lock.lock()
            let position = SIMD3(p.x, p.y, p.z)
            if capturedAt - lights[side].time < 0.2 {
                lights[side].position += (position - lights[side].position) * 0.5
            } else {
                lights[side].position = position
            }
            lights[side].time = capturedAt
            lock.unlock()
        }
    }

    /// The largest connected patch of a color: its middle and longer side, in cells.
    private static func largest(_ mask: [UInt8], w: Int, h: Int, bit: UInt8) -> (center: SIMD2<Float>, length: Float)? {
        var visited = [Bool](repeating: false, count: mask.count)
        var best: (center: SIMD2<Float>, length: Float)? = nil
        var bestArea = 3                       // smaller patches are noise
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
            if area > bestArea && area < 1500 {          // a bigger one is a wall or a screen
                bestArea = area
                best = (SIMD2(Float(sumX) / Float(area) + 0.5, Float(sumY) / Float(area) + 0.5),
                        Float(max(maxX - minX, maxY - minY) + 1))
            }
        }
        return best
    }

    /// A small grayscale picture with the light bars and hand points painted.
    private func makePreview(mask: [UInt8], w: Int, h: Int, luma: UnsafeMutablePointer<UInt8>, lumaRow: Int) {
        let pw = w / 2, ph = h / 2
        var rgba = [UInt8](repeating: 255, count: pw * ph * 4)
        for y in 0..<ph {
            for x in 0..<pw {
                let gray = luma[y * 8 * lumaRow + x * 8]
                var color: (UInt8, UInt8, UInt8) = (gray, gray, gray)
                let bits = mask[y * 2 * w + x * 2]
                if bits & 2 != 0 { color = (255, 30, 30) }
                else if bits & 1 != 0 { color = (40, 80, 255) }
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
