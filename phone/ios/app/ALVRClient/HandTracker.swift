//
//  HandTracker.swift
//  ALVRClient
//
//  Hand tracking from the rear camera: Vision finds 21 points per hand in the
//  ARKit image, and they are sent to ALVR as OpenXR hand skeletons (26 joints).
//  There is no depth sensor to rely on, so the distance comes from the size of the
//  hand in the image and all joints are placed at that one distance: hand position
//  and pinches work, bent fingers are only approximate.
//

import ARKit
import Vision

/// A "1 euro" filter for a point: steady when still, quick when moving. It also
/// keeps a filtered velocity, used to predict where the point will be.
struct OneEuro3 {
    private(set) var value = SIMD3<Float>(repeating: 0)
    private(set) var velocity = SIMD3<Float>(repeating: 0)
    private var time = 0.0
    private var started = false

    static func alpha(_ cutoff: Float, _ dt: Float) -> Float {
        return 1 / (1 + 1 / (2 * Float.pi * cutoff * dt))
    }

    mutating func update(_ x: SIMD3<Float>, at t: Double, minCutoff: Float, beta: Float) {
        guard started, t > time, t - time < 0.5 else {
            value = x; velocity = SIMD3(repeating: 0); time = t; started = true
            return
        }
        let dt = Float(t - time)
        velocity += ((x - value) / dt - velocity) * OneEuro3.alpha(2.0, dt)
        value += (x - value) * OneEuro3.alpha(minCutoff + beta * simd_length(velocity), dt)
        time = t
    }

    /// How far the point is expected to move in `ahead` seconds. Slow movement is
    /// mostly noise, so it isn't extrapolated.
    func displacement(ahead: Float) -> SIMD3<Float> {
        let speed = simd_length(velocity)
        let trust = min(max((speed - 0.05) / 0.2, 0), 1)
        return velocity * (ahead * trust)
    }
}

final class HandTracker {
    static let shared = HandTracker()

    private struct Hand {
        var positions: [SIMD3<Float>]       // the 21 Vision points, world space
        var joints: [AlvrPose]              // 26 OpenXR joints
        var depth: Float                    // smoothed distance from the camera, m
        var time: Double                    // camera frame of the last update
        var seenTime: Double                // camera frame where Vision last found it
        var wrist: OneEuro3                 // smoothed wrist position
        var fingers: [OneEuro3]             // the 21 points relative to the wrist
        var depths: [Float]                 // last measured distances, for a median
        var history: [(time: Double, position: SIMD3<Float>)]   // recent wrist positions
        var velocity: SIMD3<Float>          // of the wrist, fitted to the history
        var patch: Patch?                   // how it looked, to follow it when Vision can't
    }

    /// A small gray picture of a hand, and where its middle was.
    private struct Patch {
        var gray: [Float]                   // patchSize x patchSize, mean removed
        var side: Float                     // width in image pixels
        var center: SIMD3<Float>            // world
    }

    /// What Vision found of one hand in one frame.
    private struct Candidate {
        var pixels: [SIMD2<Float>]          // 21, meaningless where not sure
        var sure: [Bool]
        var chirality: Int                  // 0 left, 1 right, -1 unknown
        var measured: Float?                // distance, m
        var middle: SIMD2<Float>            // of the wrist and knuckles seen, pixels
        var size: Float                     // of the palm, pixels
    }

    private let queue = DispatchQueue(label: "Hand tracking", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var lastSubmit = 0.0
    private var hands: [Hand?] = [nil, nil]   // left, right
    private var rejected = [0, 0]             // jumps ignored in a row
    private var processMs = 0.0
    private var processedAt: [Double] = []
    private var foundAt: [[Double]] = [[], []]
    private var shown: [SIMD3<Float>?] = [nil, nil]   // where each wrist was last drawn
    private var shownTime = [0.0, 0.0]
    private var lastPixels: [(points: [SIMD2<Float>], time: Double)?] = [nil, nil]

    /// For the Experimental tab.
    struct Stats {
        var fps: Int
        var processMs: Double
        var distance: [Float?]              // left, right
        var found: [Int]                    // times Vision found each hand in the last second
    }

    private let request: VNDetectHumanHandPoseRequest = {
        let r = VNDetectHumanHandPoseRequest()
        r.maximumHandCount = 2
        return r
    }()

    /// Keep a hand this long after it was last seen, so one missed frame doesn't
    /// make it blink.
    private static let holdSeconds = 0.8
    /// How long a hand is followed by its picture after Vision last found it (a
    /// fist is often not recognized as a hand).
    private static let followSeconds = 3.0
    private static let patchSize = 20
    /// The rear camera is this far to the side of the point between the eyes, m.
    private static let cameraOffset = WorldTracker.eyesFromCamera.x

    private static let names: [VNHumanHandPoseObservation.JointName] = [
        .wrist,
        .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
        .indexMCP, .indexPIP, .indexDIP, .indexTip,
        .middleMCP, .middlePIP, .middleDIP, .middleTip,
        .ringMCP, .ringPIP, .ringDIP, .ringTip,
        .littleMCP, .littlePIP, .littleDIP, .littleTip,
    ]

    /// Typical adult lengths in meters between pairs of the points above. The hand
    /// only ever looks shorter than it is (when turned), so the nearest estimate of
    /// the four is the best one.
    private static let spans: [(Int, Int, Float)] = [(0, 5, 0.090), (0, 9, 0.088), (0, 17, 0.080), (5, 17, 0.063)]

    /// How far to move a hand from its last measurement: along its recent velocity
    /// for the age of the camera frame plus the user's extra prediction, slowing
    /// down as it goes (hands don't keep their speed for long), and eased so a new
    /// measurement doesn't make it jump. Call with the lock held.
    private func offset(side: Int, hand: Hand, now: Double) -> SIMD3<Float> {
        let base = hand.wrist.value
        var goal = base
        let extra = Double(VRSettings.current.handPredictionMs) / 1000
        if extra > 0 {
            let ahead = Float(min(max(now - hand.time + extra, 0), 0.25))
            let speed = simd_length(hand.velocity)
            let trust = min(max((speed - 0.08) / 0.25, 0), 1)
            let tau: Float = 0.12
            goal += hand.velocity * (trust * tau * (1 - exp(-ahead / tau)))
        }
        var out = goal
        let dt = Float(now - shownTime[side])
        if let last = shown[side], dt >= 0, dt < 0.2, simd_length(goal - last) < 0.25 {
            out = last + (goal - last) * (1 - exp(-dt / 0.025))
        }
        shown[side] = out
        shownTime[side] = now
        return out - base
    }

    /// Current skeletons (left, right), moved to where the hands are expected to
    /// be; nil for a hand that isn't visible.
    func skeletons() -> [[AlvrPose]?] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        return (0..<2).map { side -> [AlvrPose]? in
            guard let hand = hands[side], now - hand.time < HandTracker.holdSeconds else { return nil }
            let d = offset(side: side, hand: hand, now: now)
            return hand.joints.map { joint in
                var out = joint
                out.position = (joint.position.0 + d.x, joint.position.1 + d.y, joint.position.2 + d.z)
                return out
            }
        }
    }

    /// The 21 points of each visible hand (predicted), for drawing in test mode.
    func points() -> [[SIMD3<Float>]?] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        return (0..<2).map { side -> [SIMD3<Float>]? in
            guard let hand = hands[side], now - hand.time < HandTracker.holdSeconds else { return nil }
            let d = offset(side: side, hand: hand, now: now)
            return hand.positions.map { $0 + d }
        }
    }

    /// The points Vision found just now, in camera image pixels, for the preview.
    func imagePoints() -> [[SIMD2<Float>]] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        return lastPixels.map { found in
            guard let found, now - found.time < 0.3 else { return [] }
            return found.points
        }
    }

    func stats() -> Stats {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        return Stats(fps: processedAt.filter { now - $0 < 1 }.count, processMs: processMs,
                     distance: hands.map { hand in
                         guard let hand, now - hand.time < HandTracker.holdSeconds else { return nil }
                         return hand.depth
                     },
                     found: foundAt.map { times in times.filter { now - $0 < 1 }.count })
    }

    /// Look for hands in a camera frame. At most ~30 times a second, and frames are
    /// skipped while the previous one is still being processed.
    func submit(image: CVPixelBuffer, capturedAt: Double, intrinsics: simd_float3x3, cameraToWorld: simd_float4x4, upsideDown: Bool) {
        let now = CACurrentMediaTime()
        lock.lock()
        if busy || now - lastSubmit < 0.030 { lock.unlock(); return }
        busy = true
        lastSubmit = now
        lock.unlock()
        queue.async { [self] in
            let start = CACurrentMediaTime()
            process(image: image, capturedAt: capturedAt, intrinsics: intrinsics, cameraToWorld: cameraToWorld, upsideDown: upsideDown)
            let end = CACurrentMediaTime()
            lock.lock()
            processMs = (end - start) * 1000
            processedAt = processedAt.filter { end - $0 < 1 } + [end]
            busy = false
            lock.unlock()
        }
    }

    /// The camera of one frame.
    private struct Camera {
        let fx: Float, fy: Float, cx: Float, cy: Float
        let toWorld: simd_float4x4
        let upsideDown: Bool

        /// A point of the image at a distance from the camera, in world space.
        func world(_ p: SIMD2<Float>, _ depth: Float) -> SIMD3<Float> {
            // ARKit camera axes: x right, y up, looking along -z.
            let c = SIMD4<Float>((p.x - cx) / fx * depth, -(p.y - cy) / fy * depth, -depth, 1)
            let w = toWorld * c
            return SIMD3(w.x, w.y, w.z)
        }

        /// Where a world point appears in the image, or nil if behind the camera.
        func pixel(_ p: SIMD3<Float>) -> SIMD2<Float>? {
            let c = toWorld.inverse * SIMD4<Float>(p.x, p.y, p.z, 1)
            guard c.z < -0.05 else { return nil }
            return SIMD2(cx + fx * c.x / -c.z, cy - fy * c.y / -c.z)
        }
    }

    private static let knuckles = [5, 9, 13, 17]

    private func candidate(_ observation: VNHumanHandPoseObservation, size: SIMD2<Float>, camera: Camera) -> Candidate? {
        guard let points = try? observation.recognizedPoints(.all) else { return nil }
        var pixels: [SIMD2<Float>] = []
        var sure: [Bool] = []
        for name in HandTracker.names {
            let point = points[name]
            sure.append((point?.confidence ?? 0) > 0.2)
            // Vision: 0...1 from the bottom left of the oriented image. Back to
            // pixels of the camera image (from its top left).
            var u = Float(point?.location.x ?? 0), v = 1 - Float(point?.location.y ?? 0)
            if camera.upsideDown { u = 1 - u; v = 1 - v }
            pixels.append(SIMD2(u, v) * size)
        }
        // A closed fist hides most of the fingers: the wrist and knuckles are enough.
        let palm = ([0] + HandTracker.knuckles).filter { sure[$0] }
        guard palm.count >= 3, sure.filter({ $0 }).count >= 6 else { return nil }

        var measured = Float.greatestFiniteMagnitude
        for (a, b, meters) in HandTracker.spans where sure[a] && sure[b] {
            let length = simd_length(pixels[a] - pixels[b])
            if length > 1 { measured = min(measured, meters * camera.fx / length) }
        }
        measured *= VRSettings.current.handScale          // the user's hand size calibration
        let usable = measured > 0.1 && measured < 1.2

        var middle = SIMD2<Float>(0, 0)
        for i in palm { middle += pixels[i] }
        middle /= Float(palm.count)
        var reach: Float = 0
        for i in palm { reach = max(reach, simd_length(pixels[i] - middle)) }

        var chirality = -1
        if observation.chirality == .left { chirality = 0 }
        if observation.chirality == .right { chirality = 1 }
        return Candidate(pixels: pixels, sure: sure, chirality: chirality, measured: usable ? measured : nil,
                         middle: middle, size: max(reach * 2.2, 40))
    }

    /// How badly a detection fits a side: far from where that hand just was, called
    /// the other hand by Vision, or on the other half of the view.
    private func cost(_ c: Candidate, side: Int, previous: Hand?, camera: Camera) -> Float {
        let depth = c.measured ?? previous?.depth ?? 0.45
        let mismatch: Float = c.chirality >= 0 && c.chirality != side ? 1 : 0
        if let previous {
            let distance = simd_length(previous.wrist.value - camera.world(c.pixels[0], depth))
            if distance < 0.3 { return distance * 8 + mismatch * 0.3 }
        }
        // Meters to the right of the point between the eyes.
        let x = (c.middle.x - camera.cx) / camera.fx * depth * (camera.upsideDown ? -1 : 1) - HandTracker.cameraOffset
        let wrongHalf = max(side == 0 ? x : -x, 0)
        return 2.5 + mismatch + wrongHalf * 6
    }

    private func process(image: CVPixelBuffer, capturedAt now: Double, intrinsics: simd_float3x3, cameraToWorld: simd_float4x4, upsideDown: Bool) {
        let handler = VNImageRequestHandler(cvPixelBuffer: image, orientation: upsideDown ? .down : .up)
        do {
            try handler.perform([request])
        } catch {
            return
        }
        let size = SIMD2<Float>(Float(CVPixelBufferGetWidth(image)), Float(CVPixelBufferGetHeight(image)))
        let camera = Camera(fx: intrinsics.columns.0.x, fy: intrinsics.columns.1.y,
                            cx: intrinsics.columns.2.x, cy: intrinsics.columns.2.y,
                            toWorld: cameraToWorld, upsideDown: upsideDown)

        lock.lock()
        let previous = hands.map { hand -> Hand? in
            guard let hand, now - hand.time < HandTracker.holdSeconds else { return nil }
            return hand
        }
        lock.unlock()

        // Both detections get a side of their own, whatever Vision calls them.
        let found = (request.results ?? []).compactMap { candidate($0, size: size, camera: camera) }
        var assigned: [Candidate?] = [nil, nil]
        if found.count >= 2 {
            let straight = cost(found[0], side: 0, previous: previous[0], camera: camera)
                + cost(found[1], side: 1, previous: previous[1], camera: camera)
            let crossed = cost(found[0], side: 1, previous: previous[1], camera: camera)
                + cost(found[1], side: 0, previous: previous[0], camera: camera)
            assigned = straight <= crossed ? [found[0], found[1]] : [found[1], found[0]]
        } else if let only = found.first {
            let left = cost(only, side: 0, previous: previous[0], camera: camera)
            let right = cost(only, side: 1, previous: previous[1], camera: camera)
            assigned[left <= right ? 0 : 1] = only
        }

        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }

        var updated: [Hand?] = [nil, nil]
        for side in 0..<2 {
            if let c = assigned[side] {
                updated[side] = update(previous[side], with: c, side: side, image: image, camera: camera, now: now)
            }
        }
        for side in 0..<2 where updated[side] == nil {
            guard let old = previous[side], now - old.seenTime < HandTracker.followSeconds,
                  let followed = follow(old, image: image, camera: camera, now: now) else { continue }
            // Not onto the other hand, or the same hand would show twice.
            if let other = updated[1 - side], simd_length(other.wrist.value - followed.wrist.value) < 0.1 { continue }
            updated[side] = followed
        }

        lock.lock()
        for side in 0..<2 {
            if let hand = updated[side] { hands[side] = hand }
            if let c = assigned[side] {
                foundAt[side] = foundAt[side].filter { now - $0 < 1 } + [now]
                lastPixels[side] = (c.pixels.indices.filter { c.sure[$0] }.map { c.pixels[$0] }, CACurrentMediaTime())
            }
        }
        lock.unlock()
    }

    /// The hand with a new detection. Points Vision couldn't see are filled in.
    private func update(_ old: Hand?, with c: Candidate, side: Int, image: CVPixelBuffer,
                        camera: Camera, now: Double) -> Hand? {
        // The distance is by far the noisiest part: a median of the last few
        // measurements drops spikes, then it is smoothed.
        var depths = old?.depths ?? []
        if let measured = c.measured {
            depths.append(measured)
            if depths.count > 5 { depths.removeFirst(depths.count - 5) }
        }
        guard !depths.isEmpty else { return nil }
        let median = depths.sorted()[depths.count / 2]
        let smoothing = min(max(VRSettings.current.handSmoothing, 0), 1)
        let depth = old.map { $0.depth + (0.5 - 0.38 * smoothing) * (median - $0.depth) } ?? median

        let raw = c.pixels.map { camera.world($0, depth) }
        var sure = c.sure
        let oldOffsets = old.map { hand in hand.fingers.map { $0.value } }

        // The wrist: seen, or worked out from the knuckles and the last shape.
        var wrist = raw[0]
        if !sure[0] {
            guard let oldOffsets else { return nil }
            let seen = HandTracker.knuckles.filter { sure[$0] }
            if seen.isEmpty { return nil }
            var sum = SIMD3<Float>(repeating: 0)
            for k in seen { sum += raw[k] - oldOffsets[k] }
            wrist = sum / Float(seen.count)
        }
        // A point far from the wrist is a mistake.
        for i in 1..<raw.count where simd_length(raw[i] - wrist) > 0.23 { sure[i] = false }

        // The points relative to the wrist: knuckles first, they give the palm.
        var target = raw.map { $0 - wrist }
        let seenKnuckles = HandTracker.knuckles.filter { sure[$0] }
        var average = SIMD3<Float>(repeating: 0)
        for k in seenKnuckles { average += target[k] }
        if !seenKnuckles.isEmpty { average /= Float(seenKnuckles.count) }
        for k in HandTracker.knuckles where !sure[k] { target[k] = oldOffsets?[k] ?? average }
        for i in 1...4 where !sure[i] { target[i] = oldOffsets?[i] ?? target[5] * (0.22 * Float(i)) }

        let across = target[5] - target[17]
        let cross = side == 0 ? simd_cross(across, target[9]) : simd_cross(target[9], across)
        let palm = simd_length(cross) > 1e-5 ? -simd_normalize(cross) : SIMD3<Float>(0, -1, 0)
        for k in HandTracker.knuckles {
            // A hidden finger is nearly always a bent one: curl it into the palm.
            let forward = simd_length(target[k]) > 1e-5 ? simd_normalize(target[k]) : SIMD3<Float>(0, 0, -1)
            // Written apart so the type checker doesn't time out.
            var curled = [SIMD3<Float>](repeating: .zero, count: 3)
            curled[0] = forward * Float(0.028) + palm * Float(0.010)
            curled[1] = forward * Float(0.018) + palm * Float(0.032)
            curled[2] = forward * Float(-0.004) + palm * Float(0.028)
            for j in 1...3 where !sure[k + j] { target[k + j] = target[k] + curled[j - 1] }
        }

        // A hand can't move 6 m/s here: that is another object.
        if let old, now > old.time, simd_length(wrist - old.wrist.value) / Float(now - old.time) > 6,
           now - old.seenTime < 0.2 {
            return nil
        }

        // The wrist and the finger shape are filtered apart, so a moving hand
        // doesn't stretch.
        let minCutoff = 4 * pow(0.1, smoothing)         // Hz
        var wristFilter = old?.wrist ?? OneEuro3()
        wristFilter.update(wrist, at: now, minCutoff: minCutoff, beta: 8)
        var fingers = old?.fingers ?? Array(repeating: OneEuro3(), count: raw.count)
        for i in target.indices { fingers[i].update(target[i], at: now, minCutoff: minCutoff * 2, beta: 12) }
        let positions = target.indices.map { wristFilter.value + fingers[$0].value }

        var history = (old?.history ?? []).filter { now - $0.time < 0.16 }
        history.append((now, wrist))
        return Hand(positions: positions, joints: HandTracker.skeleton(positions, left: side == 0),
                    depth: depth, time: now, seenTime: now, wrist: wristFilter, fingers: fingers,
                    depths: depths, history: history, velocity: HandTracker.velocity(history),
                    patch: makePatch(image, c, depth: depth, camera: camera))
    }

    /// The speed that best fits the recent positions (a line through them).
    private static func velocity(_ history: [(time: Double, position: SIMD3<Float>)]) -> SIMD3<Float> {
        guard history.count >= 3, let first = history.first?.time else { return SIMD3(repeating: 0) }
        var meanTime: Float = 0
        var mean = SIMD3<Float>(repeating: 0)
        for sample in history {
            meanTime += Float(sample.time - first)
            mean += sample.position
        }
        meanTime /= Float(history.count)
        mean /= Float(history.count)
        var top = SIMD3<Float>(repeating: 0)
        var bottom: Float = 0
        for sample in history {
            let t = Float(sample.time - first) - meanTime
            top += (sample.position - mean) * t
            bottom += t * t
        }
        return bottom > 1e-6 ? top / bottom : SIMD3(repeating: 0)
    }

    /// patchSize x patchSize brightness samples of a square of the image, with the
    /// mean removed; nil if it leaves the image.
    private func sample(_ image: CVPixelBuffer, center: SIMD2<Float>, side: Float) -> [Float]? {
        guard let base = CVPixelBufferGetBaseAddressOfPlane(image, 0) else { return nil }
        let luma = base.assumingMemoryBound(to: UInt8.self)
        let row = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let width = CVPixelBufferGetWidthOfPlane(image, 0), height = CVPixelBufferGetHeightOfPlane(image, 0)
        let n = HandTracker.patchSize
        let step = side / Float(n)
        let x0 = center.x - side / 2, y0 = center.y - side / 2
        guard x0 >= 0, y0 >= 0, x0 + side < Float(width - 1), y0 + side < Float(height - 1) else { return nil }
        var out = [Float](repeating: 0, count: n * n)
        var sum: Float = 0
        for j in 0..<n {
            let line = Int(y0 + (Float(j) + 0.5) * step) * row
            for i in 0..<n {
                let value = Float(luma[line + Int(x0 + (Float(i) + 0.5) * step)])
                out[j * n + i] = value
                sum += value
            }
        }
        let mean = sum / Float(n * n)
        for i in out.indices { out[i] -= mean }
        return out
    }

    private func makePatch(_ image: CVPixelBuffer, _ c: Candidate, depth: Float, camera: Camera) -> Patch? {
        guard let gray = sample(image, center: c.middle, side: c.size) else { return nil }
        return Patch(gray: gray, side: c.size, center: camera.world(c.middle, depth))
    }

    /// Find the hand's last picture near where it should be now and move the hand
    /// there, keeping its shape.
    private func follow(_ old: Hand, image: CVPixelBuffer, camera: Camera, now: Double) -> Hand? {
        guard let patch = old.patch, let expected = camera.pixel(patch.center) else { return nil }
        let step = patch.side / Float(HandTracker.patchSize)
        var best = Float.greatestFiniteMagnitude
        var bestPixel = expected
        for dy in -12...12 {
            for dx in -12...12 {
                let pixel = expected + SIMD2(Float(dx), Float(dy)) * step
                guard let gray = sample(image, center: pixel, side: patch.side) else { continue }
                var difference: Float = 0
                for i in gray.indices { difference += abs(gray[i] - patch.gray[i]) }
                // On a tie, the place nearest the expected one.
                let score = difference / Float(gray.count) + Float(abs(dx) + abs(dy)) * 0.15
                if score < best { best = score; bestPixel = pixel }
            }
        }
        var contrast: Float = 0
        for value in patch.gray { contrast += abs(value) }
        contrast /= Float(patch.gray.count)
        // It has to look much more like the hand than a flat patch would.
        guard best < min(22, contrast * 0.8) else { return nil }

        let center = camera.world(bestPixel, old.depth)
        let moved = center - patch.center
        var hand = old
        var wrist = old.wrist
        wrist.update(old.wrist.value + moved, at: now, minCutoff: 3, beta: 8)
        let shift = wrist.value - old.wrist.value
        hand.wrist = wrist
        hand.positions = old.positions.map { $0 + shift }
        hand.joints = old.joints.map { joint in
            var out = joint
            out.position = (joint.position.0 + shift.x, joint.position.1 + shift.y, joint.position.2 + shift.z)
            return out
        }
        hand.time = now
        hand.history = old.history.filter { now - $0.time < 0.16 } + [(now, wrist.value)]
        hand.velocity = HandTracker.velocity(hand.history)
        hand.patch?.center = patch.center + shift
        return hand
    }

    /// The 21 Vision points as OpenXR's 26 joints. Each joint's -z points along its
    /// bone toward the fingertip and +y out of the back of the hand.
    private static func skeleton(_ p: [SIMD3<Float>], left: Bool) -> [AlvrPose] {
        let forward = p[9] - p[0]        // wrist to middle knuckle
        let across = p[5] - p[17]        // little knuckle to index knuckle
        let back = simd_normalize(left ? simd_cross(across, forward) : simd_cross(forward, across))

        func pose(_ position: SIMD3<Float>, toward direction: SIMD3<Float>) -> AlvrPose {
            var q = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            if simd_length(direction) > 1e-5 {
                let z = -simd_normalize(direction)
                let y = back - z * simd_dot(back, z)
                if simd_length(y) > 1e-4 {
                    let yn = simd_normalize(y)
                    q = simd_quatf(simd_float3x3(simd_cross(yn, z), yn, z))
                }
            }
            return AlvrPose(orientation: AlvrQuat(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real),
                            position: (position.x, position.y, position.z))
        }

        var joints: [AlvrPose] = []
        joints.reserveCapacity(26)
        // 0 palm, 1 wrist
        let middleBase = simd_mix(p[0], p[9], SIMD3(repeating: 0.25))
        joints.append(pose((middleBase + p[9]) / 2, toward: forward))
        joints.append(pose(p[0], toward: forward))
        // 2...5 thumb
        for i in 1...4 {
            joints.append(pose(p[i], toward: i < 4 ? p[i + 1] - p[i] : p[4] - p[3]))
        }
        // 6...25 index to little: metacarpal (not in Vision, placed a quarter of the
        // way from the wrist to the knuckle), then knuckle, two joints and the tip.
        for start in [5, 9, 13, 17] {
            let base = simd_mix(p[0], p[start], SIMD3(repeating: 0.25))
            joints.append(pose(base, toward: p[start] - base))
            for i in start..<(start + 4) {
                joints.append(pose(p[i], toward: i < start + 3 ? p[i + 1] - p[i] : p[i] - p[i - 1]))
            }
        }
        return joints
    }
}
