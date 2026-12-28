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

final class HandTracker {
    static let shared = HandTracker()

    private struct Hand {
        var positions: [SIMD3<Float>]       // the 21 Vision points, world space
        var joints: [AlvrPose]              // 26 OpenXR joints
        var time: Double
    }

    private let queue = DispatchQueue(label: "Hand tracking", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var lastSubmit = 0.0
    private var hands: [Hand?] = [nil, nil]   // left, right

    private let request: VNDetectHumanHandPoseRequest = {
        let r = VNDetectHumanHandPoseRequest()
        r.maximumHandCount = 2
        return r
    }()

    /// Keep a hand this long after it was last seen, so one missed frame doesn't
    /// make it blink.
    private static let holdSeconds = 0.3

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

    /// Current skeletons (left, right); nil for a hand that isn't visible.
    func skeletons() -> [[AlvrPose]?] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        return hands.map { hand in
            guard let hand, now - hand.time < HandTracker.holdSeconds else { return nil }
            return hand.joints
        }
    }

    /// Look for hands in a camera frame. At most ~30 times a second, and frames are
    /// skipped while the previous one is still being processed.
    func submit(image: CVPixelBuffer, intrinsics: simd_float3x3, cameraToWorld: simd_float4x4, upsideDown: Bool) {
        let now = CACurrentMediaTime()
        lock.lock()
        if busy || now - lastSubmit < 0.030 { lock.unlock(); return }
        busy = true
        lastSubmit = now
        lock.unlock()
        queue.async { [self] in
            process(image: image, intrinsics: intrinsics, cameraToWorld: cameraToWorld, upsideDown: upsideDown)
            lock.lock()
            busy = false
            lock.unlock()
        }
    }

    private func process(image: CVPixelBuffer, intrinsics: simd_float3x3, cameraToWorld: simd_float4x4, upsideDown: Bool) {
        let handler = VNImageRequestHandler(cvPixelBuffer: image, orientation: upsideDown ? .down : .up)
        do {
            try handler.perform([request])
        } catch {
            return
        }
        let size = SIMD2<Float>(Float(CVPixelBufferGetWidth(image)), Float(CVPixelBufferGetHeight(image)))
        let fx = intrinsics.columns.0.x, fy = intrinsics.columns.1.y
        let cx = intrinsics.columns.2.x, cy = intrinsics.columns.2.y
        var seen = [false, false]

        for observation in request.results ?? [] {
            guard let points = try? observation.recognizedPoints(.all) else { continue }
            var pixels: [SIMD2<Float>] = []
            var confident = 0
            for name in HandTracker.names {
                guard let point = points[name], point.confidence > 0 else { break }
                if point.confidence > 0.3 { confident += 1 }
                // Vision: 0...1 from the bottom left of the oriented image. Back to
                // pixels of the camera image (from its top left).
                var u = Float(point.location.x), v = 1 - Float(point.location.y)
                if upsideDown { u = 1 - u; v = 1 - v }
                pixels.append(SIMD2(u, v) * size)
            }
            guard pixels.count == HandTracker.names.count, confident >= 14 else { continue }

            var depth = Float.greatestFiniteMagnitude
            for (a, b, meters) in HandTracker.spans {
                let length = simd_length(pixels[a] - pixels[b])
                if length > 1 { depth = min(depth, meters * fx / length) }
            }
            guard depth > 0.1, depth < 1.2 else { continue }

            var positions = pixels.map { p -> SIMD3<Float> in
                // ARKit camera axes: x right, y up, looking along -z.
                let c = SIMD4<Float>((p.x - cx) / fx * depth, -(p.y - cy) / fy * depth, -depth, 1)
                let w = cameraToWorld * c
                return SIMD3(w.x, w.y, w.z)
            }

            let side: Int
            switch observation.chirality {
            case .left: side = 0
            case .right: side = 1
            default: continue
            }
            if seen[side] { continue }
            seen[side] = true

            let now = CACurrentMediaTime()
            lock.lock()
            // Light smoothing against jitter.
            if let old = hands[side], now - old.time < HandTracker.holdSeconds {
                for i in positions.indices { positions[i] = simd_mix(old.positions[i], positions[i], SIMD3(repeating: 0.6)) }
            }
            hands[side] = Hand(positions: positions, joints: HandTracker.skeleton(positions, left: side == 0), time: now)
            lock.unlock()
        }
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
