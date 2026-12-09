import Foundation
import UIKit
import XCTest

/// Plugin-owned, zero-target-code-modification XCUITest Touch Bridge for Customer Simulator.
///
/// Communicates with the host MCP server over loopback `127.0.0.1` using a per-session bearer
/// token (`CS_BRIDGE_URL`, `CS_BRIDGE_TOKEN`). Can drive ANY installed iOS/iPadOS Simulator app
/// (SwiftUI, UIKit, React Native, Flutter, or `com.apple.mobilesafari`) via real touch gestures
/// (tap, double-tap, long-press, swipe/drag, pinch, two-finger rotate, iOS keyboard typing)
/// while exposing fast single-IPC accessibility snapshots (`app.snapshot()`) strictly for the
/// Observer and Layer-2 pre-tap safety guardrails.
final class CustomerSimTouchBridgeTests: XCTestCase {

    private var activeBundleId: String = "com.apple.mobilesafari"
    private let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
    private let minTouchTargetPt: Double = 44.0

    override func setUpWithError() throws {
        continueAfterFailure = true
    }

    func testCustomerSimulatorBridge() throws {
        let env = ProcessInfo.processInfo.environment
        guard let baseURLString = env["CS_BRIDGE_URL"], !baseURLString.isEmpty,
              let baseURL = URL(string: baseURLString) else {
            // Allow `xcodebuild build-for-testing` / smoke invocation without bridge env to exit cleanly.
            XCTContext.runActivity(named: "No CS_BRIDGE_URL set; idle check passed") { _ in }
            return
        }
        let token = env["CS_BRIDGE_TOKEN"] ?? ""
        if let initialBundle = env["CS_TARGET_BUNDLE_ID"], !initialBundle.isEmpty {
            activeBundleId = initialBundle
        }

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 35
        cfg.timeoutIntervalForResource = 60
        let session = URLSession(configuration: cfg)

        let pollURL = baseURL.appendingPathComponent("poll")
        let resultURL = baseURL.appendingPathComponent("result")
        var consecutiveErrors = 0

        while true {
            var req = URLRequest(url: pollURL)
            req.httpMethod = "GET"
            req.setValue(token, forHTTPHeaderField: "X-CS-Token")

            let (statusCode, data, err) = syncRequest(session: session, request: req)
            if err != nil {
                consecutiveErrors += 1
                if consecutiveErrors >= 6 {
                    break
                }
                Thread.sleep(forTimeInterval: 0.4)
                continue
            }
            consecutiveErrors = 0

            if statusCode == 204 || data == nil || data!.isEmpty {
                continue
            }
            if statusCode == 410 {
                // Host signaled bridge shutdown
                break
            }
            guard statusCode == 200,
                  let rawData = data,
                  let cmd = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any],
                  let cmdId = cmd["id"] as? String,
                  let action = cmd["action"] as? String else {
                Thread.sleep(forTimeInterval: 0.15)
                continue
            }

            let params = (cmd["params"] as? [String: Any]) ?? [:]
            if let bid = params["bundleId"] as? String, !bid.isEmpty {
                activeBundleId = bid
            }

            if action == "shutdown" {
                postResult(session: session, url: resultURL, token: token, payload: [
                    "id": cmdId,
                    "ok": true,
                    "result": ["status": "shutting_down"],
                    "latencyMs": 0,
                ])
                break
            }

            let t0 = CFAbsoluteTimeGetCurrent()
            var responsePayload: [String: Any]
            do {
                let res = try executeCommand(action: action, params: params)
                let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - t0) * 1000.0).rounded())
                responsePayload = [
                    "id": cmdId,
                    "ok": true,
                    "result": res,
                    "latencyMs": elapsedMs,
                ]
            } catch {
                let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - t0) * 1000.0).rounded())
                responsePayload = [
                    "id": cmdId,
                    "ok": false,
                    "error": error.localizedDescription,
                    "latencyMs": elapsedMs,
                ]
            }

            postResult(session: session, url: resultURL, token: token, payload: responsePayload)
        }
    }

    // MARK: - HTTP Sync Helpers

    private func syncRequest(session: URLSession, request: URLRequest) -> (Int, Data?, Error?) {
        let sem = DispatchSemaphore(value: 0)
        var status = 0
        var outData: Data?
        var outErr: Error?
        let task = session.dataTask(with: request) { data, response, error in
            if let http = response as? HTTPURLResponse {
                status = http.statusCode
            }
            outData = data
            outErr = error
            sem.signal()
        }
        task.resume()
        _ = sem.wait(timeout: .now() + 40.0)
        return (status, outData, outErr)
    }

    private func postResult(session: URLSession, url: URL, token: String, payload: [String: Any]) {
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(token, forHTTPHeaderField: "X-CS-Token")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload, options: [])
        _ = syncRequest(session: session, request: req)
    }

    // MARK: - Command Dispatch

    private func targetApp(_ params: [String: Any]) -> XCUIApplication {
        let bid = (params["bundleId"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolved = (bid != nil && !bid!.isEmpty) ? bid! : activeBundleId
        return XCUIApplication(bundleIdentifier: resolved)
    }

    private func screenFrame(for app: XCUIApplication) -> CGRect {
        let bounds = UIScreen.main.bounds
        if bounds.width > 10 && bounds.height > 10 {
            return bounds
        }
        if app.state == .runningForeground {
            let appFrame = app.frame
            if appFrame.width > 10 && appFrame.height > 10 {
                return appFrame
            }
        }
        return CGRect(x: 0, y: 0, width: 393, height: 852)
    }

    private func resolvePoint(params: [String: Any], app: XCUIApplication, xKey: String = "x", yKey: String = "y") -> CGPoint? {
        guard let rawX = numberParam(params, xKey), let rawY = numberParam(params, yKey) else {
            return nil
        }
        let frame = screenFrame(for: app)
        let normalized = (params["normalized"] as? Bool) ?? (rawX >= 0.0 && rawX <= 1.0 && rawY >= 0.0 && rawY <= 1.0)
        if normalized {
            return CGPoint(
                x: frame.minX + rawX * frame.width,
                y: frame.minY + rawY * frame.height
            )
        }
        return CGPoint(x: rawX, y: rawY)
    }

    private func numberParam(_ params: [String: Any], _ key: String) -> Double? {
        if let d = params[key] as? Double { return d }
        if let i = params[key] as? Int { return Double(i) }
        if let n = params[key] as? NSNumber { return n.doubleValue }
        return nil
    }

    private func orientationName(_ o: UIDeviceOrientation) -> String {
        switch o {
        case .portrait: return "portrait"
        case .portraitUpsideDown: return "portraitUpsideDown"
        case .landscapeLeft: return "landscapeLeft"
        case .landscapeRight: return "landscapeRight"
        default: return "unknown"
        }
    }

    private func executeCommand(action: String, params: [String: Any]) throws -> [String: Any] {
        let app = targetApp(params)

        switch action {
        case "ping":
            let state = app.state
            let frame = screenFrame(for: app)
            let kbVisible = state == .runningForeground ? (app.keyboards.count > 0) : false
            return [
                "status": "ready",
                "bundleId": activeBundleId,
                "appState": appStateName(state),
                "screen": [
                    "widthPt": round1(frame.width),
                    "heightPt": round1(frame.height),
                    "scale": round1(UIScreen.main.scale),
                ],
                "orientation": orientationName(XCUIDevice.shared.orientation),
                "keyboardVisible": kbVisible,
            ]

        case "launch_app":
            app.launch()
            let frame = screenFrame(for: app)
            return [
                "status": "launched",
                "bundleId": activeBundleId,
                "appState": appStateName(app.state),
                "screen": ["widthPt": round1(frame.width), "heightPt": round1(frame.height)],
            ]

        case "activate_app":
            app.activate()
            let frame = screenFrame(for: app)
            return [
                "status": "activated",
                "bundleId": activeBundleId,
                "appState": appStateName(app.state),
                "screen": ["widthPt": round1(frame.width), "heightPt": round1(frame.height)],
            ]

        case "terminate_app":
            app.terminate()
            return [
                "status": "terminated",
                "bundleId": activeBundleId,
                "appState": appStateName(app.state),
            ]

        case "snapshot_ax":
            let maxNodes = (params["maxNodes"] as? Int) ?? 180
            let minTargetPt = numberParam(params, "minTouchTargetPt") ?? minTouchTargetPt
            return buildSnapshotSummary(for: app, maxNodes: maxNodes, minTargetPt: minTargetPt)

        case "inspect_target":
            return inspectTarget(app: app, params: params)

        case "tap":
            return try performTap(app: app, params: params, mode: "tap")

        case "double_tap":
            return try performTap(app: app, params: params, mode: "double_tap")

        case "long_press":
            return try performTap(app: app, params: params, mode: "long_press")

        case "rapid_tap":
            return try performRapidTap(app: app, params: params)

        case "swipe":
            return try performSwipe(app: app, params: params)

        case "pinch":
            let scale = numberParam(params, "scale") ?? 1.6
            let velocity = numberParam(params, "velocity") ?? (scale >= 1.0 ? 1.5 : -1.5)
            if let label = params["label"] as? String, !label.isEmpty,
               let el = findElement(in: app, label: label, identifier: params["identifier"] as? String, index: (params["index"] as? Int) ?? 0) {
                el.pinch(withScale: CGFloat(scale), velocity: CGFloat(velocity))
                return ["status": "pinched", "target": label, "scale": scale, "velocity": velocity]
            }
            let target = app.windows.firstMatch.exists ? app.windows.firstMatch : app
            target.pinch(withScale: CGFloat(scale), velocity: CGFloat(velocity))
            return ["status": "pinched", "target": "window", "scale": scale, "velocity": velocity]

        case "rotate_gesture":
            let rotation = numberParam(params, "rotation") ?? 0.785
            let velocity = numberParam(params, "velocity") ?? 1.0
            let target = app.windows.firstMatch.exists ? app.windows.firstMatch : app
            target.rotate(CGFloat(rotation), withVelocity: CGFloat(velocity))
            return ["status": "rotated_gesture", "rotationRad": rotation, "velocity": velocity]

        case "type_text":
            return try performTypeText(app: app, params: params)

        case "press_key":
            return performPressKey(app: app, params: params)

        case "set_orientation":
            let target = ((params["orientation"] as? String) ?? "portrait").lowercased()
            switch target {
            case "landscape", "landscapeleft", "landscape-left":
                XCUIDevice.shared.orientation = .landscapeLeft
            case "landscaperight", "landscape-right":
                XCUIDevice.shared.orientation = .landscapeRight
            case "portraitupsidedown", "upside-down":
                XCUIDevice.shared.orientation = .portraitUpsideDown
            default:
                XCUIDevice.shared.orientation = .portrait
            }
            Thread.sleep(forTimeInterval: 0.35)
            let frame = screenFrame(for: app)
            return [
                "status": "orientation_updated",
                "orientation": orientationName(XCUIDevice.shared.orientation),
                "screen": ["widthPt": round1(frame.width), "heightPt": round1(frame.height)],
            ]

        default:
            throw NSError(
                domain: "CustomerSimTouchBridge",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported action: \(action)"]
            )
        }
    }

    // MARK: - Touch Actions

    private func performTap(app: XCUIApplication, params: [String: Any], mode: String) throws -> [String: Any] {
        let duration = numberParam(params, "duration") ?? 0.8
        let label = (params["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let identifier = (params["identifier"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let index = (params["index"] as? Int) ?? 0

        if let pt = resolvePoint(params: params, app: app) {
            let origin = app.coordinate(withNormalizedOffset: CGVector(dx: 0, dy: 0))
            let coord = origin.withOffset(CGVector(dx: pt.x, dy: pt.y))
            switch mode {
            case "double_tap": coord.doubleTap()
            case "long_press": coord.press(forDuration: duration)
            default: coord.tap()
            }
            return [
                "status": mode,
                "mode": "coordinate",
                "point": ["x": round1(pt.x), "y": round1(pt.y)],
                "keyboardVisible": keyboardInfo(for: app).visible,
            ]
        }

        guard (label != nil && !label!.isEmpty) || (identifier != nil && !identifier!.isEmpty) else {
            throw NSError(
                domain: "CustomerSimTouchBridge",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "\(mode) requires either (x, y) coordinates or label/identifier"]
            )
        }

        // Check foreground app first, then springboard alerts (system sheets/prompts)
        let el = findElement(in: app, label: label, identifier: identifier, index: index)
            ?? findElement(in: springboard, label: label, identifier: identifier, index: index)

        guard let target = el, target.exists else {
            return [
                "status": "not_found",
                "mode": "label",
                "requestedLabel": label ?? "",
                "requestedIdentifier": identifier ?? "",
            ]
        }

        let f = target.frame
        let minTargetPt = numberParam(params, "minTouchTargetPt") ?? minTouchTargetPt
        let under44 = (f.width > 0 && f.width < 44.0) || (f.height > 0 && f.height < 44.0)
        let underMin = (f.width > 0 && f.width < minTargetPt) || (f.height > 0 && f.height < minTargetPt)
        if target.isHittable {
            switch mode {
            case "double_tap": target.doubleTap()
            case "long_press": target.press(forDuration: duration)
            default: target.tap()
            }
        } else {
            // Fallback coordinate tap at element center so even partially obscured controls can be tested realistically
            let origin = app.coordinate(withNormalizedOffset: CGVector(dx: 0, dy: 0))
            let coord = origin.withOffset(CGVector(dx: f.midX, dy: f.midY))
            switch mode {
            case "double_tap": coord.doubleTap()
            case "long_press": coord.press(forDuration: duration)
            default: coord.tap()
            }
        }

        return [
            "status": mode,
            "mode": "label",
            "matchedLabel": target.label,
            "matchedIdentifier": target.identifier,
            "wasHittable": target.isHittable,
            "under44pt": under44,
            "underMinTarget": underMin,
            "minTouchTargetPt": minTargetPt,
            "frame": frameDict(f),
            "keyboardVisible": keyboardInfo(for: app).visible,
        ]
    }

    private func performRapidTap(app: XCUIApplication, params: [String: Any]) throws -> [String: Any] {
        let count = max(2, min(6, (params["count"] as? Int) ?? 3))
        let intervalMs = max(30.0, min(400.0, numberParam(params, "intervalMs") ?? 90.0))
        let origin = app.coordinate(withNormalizedOffset: CGVector(dx: 0, dy: 0))
        var pt = resolvePoint(params: params, app: app)
        var matchedLabel = ""

        if pt == nil {
            let label = (params["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let identifier = (params["identifier"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let index = (params["index"] as? Int) ?? 0
            if let el = findElement(in: app, label: label, identifier: identifier, index: index), el.exists {
                let f = el.frame
                pt = CGPoint(x: f.midX, y: f.midY)
                matchedLabel = el.label
            }
        }

        guard let tapPt = pt else {
            return ["status": "not_found", "mode": "rapid_tap", "count": count]
        }

        let coord = origin.withOffset(CGVector(dx: tapPt.x, dy: tapPt.y))
        for i in 0..<count {
            coord.tap()
            if i + 1 < count {
                Thread.sleep(forTimeInterval: intervalMs / 1000.0)
            }
        }

        return [
            "status": "rapid_tap",
            "count": count,
            "intervalMs": intervalMs,
            "matchedLabel": matchedLabel,
            "point": ["x": round1(tapPt.x), "y": round1(tapPt.y)],
            "keyboardVisible": keyboardInfo(for: app).visible,
        ]
    }

    private func performSwipe(app: XCUIApplication, params: [String: Any]) throws -> [String: Any] {
        let frame = screenFrame(for: app)
        let origin = app.coordinate(withNormalizedOffset: CGVector(dx: 0, dy: 0))
        let holdDuration = numberParam(params, "holdDuration") ?? 0.05
        let dropEarlyRatio = max(0.25, min(1.0, numberParam(params, "dropEarlyRatio") ?? 1.0))

        var startPt: CGPoint
        var endPt: CGPoint

        if let p1 = resolvePoint(params: params, app: app, xKey: "fromX", yKey: "fromY"),
           let p2 = resolvePoint(params: params, app: app, xKey: "toX", yKey: "toY") {
            startPt = p1
            endPt = p2
        } else {
            let dir = ((params["direction"] as? String) ?? "up").lowercased()
            let cx = frame.midX
            let cy = frame.midY
            switch dir {
            case "down":
                startPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.28)
                endPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.78)
            case "left":
                startPt = CGPoint(x: frame.minX + frame.width * 0.82, y: cy)
                endPt = CGPoint(x: frame.minX + frame.width * 0.18, y: cy)
            case "right":
                startPt = CGPoint(x: frame.minX + frame.width * 0.18, y: cy)
                endPt = CGPoint(x: frame.minX + frame.width * 0.82, y: cy)
            case "edge-back", "back":
                startPt = CGPoint(x: frame.minX + max(4.0, frame.width * 0.02), y: cy)
                endPt = CGPoint(x: frame.minX + frame.width * 0.78, y: cy)
            case "pull-to-refresh", "refresh":
                startPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.22)
                endPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.75)
            default: // "up" (scroll down the page!)
                startPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.74)
                endPt = CGPoint(x: cx, y: frame.minY + frame.height * 0.24)
            }
        }

        if dropEarlyRatio < 0.999 {
            endPt = CGPoint(
                x: startPt.x + (endPt.x - startPt.x) * CGFloat(dropEarlyRatio),
                y: startPt.y + (endPt.y - startPt.y) * CGFloat(dropEarlyRatio)
            )
        }

        let startCoord = origin.withOffset(CGVector(dx: startPt.x, dy: startPt.y))
        let endCoord = origin.withOffset(CGVector(dx: endPt.x, dy: endPt.y))
        startCoord.press(forDuration: holdDuration, thenDragTo: endCoord)

        return [
            "status": "swiped",
            "from": ["x": round1(startPt.x), "y": round1(startPt.y)],
            "to": ["x": round1(endPt.x), "y": round1(endPt.y)],
            "holdDuration": holdDuration,
            "dropEarlyRatio": dropEarlyRatio,
        ]
    }

    private func performTypeText(app: XCUIApplication, params: [String: Any]) throws -> [String: Any] {
        guard let text = params["text"] as? String else {
            throw NSError(
                domain: "CustomerSimTouchBridge",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "type_text requires 'text' string"]
            )
        }
        let clearFirst = (params["clearFirst"] as? Bool) ?? false
        let submit = (params["submit"] as? Bool) ?? false
        let label = (params["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let identifier = (params["identifier"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)

        var targetEl: XCUIElement?
        if let pt = resolvePoint(params: params, app: app) {
            let origin = app.coordinate(withNormalizedOffset: CGVector(dx: 0, dy: 0))
            origin.withOffset(CGVector(dx: pt.x, dy: pt.y)).tap()
            Thread.sleep(forTimeInterval: 0.25)
        } else if (label != nil && !label!.isEmpty) || (identifier != nil && !identifier!.isEmpty) {
            targetEl = findElement(in: app, label: label, identifier: identifier, index: (params["index"] as? Int) ?? 0)
            if let el = targetEl, el.exists {
                el.tap()
                Thread.sleep(forTimeInterval: 0.25)
            }
        }

        if clearFirst {
            if let el = targetEl, let val = el.value as? String, !val.isEmpty {
                let deleteStr = String(repeating: XCUIKeyboardKey.delete.rawValue, count: min(val.count + 4, 80))
                el.typeText(deleteStr)
            } else {
                app.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: 24))
            }
        }

        let payload = submit ? "\(text)\n" : text
        if let el = targetEl, el.exists {
            el.typeText(payload)
        } else {
            app.typeText(payload)
        }

        let kb = keyboardInfo(for: app)
        return [
            "status": "typed",
            "charCount": text.count,
            "submitted": submit,
            "keyboardVisible": kb.visible,
            "keyboardFrame": kb.frameDict as Any,
        ]
    }

    private func performPressKey(app: XCUIApplication, params: [String: Any]) -> [String: Any] {
        let key = ((params["key"] as? String) ?? "return").lowercased()
        switch key {
        case "home":
            XCUIDevice.shared.press(.home)
        case "delete", "backspace":
            app.typeText(XCUIKeyboardKey.delete.rawValue)
        case "escape", "esc":
            app.typeText(XCUIKeyboardKey.escape.rawValue)
        case "tab":
            app.typeText(XCUIKeyboardKey.tab.rawValue)
        case "space":
            app.typeText(" ")
        default:
            app.typeText("\n")
        }
        return ["status": "key_pressed", "key": key]
    }

    // MARK: - Single-IPC Accessibility Snapshot & Pre-Tap Safety Inspection

    private func findElement(in root: XCUIApplication, label: String?, identifier: String?, index: Int) -> XCUIElement? {
        if let id = identifier, !id.isEmpty {
            let q = root.descendants(matching: .any).matching(identifier: id)
            if q.count > index { return q.element(boundBy: index) }
            if q.firstMatch.exists { return q.firstMatch }
        }
        if let lbl = label, !lbl.isEmpty {
            // 1. Exact label/title match
            let exactPred = NSPredicate(format: "label ==[c] %@ OR title ==[c] %@", lbl, lbl)
            let exact = root.descendants(matching: .any).matching(exactPred)
            if exact.count > index { return exact.element(boundBy: index) }
            if exact.firstMatch.exists { return exact.firstMatch }

            // 2. Substring match
            let containsPred = NSPredicate(format: "label CONTAINS[cd] %@ OR title CONTAINS[cd] %@", lbl, lbl)
            let partial = root.descendants(matching: .any).matching(containsPred)
            if partial.count > index { return partial.element(boundBy: index) }
            if partial.firstMatch.exists { return partial.firstMatch }
        }
        return nil
    }

    private func keyboardInfo(for app: XCUIApplication) -> (visible: Bool, frame: CGRect, frameDict: [String: Any]?) {
        guard app.state == .runningForeground else {
            return (false, .zero, nil)
        }
        if app.keyboards.count > 0 {
            let kb = app.keyboards.firstMatch
            if kb.frame.height > 20 {
                return (true, kb.frame, frameDict(kb.frame))
            }
        }
        return (false, .zero, nil)
    }

    private func buildSnapshotSummary(for app: XCUIApplication, maxNodes: Int, minTargetPt: Double = 44.0) -> [String: Any] {
        let frame = screenFrame(for: app)
        let kb = keyboardInfo(for: app)
        var elements: [[String: Any]] = []
        var smallTargets: [[String: Any]] = []
        var keyboardOccluded: [[String: Any]] = []
        var alerts: [[String: Any]] = []

        if let rootSnap = try? app.snapshot() {
            collectNodes(
                from: rootSnap,
                screenBounds: frame,
                keyboardFrame: kb.visible ? kb.frame : nil,
                maxNodes: maxNodes,
                minTargetPt: minTargetPt,
                elements: &elements,
                smallTargets: &smallTargets,
                keyboardOccluded: &keyboardOccluded,
                alerts: &alerts
            )
        }

        // Also capture system SpringBoard alerts (Face ID / Apple Pay / Permissions / Confirmations)
        if springboard.alerts.count > 0, let sbSnap = try? springboard.snapshot() {
            collectAlerts(from: sbSnap, alerts: &alerts)
        }

        return [
            "bundleId": activeBundleId,
            "appState": appStateName(app.state),
            "orientation": orientationName(XCUIDevice.shared.orientation),
            "screen": [
                "widthPt": round1(frame.width),
                "heightPt": round1(frame.height),
                "scale": round1(UIScreen.main.scale),
            ],
            "minTouchTargetPt": minTargetPt,
            "keyboardVisible": kb.visible,
            "keyboardFrame": kb.frameDict as Any,
            "elementCount": elements.count,
            "elements": elements,
            "smallTouchTargetsUnder44pt": smallTargets,
            "smallTouchTargetsUnderMinPt": smallTargets,
            "keyboardOccludedControls": keyboardOccluded,
            "activeAlertsAndSheets": alerts,
        ]
    }

    private func inspectTarget(app: XCUIApplication, params: [String: Any]) -> [String: Any] {
        let label = (params["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let identifier = (params["identifier"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let point = resolvePoint(params: params, app: app)

        var hits: [[String: Any]] = []
        var alerts: [[String: Any]] = []

        if app.state == .runningForeground, let rootSnap = try? app.snapshot() {
            findSnapshotHits(
                node: rootSnap,
                point: point,
                label: label,
                identifier: identifier,
                hits: &hits
            )
            collectAlerts(from: rootSnap, alerts: &alerts)
        }
        if springboard.alerts.count > 0, let sbSnap = try? springboard.snapshot() {
            findSnapshotHits(
                node: sbSnap,
                point: point,
                label: label,
                identifier: identifier,
                hits: &hits
            )
            collectAlerts(from: sbSnap, alerts: &alerts)
        }

        // Sort smallest containing element first (most specific control under finger!)
        hits.sort { a, b in
            let fa = (a["area"] as? Double) ?? 1e9
            let fb = (b["area"] as? Double) ?? 1e9
            return fa < fb
        }

        return [
            "bundleId": activeBundleId,
            "point": point != nil ? ["x": round1(point!.x), "y": round1(point!.y)] : NSNull(),
            "matchedElements": Array(hits.prefix(6)),
            "activeAlertsAndSheets": alerts,
        ]
    }

    private func findSnapshotHits(
        node: XCUIElementSnapshot,
        point: CGPoint?,
        label: String?,
        identifier: String?,
        hits: inout [[String: Any]]
    ) {
        let f = node.frame
        let lbl = node.label.trimmingCharacters(in: .whitespacesAndNewlines)
        let ttl = node.title.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = node.identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasText = !lbl.isEmpty || !ttl.isEmpty || !id.isEmpty

        var matched = false
        if let pt = point, f.width > 0, f.height > 0, f.contains(pt), hasText {
            matched = true
        }
        if let q = label, !q.isEmpty {
            if lbl.localizedCaseInsensitiveContains(q) || ttl.localizedCaseInsensitiveContains(q) {
                matched = true
            }
        }
        if let qid = identifier, !qid.isEmpty, id.caseInsensitiveCompare(qid) == .orderedSame {
            matched = true
        }

        if matched {
            let under44 = (f.width > 0 && f.width < minTouchTargetPt) || (f.height > 0 && f.height < minTouchTargetPt)
            hits.append([
                "label": lbl,
                "title": ttl,
                "identifier": id,
                "type": elementTypeName(node.elementType),
                "isEnabled": node.isEnabled,
                "frame": frameDict(f),
                "area": round1(f.width * f.height),
                "under44pt": under44,
            ])
        }

        for child in node.children {
            findSnapshotHits(node: child, point: point, label: label, identifier: identifier, hits: &hits)
        }
    }

    private func collectNodes(
        from node: XCUIElementSnapshot,
        screenBounds: CGRect,
        keyboardFrame: CGRect?,
        maxNodes: Int,
        minTargetPt: Double,
        elements: inout [[String: Any]],
        smallTargets: inout [[String: Any]],
        keyboardOccluded: inout [[String: Any]],
        alerts: inout [[String: Any]]
    ) {
        if elements.count >= maxNodes { return }

        let type = node.elementType
        let f = node.frame
        let lbl = node.label.trimmingCharacters(in: .whitespacesAndNewlines)
        let ttl = node.title.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = node.identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        let val = (node.value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

        if type == .alert || type == .sheet || type == .dialog {
            alerts.append([
                "type": elementTypeName(type),
                "label": lbl,
                "title": ttl,
                "frame": frameDict(f),
            ])
        }

        let interactive = isInteractiveType(type)
        let visible = f.width > 1 && f.height > 1 && f.intersects(screenBounds)
        let meaningful = visible && (interactive || !lbl.isEmpty || !ttl.isEmpty || !val.isEmpty)

        if meaningful && type != .window && type != .application && type != .other {
            let underMin = interactive && (f.width < minTargetPt || f.height < minTargetPt)
            let entry: [String: Any] = [
                "type": elementTypeName(type),
                "label": lbl,
                "title": ttl,
                "identifier": id,
                "value": String(val.prefix(80)),
                "isEnabled": node.isEnabled,
                "interactive": interactive,
                "under44pt": interactive && (f.width < 44.0 || f.height < 44.0),
                "underMinTarget": underMin,
                "frame": frameDict(f),
            ]
            elements.append(entry)

            if underMin {
                smallTargets.append([
                    "type": elementTypeName(type),
                    "label": !lbl.isEmpty ? lbl : (!ttl.isEmpty ? ttl : id),
                    "widthPt": round1(f.width),
                    "heightPt": round1(f.height),
                    "minRequiredPt": minTargetPt,
                    "frame": frameDict(f),
                ])
            }
            if interactive, let kbF = keyboardFrame, f.intersects(kbF), type != .key && type != .keyboard {
                keyboardOccluded.append([
                    "type": elementTypeName(type),
                    "label": !lbl.isEmpty ? lbl : (!ttl.isEmpty ? ttl : id),
                    "frame": frameDict(f),
                ])
            }
        }

        for child in node.children {
            if elements.count >= maxNodes { break }
            collectNodes(
                from: child,
                screenBounds: screenBounds,
                keyboardFrame: keyboardFrame,
                maxNodes: maxNodes,
                minTargetPt: minTargetPt,
                elements: &elements,
                smallTargets: &smallTargets,
                keyboardOccluded: &keyboardOccluded,
                alerts: &alerts
            )
        }
    }

    private func collectAlerts(from node: XCUIElementSnapshot, alerts: inout [[String: Any]]) {
        if node.elementType == .alert || node.elementType == .sheet || node.elementType == .dialog {
            var buttons: [String] = []
            for child in node.children {
                collectButtonLabels(node: child, out: &buttons)
            }
            alerts.append([
                "type": elementTypeName(node.elementType),
                "label": node.label,
                "title": node.title,
                "buttons": buttons,
                "frame": frameDict(node.frame),
            ])
        }
        for child in node.children {
            collectAlerts(from: child, alerts: &alerts)
        }
    }

    private func collectButtonLabels(node: XCUIElementSnapshot, out: inout [String]) {
        if node.elementType == .button {
            let lbl = node.label.trimmingCharacters(in: .whitespacesAndNewlines)
            if !lbl.isEmpty { out.append(lbl) }
        }
        for child in node.children {
            collectButtonLabels(node: child, out: &out)
        }
    }

    private func isInteractiveType(_ t: XCUIElement.ElementType) -> Bool {
        switch t {
        case .button, .link, .textField, .secureTextField, .textView, .searchField,
             .switch, .toggle, .checkBox, .slider, .stepper, .picker, .pickerWheel,
             .segmentedControl, .tab, .cell, .menuItem, .popUpButton:
            return true
        default:
            return false
        }
    }

    private func elementTypeName(_ t: XCUIElement.ElementType) -> String {
        switch t {
        case .button: return "button"
        case .staticText: return "staticText"
        case .textField: return "textField"
        case .secureTextField: return "secureTextField"
        case .textView: return "textView"
        case .searchField: return "searchField"
        case .link: return "link"
        case .image: return "image"
        case .switch: return "switch"
        case .toggle: return "toggle"
        case .slider: return "slider"
        case .stepper: return "stepper"
        case .picker, .pickerWheel: return "picker"
        case .segmentedControl: return "segmentedControl"
        case .tab: return "tab"
        case .tabBar: return "tabBar"
        case .navigationBar: return "navigationBar"
        case .toolbar: return "toolbar"
        case .cell: return "cell"
        case .table: return "table"
        case .collectionView: return "collectionView"
        case .scrollView: return "scrollView"
        case .webView: return "webView"
        case .alert: return "alert"
        case .sheet: return "sheet"
        case .dialog: return "dialog"
        case .keyboard: return "keyboard"
        case .key: return "key"
        default: return "element(\(t.rawValue))"
        }
    }

    private func appStateName(_ state: XCUIApplication.State) -> String {
        switch state {
        case .notRunning: return "notRunning"
        case .runningBackgroundSuspended: return "backgroundSuspended"
        case .runningBackground: return "background"
        case .runningForeground: return "foreground"
        default: return "unknown"
        }
    }

    private func frameDict(_ r: CGRect) -> [String: Double] {
        [
            "x": round1(r.origin.x),
            "y": round1(r.origin.y),
            "w": round1(r.size.width),
            "h": round1(r.size.height),
        ]
    }

    private func round1(_ v: CGFloat) -> Double {
        (Double(v) * 10.0).rounded() / 10.0
    }
}
