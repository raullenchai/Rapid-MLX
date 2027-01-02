import AVFoundation
import CoreAudio
import Foundation

/// Output audio route classification used to decide whether full-duplex
/// voice barge-in during assistant TTS is acoustically safe.
enum LiveVoiceAudioRoute: Equatable, Sendable {
    /// Built-in Mac speakers where TTS playback bleeds directly into the
    /// built-in microphone; defaults to echo-safe pause-while-speaking.
    case builtInSpeaker
    /// Headphones, AirPods/Bluetooth, USB headset, or external audio interface
    /// where acoustic feedback into the mic is isolated enough for duplex barge-in.
    case headphonesOrExternal
    case unknown

    var supportsDuplexBargeInByDefault: Bool {
        self == .headphonesOrExternal
    }
}

/// Process-wide single microphone owner so Live Voice CUA, Dictation, and Chat
/// Voice never compete for the input device simultaneously.
@MainActor
final class LiveMicrophoneArbiter {
    static let shared = LiveMicrophoneArbiter()

    private var activeOwnerID: String?
    private var releaseHandler: (@MainActor () -> Void)?

    func acquire(ownerID: String, onRevoke: @escaping @MainActor () -> Void) {
        if let current = activeOwnerID, current != ownerID {
            let revoke = releaseHandler
            activeOwnerID = nil
            releaseHandler = nil
            revoke?()
        }
        activeOwnerID = ownerID
        releaseHandler = onRevoke
    }

    func release(ownerID: String) {
        guard activeOwnerID == ownerID else { return }
        activeOwnerID = nil
        releaseHandler = nil
    }

    var currentOwnerID: String? { activeOwnerID }
}

/// Pure, deterministic 16 kHz mono float32 voice activity & utterance boundary
/// detector with a bounded 300 ms rolling pre-roll buffer.
///
/// Designed for sub-100 ms speech-onset barge-in and clean per-utterance
/// handoff to the stateless `VoiceTranscriber` subprocess.
struct LiveVoiceVAD: Sendable {
    struct Configuration: Equatable, Sendable {
        var sampleRate: Double = 16_000
        /// Pre-roll kept before speech onset so the first syllable is preserved.
        var preRollSeconds: TimeInterval = 0.30
        /// Minimum RMS threshold above noise floor to consider a frame voiced.
        var minSpeechRMS: Float = 0.018
        /// Multiplier over the adaptive ambient noise floor.
        var noiseFloorMultiplier: Float = 2.6
        /// Consecutive voiced duration required before emitting `.speechStarted`.
        var onsetHoldSeconds: TimeInterval = 0.05
        /// Trailing silence duration before closing an utterance.
        var endpointSilenceSeconds: TimeInterval = 0.36
        /// Hard cap on a single utterance so memory and ASR latency stay bounded.
        var maxUtteranceSeconds: TimeInterval = 20.0
    }

    enum EndReason: Equatable, Sendable {
        case silence
        case maxDuration
    }

    enum Output: Equatable, Sendable {
        case speechStarted(preRoll: Data)
        case speechAudio(Data)
        case speechEnded(reason: EndReason)
    }

    let config: Configuration
    private(set) var isInSpeech = false
    private var preRollSamples: [Float] = []
    private var pendingOnsetSamples: [Float] = []
    private var noiseFloorRMS: Float = 0.005
    private var voicedDuration: TimeInterval = 0
    private var silenceDuration: TimeInterval = 0
    private var utteranceDuration: TimeInterval = 0

    init(config: Configuration = Configuration()) {
        self.config = config
    }

    mutating func reset() {
        isInSpeech = false
        preRollSamples.removeAll(keepingCapacity: true)
        pendingOnsetSamples.removeAll(keepingCapacity: true)
        voicedDuration = 0
        silenceDuration = 0
        utteranceDuration = 0
    }

    /// Processes a chunk of 16 kHz mono float32 samples and returns zero or
    /// more boundary/audio events.
    mutating func process(samples: [Float], suppressOnset: Bool = false) -> [Output] {
        guard !samples.isEmpty else { return [] }
        let frameDuration = Double(samples.count) / config.sampleRate
        let rms = Self.computeRMS(samples)
        let threshold = max(config.minSpeechRMS, noiseFloorRMS * config.noiseFloorMultiplier)
        let isVoiced = rms >= threshold

        if !isInSpeech {
            if !isVoiced {
                // Smoothly track ambient noise floor while idle.
                noiseFloorRMS = noiseFloorRMS * 0.92 + rms * 0.08
                voicedDuration = 0
                pendingOnsetSamples.removeAll(keepingCapacity: true)
                appendToPreRoll(samples)
                return []
            }
            if suppressOnset {
                voicedDuration = 0
                pendingOnsetSamples.removeAll(keepingCapacity: true)
                appendToPreRoll(samples)
                return []
            }
            voicedDuration += frameDuration
            pendingOnsetSamples.append(contentsOf: samples)
            if voicedDuration >= config.onsetHoldSeconds {
                isInSpeech = true
                silenceDuration = 0
                utteranceDuration = voicedDuration
                var initial = preRollSamples
                initial.append(contentsOf: pendingOnsetSamples)
                preRollSamples.removeAll(keepingCapacity: true)
                pendingOnsetSamples.removeAll(keepingCapacity: true)
                let preRollData = Self.floatData(initial)
                return [.speechStarted(preRoll: preRollData)]
            }
            return []
        }

        // Currently inside an active utterance.
        utteranceDuration += frameDuration
        var outputs: [Output] = [.speechAudio(Self.floatData(samples))]

        if isVoiced {
            silenceDuration = 0
        } else {
            silenceDuration += frameDuration
        }

        if utteranceDuration >= config.maxUtteranceSeconds {
            isInSpeech = false
            voicedDuration = 0
            silenceDuration = 0
            utteranceDuration = 0
            outputs.append(.speechEnded(reason: .maxDuration))
        } else if silenceDuration >= config.endpointSilenceSeconds {
            isInSpeech = false
            voicedDuration = 0
            silenceDuration = 0
            utteranceDuration = 0
            outputs.append(.speechEnded(reason: .silence))
        }
        return outputs
    }

    private mutating func appendToPreRoll(_ samples: [Float]) {
        let cap = max(1, Int(config.sampleRate * config.preRollSeconds))
        preRollSamples.append(contentsOf: samples)
        if preRollSamples.count > cap {
            preRollSamples.removeFirst(preRollSamples.count - cap)
        }
    }

    static func computeRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Float = 0
        for s in samples { sumSq += s * s }
        return sqrt(sumSq / Float(samples.count))
    }

    static func floatData(_ samples: [Float]) -> Data {
        samples.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return Data() }
            return Data(bytes: base, count: buf.count * MemoryLayout<Float>.size)
        }
    }
}

/// Continuous bounded 16 kHz mono microphone capture for Live Voice CUA.
///
/// Wraps `AVAudioEngine` directly rather than accumulating an unbounded WAV
/// buffer; feeds converted 16 kHz mono float32 frames into ``LiveVoiceVAD``.
final class LiveVoiceCapture: @unchecked Sendable {
    enum CaptureError: Error, LocalizedError {
        case microphoneDenied
        case noInputDevice
        case engineStartFailed(String)

        var errorDescription: String? {
            switch self {
            case .microphoneDenied:
                return "Rapid needs microphone access for Live Voice. Enable it in System Settings → Privacy & Security → Microphone."
            case .noInputDevice:
                return "No microphone input device is available."
            case .engineStartFailed(let msg):
                return "Live microphone failed to start: \(msg)"
            }
        }
    }

    static let targetSampleRate: Double = 16_000

    private let engine = AVAudioEngine()
    private let lock = NSLock()
    private var vad: LiveVoiceVAD
    private var converter: AVAudioConverter?
    private var sourceFormat: AVAudioFormat?
    private var isRunning = false
    private var suppressOnset = false
    private var isMuted = false

    /// Delivered on the audio thread — hop to `@MainActor` before mutating UI.
    var onVADEvent: (@Sendable (LiveVoiceVAD.Output) -> Void)?
    var onLevel: (@Sendable (Float) -> Void)?

    init(vadConfiguration: LiveVoiceVAD.Configuration = .init()) {
        self.vad = LiveVoiceVAD(config: vadConfiguration)
    }

    /// Suppresses new speech-onset detection (used while assistant TTS plays on
    /// built-in speakers to prevent acoustic self-triggering).
    func setSuppressOnset(_ suppressed: Bool) {
        lock.lock()
        suppressOnset = suppressed
        if suppressed && !vad.isInSpeech {
            vad.reset()
        }
        lock.unlock()
    }

    func setMuted(_ muted: Bool) {
        lock.lock()
        isMuted = muted
        if muted { vad.reset() }
        lock.unlock()
    }

    func forceEndUtteranceIfActive() {
        lock.lock()
        let wasActive = vad.isInSpeech
        vad.reset()
        let callback = onVADEvent
        lock.unlock()
        if wasActive {
            callback?(.speechEnded(reason: .silence))
        }
    }

    func start() throws {
        guard DictationRecorder.microphoneAuthorization == .authorized else {
            throw CaptureError.microphoneDenied
        }
        lock.lock()
        let alreadyRunning = isRunning
        lock.unlock()
        guard !alreadyRunning else { return }

        let input = engine.inputNode
        let hwFormat = input.inputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0 else {
            throw CaptureError.noInputDevice
        }
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Self.targetSampleRate,
            channels: 1,
            interleaved: false
        ) else {
            throw CaptureError.noInputDevice
        }

        let conv = AVAudioConverter(from: hwFormat, to: targetFormat)
        lock.lock()
        converter = conv
        sourceFormat = hwFormat
        vad.reset()
        isRunning = true
        lock.unlock()

        // 1024 frames @ 48 kHz ≈ 21 ms latency for fast speech-onset detection.
        input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [weak self] buffer, _ in
            self?.consume(buffer)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            stop()
            throw CaptureError.engineStartFailed(error.localizedDescription)
        }
    }

    func stop() {
        lock.lock()
        let wasRunning = isRunning
        isRunning = false
        vad.reset()
        converter = nil
        sourceFormat = nil
        lock.unlock()

        if wasRunning {
            engine.inputNode.removeTap(onBus: 0)
            if engine.isRunning {
                engine.stop()
            }
        }
    }

    /// Inspects macOS's default audio output device transport type so
    /// ``LiveVoiceSession`` can default to echo-safe pause-while-speaking on
    /// built-in speakers and allow full-duplex barge-in on headphones/headsets.
    static func currentOutputRoute() -> LiveVoiceAudioRoute {
        var deviceID = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &deviceID
        ) == noErr, deviceID != 0 else {
            return .unknown
        }

        var transport: UInt32 = 0
        var tSize = UInt32(MemoryLayout<UInt32>.size)
        var tAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyTransportType,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectGetPropertyData(
            deviceID, &tAddr, 0, nil, &tSize, &transport
        ) == noErr else {
            return .unknown
        }

        switch transport {
        case kAudioDeviceTransportTypeBluetooth,
             kAudioDeviceTransportTypeBluetoothLE,
             kAudioDeviceTransportTypeUSB,
             kAudioDeviceTransportTypeDisplayPort,
             kAudioDeviceTransportTypeHDMI,
             kAudioDeviceTransportTypeAirPlay:
            return .headphonesOrExternal
        case kAudioDeviceTransportTypeBuiltIn:
            // Check whether wired headphones are plugged into the built-in jack.
            var dataSource: UInt32 = 0
            var dsSize = UInt32(MemoryLayout<UInt32>.size)
            var dsAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyDataSource,
                mScope: kAudioDevicePropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectGetPropertyData(
                deviceID, &dsAddr, 0, nil, &dsSize, &dataSource
            ) == noErr {
                // 'hdpn' (0x6864706E) == wired headphones on Apple built-in audio.
                if dataSource == 0x6864_706E {
                    return .headphonesOrExternal
                }
            }
            return .builtInSpeaker
        default:
            return .unknown
        }
    }

    private func consume(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        let running = isRunning
        let muted = isMuted
        let conv = converter
        let srcFmt = sourceFormat
        lock.unlock()

        guard running, !muted, let conv, let srcFmt,
              srcFmt.sampleRate == buffer.format.sampleRate
        else {
            onLevel?(0)
            return
        }

        let ratio = Self.targetSampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let output = AVAudioPCMBuffer(
            pcmFormat: conv.outputFormat,
            frameCapacity: capacity
        ) else { return }

        final class OneShot: @unchecked Sendable { var used = false }
        let oneShot = OneShot()
        var err: NSError?
        conv.convert(to: output, error: &err) { _, status in
            if oneShot.used {
                status.pointee = .noDataNow
                return nil
            }
            oneShot.used = true
            status.pointee = .haveData
            return buffer
        }
        guard err == nil,
              output.frameLength > 0,
              let ptr = output.floatChannelData?[0]
        else { return }

        let count = Int(output.frameLength)
        let samples = Array(UnsafeBufferPointer(start: ptr, count: count))
        var peak: Float = 0
        for s in samples { peak = max(peak, abs(s)) }
        onLevel?(peak)

        lock.lock()
        let outputs = vad.process(samples: samples, suppressOnset: suppressOnset)
        let callback = onVADEvent
        lock.unlock()

        for event in outputs {
            callback?(event)
        }
    }
}
