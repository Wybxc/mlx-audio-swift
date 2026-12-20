import Foundation
import Hub
import MLX
import MLXAudioCodecs
import MLXAudioCore
import MLXNN
import Testing
import Tokenizers

@testable import MLXAudioTTS

// Goldens come from the Python mlx-audio implementation (irodori_tts) run on the same
// tiny configurations. Parameters are filled by shape-only deterministic rules
// so both sides agree without a key mapping.

/// scale·(0.05·sin(0.37·i + 0.13·(n mod 97)) + 0.02·cos(0.11·i)) over the flattened parameter.
private func irodoriTestFill(_ module: Module, scale: Float = 1) {
    let filled = module.parameters().flattened().map { key, p -> (String, MLXArray) in
        let n = p.size
        let i = MLXArray(0 ..< n).asType(.float32)
        let v = 0.05 * MLX.sin(i * 0.37 + Float(n % 97) * 0.13) + 0.02 * MLX.cos(i * 0.11)
        return (key, (scale * v).reshaped(p.shape))
    }
    module.update(parameters: ModuleParameters.unflattened(filled))
}

private func irodoriTestDecode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(type, from: Data(json.utf8))
}

private let tinyModernBertJSON = """
    {"model_type": "modernbert", "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
     "num_hidden_layers": 4, "num_attention_heads": 2, "global_attn_every_n_layers": 3,
     "local_attention": 4, "norm_bias": false, "attention_bias": false, "mlp_bias": false,
     "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 160000.0},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}}
    """

/// Tiny v4.1-MF DiT: pretrained (ModernBERT) text/caption encoder, residual_mlp
/// projectors, speaker patch size 4, MeanFlow delta conditioning.
private func tinyMeanFlowDiTConfig() throws -> IrodoriDiTConfig {
    var cfg = IrodoriDiTConfig()
    cfg.flowParameterization = "meanflow"
    cfg.latentDim = 4
    cfg.modelDim = 32
    cfg.numLayers = 2
    cfg.numHeads = 4
    cfg.mlpRatio = 2
    cfg.textMlpRatio = 2
    cfg.speakerMlpRatio = 2
    cfg.textVocabSize = 32
    cfg.textDim = 16
    cfg.textLayers = 1
    cfg.textHeads = 2
    cfg.textEncoderType = "pretrained"
    cfg.textEncoderConfig = try irodoriTestDecode(IrodoriModernBertConfig.self, tinyModernBertJSON)
    cfg.pretrainedProjectorType = "residual_mlp"
    cfg.speakerDim = 16
    cfg.speakerLayers = 1
    cfg.speakerHeads = 2
    cfg.speakerPatchSize = 4
    cfg.timestepEmbedDim = 16
    cfg.adalnRank = 4
    cfg.useCaptionCondition = true
    cfg.useSpeakerCondition = true
    cfg.captionVocabSize = 32
    cfg.captionDim = 16
    cfg.useDurationPredictor = false
    return cfg
}

private func expectClose(_ got: MLXArray, _ want: [Float], atol: Float = 1e-4) {
    let values = got.asType(.float32).asArray(Float.self)
    #expect(values.count == want.count)
    let maxDiff = zip(values, want).map { abs($0 - $1) }.max() ?? .infinity
    #expect(maxDiff <= atol, "max |Δ| = \(maxDiff)")
}

private func tinyIrodoriWithCodec(v5: Bool = false, meanFlow: Bool = false) throws -> IrodoriTTSModel {
    var config = IrodoriTTSConfig()
    config.dit = try tinyMeanFlowDiTConfig()
    config.maxTextLength = 8
    config.maxCaptionLength = 8
    config.audioDownsampleFactor = 2
    config.sampler.numSteps = 2
    config.sampler.sequenceLength = 24
    if v5 {
        config.modelVersion = 5
        config.dit.flowParameterization = meanFlow ? "meanflow" : "rf_velocity"
        config.dit.prefixDim = 16
        config.dit.prefixHeads = 2
        config.dit.prefixLayers = 1
        config.dit.durationHiddenDim = 16
        config.dit.durationLayers = 1
        config.dit.useDurationPredictor = true
        config.sampler.minSeconds = 0.0001
        config.sampler.trimTail = false
        config.minFrames = 4
        config.maxClipFrames = 24
    }
    let model = try IrodoriTTSModel(config: config)
    let codec = DACVAE(config: .init(
        encoderDim: 4, encoderRates: [2], latentDim: 8,
        decoderDim: 12, decoderRates: [2], codebookDim: config.dit.latentDim))
    model.dacvae = codec
    irodoriTestFill(model.model)
    irodoriTestFill(codec)

    let tokenizerConfig: Config = [
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "bos_token": "<s>",
    ]
    let tokenizerData: Config = [
        "model": [
            "type": "BPE", "vocab": ["<unk>": 0, "<s>": 1, "あ": 2],
            "merges": [], "unk_token": "<unk>",
        ], "added_tokens": [],
    ]
    let tokenizer = try AutoTokenizer.from(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData)
    model.tokenizer = tokenizer
    model.captionTokenizer = tokenizer
    return model
}

@Suite("Irodori-TTS v4", .serialized)
struct IrodoriTTSV4Tests {
    @Test func configDecodesV41MeanFlowAndKeepsV3Defaults() throws {
        let v41mf = try irodoriTestDecode(IrodoriTTSConfig.self, """
            {"model_type": "irodori_tts", "max_text_length": 256, "ref_max_seconds": 120.0,
             "dit": {"flow_parameterization": "meanflow", "text_vocab_size": 102400,
                     "text_tokenizer_repo": "sbintuitions/modernbert-ja-310m",
                     "text_encoder_type": "pretrained",
                     "text_encoder_config": {"model_type": "modernbert", "hidden_size": 768,
                        "num_hidden_layers": 25, "num_attention_heads": 12, "local_attention": 128,
                        "rope_parameters": {"full_attention": {"rope_theta": 50000.0},
                                            "sliding_attention": {"rope_theta": 2500.0}}},
                     "pretrained_projector_type": "residual_mlp",
                     "pretrained_projector_hidden_ratio": 2.0, "speaker_patch_size": 4,
                     "use_caption_condition": true, "use_speaker_condition": true,
                     "caption_layers": null, "caption_heads": null, "caption_mlp_ratio": null},
             "sampler": {"num_steps": 4, "min_seconds": 0.5, "max_seconds": 30.0}}
            """)
        #expect(v41mf.dit.useMeanflow)
        #expect(v41mf.dit.usePretrainedTextEncoder)
        #expect(v41mf.dit.pretrainedProjectorType == "residual_mlp")
        #expect(v41mf.dit.speakerPatchSize == 4)
        #expect(v41mf.refMaxSeconds == 120)
        #expect(v41mf.sampler.numSteps == 4)
        let bert = try #require(v41mf.dit.textEncoderConfig)
        #expect(bert.numHiddenLayers == 25 && bert.localAttention == 128)
        // transformers >= 5 nests the per-layer-type RoPE thetas
        #expect(bert.globalRopeTheta == 50_000 && bert.localRopeTheta == 2_500)

        let v3 = try irodoriTestDecode(IrodoriTTSConfig.self, """
            {"model_type": "irodori_tts", "dit": {"text_vocab_size": 99574, "speaker_patch_size": 1,
             "use_caption_condition": true, "caption_layers": 10}, "sampler": {"num_steps": 40}}
            """)
        #expect(!v3.dit.useMeanflow)
        #expect(!v3.dit.usePretrainedTextEncoder)
        #expect(v3.dit.textEncoderConfig == nil)
        #expect(v3.refMaxSeconds == nil)
        #expect(v3.dit.captionLayersResolved == 10)
    }

    @Test func modernBertMatchesPython() throws {
        let config = try irodoriTestDecode(IrodoriModernBertConfig.self, tinyModernBertJSON)
        func output(on device: Device) throws -> MLXArray {
            try Device.withDefaultDevice(device) {
                let encoder = try IrodoriModernBertEncoder(config: config)
                // Python: [((i * 37 + n % 97) % 127 - 63) / 128 for i in range(n)].
                // Exact binary fractions avoid GPU-dependent sin/cos rounding in the weights.
                let filled = encoder.parameters().flattened().map { key, p -> (String, MLXArray) in
                    let values = (0 ..< p.size).map {
                        Float(($0 * 37 + p.size % 97) % 127 - 63) / 128
                    }
                    return (key, MLXArray(values).reshaped(p.shape))
                }
                encoder.update(parameters: ModuleParameters.unflattened(filled))
                // 7 real tokens + 1 pad: exercises the key mask and the sliding window.
                let ids = MLXArray([1, 5, 9, 13, 17, 21, 25, 3] as [Int32]).reshaped(1, 8)
                let mask = MLXArray([true, true, true, true, true, true, true, false]).reshaped(1, 8)
                let out = encoder(ids, mask: mask)
                eval(out)
                return out
            }
        }
        // Check the Python CPU reference tightly, then allow GPU matmul rounding
        // (including TF32 on M5) without weakening the architecture parity check.
        let out = try output(on: .cpu)
        #expect(out.shape == [1, 8, 16])
        expectClose(out[0, 0 ..< 7, 0 ..< 4], [
            -0.113666, 0.006570, -0.191245, 0.020891, -0.104138, -0.021803, -0.303784,
            -0.187375, -0.428746, 0.088533, -0.216628, -0.953275, -0.222690, -0.020359,
            -0.103560, -0.199524, -0.094686, -0.033718, -0.360255, -0.215894, -0.490636,
            0.069345, -0.066360, 1.472535, -0.218640, -0.096001, 0.110103, -0.240162,
        ])
        #expect(abs(out[0, 0 ..< 7].sum().item(Float.self) - 0.300031) < 1e-3)
        let gpuOut = try output(on: .gpu)
        #expect(MLX.abs(gpuOut - out).max().item(Float.self) < 3e-3)
    }

    @Test func bundledTokenizerCachePublishesCompleteCopiesConcurrently() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source")
        let cache = root.appendingPathComponent("cache")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        let tokenizer = Data("""
            {"model":{"type":"Unigram"},"post_processor":{"type":"TemplateProcessing"},
             "decoder":{"type":"Sequence"}}
            """.utf8)
        let config = Data("""
            {"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":99999999}
            """.utf8)
        try tokenizer.write(to: source.appendingPathComponent("tokenizer.json"))
        try config.write(to: source.appendingPathComponent("tokenizer_config.json"))

        let copies = try await withThrowingTaskGroup(of: URL.self) { group in
            for _ in 0 ..< 16 {
                group.addTask {
                    let copy = try irodoriSanitizedTokenizerCopy(of: source, cacheDirectory: cache)
                    let tok = try JSONSerialization.jsonObject(
                        with: Data(contentsOf: copy.appendingPathComponent("tokenizer.json"))) as! [String: Any]
                    let cfg = try JSONSerialization.jsonObject(
                        with: Data(contentsOf: copy.appendingPathComponent("tokenizer_config.json"))) as! [String: Any]
                    #expect(tok["post_processor"] is NSNull)
                    #expect(tok["decoder"] is NSNull)
                    #expect(cfg["tokenizer_class"] as? String == "XLMRobertaTokenizer")
                    #expect(cfg["model_max_length"] as? Int == 4096)
                    return copy
                }
            }
            var copies = [URL]()
            for try await copy in group { copies.append(copy) }
            return copies
        }
        #expect(copies.count == 16)
        #expect(Set(copies).count == 1)
        #expect(try Data(contentsOf: source.appendingPathComponent("tokenizer.json")) == tokenizer)
        #expect(try Data(contentsOf: source.appendingPathComponent("tokenizer_config.json")) == config)
        let cacheRoot = try #require(copies.first).deletingLastPathComponent()
        #expect(try fm.contentsOfDirectory(atPath: cacheRoot.path).count == 1)
    }

    @Test func bundledTokenizerCacheTracksContentsAndRejectsInvalidJSON() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source")
        let cache = root.appendingPathComponent("cache")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        let tokenizerURL = source.appendingPathComponent("tokenizer.json")
        let configURL = source.appendingPathComponent("tokenizer_config.json")
        try Data("{}".utf8).write(to: tokenizerURL)
        try Data("{\"revision\":1}".utf8).write(to: configURL)
        let originalDate = try configURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        let first = try irodoriSanitizedTokenizerCopy(of: source, cacheDirectory: cache)

        try Data("{\"revision\":2}".utf8).write(to: configURL)
        try fm.setAttributes([.modificationDate: try #require(originalDate)], ofItemAtPath: configURL.path)
        let second = try irodoriSanitizedTokenizerCopy(of: source, cacheDirectory: cache)
        #expect(first != second)
        for (copy, revision) in [(first, 1), (second, 2)] {
            let cfg = try JSONSerialization.jsonObject(
                with: Data(contentsOf: copy.appendingPathComponent("tokenizer_config.json"))) as! [String: Any]
            #expect(cfg["revision"] as? Int == revision)
        }

        try Data("invalid JSON".utf8).write(to: tokenizerURL)
        #expect(throws: (any Error).self) {
            try irodoriSanitizedTokenizerCopy(of: source, cacheDirectory: cache)
        }
        // Failed sanitization must leave neither a published cache nor a staging directory.
        #expect(try fm.contentsOfDirectory(atPath: first.deletingLastPathComponent().path).count == 2)
    }

    @Test func meanFlowSamplerMatchesPython() throws {
        let dit = try IrodoriDiT(cfg: try tinyMeanFlowDiTConfig())
        // Large enough weights that the delta_t conditioning visibly moves the output.
        irodoriTestFill(dit, scale: 4)
        let enc = dit.encodeConditionsFull(
            textInputIDs: MLXArray([1, 4, 8, 15, 16, 23] as [Int32]).reshaped(1, 6),
            textMask: MLXArray.ones([1, 6], dtype: .bool),
            refLatent: MLXArray.zeros([1, 4, 4]),
            refMask: MLXArray.zeros([1, 4], dtype: .bool),
            captionInputIDs: MLXArray([1, 7, 11] as [Int32]).reshaped(1, 3),
            captionMask: MLXArray.ones([1, 3], dtype: .bool))
        // Python: mx.random.seed(0); mx.random.normal((1, 5, 4))
        let noise = MLXArray([
            0.519983, -0.273471, 0.311575, 0.730221, 2.001783, 0.492771, 0.452304, 0.884373,
            0.000688, -0.732530, 0.833127, -0.526324, -0.339867, -0.426560, 0.667879, -1.136015,
            -0.305548, -1.919324, -2.106826, 0.579773,
        ] as [Float]).reshaped(1, 5, 4)
        let out = try irodoriSampleEulerMeanFlow(
            model: dit, encoded: enc, latentDim: 4, sequenceLength: 5, rngSeed: 0, numSteps: 4,
            initialNoise: noise)
        // Python: sample_euler_meanflow(..., sequence_length=5, num_steps=4)
        expectClose(out, [
            0.194378, -0.669000, 0.023873, 0.463021, 1.744015, 0.082289, 0.201642, 0.560532,
            -0.336010, -1.091838, 0.554811, -0.766227, -0.680117, -0.762569, 0.400826, -1.372530,
            -0.595871, -2.154732, -2.358053, 0.335465,
        ], atol: 1e-3)
    }

    @Test func zeroReferenceSpansOneSpeakerPatch() throws {
        var config = IrodoriTTSConfig()
        config.dit = try tinyMeanFlowDiTConfig()
        let model = try IrodoriTTSModel(config: config)
        let latent = model.zeroReferenceLatent()
        let enc = model.model.encodeConditionsFull(
            textInputIDs: MLXArray([1, 4] as [Int32]).reshaped(1, 2),
            textMask: MLXArray.ones([1, 2], dtype: .bool),
            refLatent: latent,
            refMask: MLXArray.zeros([1, latent.shape[1]], dtype: .bool),
            captionInputIDs: nil, captionMask: nil)
        // speaker_patch_size 4: a shorter placeholder would patch to an empty sequence.
        #expect(enc.speakerState?.shape == [1, 1, 16])
        #expect(enc.speakerMask?.shape == [1, 1])
    }

    @Test func preparedReferenceMatchesRawAudioAndSkipsReferenceEncoding() async throws {
        let model = try tinyIrodoriWithCodec()
        let audio = (sin(MLXArray(0..<32).asType(.float32)) * 0.1).materialized()
        let conditioning = try model.prepareReferenceConditioning(refAudio: audio)
        let parameters = model.defaultGenerationParameters
        let raw = try await model.generate(
            text: "あ", voice: "", refAudio: audio, refText: nil, language: nil,
            generationParameters: parameters)
        let rawTimings = try #require(model.lastTimings)
        #expect(rawTimings.referenceEncode > 0)
        #expect(rawTimings.encode >= rawTimings.referenceEncode)
        let samples = raw.asArray(Float.self)
        #expect(!samples.isEmpty)
        #expect(samples.allSatisfy { $0.isFinite })

        let prepared = try await model.generate(
            text: "あ", voice: "", conditioning: conditioning, generationParameters: parameters)
        expectClose(prepared, samples)
        #expect(model.lastTimings?.referenceEncode == 0)

        for usePrepared in [false, true] {
            let stream = usePrepared
                ? model.generateStream(text: "あ", voice: "", conditioning: conditioning, generationParameters: parameters)
                : model.generateStream(text: "あ", voice: "", refAudio: audio, refText: nil, language: nil,
                                       generationParameters: parameters)
            var audioEvents = 0
            for try await event in stream {
                if case .audio(let waveform) = event {
                    expectClose(waveform, samples)
                    audioEvents += 1
                }
            }
            #expect(audioEvents == 1)
            let timings = try #require(model.lastTimings)
            #expect(timings.encode >= timings.referenceEncode)
            if usePrepared {
                #expect(timings.referenceEncode == 0)
            } else {
                #expect(timings.referenceEncode > 0)
            }
        }
    }

    @Test func referenceConditioningRejectsInvalidAudioAndForeignModel() async throws {
        let model = try tinyIrodoriWithCodec()
        let parameters = model.defaultGenerationParameters
        for (samples, expectedReason) in [
            (0, "Expected a nonempty reference waveform"),
            (7, "too short for one speaker patch"),
        ] {
            let audio = MLXArray.zeros([samples]).materialized()
            do {
                _ = try await model.generate(
                    text: "あ", voice: "", refAudio: audio, refText: nil, language: nil,
                    generationParameters: parameters)
                Issue.record("Expected invalid reference audio to be rejected")
            } catch AudioGenerationError.invalidInput(let message) {
                #expect(message.contains(expectedReason))
            }
        }
        let conditioning = try model.prepareReferenceConditioning(
            refAudio: MLXArray.zeros([8]).materialized())
        let otherModel = try tinyIrodoriWithCodec()
        do {
            _ = try await otherModel.generate(
                text: "あ", voice: "", conditioning: conditioning, generationParameters: parameters)
            Issue.record("Expected foreign reference conditioning to be rejected")
        } catch AudioGenerationError.invalidInput(let message) {
            #expect(message.contains("another Irodori model instance"))
        }
    }

    @Test func upstreamNormalizerMatchesPython() {
        let cases: [(String, String)] = [
            ("「前半」と「後半」", "「前半」と「後半」"),
            ("（(x)）", "x"),
            ("ｷﾞｭｳﾆｭｳ。", "ギュウニュウ。"),
            ("えっと...そう..です、はい。", "えっと…そう…です、はい。"),
            ("Ｈｅｌｌｏ\u{3000}Ｗｏｒｌｄ！", "HelloWorld!"),
            ("わ〜い♥ ㈱Ⅲ", "わーい♡ (株)III"),
        ]
        for (input, want) in cases {
            let got = irodoriNormalizeTextUpstream(input).irodoriPythonStripped()
            #expect(Array(got.unicodeScalars) == Array(want.unicodeScalars), "\(input) -> \(got)")
        }
    }
}

@Suite("Irodori-TTS v5", .serialized)
struct IrodoriTTSV5Tests {
    @Test func configAndEmbeddedMetadata() throws {
        let dit = #"{"prefix_dim":768,"speaker_patch_size":4,"max_text_len":900}"#
        let config = try IrodoriTTSConfig.fromV5Metadata([
            "config_json": dit, "text_encoder_config_json": tinyModernBertJSON,
        ])
        #expect(config.modelVersion == 5)
        #expect(config.maxTextLength == 900)
        #expect(config.dit.usePretrainedTextEncoder)
        #expect(config.dit.pretrainedProjectorType == "residual_mlp")
        #expect(config.dit.useSpeakerConditionResolved && config.dit.useCaptionCondition)
        #expect(config.sampler.maxSeconds == 60)
        let converted = try irodoriTestDecode(IrodoriTTSConfig.self, """
            {"model_version":5, "dit":{"prefix_dim":768, "text_encoder_config":\(tinyModernBertJSON)},
             "sampler":{"max_seconds":null,"cfg_scale_tag":4.0}}
            """)
        #expect(converted.sampler.cfgScaleTag == 4)
        #expect(converted.sampler.maxSeconds == 60)
        #expect(converted.dit.speakerPatchSize == 4)
        let mf = try IrodoriTTSConfig.fromV5Metadata([
            "config_json": #"{"prefix_dim":768,"flow_parameterization":"meanflow"}"#,
            "text_encoder_config_json": tinyModernBertJSON,
        ])
        #expect(mf.dit.useMeanflow && mf.sampler.numSteps == 4)
    }

    @Test func factoryChecksMetadataWithoutConfigJSON() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let tokenizer = root.appendingPathComponent("tokenizer")
        try fm.createDirectory(at: tokenizer, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer.json"))
        let file = root.appendingPathComponent("model.safetensors")
        try Data(repeating: 0xff, count: 8).write(to: file)
        #expect(TTS.localModelDirectory(root.path) == nil)
        try MLX.save(arrays: ["layer.weight": MLXArray([0])], url: file)
        #expect(TTS.localModelDirectory(root.path) == nil)
        try MLX.save(
            arrays: ["prefix_encoder.in_proj.weight": MLXArray([0])],
            metadata: ["config_json": #"{"prefix_dim":768}"#, "text_encoder_config_json": tinyModernBertJSON],
            url: file)
        let directory = try #require(TTS.localModelDirectory(root.path))
        #expect(try TTS.localModelType(directory) == "irodori_tts")
        #expect(throws: (any Error).self) {
            try IrodoriTTSConfig.fromV5Metadata([
                "config_json": #"{"prefix_dim":768,"prefix_heads":0}"#,
                "text_encoder_config_json": tinyModernBertJSON,
            ])
        }
    }

    @Test func tagLayoutAndPartialPatch() {
        #expect(irodoriV5Normalize("「[Ａ...]<slow>ｷﾞ...</slow>」") == "[Ａ...]<slow>ギ…</slow>")
        let layout = IrodoriDurationLayout(
            ids: [1, 10, 2, 10, 3, 11, 4, 11, 5, 6, 7, 5],
            codes: [0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 2, 5], base: 10, tags: ["<slow>", "</slow>"])
        #expect(layout.units == [8..<11])
        #expect(layout.sources[4] == [3])
        #expect(layout.sources[6] == [1])
        #expect(layout.silent == [false, true, false, true, false, true, false, true, true, true, true, false])
        let patch = irodoriV5Patch(MLXArray(1...5).reshaped(1, 5, 1), size: 4)
        #expect(patch.shape == [1, 2, 4])
        expectClose(patch, [1, 2, 3, 4, 5, 0, 0, 0])
    }

    @Test func referenceLoudnessAndPadding() throws {
        // audiotools AudioSignal.loudness() at 48 kHz, including a short clip.
        for (hz, amplitude, samples, loudness, peak) in [
            (440.0, 0.12, 36_555, -22.2370, 0.2460534),
            (220.0, 0.08, 9_121, -30.4379, 0.421683),
        ] {
            let omega = 2 * Double.pi * hz / 48_000
            let wave = (0..<samples).map { Float(amplitude * sin(omega * Double($0))) }
            #expect(abs(irodoriV5Loudness(wave) - loudness) < 0.003)
            let padded = try irodoriV5CodecInput(MLXArray(wave), hop: 1920, targetDB: -16, ensureMax: true)
            #expect(abs(padded.max().item(Float.self) - Float(peak)) < 0.0003)
            #expect(padded.dim(1).isMultiple(of: 1920))
        }
        #expect(irodoriV5Loudness([0, 0]) == -70)
        let reflected = try irodoriV5CodecInput(MLXArray(1...5), hop: 4, targetDB: nil, ensureMax: false)
        expectClose(reflected, [1, 2, 3, 4, 5, 4, 3, 2])
        #expect(throws: (any Error).self) {
            try irodoriV5CodecInput(MLXArray([Float.nan, 0]), hop: 2, targetDB: nil, ensureMax: true)
        }
    }

    @Test func continuationTranscriptAndInputValidation() async throws {
        let model = try tinyIrodoriWithCodec(v5: true)
        let c = try model.v5Conditions(text: "あ", voice: nil, style: nil, ref: nil, prefixText: "あ")
        #expect(c.durationIDs.asArray(Int32.self) == [1, 2])
        #expect(c.durationText.dim(1) == 2)
        #expect(c.text.dim(1) == 3)
        let maxLength = try model.v5TargetLength(c, seconds: 10, continuing: true)
        #expect(maxLength.frames == 20 && maxLength.samples == 40)
        #expect(throws: (any Error).self) {
            try model.v5Conditions(text: "あ", voice: nil, style: nil, ref: nil, prefixText: "あああああああ")
        }
        let ref = MLXArray.zeros([26]).materialized()
        await #expect(throws: AudioGenerationError.self) {
            try await model.generateV5(text: "あ", prefixAudio: ref)
        }
        await #expect(throws: AudioGenerationError.self) {
            try await model.generateV5(text: "あ", prefixText: "あ")
        }
        await #expect(throws: AudioGenerationError.self) {
            try await model.generateV5(text: "あ", voice: "あ", refAudio: ref)
        }
    }

    @Test func meanFlowAndUncachedSampling() async throws {
        let model = try tinyIrodoriWithCodec(v5: true, meanFlow: true)
        let c = try model.v5Conditions(text: "あ", voice: nil, style: "あ", ref: nil)
        var sampler = model.config.sampler
        let cached = try model.sampleV5(c, frames: 8, seed: 42)
        sampler.contextKvCache = false
        let uncached = try model.sampleV5(c, frames: 8, seed: 42, sampler: sampler)
        expectClose(uncached, cached.asArray(Float.self))
        await #expect(throws: AudioGenerationError.self) {
            try await model.generateV5(text: "あ", voice: "あ")
        }
    }

    @Test func generationStreamAndContinuation() async throws {
        let model = try tinyIrodoriWithCodec(v5: true)
        let ref = (sin(MLXArray(0..<26).asType(.float32)) * 0.1).materialized()
        let prepared = try model.prepareReferenceConditioning(refAudio: ref)
        let params = model.defaultGenerationParameters
        let raw = try await model.generate(
            text: "あ", voice: nil, refAudio: ref, refText: nil, language: nil, generationParameters: params)
        #expect(raw.size > 0)
        #expect(raw.asArray(Float.self).allSatisfy { $0.isFinite })
        var count = 0
        for try await event in model.generateStream(
            text: "あ", voice: nil, conditioning: prepared, generationParameters: params
        ) {
            if case .audio(let audio) = event {
                count += 1
                expectClose(audio, raw.asArray(Float.self))
            }
        }
        #expect(count == 1)
        #expect(model.lastTimings?.referenceEncode == 0)
        let continued = try await model.generateV5(
            text: "あ", style: "あ", conditioning: prepared, prefixAudio: ref, prefixText: "あ",
            seed: 12, seconds: 0.0004)
        #expect(continued.size == 19)
        #expect(continued.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    // Optional original FP32 checkpoint. Goldens from Aratako/Irodori-TTS,
    // sample_euler_rf_cfg with identical initial noise and sampler settings.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_V5_DIR"] != nil))
    func originalSmallMatchesPyTorch() async throws {
        let directory = try #require(ProcessInfo.processInfo.environment["IRODORI_V5_DIR"])
        let loaded = try await TTS.loadModel(modelRepo: directory)
        let model = try #require(loaded as? IrodoriTTSModel)
        let c = try model.v5Conditions(
            text: "[calm, measured narration]こんにちは。今日はいい天気ですね。",
            voice: "明るく、やさしい女性の声。", style: nil, ref: nil)
        #expect(c.durationIDs.asArray(Int32.self) == [
            1, 376, 4989, 381, 273, 271, 11077, 7643, 337, 379, 3570, 278, 1707, 89754, 875, 278,
        ])
        let duration = try #require(model.model.v5Duration)
        let frames = duration.frames(ids: c.durationIDs, text: c.durationText, speaker: nil, voice: c.voice, style: nil)
        #expect(abs(frames - 93.3225) < 0.02)
        let noise = sin(MLXArray(0..<256).asType(.float32) * 0.37).reshaped(1, 8, 32)
        var sampler = model.config.sampler
        sampler.numSteps = 4
        let latent = try model.sampleV5(c, frames: 8, seed: 0, initialNoise: noise, sampler: sampler)
        expectClose(latent[0, 0, 0..<8], [-1.5678, -0.5054, -0.1140, -0.1141, 0.0483, 0.1181, -0.2212, -0.2455], atol: 0.002)
        // Non-aligned speaker and history lengths exercise both partial patch
        // encoders and the difference between patch and frame RoPE positions.
        let ref = sin(MLXArray(0..<(13 * 32)).asType(.float32) * 0.1).reshaped(1, 13, 32)
        var scoped = try model.v5Conditions(
            text: "<slow>こんにちは</slow>", voice: nil, style: "穏やかに話す", ref: ref)
        #expect(scoped.durationIDs.asArray(Int32.self) == [1, 102408, 3570, 102409])
        let scopedFrames = duration.frames(
            ids: scoped.durationIDs, text: scoped.durationText, speaker: scoped.speaker, voice: nil, style: scoped.style)
        #expect(abs(scopedFrames - 36.2413) < 0.02)
        try scoped.addPrefix(ref[0..., 0..<7], model: model.model)
        let continuation = try model.sampleV5(scoped, frames: 8, seed: 0, initialNoise: noise, sampler: sampler)
        expectClose(continuation[0, 0, 0..<8],
                    [2.4129, 0.1515, 0.2189, 0.4969, 0.5557, 0.4440, 0.0142, 0.5678], atol: 0.002)

        let full = try model.sampleV5(scoped, frames: 8, seed: 0, initialNoise: noise)
        expectClose(full[0, 0, 0..<8],
                    [2.0350, -0.6296, 0.2995, 0.5701, 0.6124, 0.5045, 0.1248, 0.5673], atol: 0.002)
        sampler.cfgGuidanceMode = "alternating"
        sampler.tScheduleMode = "sway"
        sampler.swayCoeff = -0.4
        sampler.speakerKvScale = 1.2
        sampler.speakerKvMaxLayers = 2
        sampler.speakerKvMinT = 0.65
        let alternating = try model.sampleV5(scoped, frames: 8, seed: 0, initialNoise: noise, sampler: sampler)
        expectClose(alternating[0, 0, 0..<8],
                    [1.4021, 0.0367, -0.0683, 0.2658, 0.4159, 0.1911, 0.1408, -0.0408], atol: 0.002)

        // Also exercise the public waveform API and the real 48 kHz codec.
        let speech = try await model.generateV5(
            text: "[calm, measured narration]こんにちは。今日はいい天気ですね。",
            voice: "明るく、やさしい女性の声。", seed: 0)
        #expect(model.sampleRate == 48_000)
        #expect(speech.size == 93 * 1920)
        let samples = speech.asArray(Float.self)
        #expect(samples.allSatisfy { $0.isFinite })
        #expect(samples.contains { abs($0) > 0.01 })
        let reference = try model.prepareReferenceConditioning(refAudio: speech)
        let next = try await model.generateV5(
            text: "散歩に行きましょう。", style: "楽しそうに", conditioning: reference,
            prefixAudio: speech, prefixText: "こんにちは。今日はいい天気ですね。", seed: 43)
        let newSamples = next.asArray(Float.self)
        #expect(newSamples.count > model.sampleRate / 2)
        #expect(newSamples.allSatisfy { $0.isFinite })
        #expect(newSamples.contains { abs($0) > 0.01 })
    }
}
