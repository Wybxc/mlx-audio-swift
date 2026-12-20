# Irodori TTS

Japanese flow-matching text-to-speech (Echo-TTS family): a DiT over continuous
`Semantic-DACVAE-Japanese-32dim` latents at 48 kHz, with automatic duration
prediction and voice conditioning from descriptions or reference audio.

## Supported checkpoints

| Version | Model repo | Text encoder | Sampler |
|---|---|---|---|
| v3 VoiceDesign | [mlx-community/Irodori-TTS-600M-v3-VoiceDesign-8bit](https://huggingface.co/mlx-community/Irodori-TTS-600M-v3-VoiceDesign-8bit) | scratch-trained, `llm-jp/llm-jp-3-150m` tokenizer | 40-step Euler + CFG |
| v4.1 | [mlx-community/Irodori-TTS-v4.1-Small-8bit](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-8bit) | pretrained ModernBERT-ja-310m (bundled) | 40-step Euler + CFG |
| v4.1-MF | [mlx-community/Irodori-TTS-v4.1-Small-MF-8bit](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-MF-8bit) | pretrained ModernBERT-ja-310m (bundled) | 4-step MeanFlow, no CFG |
| v5 Small | [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | separate ModernBERT backbones for transcript and captions | 40-step Euler + independent CFG |
| v5 Small-MF | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | separate ModernBERT backbones for transcript and captions | 4-step MeanFlow, no CFG |

Converted checkpoints use `model_type: irodori_tts` in `config.json`. The original
v5 Small checkpoint stores its configuration in the safetensors header.
v4-Large (T5Gemma2 text encoder) is not supported.

v4.1-MF is a MeanFlow distillation of v4.1. Classifier-free guidance is baked in,
so it runs one forward pass per step for 4 steps instead of up to 3 batched passes
for 40 steps. On an M-series Mac its sampler takes ~0.15–0.2 s per sentence versus
~3.5–5 s for v3, which leaves the DACVAE decode as the largest cost.

## v5 Small

The original FP32 checkpoint loads directly through `TTS.loadModel` or
`IrodoriTTSModel.fromPretrained`. Keep the original `tokenizer/` next to
`model.safetensors` when loading a local directory. If `dacvae/` is absent,
the loader downloads only that directory from
[the MLX conversion](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16).
The same loader accepts the converted v5 layout with `model_version: 5`.
For [v5 Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF),
omit `voice`. This distilled model accepts speaker references and style
descriptions but has no trained voice description path.

```bash
mlx-audio-swift-tts --model Aratako/Irodori-TTS-v5-Small \
  --text '[calm, measured narration]こんにちは。今日はいい天気ですね。' \
  --voice '明るく、やさしい女性の声。' --output sample.wav
```

Use `voice` for a speaker description. Omit it for text-only generation or
supply `--ref_audio` to clone a reference. Both `generate` and `generateStream`
accept raw audio or prepared reference conditioning as shown below. The stream
emits generation metrics followed by one complete waveform.

```swift
import MLXAudioTTS

let model = try await IrodoriTTSModel.fromPretrained("Aratako/Irodori-TTS-v5-Small")
let firstText = "おはようございます。<slow>今日はいい天気ですね。</slow>"
let first = try await model.generateV5(
    text: firstText,
    voice: "明るい女性の声", style: "穏やかに話す", seed: 42)
let reference = try model.prepareReferenceConditioning(refAudio: first)
let next = try await model.generateV5(
    text: "少し散歩しませんか？", style: "楽しそうに",
    conditioning: reference, prefixAudio: first, prefixText: firstText, seed: 43)
```

Choose a voice description or a speaker reference. Either can be combined
with a delivery style. Provide plain descriptions without the `Voice: ` and
`Style: ` labels.
Bracketed events and scoped tags participate in duration prediction and guidance.
The limits are 1,024 transcript tokens and 256 tokens per caption, including
labels and BOS. Oversized inputs throw. For continuation, supply both the
preceding mono 48 kHz audio and its transcript. The model fits the most recent
audio into the 60-second window shared with the target. Duration prediction
and the returned waveform cover only the new speech. Speaker references are
capped at 120 seconds. By default the model normalizes reference and prefix
audio to −16 LUFS, limiting peaks to full scale.

For the optional FP32 numerical test set `TEST_RUNNER_IRODORI_V5_DIR` to
the absolute local checkpoint directory and `TEST_RUNNER_MLX_ENABLE_TF32=0`
when running the Xcode test command in CONTRIBUTING.md.

## CLI Example

```bash
mlx-audio-swift-tts \
  --model mlx-community/Irodori-TTS-v4.1-Small-MF-8bit \
  --text "こんにちは。今日はいい天気ですね。" \
  --voice "落ち着いた自然な女性の声"
```

## Swift Example

```swift
import Foundation
import MLXAudioCore
import MLXAudioTTS

let repo = "mlx-community/Irodori-TTS-v4.1-Small-MF-8bit"
let model = try await IrodoriTTSModel.fromPretrained(repo)

let (_, referenceAudio) = try loadAudioArray(
    from: URL(fileURLWithPath: "reference.wav"), sampleRate: model.sampleRate)

// Use the same generate and generateStream interfaces as other TTS models.
let speech = try await model.generate(
    text: "こんにちは。今日はいい天気ですね。",
    voice: "", refAudio: referenceAudio, refText: nil, language: nil,
    generationParameters: model.defaultGenerationParameters)

// Prepare the reference once when synthesizing multiple sentences.
let conditioning = try model.prepareReferenceConditioning(refAudio: referenceAudio)
for sentence in ["おはようございます。", "今日はいい天気ですね。"] {
    let speech = try await model.generate(
        text: sentence, voice: "", conditioning: conditioning,
        generationParameters: model.defaultGenerationParameters)
    // Save or play speech.
}
```

`TTS.loadModel(modelRepo:)` also supports raw reference audio through
`SpeechGenerationModel`. The CLI accepts it with `--ref_audio`. Use the concrete
`IrodoriTTSModel` for prepared conditioning with `generate` or `generateStream`. Both methods
require the model instance that prepared the conditioning. On v3 and v4, if `voice` is `nil`, the model
uses its default VoiceDesign caption. An empty string masks the caption. On v4,
reference audio is capped at the checkpoint's `ref_max_seconds` (120 seconds).

## Notes

- v3: the tokenizer is `llm-jp/llm-jp-3-150m` (SentencePiece Unigram), downloaded
  separately on first load.
- v4: the ModernBERT-ja tokenizer ships in the model repo under `tokenizer/`. A
  sanitized copy is written to the user Caches directory so swift-transformers can
  load it; the downloaded files are left untouched. Runs of several consecutive
  ASCII spaces can tokenize differently from Python (rare in Japanese text).
- v4 drops the token padding before the text encoder. Every consumer masks padding
  out, so the ModernBERT encoder and the DiT's context attention only see real tokens.
- v4 uses the upstream text normaliser (keeps 。/、, NFKC). v3 keeps the original
  Swift normaliser, so its output is unchanged.
- Without reference audio, v4 over-predicts duration for very short texts (a few
  tokens) and may repeat the sentence; this is upstream model behaviour.
- The DACVAE codec ships in the model repo under `dacvae/` and is loaded
  automatically.
- On memory-constrained devices running a CFG checkpoint (v3, v4.1), lower
  `sampler.sequence_length` and/or use `cfg_guidance_mode: "alternating"` to reduce
  peak memory.

## License

See the model repositories above and the upstream
[Aratako/Irodori-TTS](https://huggingface.co/Aratako) project for model weight
licensing.
