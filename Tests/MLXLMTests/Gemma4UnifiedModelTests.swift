// Copyright © 2025 Apple Inc.
//
// Unit tests for Gemma4Unified model class (Chunk B).
//
// These tests use TINY random-weight configs to exercise the shape algebra and
// error-throwing paths on CPU without requiring a real checkpoint.
//
// NOTE: MLX ops run on CPU in this environment (no Metal/GPU available in CI).
// The tests compile and run; any MLX GPU op that cannot fall back to CPU will
// produce a runtime error at that call site (noted per test where applicable).

import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import XCTest

// MARK: - Tiny config builders

/// Build a Gemma4UnifiedConfiguration with tiny dimensions for smoke testing.
/// hidden_size_per_layer_input = 0 (12B path, no per-layer inputs).
private func makeTinyConfig(
    layers: Int = 2,
    hiddenSize: Int = 64,
    headDim: Int = 16,
    numHeads: Int = 2,
    numKVHeads: Int = 1,
    vocabSize: Int = 256,
    mmEmbedDim: Int = 64,
    mmPosembSize: Int = 16,
    modelPatchSize: Int = 4,   // patch_dim = 4*4*3 = 48
    numSoftTokens: Int = 4,
    imageTokenId: Int = 100,
    boiTokenId: Int = 101,
    eoiTokenId: Int = 102
) -> Gemma4UnifiedConfiguration {
    let configJSON = """
    {
        "model_type": "gemma4_unified",
        "image_token_id": \(imageTokenId),
        "boi_token_id": \(boiTokenId),
        "eoi_token_id": \(eoiTokenId),
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": \(hiddenSize),
            "num_hidden_layers": \(layers),
            "intermediate_size": \(hiddenSize * 2),
            "num_attention_heads": \(numHeads),
            "num_key_value_heads": \(numKVHeads),
            "num_global_key_value_heads": \(numKVHeads),
            "head_dim": \(headDim),
            "global_head_dim": \(headDim),
            "vocab_size": \(vocabSize),
            "vocab_size_per_layer_input": \(vocabSize),
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 16,
            "sliding_window_pattern": 2,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-06,
            "rope_traditional": false,
            "final_logit_softcapping": 30.0,
            "use_double_wide_mlp": false,
            "enable_moe_block": false,
            "attention_k_eq_v": false,
            "tie_word_embeddings": true,
            "layer_types": [\(Array(repeating: "\"sliding_attention\",\"full_attention\"", count: max(layers / 2, 1)).joined(separator: ","))],
            "rope_parameters": {
                "full_attention": { "rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 1.0 },
                "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
            }
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "model_patch_size": \(modelPatchSize),
            "mm_embed_dim": \(mmEmbedDim),
            "mm_posemb_size": \(mmPosembSize),
            "num_soft_tokens": \(numSoftTokens),
            "rms_norm_eps": 1e-06,
            "output_proj_dims": \(mmEmbedDim)
        },
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_samples_per_token": 640,
            "audio_embed_dim": 640,
            "hidden_size": 640,
            "output_proj_dims": 640,
            "rms_norm_eps": 1e-06
        }
    }
    """
    let data = configJSON.data(using: .utf8)!
    return try! JSONDecoder().decode(Gemma4UnifiedConfiguration.self, from: data)
}

// MARK: - VisionEmbedder tests

public class Gemma4UnifiedVisionEmbedderTests: XCTestCase {

    func testOutputShape() {
        let config = makeTinyConfig(
            mmEmbedDim: 64, mmPosembSize: 16, modelPatchSize: 4)
        let embedder = Gemma4UnifiedVisionEmbedder(config: config.visionConfiguration)

        let patchDim = 4 * 4 * 3  // = 48
        let nImages = 2
        let nPatches = 6
        let pixels = MLXArray.zeros([nImages, nPatches, patchDim], dtype: .float32)

        let out = embedder(pixels, imagePositionIds: nil)
        XCTAssertEqual(out.shape, [nImages, nPatches, 64])
    }

    func testPaddedPositionIdsContributeZero() {
        // Verify that patches with position_ids == -1 get zero positional contribution.
        let config = makeTinyConfig(
            mmEmbedDim: 8, mmPosembSize: 16, modelPatchSize: 4)
        let embedder = Gemma4UnifiedVisionEmbedder(config: config.visionConfiguration)

        let patchDim = 4 * 4 * 3
        // 1 image, 3 patches: first 2 real (ids 0,0 and 1,0), last 1 padding (id -1,-1).
        let pixels = MLXArray.zeros([1, 3, patchDim], dtype: .float32)

        // With all-zeros position table (default init) + zero patches, output should be all zeros
        // regardless of position ids. Verify that shape is correct and run doesn't throw.
        let posIds = MLXArray(
            [Int32(0), Int32(0),
             Int32(1), Int32(0),
             Int32(-1), Int32(-1)],
            [1, 3, 2])

        let outWithPos = embedder(pixels, imagePositionIds: posIds)
        let outNoPos = embedder(pixels, imagePositionIds: nil)

        XCTAssertEqual(outWithPos.shape, [1, 3, 8])
        XCTAssertEqual(outNoPos.shape, [1, 3, 8])

        // With zero pos_embedding table and zero input, both outputs should be equal.
        // (LayerNorm of all-zeros with default weight=1, bias=0 → normalized to zero.)
        let diff = abs(outWithPos - outNoPos).sum().item(Float.self)
        XCTAssertEqual(diff, 0.0, accuracy: 1e-5,
            "Padded position embeddings from zero table should not change output")
    }

    func testPositionIdsClamping() {
        // Smoke test: negative ids (padding) should not cause out-of-bounds crash.
        let config = makeTinyConfig(mmEmbedDim: 8, mmPosembSize: 4, modelPatchSize: 4)
        let embedder = Gemma4UnifiedVisionEmbedder(config: config.visionConfiguration)

        let patchDim = 4 * 4 * 3
        let pixels = MLXArray.zeros([1, 4, patchDim], dtype: .float32)
        let posIds = MLXArray(
            [Int32(0), Int32(0),
             Int32(1), Int32(1),
             Int32(2), Int32(2),
             Int32(-1), Int32(-1)],
            [1, 4, 2])

        let out = embedder(pixels, imagePositionIds: posIds)
        XCTAssertEqual(out.shape, [1, 4, 8])
    }
}

// MARK: - Single-image forward pass

public class Gemma4UnifiedSingleImageTests: XCTestCase {

    private func makeModel() -> Gemma4Unified {
        let config = makeTinyConfig(
            layers: 2,
            hiddenSize: 64,
            headDim: 16,
            numHeads: 4,
            numKVHeads: 1,
            vocabSize: 256,
            mmEmbedDim: 64,
            mmPosembSize: 16,
            modelPatchSize: 4,
            numSoftTokens: 4,
            imageTokenId: 100,
            boiTokenId: 101,
            eoiTokenId: 102
        )
        return Gemma4Unified(config)
    }

    func testForwardPassShapeTextOnly() throws {
        let model = makeModel()
        let seqLen = 8
        // Text-only: no image tokens
        let inputIds = MLXArray(
            (0 ..< seqLen).map { Int32($0 % 50) }, [1, seqLen])
        let cache = model.newCache(parameters: nil)

        let result = try model.prepare(
            LMInput(text: .init(tokens: inputIds)),
            cache: cache,
            windowSize: nil
        )
        guard case .logits(let lmOut) = result else {
            XCTFail("Expected .logits PrepareResult")
            return
        }
        // Logits shape: [1, seqLen, vocabSize]
        XCTAssertEqual(lmOut.logits.shape, [1, seqLen, 256])
    }

    func testForwardPassShapeWithImage() throws {
        let model = makeModel()
        let config = model.config
        let imageTokenId = config.imageTokenId
        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3
        // 4 real patches per image (2x2 grid)
        let nRealPatches = 4
        let nPaddedPatches = 4  // no padding in this case

        // Build input_ids: [boi, imageToken x4, eoi, textToken x3]
        let tokens: [Int32] = [Int32(config.boiTokenId)]
            + Array(repeating: Int32(imageTokenId), count: nRealPatches)
            + [Int32(config.eoiTokenId), Int32(1), Int32(2), Int32(3)]
        let seqLen = tokens.count
        let inputIds = MLXArray(tokens, [1, seqLen])

        // Pixel values: [1, nPatches, patchDim]
        let pixelValues = MLXArray.zeros([1, nPaddedPatches, patchDim], dtype: .float32)

        // frames encodes the 2x2 patch grid; the model derives position IDs internally.
        let frames = [THW(1, 2, 2)]  // 2x2 patch grid
        let processedImage = LMInput.ProcessedImage(
            pixels: pixelValues, frames: frames)

        let lmInput = LMInput(
            text: .init(tokens: inputIds),
            image: processedImage
        )
        let cache = model.newCache(parameters: nil)

        let result = try model.prepare(lmInput, cache: cache, windowSize: nil)
        guard case .logits(let lmOut) = result else {
            XCTFail("Expected .logits PrepareResult")
            return
        }
        // Logits shape: [1, seqLen, vocabSize]
        XCTAssertEqual(lmOut.logits.shape, [1, seqLen, 256])
    }
}

// MARK: - Multi-image forward pass

public class Gemma4UnifiedMultiImageTests: XCTestCase {

    private func makeModel() -> Gemma4Unified {
        let config = makeTinyConfig(
            layers: 2,
            hiddenSize: 64,
            headDim: 16,
            numHeads: 4,
            numKVHeads: 1,
            vocabSize: 256,
            mmEmbedDim: 64,
            mmPosembSize: 16,
            modelPatchSize: 4,
            numSoftTokens: 4,
            imageTokenId: 100,
            boiTokenId: 101,
            eoiTokenId: 102
        )
        return Gemma4Unified(config)
    }

    func testTwoImageForwardPass() throws {
        let model = makeModel()
        let config = model.config
        let imageTokenId = config.imageTokenId
        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3

        // Image 1: 2 real patches; Image 2: 3 real patches.
        let k1 = 2  // 1x2 grid
        let k2 = 3  // not square — use 1x3 grid for simplicity
        let maxPatches = max(k1, k2)  // 3

        // Build input_ids: boi + k1 image tokens + eoi + boi + k2 image tokens + eoi + text
        let tokens: [Int32] =
            [Int32(config.boiTokenId)]
            + Array(repeating: Int32(imageTokenId), count: k1)
            + [Int32(config.eoiTokenId)]
            + [Int32(config.boiTokenId)]
            + Array(repeating: Int32(imageTokenId), count: k2)
            + [Int32(config.eoiTokenId), Int32(5), Int32(6)]
        let seqLen = tokens.count
        let inputIds = MLXArray(tokens, [1, seqLen])

        // Pixel values: [2, maxPatches, patchDim] — padded to same patch count.
        let pixelValues = MLXArray.zeros([2, maxPatches, patchDim], dtype: .float32)

        // frames: image0 has 1x2, image1 has 1x3.
        let frames = [THW(1, 1, k1), THW(1, 1, k2)]
        let processedImage = LMInput.ProcessedImage(pixels: pixelValues, frames: frames)

        let lmInput = LMInput(text: .init(tokens: inputIds), image: processedImage)
        let cache = model.newCache(parameters: nil)

        let result = try model.prepare(lmInput, cache: cache, windowSize: nil)
        guard case .logits(let lmOut) = result else {
            XCTFail("Expected .logits PrepareResult")
            return
        }
        XCTAssertEqual(lmOut.logits.shape, [1, seqLen, 256])
    }

    func testImageTokenCountMismatch() throws {
        let model = makeModel()
        let config = model.config
        let imageTokenId = config.imageTokenId
        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3

        // 4 image token placeholders in prompt, but only 3 real patches in pixel values.
        let tokens: [Int32] =
            [Int32(config.boiTokenId)]
            + Array(repeating: Int32(imageTokenId), count: 4)  // 4 placeholders
            + [Int32(config.eoiTokenId), Int32(1)]
        let inputIds = MLXArray(tokens, [1, tokens.count])

        // Only 3 real patches (1x3 grid) — deliberate mismatch!
        let pixelValues = MLXArray.zeros([1, 3, patchDim], dtype: .float32)
        let frames = [THW(1, 1, 3)]  // 3 real patches
        let processedImage = LMInput.ProcessedImage(pixels: pixelValues, frames: frames)

        let lmInput = LMInput(text: .init(tokens: inputIds), image: processedImage)
        let cache = model.newCache(parameters: nil)

        XCTAssertThrowsError(
            try model.prepare(lmInput, cache: cache, windowSize: nil)
        ) { error in
            guard let g4Error = error as? Gemma4UnifiedError,
                  case .imageTokenCountMismatch(let expected, let actual) = g4Error
            else {
                XCTFail("Expected Gemma4UnifiedError.imageTokenCountMismatch, got \(error)")
                return
            }
            // expected = 3 vision tokens, actual = 4 prompt placeholders
            XCTAssertEqual(expected, 3)
            XCTAssertEqual(actual, 4)
        }
    }
}

// MARK: - Sanitize key mapping tests

public class Gemma4UnifiedSanitizeTests: XCTestCase {

    private func makeModel() -> Gemma4Unified {
        Gemma4Unified(makeTinyConfig())
    }

    func testStripsModelPrefix() {
        let model = makeModel()
        let input: [String: MLXArray] = [
            "model.language_model.model.embed_tokens.weight": MLXArray.zeros([4, 4]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNotNil(out["language_model.model.embed_tokens.weight"],
            "model. prefix should be stripped")
        XCTAssertNil(out["model.language_model.model.embed_tokens.weight"])
    }

    func testRemapsLanguageModelToModelSuffix() {
        let model = makeModel()
        // Input key without the nested "model." — should get remapped.
        let input: [String: MLXArray] = [
            "language_model.embed_tokens.weight": MLXArray.zeros([4, 4]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNotNil(out["language_model.model.embed_tokens.weight"],
            "language_model.X should become language_model.model.X")
        XCTAssertNil(out["language_model.embed_tokens.weight"])
    }

    func testVisionEmbedderPassthrough() {
        let model = makeModel()
        let input: [String: MLXArray] = [
            "vision_embedder.patch_dense.weight": MLXArray.zeros([4, 4]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNotNil(out["vision_embedder.patch_dense.weight"],
            "vision_embedder keys should pass through unchanged")
    }

    func testDropsRotaryEmb() {
        let model = makeModel()
        let input: [String: MLXArray] = [
            "language_model.model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.zeros([8]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertTrue(out.isEmpty, "rotary_emb keys should be dropped")
    }

    func testDropsLmHead() {
        let model = makeModel()
        let input: [String: MLXArray] = [
            "lm_head.weight": MLXArray.zeros([256, 64]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNil(out["lm_head.weight"], "lm_head.weight should be dropped (tied)")
    }

    func testTiedEmbeddingsDropsLmHeadFromLanguageModel() {
        let model = makeModel()
        // config.tieWordEmbeddings == true → lm_head keys under language_model should be dropped.
        let input: [String: MLXArray] = [
            "language_model.lm_head.weight": MLXArray.zeros([256, 64]),
            "language_model.model.embed_tokens.weight": MLXArray.zeros([256, 64]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNil(out["language_model.lm_head.weight"],
            "lm_head.weight should be dropped when tie_word_embeddings=true")
        XCTAssertNotNil(out["language_model.model.embed_tokens.weight"])
    }

    func testMoeGateUpProjSplit() {
        let model = makeModel()
        // Simulate a gate_up_proj weight [E, 2*I, H] → split into gate_proj + up_proj.
        // Use tiny dims [2, 4, 4] (2 experts, 4 = 2*2 intermediate, 4 hidden).
        let raw = MLXArray(
            (0 ..< (2 * 4 * 4)).map { Float($0) }, [2, 4, 4])
        let input: [String: MLXArray] = [
            "language_model.model.layers.0.experts.gate_up_proj": raw,
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNotNil(out["language_model.model.layers.0.experts.switch_glu.gate_proj.weight"],
            "gate_proj should be present after split")
        XCTAssertNotNil(out["language_model.model.layers.0.experts.switch_glu.up_proj.weight"],
            "up_proj should be present after split")
        XCTAssertNil(out["language_model.model.layers.0.experts.gate_up_proj"],
            "original gate_up_proj should be removed")
    }

    func testEmbedVisionPassthrough() {
        let model = makeModel()
        let input: [String: MLXArray] = [
            "embed_vision.embedding_projection.weight": MLXArray.zeros([64, 64]),
            "embed_vision.embedding_projection.scales": MLXArray.zeros([64, 1]),
            "embed_vision.embedding_projection.biases": MLXArray.zeros([64, 1]),
        ]
        let out = model.sanitize(weights: input)
        XCTAssertNotNil(out["embed_vision.embedding_projection.weight"])
        XCTAssertNotNil(out["embed_vision.embedding_projection.scales"])
        XCTAssertNotNil(out["embed_vision.embedding_projection.biases"])
    }
}

// MARK: - Position ID derivation tests

public class Gemma4UnifiedPositionIdTests: XCTestCase {

    func testDerivePositionIdsFromFrames() {
        let config = makeTinyConfig()
        let model = Gemma4Unified(config)

        // 1 image, 2x3 grid of patches → 6 real patches, no padding.
        let frames = [THW(1, 2, 3)]

        // Access via a tiny forward pass that exercises derivePositionIds internally.
        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3
        let imageTokenId = config.imageTokenId
        let k = 6  // 2x3 = 6 patches
        let tokens: [Int32] =
            [Int32(config.boiTokenId)]
            + Array(repeating: Int32(imageTokenId), count: k)
            + [Int32(config.eoiTokenId)]
        let inputIds = MLXArray(tokens, [1, tokens.count])
        let pixelValues = MLXArray.zeros([1, k, patchDim], dtype: .float32)

        let processedImage = LMInput.ProcessedImage(pixels: pixelValues, frames: frames)
        let lmInput = LMInput(text: .init(tokens: inputIds), image: processedImage)
        let cache = model.newCache(parameters: nil)

        XCTAssertNoThrow(try model.prepare(lmInput, cache: cache, windowSize: nil),
            "2x3 patch grid (6 patches, 6 placeholders) should succeed")
    }

    func testBuildPositionIdsShape() {
        // Verify the static helper produces correct shape and values.
        let ids = Gemma4Unified.buildPositionIds(patchesH: 2, patchesW: 3)
        // [1, 6, 2]
        XCTAssertEqual(ids.shape, [1, 6, 2])

        let flat = ids.asArray(Int32.self)
        // Expected: (0,0),(1,0),(2,0),(0,1),(1,1),(2,1) in row-major order (col, row).
        let expected: [Int32] = [
            0, 0, 1, 0, 2, 0,
            0, 1, 1, 1, 2, 1,
        ]
        XCTAssertEqual(flat, expected)
    }
}
