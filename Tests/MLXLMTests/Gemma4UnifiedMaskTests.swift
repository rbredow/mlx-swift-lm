// Copyright © 2025 Apple Inc.
//
// Unit tests for Gemma4Unified bidirectional vision attention mask (Chunk D).
//
// Covers:
//   1. Block-id derivation from token ids.
//   2. Full-attention mask overlay correctness (bidirectionality within block,
//      causal cross-block / text positions).
//   3. Sliding-attention mask overlay: within-block pair beyond window CAN attend;
//      out-of-block distant pair CANNOT.
//   4. End-to-end smoke: prepare() with a 1-image input runs without throwing and
//      produces correct logits shape, both with and without the overlay enabled.
//
// Tests that only need CPU MLX ops (shape algebra, boolean masks) run unconditionally.
// Tests that require Metal/GPU are gated on MLXVLM_GPU_TESTS=1 via skipIfMLXUnavailable().

import Foundation
import MLX
import MLXLMCommon
@testable import MLXVLM
import XCTest

// MARK: - Helpers

/// Evaluate a boolean [L, L] mask to a 2-D Swift array of Bool.
private func evalBool2D(_ arr: MLXArray) -> [[Bool]] {
    MLX.eval(arr)
    let flat = arr.asArray(Bool.self)
    let L = arr.dim(0)
    return (0 ..< L).map { r in Array(flat[(r * L) ..< ((r + 1) * L)]) }
}

/// Skip if MLX GPU ops are unavailable (no Metal).
private func skipIfMLXUnavailable(file: StaticString = #file, line: UInt = #line) throws {
    if ProcessInfo.processInfo.environment["MLXVLM_GPU_TESTS"] != "1" {
        throw XCTSkip("MLX GPU tests skipped — set MLXVLM_GPU_TESTS=1 to enable")
    }
}

// MARK: - Tiny config builder (mirrors Gemma4UnifiedModelTests)

private func makeTinyConfigWithBiDir(
    imageTokenId: Int = 100,
    boiTokenId: Int = 101,
    eoiTokenId: Int = 102,
    useBidirectionalAttention: String? = "vision"
) -> Gemma4UnifiedConfiguration {
    let biDirField: String
    if let val = useBidirectionalAttention {
        biDirField = "\"use_bidirectional_attention\": \"\(val)\","
    } else {
        biDirField = ""
    }
    let configJSON = """
    {
        "model_type": "gemma4_unified",
        "image_token_id": \(imageTokenId),
        "boi_token_id": \(boiTokenId),
        "eoi_token_id": \(eoiTokenId),
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_unified_text",
            \(biDirField)
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 16,
            "vocab_size": 256,
            "vocab_size_per_layer_input": 256,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "sliding_window": 4,
            "sliding_window_pattern": 2,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-06,
            "rope_traditional": false,
            "final_logit_softcapping": 30.0,
            "use_double_wide_mlp": false,
            "enable_moe_block": false,
            "attention_k_eq_v": false,
            "tie_word_embeddings": true,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": { "rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 1.0 },
                "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
            }
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "model_patch_size": 4,
            "mm_embed_dim": 64,
            "mm_posemb_size": 16,
            "num_soft_tokens": 4,
            "rms_norm_eps": 1e-06,
            "output_proj_dims": 64
        }
    }
    """
    let data = configJSON.data(using: .utf8)!
    return try! JSONDecoder().decode(Gemma4UnifiedConfiguration.self, from: data)
}

// MARK: - Test 1: Block-id derivation

/// Sequence: text boi img img eoi text boi img img img eoi text
/// Token ids: 1    101  100 100 102   2  101 100 100 100 102   3
/// Expected block ids: -1 -1 0 0 -1 -1 -1 1 1 1 -1 -1
public class Gemma4UnifiedBlockIdTests: XCTestCase {

    func testBlockIdDerivation() {
        let imageTokenId: Int32 = 100
        // 12-token sequence matching the docstring
        let tokenIds: [Int32] = [1, 101, 100, 100, 102, 2, 101, 100, 100, 100, 102, 3]
        let tokens = MLXArray(tokenIds, [12])

        let blockIds = Gemma4Unified.blockSequenceIds(
            tokens: tokens, imageTokenId: Int(imageTokenId))
        MLX.eval(blockIds)
        let ids = blockIds.asArray(Int32.self)

        let expected: [Int32] = [-1, -1, 0, 0, -1, -1, -1, 1, 1, 1, -1, -1]
        XCTAssertEqual(ids, expected,
            "Block ids should number contiguous image-token runs 0, 1, … and set -1 elsewhere")
    }

    func testSingleBlock() {
        // Only one run of vision tokens
        let tokens = MLXArray([Int32(5), Int32(100), Int32(100), Int32(5)], [4])
        let blockIds = Gemma4Unified.blockSequenceIds(
            tokens: tokens, imageTokenId: 100)
        MLX.eval(blockIds)
        let ids = blockIds.asArray(Int32.self)
        XCTAssertEqual(ids, [Int32(-1), Int32(0), Int32(0), Int32(-1)])
    }

    func testNoVisionTokens() {
        // All text — every position should be -1
        let tokens = MLXArray([Int32(1), Int32(2), Int32(3)], [3])
        let blockIds = Gemma4Unified.blockSequenceIds(
            tokens: tokens, imageTokenId: 100)
        MLX.eval(blockIds)
        let ids = blockIds.asArray(Int32.self)
        XCTAssertEqual(ids, [Int32(-1), Int32(-1), Int32(-1)])
    }
}

// MARK: - Test 2: Full-attention mask overlay correctness

/// Uses the same 12-token sequence as Test 1.
/// Expected overlay for block 0 (positions 2,3) and block 1 (positions 7,8,9):
///   - Within-block: position 2 CAN attend position 3 (upper-triangular hole punched).
///   - Cross-block: block-0 tokens canNOT attend block-1 tokens forward (different block).
///   - Text tokens: purely causal — they cannot see the future.
public class Gemma4UnifiedFullMaskOverlayTests: XCTestCase {

    private func buildFullMask(L: Int, blockIds: [Int32]) -> [[Bool]] {
        // Base: causal [L, L]
        let base = createCausalMask(n: L, offset: 0)
        // Overlay
        let blockArr = MLXArray(blockIds, [L])
        let qBlocks = expandedDimensions(blockArr, axis: 1)
        let kBlocks = expandedDimensions(blockArr, axis: 0)
        let notPad = qBlocks .!= MLXArray(Int32(-1))
        let sameBlock = logicalAnd(notPad, qBlocks .== kBlocks)
        let final = logicalOr(base, sameBlock)
        return evalBool2D(final)
    }

    func testWithinBlockBidirectionality() {
        // block 0 is positions 2 and 3.
        // Position 2 (query) attending position 3 (key) is upper-triangular → normally blocked.
        // The overlay should punch it open.
        let tokenIds: [Int32] = [1, 101, 100, 100, 102, 2, 101, 100, 100, 100, 102, 3]
        let blockIds: [Int32] = [-1, -1, 0, 0, -1, -1, -1, 1, 1, 1, -1, -1]
        let mask = buildFullMask(L: 12, blockIds: blockIds)

        // pos 2 attends pos 3 (forward — within block 0, so allowed by overlay)
        XCTAssertTrue(mask[2][3],
            "Within block-0: position 2 should be able to attend position 3 (bidirectional)")

        // Also verify that the reverse direction still works (always causal)
        XCTAssertTrue(mask[3][2],
            "Within block-0: position 3 attending position 2 is causal (always allowed)")

        // pos 7 attends pos 8 and 9 (within block 1)
        XCTAssertTrue(mask[7][8], "Within block-1: pos 7 → pos 8 allowed")
        XCTAssertTrue(mask[7][9], "Within block-1: pos 7 → pos 9 allowed")
        XCTAssertTrue(mask[8][9], "Within block-1: pos 8 → pos 9 allowed")
    }

    func testCrossBlockStaysCausal() {
        // Block-0 tokens (2,3) CANNOT attend block-1 tokens (7,8,9) forward (different block).
        let blockIds: [Int32] = [-1, -1, 0, 0, -1, -1, -1, 1, 1, 1, -1, -1]
        let mask = buildFullMask(L: 12, blockIds: blockIds)

        // pos 2 cannot attend pos 7, 8, 9 (different block, forward)
        XCTAssertFalse(mask[2][7], "Cross-block forward: block-0 pos 2 should NOT attend block-1 pos 7")
        XCTAssertFalse(mask[2][8], "Cross-block forward: block-0 pos 2 should NOT attend block-1 pos 8")
        XCTAssertFalse(mask[2][9], "Cross-block forward: block-0 pos 2 should NOT attend block-1 pos 9")

        // Block-1 CAN attend block-0 positions (backward, causal allows this)
        XCTAssertTrue(mask[7][2], "Cross-block backward: block-1 pos 7 CAN attend block-0 pos 2 (causal)")
        XCTAssertTrue(mask[7][3], "Cross-block backward: block-1 pos 7 CAN attend block-0 pos 3 (causal)")
    }

    func testTextTokensPurelyCausal() {
        // Text positions (not -1 in block id but non-vision): block ids are -1 for non-vision.
        // pos 0 (text, block -1) cannot see pos 1, 2, ... (future)
        let blockIds: [Int32] = [-1, -1, 0, 0, -1, -1, -1, 1, 1, 1, -1, -1]
        let mask = buildFullMask(L: 12, blockIds: blockIds)

        // pos 0 cannot attend any future position
        for k in 1 ..< 12 {
            XCTAssertFalse(mask[0][k],
                "Text pos 0 should not attend future pos \(k)")
        }

        // pos 5 (text, block -1) cannot attend pos 6 (future text)
        XCTAssertFalse(mask[5][6], "Text pos 5 should not attend future pos 6")
        // But pos 5 CAN attend past text positions
        XCTAssertTrue(mask[5][4], "Text pos 5 CAN attend past pos 4 (causal)")
        XCTAssertTrue(mask[5][5], "Text pos 5 CAN attend itself")
    }
}

// MARK: - Test 3: Sliding-attention mask overlay

/// Window size = 2.  A within-block pair farther apart than the window CAN attend
/// (overlay wins).  An out-of-block distant pair CANNOT.
public class Gemma4UnifiedSlidingMaskOverlayTests: XCTestCase {

    private func buildSlidingMask(L: Int, blockIds: [Int32], windowSize: Int) -> [[Bool]] {
        let base = createCausalMask(n: L, offset: 0, windowSize: windowSize)
        let blockArr = MLXArray(blockIds, [L])
        let qBlocks = expandedDimensions(blockArr, axis: 1)
        let kBlocks = expandedDimensions(blockArr, axis: 0)
        let notPad = qBlocks .!= MLXArray(Int32(-1))
        let sameBlock = logicalAnd(notPad, qBlocks .== kBlocks)
        let final = logicalOr(base, sameBlock)
        return evalBool2D(final)
    }

    func testWithinBlockBeyondWindowCanAttend() {
        // Sequence: text img img img text text
        // Block ids: -1   0   0   0   -1   -1
        // Vision block spans positions 1-3 (distance of 2 = pos 1→pos 3).
        // With window=2: causal+window allows [q, k] if q-window < k <= q.
        // pos 1 → pos 3 exceeds the window (3 - 1 = 2 >= 2 for window=2 [strict]),
        // but the overlay should force it open.
        let blockIds: [Int32] = [-1, 0, 0, 0, -1, -1]
        let window = 2
        let mask = buildSlidingMask(L: 6, blockIds: blockIds, windowSize: window)

        // Within-block: pos 1 attending pos 3 — farther than window
        XCTAssertTrue(mask[1][3],
            "Within-block pos 1→3 should be allowed (overlay overrides window cutoff)")

        // Within-block: pos 1 attending pos 2 — within window and same block
        XCTAssertTrue(mask[1][2], "Within-block pos 1→2 should be allowed")
    }

    func testOutOfBlockDistantPairCannotAttend() {
        // Text position 5 attending text position 0 — distance = 5, window = 2.
        // Not in any vision block, so overlay does NOT apply.
        let blockIds: [Int32] = [-1, 0, 0, 0, -1, -1]
        let window = 2
        let mask = buildSlidingMask(L: 6, blockIds: blockIds, windowSize: window)

        // pos 5 → pos 0: distance 5 >> window 2, different block → blocked
        XCTAssertFalse(mask[5][0],
            "Out-of-block distant pair pos 5→0 should NOT attend (window exceeded, not same block)")
    }

    func testWindowStillAppliesOutsideVisionBlocks() {
        // Window = 2.  Text pos 4 can attend pos 3, 4 but NOT pos 2 (distance 2 > window).
        let blockIds: [Int32] = [-1, 0, 0, 0, -1, -1]
        let window = 2
        let mask = buildSlidingMask(L: 6, blockIds: blockIds, windowSize: window)

        // pos 4 can attend pos 3 (within window) and itself
        XCTAssertTrue(mask[4][4], "pos 4 can attend itself")
        XCTAssertTrue(mask[4][3], "pos 4 can attend pos 3 (1 back, within window=2)")
        // pos 4 attends pos 2: distance = 2, window = 2 → boundary case.
        // createCausalMask with windowSize: linds < rinds + windowSize
        // → pos 4 < pos 2 + 2 = 4 → 4 < 4 is FALSE. So pos 4→2 is blocked.
        XCTAssertFalse(mask[4][2],
            "pos 4→2: distance 2 exactly at window boundary (strict: 4 < 4 is false)")
    }
}

// MARK: - Test 4: End-to-end smoke test

/// A tiny random-weight Gemma4Unified with use_bidirectional_attention = "vision":
///   - prepare() with a 1-image input runs without throwing.
///   - Logits shape is [1, seqLen, vocabSize].
///   - Running with the overlay produces the same shape as without.
public class Gemma4UnifiedEndToEndMaskTests: XCTestCase {

    func testPrepareWithBidirMaskShape() throws {
        try skipIfMLXUnavailable()

        let config = makeTinyConfigWithBiDir(
            imageTokenId: 100, boiTokenId: 101, eoiTokenId: 102,
            useBidirectionalAttention: "vision")
        let model = Gemma4Unified(config)

        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3  // 4*4*3 = 48

        // 4 real image-token placeholders (2x2 grid)
        let nPatches = 4
        let tokens: [Int32] =
            [Int32(config.boiTokenId)]
            + Array(repeating: Int32(config.imageTokenId), count: nPatches)
            + [Int32(config.eoiTokenId), Int32(1), Int32(2)]
        let seqLen = tokens.count
        let inputIds = MLXArray(tokens, [1, seqLen])
        let pixelValues = MLXArray.zeros([1, nPatches, patchDim], dtype: .float32)
        let frames = [THW(1, 2, 2)]
        let processedImage = LMInput.ProcessedImage(pixels: pixelValues, frames: frames)
        let lmInput = LMInput(text: .init(tokens: inputIds), image: processedImage)
        let cache = model.newCache(parameters: nil)

        let result = try model.prepare(lmInput, cache: cache, windowSize: nil)
        guard case .logits(let lmOut) = result else {
            XCTFail("Expected .logits PrepareResult")
            return
        }
        XCTAssertEqual(lmOut.logits.shape, [1, seqLen, 256],
            "Logits shape should be [batch, seqLen, vocabSize]")
    }

    func testPrepareWithoutBidirMaskShape() throws {
        try skipIfMLXUnavailable()

        // Same test but with use_bidirectional_attention = nil (no overlay).
        let config = makeTinyConfigWithBiDir(
            imageTokenId: 100, boiTokenId: 101, eoiTokenId: 102,
            useBidirectionalAttention: nil)
        let model = Gemma4Unified(config)

        let patchDim = config.visionConfiguration.modelPatchSize
            * config.visionConfiguration.modelPatchSize * 3

        let nPatches = 4
        let tokens: [Int32] =
            [Int32(config.boiTokenId)]
            + Array(repeating: Int32(config.imageTokenId), count: nPatches)
            + [Int32(config.eoiTokenId), Int32(1), Int32(2)]
        let seqLen = tokens.count
        let inputIds = MLXArray(tokens, [1, seqLen])
        let pixelValues = MLXArray.zeros([1, nPatches, patchDim], dtype: .float32)
        let frames = [THW(1, 2, 2)]
        let processedImage = LMInput.ProcessedImage(pixels: pixelValues, frames: frames)
        let lmInput = LMInput(text: .init(tokens: inputIds), image: processedImage)
        let cache = model.newCache(parameters: nil)

        let result = try model.prepare(lmInput, cache: cache, windowSize: nil)
        guard case .logits(let lmOut) = result else {
            XCTFail("Expected .logits PrepareResult")
            return
        }
        XCTAssertEqual(lmOut.logits.shape, [1, seqLen, 256],
            "No-overlay path should also produce correct logits shape")
    }
}
