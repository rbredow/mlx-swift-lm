// Copyright © 2025 Apple Inc.
//
// Gemma4Unified (gemma4_unified / Gemma 4 12B) — encoder-free multimodal Swift implementation.
//
// Ported from:
//   mlx_vlm/models/gemma4_unified/gemma4_unified.py  (409 lines)
// with the language model stack fully reused from Gemma4.swift.
//
// Architecture overview:
//   - VisionEmbedder: encoder-free patchifier (LayerNorm → Linear → LayerNorm → pos_embedding)
//   - Gemma4MultimodalEmbedder: RMSNormNoScale → Linear projection (reused from Gemma4.swift)
//   - embed_audio: Gemma4MultimodalEmbedder stub for 640 → 3840 (weights load, never invoked)
//   - Gemma4TextLanguageModel: full 48-layer text stack (reused from Gemma4.swift)
//   - sanitize: strips rotary_emb, lm_head (tied), remaps language_model.X → language_model.model.X

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Errors

public enum Gemma4UnifiedError: LocalizedError {
    case imageTokenCountMismatch(expectedVisionTokens: Int, actualPromptTokens: Int)
    case visionConfigMissing

    public var errorDescription: String? {
        switch self {
        case .imageTokenCountMismatch(let expected, let actual):
            return
                "Gemma4Unified image token count mismatch: vision produced \(expected) tokens, but prompt has \(actual) image-token placeholders."
        case .visionConfigMissing:
            return "Gemma4Unified: pixel_values provided but vision_config is nil."
        }
    }
}

// MARK: - Vision Embedder (encoder-free)

/// Encoder-free patch embedder for Gemma4Unified.
///
/// Architecture (Python lines 23-60):
///   pixel_values [N, P, patch_dim]
///   → patch_ln1 (LayerNorm patch_dim)
///   → patch_dense (Linear patch_dim → mm_embed_dim)
///   → patch_ln2 (LayerNorm mm_embed_dim)
///   → add positional embedding: pos_embedding[x_id, 0] + pos_embedding[y_id, 1]
///      (masked by id != -1)
///   → pos_norm (LayerNorm mm_embed_dim)
///
/// `pos_embedding` is a raw parameter of shape [mm_posemb_size, 2, mm_embed_dim]
/// (NOT an nn.Embedding — indexed directly).
public final class Gemma4UnifiedVisionEmbedder: Module {

    let patchDim: Int

    // LayerNorms use standard weight + bias, NOT RMSNorm.
    @ModuleInfo(key: "patch_ln1") var patchLN1: LayerNorm
    @ModuleInfo(key: "patch_dense") var patchDense: Linear
    @ModuleInfo(key: "patch_ln2") var patchLN2: LayerNorm
    @ParameterInfo(key: "pos_embedding") var posEmbedding: MLXArray
    @ModuleInfo(key: "pos_norm") var posNorm: LayerNorm

    public init(config: Gemma4UnifiedVisionConfiguration) {
        let patchDim = config.modelPatchSize * config.modelPatchSize * 3
        self.patchDim = patchDim

        self._patchLN1.wrappedValue = LayerNorm(dimensions: patchDim)
        // The real checkpoint contains patch_dense.bias [3840] — use bias: true.
        self._patchDense.wrappedValue = Linear(patchDim, config.mmEmbedDim, bias: true)
        self._patchLN2.wrappedValue = LayerNorm(dimensions: config.mmEmbedDim)
        // Plain parameter [mm_posemb_size, 2, mm_embed_dim], initialised to zeros like Python.
        self._posEmbedding.wrappedValue = MLXArray.zeros(
            [config.mmPosembSize, 2, config.mmEmbedDim])
        self._posNorm.wrappedValue = LayerNorm(dimensions: config.mmEmbedDim)
        super.init()
    }

    /// - Parameters:
    ///   - pixelValues: [N, P, patch_dim] — flattened pixel patches, already pre-processed.
    ///   - imagePositionIds: Optional [N, P, 2] int32 — xy grid ids, -1 = padding.
    /// - Returns: [N, P, mm_embed_dim]
    public func callAsFunction(
        _ pixelValues: MLXArray,
        imagePositionIds: MLXArray? = nil
    ) -> MLXArray {
        var x = pixelValues
        // Handle [N, H, W, patch_dim] → [N, H*W, patch_dim] if needed (defensive).
        if x.ndim == 4 && x.dim(x.ndim - 1) == patchDim {
            x = x.reshaped(x.dim(0), -1, patchDim)
        }

        var h = patchLN1(x)
        h = patchDense(h)
        h = patchLN2(h)

        if let posIds = imagePositionIds {
            // Clamp -1 → 0 for the index lookup; then zero-out padding rows.
            let clamped = maximum(posIds, 0).asType(.int32)
            let valid = (posIds .!= -1).asType(h.dtype)

            // posEmbedding: [mm_posemb_size, 2, mm_embed_dim]
            // clamped[..., 0]: [N, P] → index into dim-0 axis-0
            // clamped[..., 1]: [N, P] → index into dim-0 axis-0 (slice 1)
            let xIdx = clamped[.ellipsis, 0].flattened().asType(.int32)  // [N*P]
            let yIdx = clamped[.ellipsis, 1].flattened().asType(.int32)  // [N*P]

            let nImages = x.dim(0)
            let nPatches = x.dim(1)
            let embedDim = h.dim(2)

            // Gather x and y positional embeddings.
            let xEmb = posEmbedding[xIdx, 0].reshaped(nImages, nPatches, embedDim)  // [N, P, D]
            let yEmb = posEmbedding[yIdx, 1].reshaped(nImages, nPatches, embedDim)  // [N, P, D]

            // valid[..., 0]: [N, P] → expand to [N, P, 1] for broadcast
            let xMask = expandedDimensions(valid[.ellipsis, 0], axis: -1)
            let yMask = expandedDimensions(valid[.ellipsis, 1], axis: -1)

            h = h + xEmb * xMask + yEmb * yMask
        }

        return posNorm(h)
    }
}

// MARK: - Compact prefix rows (Python _compact_prefix_rows, lines 12-20)

/// For each image in the batch, keep only the leading `sum(valid)` patches
/// (the valid_mask is True for non-padding rows). Returns a 2-D tensor
/// [total_real_patches, embed_dim] concatenating across all images.
private func gemma4UnifiedCompactPrefixRows(
    features: MLXArray, validMask: MLXArray
) -> MLXArray {
    // features: [N, P, D]   validMask: [N, P] Bool
    let nImages = features.dim(0)
    let embedDim = features.dim(2)
    let validBool = validMask.asArray(Bool.self)  // evaluate eagerly

    var rows: [MLXArray] = []
    for i in 0 ..< nImages {
        let rowMask = Array(validBool[(i * validMask.dim(1)) ..< ((i + 1) * validMask.dim(1))])
        let length = rowMask.filter { $0 }.count
        if length > 0 {
            rows.append(features[i, ..<length])  // [length, D]
        }
    }
    if rows.isEmpty {
        return features.reshaped(-1, embedDim)[..<0]  // empty [0, D]
    }
    return concatenated(rows, axis: 0)
}

// MARK: - Model

/// Gemma4Unified (Gemma 4 12B encoder-free multimodal model).
///
/// Conformances mirror Gemma4 exactly: `VLMModel`, `KVCacheDimensionProvider`.
///
/// Weight key hierarchy (verified against model.safetensors.index.json):
///   language_model.model.layers.N.{mlp,self_attn,...}
///   vision_embedder.{patch_ln1,patch_dense,patch_ln2,pos_embedding,pos_norm}
///   embed_vision.embedding_projection.{weight,scales,biases}
///   embed_audio.embedding_projection.{weight,scales,biases}
///
/// Quantization: default 4-bit g64 from config; patch_dense and embedding_projection weights
/// are quantized (.scales/.biases present in index.json); pos_embedding and LayerNorms are NOT.
/// patch_dense also has a plain bias (.bias key in weights) — `bias: true` is required.
public final class Gemma4Unified: Module, VLMModel, KVCacheDimensionProvider {

    @ModuleInfo(key: "language_model") private var languageModel: Gemma4TextLanguageModel
    @ModuleInfo(key: "vision_embedder") private var visionEmbedder: Gemma4UnifiedVisionEmbedder
    @ModuleInfo(key: "embed_vision") private var embedVision: Gemma4MultimodalEmbedder
    /// Audio embedder stub — weights load but audio input is never processed.
    @ModuleInfo(key: "embed_audio") private var embedAudio: Gemma4MultimodalEmbedder?

    public let config: Gemma4UnifiedConfiguration

    public var vocabularySize: Int { config.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.model.layers }

    public init(_ config: Gemma4UnifiedConfiguration) {
        self.config = config

        self._languageModel.wrappedValue = Gemma4TextLanguageModel(config.textConfiguration)
        self._visionEmbedder.wrappedValue = Gemma4UnifiedVisionEmbedder(
            config: config.visionConfiguration)
        self._embedVision.wrappedValue = Gemma4MultimodalEmbedder(
            embeddingDim: config.visionConfiguration.outputProjDims,
            textHiddenSize: config.textConfiguration.hiddenSize,
            eps: config.visionConfiguration.rmsNormEps
        )
        if let audioCfg = config.audioConfiguration {
            self._embedAudio.wrappedValue = Gemma4MultimodalEmbedder(
                embeddingDim: audioCfg.outputProjDims,
                textHiddenSize: config.textConfiguration.hiddenSize,
                eps: audioCfg.rmsNormEps
            )
        }
        super.init()
    }

    // MARK: - KVCache

    public func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        languageModel.newCache(parameters: parameters)
    }

    // MARK: - Vision features

    /// Build grid position IDs for a single image with the given patch count dimensions.
    /// Returns [1, nPatches, 2] (xy ids, no padding) or nil if nPatches == 0.
    public static func buildPositionIds(patchesH: Int, patchesW: Int) -> MLXArray {
        var values = [Int32]()
        values.reserveCapacity(patchesH * patchesW * 2)
        for row in 0 ..< patchesH {
            for col in 0 ..< patchesW {
                values.append(Int32(col))  // x
                values.append(Int32(row))  // y
            }
        }
        return MLXArray(values, [1, patchesH * patchesW, 2])
    }

    /// Compute image features from pixel patches.
    ///
    /// - Parameters:
    ///   - pixelValues: [N, P_padded, patch_dim] — N images, padded to same patch count.
    ///   - imagePositionIds: [N, P_padded, 2] — xy grid ids, -1 = padding. If nil, derived
    ///     from pixel tensor assuming all patches are valid (no padding).
    /// - Returns: [total_real_patches, hidden_size] — compacted across images.
    ///
    /// - Note: Also exposed publicly as `encodeImageForDebug` for parity testing.
    func getImageFeatures(
        pixelValues: MLXArray,
        imagePositionIds: MLXArray?
    ) throws -> MLXArray {
        // 1. Run the vision embedder: [N, P, patch_dim] → [N, P, mm_embed_dim]
        let embedded = visionEmbedder(pixelValues, imagePositionIds: imagePositionIds)

        // 2. Project through embed_vision: [N, P, mm_embed_dim] → [N, P, hidden_size]
        let projected = embedVision(embedded)

        // 3. Compact: drop padding rows, concatenate images into [total_real_patches, hidden_size].
        if let posIds = imagePositionIds {
            // padding_mask = all(position_ids == -1, axis=-1): [N, P]
            let paddingMask = MLX.all(posIds .== -1, axis: -1)
            // validMask = ~paddingMask
            let validMask = logicalNot(paddingMask)
            return gemma4UnifiedCompactPrefixRows(features: projected, validMask: validMask)
        } else {
            // No position IDs — all patches are valid; flatten [N, P, D] → [N*P, D].
            return projected.reshaped(-1, projected.dim(2))
        }
    }

    /// Public debug accessor for vision features — used by the parity test harness.
    ///
    /// Runs the vision embedder + projection for a batch of pixel patches and returns
    /// the compacted [total_real_patches, hidden_size] features. This is the exact same
    /// computation as the internal `getImageFeatures` — exposed publicly so tests can
    /// compare against Python's `model.get_image_features(...)` output without needing
    /// `@testable import` (which doesn't work across executable targets).
    public func encodeImageForDebug(
        pixelValues: MLXArray,
        imagePositionIds: MLXArray?
    ) throws -> MLXArray {
        try getImageFeatures(pixelValues: pixelValues, imagePositionIds: imagePositionIds)
    }

    // MARK: - Input embeddings

    /// Merge image features into text embeddings at image-token positions.
    ///
    /// Mirrors Python get_input_embeddings (lines 215-310), simplified:
    ///   - embed_tokens + embed_scale
    ///   - scatter image features at image_token_id positions
    ///   - per_layer_inputs path is DISABLED for 12B (hidden_size_per_layer_input == 0)
    ///   - video and audio input: NOT supported
    private func getInputEmbeddings(
        inputIds: MLXArray,
        pixelValues: MLXArray?,
        imagePositionIds: MLXArray?
    ) throws -> (inputsEmbeds: MLXArray, perLayerInputs: MLXArray?) {
        // Embed tokens and apply scale.
        var inputsEmbeds = languageModel.model.embedTokens(inputIds)
        let embedScale = Float(sqrt(Double(config.textConfiguration.hiddenSize)))
        inputsEmbeds =
            (inputsEmbeds * MLXArray(embedScale, dtype: .float32)).asType(inputsEmbeds.dtype)

        // Per-layer-inputs path: disabled for 12B (hidden_size_per_layer_input == 0).
        // The conditional block is preserved so it's correct if ever enabled.
        var perLayerInputs: MLXArray? = nil
        if config.textConfiguration.hiddenSizePerLayerInput > 0 {
            let imageMask = inputIds .== config.imageTokenId
            let audioMask: MLXArray =
                if let audioTokenId = config.audioTokenId {
                    inputIds .== audioTokenId
                } else {
                    MLXArray.zeros(like: imageMask)
                }
            let textMask = logicalNot(logicalOr(imageMask, audioMask))
            let perLayerTokens = MLX.where(textMask, inputIds, MLXArray.zeros(like: inputIds))
            perLayerInputs = languageModel.model.getPerLayerInputs(perLayerTokens)
        }

        guard let pixelValues else {
            return (inputsEmbeds, perLayerInputs)
        }

        // Compute image features: [total_real_patches, hidden_size]
        var imageFeatures = try getImageFeatures(
            pixelValues: pixelValues, imagePositionIds: imagePositionIds)
        imageFeatures = imageFeatures.asType(inputsEmbeds.dtype)

        // Count image-token placeholders in the prompt.
        let imageMask = inputIds .== config.imageTokenId
        let expectedImageTokens = imageMask.asType(.int32).sum().item(Int.self)

        // Count real patches (== dim 0 of compacted features).
        let actualVisionTokens = imageFeatures.dim(0)

        // Validate: total placeholders must equal total real patches.
        // This is the key multi-image fix — scatter consumes features in image-major order,
        // so total placeholders MUST equal total real patches exactly.
        guard expectedImageTokens == actualVisionTokens else {
            throw Gemma4UnifiedError.imageTokenCountMismatch(
                expectedVisionTokens: actualVisionTokens,
                actualPromptTokens: expectedImageTokens
            )
        }

        // Reshape imageFeatures to [1, total_real_patches, hidden_size] for masked scatter.
        let reshapedFeatures = imageFeatures.reshaped(1, actualVisionTokens, imageFeatures.dim(1))

        // Build broadcast mask: [batch, seq, 1] → [batch, seq, hidden]
        var imageMaskExpanded = expandedDimensions(imageMask, axis: -1)
        imageMaskExpanded = broadcast(imageMaskExpanded, to: inputsEmbeds.shape)

        inputsEmbeds = gemma4MaskedScatter(
            inputTensor: inputsEmbeds,
            mask: imageMaskExpanded,
            source: reshapedFeatures
        )

        return (inputsEmbeds, perLayerInputs)
    }

    // MARK: - Derive position IDs from LMInput frames

    /// Generate image_position_ids from the per-image frame dimensions stored in
    /// `LMInput.ProcessedImage.frames`. Each frame is THW(1, pH, pW) where pH and pW
    /// are the 48px patch-grid dimensions emitted by Gemma4UnifiedProcessor.
    /// We build [N, padTo, 2] with (col, row) ids in row-major patch order — identical
    /// to the Python processor's `np.meshgrid(..., indexing="xy")` — padded with -1 rows.
    ///
    /// `padTo` must equal the pixel tensor's patch-row count (pixels.dim(1), normally
    /// max_soft_tokens = 280) so positional adds broadcast against the embedded patches.
    private func derivePositionIds(from frames: [THW], padTo: Int) -> MLXArray? {
        guard !frames.isEmpty, padTo > 0 else { return nil }

        var allIds = [Int32]()
        allIds.reserveCapacity(frames.count * padTo * 2)

        for frame in frames {
            let pH = frame.h
            let pW = frame.w
            let realCount = min(pH * pW, padTo)

            // Fill real patches with (x=col, y=row) ids, row-major.
            outer: for row in 0 ..< pH {
                for col in 0 ..< pW {
                    if row * pW + col >= realCount { break outer }
                    allIds.append(Int32(col))
                    allIds.append(Int32(row))
                }
            }
            // Pad remaining rows with -1 (masked out by the vision embedder and
            // dropped during compaction).
            for _ in 0 ..< (padTo - realCount) {
                allIds.append(-1)
                allIds.append(-1)
            }
        }

        return MLXArray(allIds, [frames.count, padTo, 2])
    }

    // MARK: - Bidirectional vision mask (Chunk D)
    //
    // Matches Python gemma4_language.py lines 455-550 (_block_sequence_ids_for_mask,
    // _apply_blockwise_bidirectional_overlay, _make_masks).
    //
    // Active only during prefill (seq_len > 1) when the text config has
    // use_bidirectional_attention == "vision" and the prompt contains image tokens.
    //
    // Block derivation: image-token positions form contiguous runs (blocks 0, 1, 2 …);
    // non-image positions receive block-id -1.  We derive this purely from
    // input_ids == imageTokenId (boi/eoi tokens break the runs naturally for image inputs,
    // which is equivalent to Python's mm_token_type_ids == 1 test).
    //
    // Overlay: same_block[q,k] = (block_q != -1) & (block_q == block_k).
    // Final mask = causal_base | same_block  (punches bidirectional holes for vision).
    //
    // Output shape: [L, L] bool (broadcast over [B, H, L, L] inside SDPA).

    /// Derive contiguous-run block IDs from a flat 1-D token array.
    ///
    /// - Parameter tokens: `[L]` Int32 array of token ids.
    /// - Returns: `[L]` Int32 where vision-token runs are numbered 0, 1, 2 … and
    ///   non-vision positions are -1.
    ///
    /// - Note: `internal` (not `private`) to allow `@testable import MLXVLM` access in tests.
    internal static func blockSequenceIds(tokens: MLXArray, imageTokenId: Int) -> MLXArray {
        // is_vision: [L] bool
        let isVision = (tokens .== MLXArray(Int32(imageTokenId)))

        // Detect run starts: is_vision[i] & !is_vision[i-1].
        // Prepend a false so prev[0] = false.
        let L = tokens.dim(0)
        let falsePad = (MLXArray([Int32(0)]) .!= MLXArray([Int32(0)]))  // 1-element false bool
        let prev = concatenated([falsePad, isVision[..<(L - 1)]], axis: 0)
        let starts = logicalAnd(isVision, logicalNot(prev))

        // cumsum of starts (as int32) gives 1-based block ids; subtract 1 for 0-based.
        let groupIds = cumsum(starts.asType(DType.int32), axis: 0) - 1

        // Non-vision positions get -1.
        return MLX.where(isVision, groupIds, MLXArray(Int32(-1)))
    }

    /// Build [L, L] boolean bidirectional overlay: True where (q,k) are in the same
    /// vision block.
    private static func buildBiDirOverlay(
        blockIds: MLXArray  // [L] Int32
    ) -> MLXArray {
        // q_blocks: [L, 1]   k_blocks: [1, L]
        let qBlocks = expandedDimensions(blockIds, axis: 1)  // [L, 1]
        let kBlocks = expandedDimensions(blockIds, axis: 0)  // [1, L]
        // same_block[q,k] = (block_q != -1) && (block_q == block_k)
        let notPad = qBlocks .!= MLXArray(Int32(-1))
        let sameBlock = logicalAnd(notPad, qBlocks .== kBlocks)
        return sameBlock  // [L, L] bool
    }

    /// Build per-layer-type maskOverrides for the bidirectional vision attention overlay.
    ///
    /// Returns `nil` when the overlay conditions are not met (text-only, seq_len == 1,
    /// or `use_bidirectional_attention != "vision"`).
    ///
    /// - Parameters:
    ///   - tokens:        `[1, L]` input token ids.
    ///   - slidingWindow: The sliding-window size (from `config.textConfiguration.slidingWindow`).
    /// - Returns: `(full: .array(boolMask[L,L]), sliding: .array(boolMask[L,L]))` or `nil`.
    private func buildBidirectionalMasks(
        tokens: MLXArray,
        slidingWindow: Int
    ) -> (full: MLXFast.ScaledDotProductAttentionMaskMode,
          sliding: MLXFast.ScaledDotProductAttentionMaskMode)?
    {
        // Conditions mirror Python _make_masks lines 499-505:
        //   use_bidirectional_attention == "vision"  AND  has_visual_tokens  AND
        //   NOT has_audio_tokens  AND  seq_len > 1  (prefill only).
        guard config.textConfiguration.useBidirectionalAttention == "vision" else { return nil }

        // tokens shape is [1, L]; get the 1-D sequence.
        let L = tokens.dim(1)
        guard L > 1 else { return nil }

        let flatTokens = tokens.flattened()  // [L]

        // Check for image tokens (vision) and audio tokens.
        let hasVision = MLX.any(flatTokens .== MLXArray(Int32(config.imageTokenId))).item(Bool.self)
        guard hasVision else { return nil }

        if let audioTokenId = config.audioTokenId {
            let hasAudio = MLX.any(flatTokens .== MLXArray(Int32(audioTokenId))).item(Bool.self)
            if hasAudio { return nil }
        }

        // Derive block IDs and overlay.
        let blockIds = Self.blockSequenceIds(tokens: flatTokens, imageTokenId: config.imageTokenId)
        let overlay = Self.buildBiDirOverlay(blockIds: blockIds)  // [L, L] bool

        // Build causal base masks at offset=0 (prefill with empty caches).
        // Full-attention: plain causal [L, L].
        let fullBase = createCausalMask(n: L, offset: 0, windowSize: nil)  // [L, L] bool
        // Sliding-attention: causal with sliding window [L, L].
        let slidingBase = createCausalMask(n: L, offset: 0, windowSize: slidingWindow)  // [L, L]

        // Apply overlay: final = base | same_block.
        let fullFinal = logicalOr(fullBase, overlay)
        let slidingFinal = logicalOr(slidingBase, overlay)

        return (
            full: .array(fullFinal),
            sliding: .array(slidingFinal)
        )
    }

    // MARK: - prepare (main multimodal forward pass)
    //
    // mlx-swift-lm prefill chunking notes:
    //   The framework's TokenIterator calls prepare() once for the full prompt.
    //   mlx-swift-lm does support chunked prefill (see `chunked_prefill_policy` in Python),
    //   but for Gemma4Unified with bidirectional vision attention the policy disables chunking
    //   when visual tokens are present (no_chunked_prefill = True). Swift-side we always
    //   run ONE forward pass for the full multimodal prompt here — the backbone does NOT
    //   chunk internally for VLM prefill. This matches the Python `_base_no_chunked_prefill`
    //   flag being True when use_bidirectional_attention == "vision".

    public func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws
        -> PrepareResult
    {
        if let imageData = input.image {
            // Derive position IDs from the patch-grid frames, padded to the pixel
            // tensor's row count so shapes align in the vision embedder.
            let imagePositionIds: MLXArray?
            if let frames = imageData.frames, !frames.isEmpty {
                imagePositionIds = derivePositionIds(
                    from: frames, padTo: imageData.pixels.dim(1))
            } else {
                imagePositionIds = nil
            }

            let (inputsEmbeds, perLayerInputs) = try getInputEmbeddings(
                inputIds: input.text.tokens,
                pixelValues: imageData.pixels,
                imagePositionIds: imagePositionIds
            )

            // Chunk D: bidirectional vision mask overlay.
            // Build [L, L] boolean masks for full- and sliding-attention layers so that
            // all positions within the same vision-token run can attend to each other
            // (non-causal within-block), while text positions stay purely causal.
            // The overlay is OR-ed onto the causal base, matching Python lines 529-548.
            let maskOverrides = buildBidirectionalMasks(
                tokens: input.text.tokens,
                slidingWindow: config.textConfiguration.slidingWindow
            )

            let result = languageModel(
                nil,
                cache: cache,
                inputsEmbeds: inputsEmbeds,
                perLayerInputs: perLayerInputs,
                maskOverrides: maskOverrides
            )
            return .logits(result)
        } else {
            // Text-only path.
            let result = languageModel(input.text.tokens, cache: cache)
            return .logits(result)
        }
    }

    // MARK: - callAsFunction (token generation step)

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache).logits
    }

    // MARK: - sanitize
    //
    // Key mapping (verified against model.safetensors.index.json):
    //
    // Example 1 (rotary drop):
    //   "model.language_model.model.layers.0.self_attn.rotary_emb.inv_freq" → DROPPED
    //
    // Example 2 (model. strip + language_model remap):
    //   "model.language_model.embed_tokens.weight"
    //   → strip "model." → "language_model.embed_tokens.weight"
    //   → remap (not "language_model.model.") → "language_model.model.embed_tokens.weight"
    //   ✓ matches index.json: "language_model.model.embed_tokens.weight"
    //
    // Example 3 (vision path, no remap needed):
    //   "vision_embedder.patch_dense.weight"
    //   → strip "model." (no prefix) → "vision_embedder.patch_dense.weight"
    //   ✓ matches index.json: "vision_embedder.patch_dense.weight"
    //
    // Example 4 (embed_vision projection):
    //   "embed_vision.embedding_projection.weight"
    //   → no prefix → "embed_vision.embedding_projection.weight"
    //   ✓ matches index.json: "embed_vision.embedding_projection.weight"
    //
    // Example 5 (MoE expert — 12B is dense but we port it anyway):
    //   "model.language_model.layers.0.experts.gate_up_proj"
    //   → strip → "language_model.layers.0.experts.gate_up_proj"
    //   → remap → "language_model.model.layers.0.experts.gate_up_proj"
    //   → split into gate_proj + up_proj keys (with weight swap)
    //
    // The Gemma4TextLanguageModel.sanitize() already handles all language_model keys
    // correctly; we delegate to it and then layer our own vision/audio filtering on top.

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (k, v) in weights {
            // Drop rotary_emb buffers.
            if k.contains("rotary_emb.inv_freq") || k.contains("rotary_emb") {
                continue
            }
            // Drop tied lm_head.
            if k == "lm_head.weight" {
                continue
            }

            // Strip leading "model." prefix.
            var key = k.hasPrefix("model.") ? String(k.dropFirst("model.".count)) : k

            // Remap language_model.X → language_model.model.X when not already routed.
            if key.hasPrefix("language_model."),
                !key.hasPrefix("language_model.model."),
                !key.hasPrefix("language_model.lm_head.")
            {
                let rest = String(key.dropFirst("language_model.".count))
                key = "language_model.model.\(rest)"
            }

            // MoE expert remapping (12B is dense — harmless to port).
            if key.hasSuffix(".experts.down_proj") {
                key = key.replacingOccurrences(
                    of: ".experts.down_proj",
                    with: ".experts.switch_glu.down_proj.weight"
                )
                sanitized[key] = v
                continue
            }
            if key.hasSuffix(".experts.gate_up_proj") {
                // gate_up_proj is [numExperts, 2*moeIntermediateSize, hiddenSize] in Python.
                // swapaxes(-1, -2) then split on last dim: [:mid] gate, [mid:] up.
                let transposed = v.swappedAxes(-1, -2)
                let mid = transposed.dim(-1) / 2
                let gateKey = key.replacingOccurrences(
                    of: ".experts.gate_up_proj",
                    with: ".experts.switch_glu.gate_proj.weight"
                )
                let upKey = key.replacingOccurrences(
                    of: ".experts.gate_up_proj",
                    with: ".experts.switch_glu.up_proj.weight"
                )
                sanitized[gateKey] = transposed[.ellipsis, ..<mid].swappedAxes(-1, -2)
                sanitized[upKey] = transposed[.ellipsis, mid...].swappedAxes(-1, -2)
                continue
            }

            sanitized[key] = v
        }

        // Handle tied word embeddings.
        if config.tieWordEmbeddings {
            sanitized = sanitized.filter { key, _ in
                !key.hasPrefix("language_model.lm_head.")
            }
        } else if sanitized["language_model.lm_head.weight"] == nil,
            let embedWeight = sanitized["language_model.model.embed_tokens.weight"]
        {
            sanitized["language_model.lm_head.weight"] = embedWeight
        }

        return sanitized
    }

    // MARK: - Quantization predicate
    //
    // Per-config quantization:
    //   - Default: 4-bit g64 (from config.quantization)
    //   - All 48 layers' MLP gate/up/down: 8-bit (per-layer config dict)
    //   - vision_embedder.patch_dense: quantized (.scales/.biases in index.json)
    //   - embed_vision.embedding_projection: quantized
    //   - embed_audio.embedding_projection: quantized
    //   - pos_embedding: NOT quantized (plain parameter, no scales/biases)
    //   - LayerNorms (patch_ln1, patch_ln2, pos_norm): NOT quantized
    //
    // The framework's VLMModelFactory applies quantization driven by config.quantization
    // and per-key overrides from the config dict. The quant_predicate here delegates to
    // the language model's predicate (which already handles the MLP 8-bit overrides for
    // dense layers). Vision/audio projection weights have their own quantization config
    // entries in the real checkpoint and are handled by the factory's per-key lookup.

    public var quantizationConfig: BaseConfiguration.Quantization? {
        config.quantization
    }
}
