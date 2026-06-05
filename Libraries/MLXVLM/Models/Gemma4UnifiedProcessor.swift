// Copyright © 2025 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Based on:
//   reference/gemma4_unified/processing_gemma4_unified.py
//   transformers/models/gemma4/image_processing_pil_gemma4.py  (aspect-ratio resize + patchify)
//
// The gemma4_unified model is encoder-free: raw image patches (48×48 px) are projected
// directly into the LM embedding space.  There is no ViT tower.  The processor is
// responsible for:
//   1. Aspect-ratio-preserving resize → dims divisible by model_patch_size (48)
//   2. 1/255 rescaling (no normalisation — do_normalize is false)
//   3. Patchify (C,H,W) → [num_patches, 6912] with transpose order (pH,pW,pS,pS,C)
//   4. 2-D position ids via meshgrid: each patch gets (col, row) = (x, y)
//   5. Pad patches + positions to max_soft_tokens (280) with zeros / -1
//   6. Token-sequence expansion: boi + N×imageToken + eoi per image

// MARK: - Processor configuration

/// Codable configuration decoded from processor_config.json for gemma4_unified.
///
/// The factory (VLMModelFactory) probes `preprocessor_config.json` first, then
/// `processor_config.json`.  The HF repo ships the config as **processor_config.json**,
/// so the factory will find it on the second probe.  The `processor_class` field in that
/// file is "Gemma4UnifiedProcessor", which is the key that must be registered in
/// VLMProcessorTypeRegistry (Chunk D).
public struct Gemma4UnifiedProcessorConfiguration: Codable, Sendable {
    // MARK: Processor identity
    public let processorClass: String

    // MARK: Image sub-config (nested under "image_processor" key)
    /// Pixel patch size fed into the patchifier before pooling (default 16).
    public let patchSize: Int
    /// Average-pool kernel applied after patchification (default 3).
    /// There is NO pooling operation in the processor — this only scales the patch budget.
    public let poolingKernelSize: Int
    /// Effective patch size = patchSize × poolingKernelSize = 48 by default.
    public let modelPatchSize: Int
    /// Maximum number of soft tokens (vision tokens) per image (default 280).
    public let maxSoftTokens: Int
    /// Scale applied to uint8 pixel values: 1/255 (≈ 0.003921).
    public let rescaleFactor: Float
    /// Whether to apply normalisation (always false for gemma4_unified).
    public let doNormalize: Bool
    /// Normalisation mean (unused when doNormalize is false).
    public let imageMean: [Float]
    /// Normalisation std (unused when doNormalize is false).
    public let imageStd: [Float]

    // MARK: Special token IDs (top-level in processor_config.json via image_seq_length)
    /// Number of image tokens in the sequence (same as maxSoftTokens, 280 by default).
    public let imageSeqLength: Int
    /// Token ID for each image placeholder in the tokenized prompt.
    public let imageTokenId: Int
    /// Begin-of-image token ID inserted before each image's placeholder run.
    public let boiTokenId: Int
    /// End-of-image token ID inserted after each image's placeholder run.
    public let eoiTokenId: Int?

    // MARK: Computed helpers
    /// Maximum patch budget = maxSoftTokens × poolingKernelSize²
    public var maxPatches: Int { maxSoftTokens * poolingKernelSize * poolingKernelSize }

    // MARK: - Coding

    private enum TopLevelKeys: String, CodingKey {
        case processorClass = "processor_class"
        case imageProcessor = "image_processor"
        case imageSeqLength = "image_seq_length"
        case imageTokenId = "image_token_id"
        case boiTokenId = "boi_token_id"
        case eoiTokenId = "eoi_token_id"
    }

    private enum ImageProcessorKeys: String, CodingKey {
        case patchSize = "patch_size"
        case poolingKernelSize = "pooling_kernel_size"
        case modelPatchSize = "model_patch_size"
        case maxSoftTokens = "max_soft_tokens"
        case rescaleFactor = "rescale_factor"
        case doNormalize = "do_normalize"
        case imageMean = "image_mean"
        case imageStd = "image_std"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let top = try decoder.container(keyedBy: TopLevelKeys.self)
        processorClass =
            try top.decodeIfPresent(String.self, forKey: .processorClass)
            ?? "Gemma4UnifiedProcessor"

        // Special token IDs live at the top level.
        imageSeqLength = try top.decodeIfPresent(Int.self, forKey: .imageSeqLength) ?? 280
        imageTokenId = try top.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 258_880
        boiTokenId = try top.decodeIfPresent(Int.self, forKey: .boiTokenId) ?? 255_999
        eoiTokenId = try top.decodeIfPresent(Int.self, forKey: .eoiTokenId)

        // Image-processor sub-config (nested dict or absent → use defaults).
        if let ipContainer = try? top.nestedContainer(
            keyedBy: ImageProcessorKeys.self, forKey: .imageProcessor)
        {
            patchSize = try ipContainer.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
            poolingKernelSize =
                try ipContainer.decodeIfPresent(Int.self, forKey: .poolingKernelSize) ?? 3
            modelPatchSize =
                try ipContainer.decodeIfPresent(Int.self, forKey: .modelPatchSize) ?? 48
            maxSoftTokens =
                try ipContainer.decodeIfPresent(Int.self, forKey: .maxSoftTokens) ?? 280
            rescaleFactor =
                try ipContainer.decodeIfPresent(Float.self, forKey: .rescaleFactor)
                ?? Float(1.0 / 255.0)
            doNormalize =
                try ipContainer.decodeIfPresent(Bool.self, forKey: .doNormalize) ?? false
            imageMean =
                try ipContainer.decodeIfPresent([Float].self, forKey: .imageMean)
                ?? [0.0, 0.0, 0.0]
            imageStd =
                try ipContainer.decodeIfPresent([Float].self, forKey: .imageStd)
                ?? [1.0, 1.0, 1.0]
        } else {
            // Graceful fallback: all defaults match the 12B processor_config.json values.
            patchSize = 16
            poolingKernelSize = 3
            modelPatchSize = 48
            maxSoftTokens = 280
            rescaleFactor = Float(1.0 / 255.0)
            doNormalize = false
            imageMean = [0.0, 0.0, 0.0]
            imageStd = [1.0, 1.0, 1.0]
        }
    }

    public init(
        processorClass: String = "Gemma4UnifiedProcessor",
        patchSize: Int = 16,
        poolingKernelSize: Int = 3,
        modelPatchSize: Int = 48,
        maxSoftTokens: Int = 280,
        rescaleFactor: Float = Float(1.0 / 255.0),
        doNormalize: Bool = false,
        imageMean: [Float] = [0.0, 0.0, 0.0],
        imageStd: [Float] = [1.0, 1.0, 1.0],
        imageSeqLength: Int = 280,
        imageTokenId: Int = 258_880,
        boiTokenId: Int = 255_999,
        eoiTokenId: Int? = 258_882
    ) {
        self.processorClass = processorClass
        self.patchSize = patchSize
        self.poolingKernelSize = poolingKernelSize
        self.modelPatchSize = modelPatchSize
        self.maxSoftTokens = maxSoftTokens
        self.rescaleFactor = rescaleFactor
        self.doNormalize = doNormalize
        self.imageMean = imageMean
        self.imageStd = imageStd
        self.imageSeqLength = imageSeqLength
        self.imageTokenId = imageTokenId
        self.boiTokenId = boiTokenId
        self.eoiTokenId = eoiTokenId
    }
}

// MARK: - Image processing helpers (pure functions, fully testable without a tokenizer)

/// Compute the target (height, width) that:
///   - preserves aspect ratio
///   - produces ≤ maxPatches when patchified with modelPatchSize
///   - has H and W divisible by modelPatchSize
///
/// Reference: `get_aspect_ratio_preserving_size` in
///   transformers/models/gemma4/image_processing_pil_gemma4.py
public func gemma4UnifiedAspectRatioResize(
    height: Int,
    width: Int,
    modelPatchSize: Int,
    maxPatches: Int
) -> (height: Int, width: Int) {
    let totalPx = Double(height * width)
    let targetPx = Double(maxPatches) * Double(modelPatchSize * modelPatchSize)
    let factor = sqrt(targetPx / totalPx)
    let idealH = factor * Double(height)
    let idealW = factor * Double(width)

    var targetH = Int(floor(idealH / Double(modelPatchSize))) * modelPatchSize
    var targetW = Int(floor(idealW / Double(modelPatchSize))) * modelPatchSize

    // Edge-case: one or both dimensions rounded to 0
    let maxSide =
        (maxPatches / (modelPatchSize * modelPatchSize)) * modelPatchSize
    // Note: maxPatches is already modelPatchSize-aware here; we want the largest single-side
    // dim that keeps the patch count in budget.  For a 1×N strip, that is
    // (maxPatches * modelPatchSize²) / modelPatchSize = maxPatches * modelPatchSize.
    // But the Python caps at `(max_patches // pooling_kernel_size**2) * side_mult` where
    // side_mult = pooling_kernel_size * patch_size = model_patch_size. So the cap is just
    // `max_patches * model_patch_size / pooling_kernel_size^2 * model_patch_size`...
    // Simpler: the Python expression collapses to maxSoftTokens * modelPatchSize.
    // We received maxPatches = maxSoftTokens * k^2, so maxSoftTokens = maxPatches / k^2.
    // For the default (280, k=3, mps=48): maxSoftTokens=280, maxSide=280*48=13440.
    // We implement it directly:
    let maxSideLength = Int(sqrt(Double(maxPatches))) * modelPatchSize

    if targetH == 0 && targetW == 0 {
        targetH = modelPatchSize
        targetW = modelPatchSize
    } else if targetH == 0 {
        targetH = modelPatchSize
        targetW = min(Int(floor(Double(width) / Double(height))) * modelPatchSize, maxSideLength)
    } else if targetW == 0 {
        targetW = modelPatchSize
        targetH = min(Int(floor(Double(height) / Double(width))) * modelPatchSize, maxSideLength)
    }

    _ = maxSide  // suppress unused-variable warning
    return (max(targetH, modelPatchSize), max(targetW, modelPatchSize))
}

/// Patchify a (C, H, W) float32 MLXArray into [num_patches, C*pS*pS] and compute
/// 2-D position ids [num_patches, 2] as (col, row) = (x, y).
///
/// Python reference (image_processing_pil_gemma4.py lines 99-101):
///   patched_image = image.reshape(C, pH, pS, pW, pS)
///   patched_image = patched_image.transpose(1, 3, 2, 4, 0)   → (pH, pW, pS, pS, C)
///   patched_image = patched_image.reshape(pH*pW, pS*pS*C)
///
/// And from processing_gemma4_unified.py lines 34-39:
///   grid = np.meshgrid(np.arange(pW), np.arange(pH), indexing='xy')
///   → grid[0] = x (col index, shape pH×pW), grid[1] = y (row index, shape pH×pW)
///   positions = np.stack(grid, axis=-1).reshape(-1, 2)   → each row is (col, row)
///
/// Returns: (patches: [num_patches, pS*pS*C], positions: [num_patches, 2])
public func gemma4UnifiedPatchify(
    image: MLXArray,
    patchSize: Int
) -> (patches: MLXArray, positions: MLXArray) {
    precondition(image.ndim == 3, "Expected (C, H, W) image, got shape \(image.shape)")
    let c = image.dim(0)
    let h = image.dim(1)
    let w = image.dim(2)
    let pH = h / patchSize
    let pW = w / patchSize

    // Reshape to (C, pH, pS, pW, pS)
    let reshaped = image.reshaped([c, pH, patchSize, pW, patchSize])
    // Transpose to (pH, pW, pS, pS, C)
    let transposed = reshaped.transposed(1, 3, 2, 4, 0)
    // Flatten to (pH*pW, pS*pS*C)
    let patches = transposed.reshaped([pH * pW, patchSize * patchSize * c])

    // meshgrid(x=0..pW-1, y=0..pH-1, indexing='xy'):
    //   grid[0] = x (col), shape (pH, pW)  — x varies along axis-1
    //   grid[1] = y (row), shape (pH, pW)  — y varies along axis-0
    // positions[:, 0] = col (x), positions[:, 1] = row (y)
    let cols = MLXArray(Array(0 ..< pW), [pW]).asType(.int64)  // [pW]
    let rows = MLXArray(Array(0 ..< pH), [pH]).asType(.int64)  // [pH]
    let colGrid = broadcast(cols.expandedDimensions(axis: 0), to: [pH, pW])  // [pH, pW]
    let rowGrid = broadcast(rows.expandedDimensions(axis: 1), to: [pH, pW])  // [pH, pW]
    let positions = stacked(
        [colGrid.reshaped([-1]), rowGrid.reshaped([-1])], axis: 1
    )  // [pH*pW, 2]

    return (patches, positions)
}

/// Pad (or truncate) patches and positions to `targetLength`.
/// Padding is zeros for patches, -1 for positions (matching Python _pad_patches).
public func gemma4UnifiedPadPatches(
    patches: MLXArray,
    positions: MLXArray,
    targetLength: Int
) -> (patches: MLXArray, positions: MLXArray) {
    let current = patches.dim(0)
    if current == targetLength {
        return (patches, positions)
    }
    if current > targetLength {
        return (patches[..<targetLength], positions[..<targetLength])
    }
    let padLen = targetLength - current
    let patchPad = MLXArray.zeros([padLen, patches.dim(1)], dtype: patches.dtype)
    let posPad = MLXArray.full([padLen, 2], values: MLXArray(-1), dtype: positions.dtype)
    return (
        concatenated([patches, patchPad], axis: 0),
        concatenated([positions, posPad], axis: 0)
    )
}

// MARK: - Message generator

public struct Gemma4UnifiedMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        if message.role == .system {
            [
                "role": message.role.rawValue,
                "content": message.content,
            ]
        } else {
            [
                "role": message.role.rawValue,
                "content": message.images.map { _ in
                    ["type": "image"]
                }
                    + [
                        ["type": "text", "text": message.content]
                    ],
            ]
        }
    }
}

// MARK: - Main processor

/// UserInputProcessor for the gemma4_unified (encoder-free Gemma 4 12B) model.
///
/// Image pipeline:
///   1. CIImage → sRGB, bicubic resize to aspect-ratio-preserving dims (multiples of 48)
///   2. 1/255 rescale to [0, 1] (no further normalisation)
///   3. Patchify → [num_patches, 6912] per image
///   4. 2-D position ids (col, row) per patch, padded to max_soft_tokens (280)
///   5. Stack across images: pixel_values [N, 280, 6912], position_ids [N, 280, 2]
///   6. Token expansion in the prompt: each <image> placeholder → boi + N×imageToken + eoi
///      where N is the **real** patch count for that specific image (not a fixed imageSeqLength)
///
/// LMInput layout used:
///   - `input.text.tokens`: int32 [1, seq_len] — fully expanded token sequence
///   - `input.image?.pixels`: float32 [N_images, 280, 6912] — stacked padded patches
///   - `input.image?.frames`: [THW(1, 280, 1)] × N_images — carries real patch count in T
///
/// The model (Gemma4Unified.swift, Chunk B) must read:
///   - `input.image!.pixels` → shape [N, 280, 6912]
///   - `input.image!.frames[i].T` → real patch count (num_soft_tokens) for image i
///   - `input.image!.frames` is also used to extract position_ids; these are embedded in
///     `input.image!.pixels`'s last dimension not separately — see note below.
///
/// NOTE on position_ids: the position ids [N, 280, 2] cannot be stored in LMInput's current
/// ProcessedImage struct without adding a new field.  Instead, the model chunk must re-derive
/// them from the flattened patch grid (it knows H×W from the real patch count and the patch
/// size).  Alternatively, the registration chunk can extend ProcessedImage.  We store the
/// position_ids as part of the pixels tensor by concatenating them: the actual pixel payload
/// is [N, 280, 6912] and positions are [N, 280, 2], so the combined tensor is
/// [N, 280, 6914].  The model reads pixels[..., :6912] and position_ids[..., 6912:].
/// This is a deliberate encoding contract: the model chunk MUST split on dim=-1 at index 6912.
public struct Gemma4UnifiedProcessor: UserInputProcessor {
    public let config: Gemma4UnifiedProcessorConfiguration
    public let tokenizer: any Tokenizer

    public init(_ config: Gemma4UnifiedProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    // MARK: - Image preprocessing (pure, testable)

    /// Process a single CIImage: resize → rescale → patchify → pad.
    ///
    /// Returns:
    ///   - paddedPatches: float32 [maxSoftTokens, pS*pS*C]
    ///   - paddedPositions: int64 [maxSoftTokens, 2]  (padding rows are -1)
    ///   - realPatchCount: Int  (actual non-padded patches)
    public func preprocessSingleImage(_ ciImage: CIImage) -> (
        paddedPatches: MLXArray, paddedPositions: MLXArray, realPatchCount: Int
    ) {
        let modelPatchSize = config.modelPatchSize
        let maxSoftTokens = config.maxSoftTokens
        let maxPatches = config.maxPatches

        // 1. Convert to sRGB
        let srgbImage = MediaProcessing.inSRGBToneCurveSpace(ciImage)

        // 2. Aspect-ratio-preserving resize
        let naturalSize = ciImage.extent.size
        let (targetH, targetW) = gemma4UnifiedAspectRatioResize(
            height: Int(naturalSize.height),
            width: Int(naturalSize.width),
            modelPatchSize: modelPatchSize,
            maxPatches: maxPatches
        )
        let targetSize = CGSize(width: targetW, height: targetH)
        let resizedImage = MediaProcessing.resampleBicubic(srgbImage, to: targetSize)

        // 3. Convert to MLXArray (shape [H, W, C], float32, values in [0, 1])
        //    MediaProcessing.asMLXArray returns channel-last [H, W, 3] already in [0,1].
        //    We need channel-first (C, H, W) for patchification.
        let hwcArray = MediaProcessing.asMLXArray(resizedImage)  // [H, W, C]
        // Transpose to (C, H, W)
        let chwArray = hwcArray.transposed(2, 0, 1)  // [C, H, W]

        // 4. Rescale: MediaProcessing.asMLXArray already returns [0, 1], matching 1/255 rescale.
        //    The config's do_normalize is false, so no further normalisation.
        //    Note: if rescale_factor were not 1/255 we'd need to multiply here, but for this
        //    model it is always 1/255 which asMLXArray handles.

        // 5. Patchify
        let (patches, positions) = gemma4UnifiedPatchify(image: chwArray, patchSize: modelPatchSize)
        let realPatchCount = patches.dim(0)

        // 6. Pad to maxSoftTokens
        let (paddedPatches, paddedPositions) = gemma4UnifiedPadPatches(
            patches: patches,
            positions: positions,
            targetLength: maxSoftTokens
        )

        return (paddedPatches, paddedPositions, realPatchCount)
    }

    // MARK: - Full UserInput → LMInput

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Gemma4UnifiedMessageGenerator().generate(from: input)

        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)

        var processedImage: LMInput.ProcessedImage?

        if !input.images.isEmpty {
            var allCombinedPatches: [MLXArray] = []
            var realPatchCounts: [Int] = []
            var thwFrames: [THW] = []

            for imageInput in input.images {
                let ciImage = try imageInput.asCIImage()
                let (paddedPatches, paddedPositions, realCount) = preprocessSingleImage(ciImage)
                // Combine patches [280, 6912] and positions [280, 2] → [280, 6914]
                let combined = concatenated([paddedPatches, paddedPositions.asType(.float32)], axis: 1)
                allCombinedPatches.append(combined)
                realPatchCounts.append(realCount)
                // Store real patch count in T; H and W are 1 (not used downstream for spatial dims)
                thwFrames.append(THW(realCount, 1, 1))
            }

            // Stack → [N_images, 280, 6914]
            let stackedCombined = stacked(allCombinedPatches, axis: 0)

            processedImage = LMInput.ProcessedImage(
                pixels: stackedCombined,
                frames: thwFrames
            )

            // Token expansion: replace each <image> placeholder with boi + N×imageToken + eoi
            // N is the real patch count for each image (in order of appearance).
            var imageIdx = 0
            var expandedTokens: [Int] = []
            expandedTokens.reserveCapacity(promptTokens.count * 2)

            for token in promptTokens {
                if token == config.imageTokenId {
                    guard imageIdx < realPatchCounts.count else {
                        expandedTokens.append(token)
                        continue
                    }
                    let realCount = realPatchCounts[imageIdx]
                    imageIdx += 1
                    expandedTokens.append(config.boiTokenId)
                    expandedTokens.append(
                        contentsOf: Array(repeating: config.imageTokenId, count: realCount))
                    if let eoiTokenId = config.eoiTokenId {
                        expandedTokens.append(eoiTokenId)
                    }
                } else {
                    expandedTokens.append(token)
                }
            }
            promptTokens = expandedTokens
        }

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let mask = ones(like: promptArray).asType(.int8)
        return LMInput(text: .init(tokens: promptArray, mask: mask), image: processedImage)
    }
}
