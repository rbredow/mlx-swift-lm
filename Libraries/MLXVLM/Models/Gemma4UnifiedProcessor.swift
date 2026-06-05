// Copyright © 2025 Apple Inc.

import CoreImage
import CoreImage.CIFilterBuiltins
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
        // Default to 258882 (<image|>) — the HF processor_config.json does not include
        // eoi_token_id, but the Python Gemma4Processor reads it from the tokenizer as
        // eoi_token_id = 258882.  Hard-code the same default here so the eoi is always emitted.
        eoiTokenId = try top.decodeIfPresent(Int.self, forKey: .eoiTokenId) ?? 258_882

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
/// Faithful port of transformers' `get_aspect_ratio_preserving_size`
/// (video_processing_gemma4.py): scale (up OR down) toward a total-pixel budget
/// of `maxPatches × patchSize²` (with the default 2520 × 16² = 645,120 px),
/// flooring both dims to multiples of `poolingKernelSize × patchSize` (48).
/// The resulting 48px model-patch count is therefore ≤ maxPatches / k² = 280.
public func gemma4UnifiedAspectRatioResize(
    height: Int,
    width: Int,
    patchSize: Int,
    maxPatches: Int,
    poolingKernelSize: Int
) -> (height: Int, width: Int) {
    let totalPx = Double(height * width)
    let targetPx = Double(maxPatches) * Double(patchSize * patchSize)
    let factor = (targetPx / totalPx).squareRoot()
    let idealH = factor * Double(height)
    let idealW = factor * Double(width)
    let sideMult = poolingKernelSize * patchSize  // = model_patch_size = 48

    var targetH = Int(floor(idealH / Double(sideMult))) * sideMult
    var targetW = Int(floor(idealW / Double(sideMult))) * sideMult

    precondition(
        targetH != 0 || targetW != 0,
        "Attempting to resize \(height)x\(width) to a 0x0 image")

    // Extreme aspect ratios: one dimension floored to 0 — pin it to one
    // patch row/col and cap the other (matches the Python edge-case handling).
    let maxSideLength = (maxPatches / (poolingKernelSize * poolingKernelSize)) * sideMult
    if targetH == 0 {
        targetH = sideMult
        targetW = min(Int(floor(Double(width) / Double(height))) * sideMult, maxSideLength)
    } else if targetW == 0 {
        targetW = sideMult
        targetH = min(Int(floor(Double(height) / Double(width))) * sideMult, maxSideLength)
    }

    return (targetH, targetW)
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
/// LMInput layout used (consumed by Gemma4Unified.prepare):
///   - `input.text.tokens`: int32 [1, seq_len] — fully expanded token sequence
///   - `input.image?.pixels`: float32 [N_images, 280, 6912] — stacked padded patches
///   - `input.image?.frames`: [THW(1, pH_i, pW_i)] × N_images — the 48px patch grid of
///     image i (so realPatchCount_i = pH_i × pW_i). The model re-derives position ids
///     (col, row) row-major from the grid — identical to the meshgrid this processor
///     computes — padded with -1 rows to pixels.dim(1). ProcessedImage has no slot for
///     a separate position-id tensor, and the grid fully determines it.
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
    ///   - realPatchCount: Int  (actual non-padded patches, == gridH × gridW)
    ///   - gridH/gridW: the 48px patch grid dimensions after resize
    public func preprocessSingleImage(_ ciImage: CIImage) -> (
        paddedPatches: MLXArray, paddedPositions: MLXArray, realPatchCount: Int,
        gridH: Int, gridW: Int
    ) {
        let modelPatchSize = config.modelPatchSize
        let maxSoftTokens = config.maxSoftTokens
        let maxPatches = config.maxPatches

        // 1. Convert to sRGB
        let srgbImage = MediaProcessing.inSRGBToneCurveSpace(ciImage)

        // 2. Aspect-ratio-preserving resize (edge-clamped bicubic).
        //    PIL's resize clamps at image edges; CIBicubicScaleTransform samples
        //    transparent black beyond the extent, which bleeds darkness into edge
        //    patches (catastrophically so when upscaling small images). Clamp to
        //    extent first, scale, then crop to the exact target rect.
        let naturalSize = ciImage.extent.size
        let (targetH, targetW) = gemma4UnifiedAspectRatioResize(
            height: Int(naturalSize.height),
            width: Int(naturalSize.width),
            patchSize: config.patchSize,
            maxPatches: maxPatches,
            poolingKernelSize: config.poolingKernelSize
        )
        let scaleFilter = CIFilter.bicubicScaleTransform()
        scaleFilter.inputImage = srgbImage.clampedToExtent()
        scaleFilter.scale = Float(CGFloat(targetH) / srgbImage.extent.height)
        scaleFilter.aspectRatio = Float(
            (CGFloat(targetW) / srgbImage.extent.width)
                / (CGFloat(targetH) / srgbImage.extent.height))
        let resizedImage = scaleFilter.outputImage!.cropped(
            to: CGRect(x: 0, y: 0, width: targetW, height: targetH))

        // 3. Convert to MLXArray. MediaProcessing.asMLXArray returns [1, C, H, W]
        //    float32 in [0, 1]; drop the batch dim for patchification.
        let chwArray = MediaProcessing.asMLXArray(resizedImage).squeezed(axis: 0)  // [C, H, W]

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

        return (paddedPatches, paddedPositions, realPatchCount, targetH / modelPatchSize,
            targetW / modelPatchSize)
    }

    // MARK: - Full UserInput → LMInput

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Gemma4UnifiedMessageGenerator().generate(from: input)

        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)

        var processedImage: LMInput.ProcessedImage?

        if !input.images.isEmpty {
            var allPatches: [MLXArray] = []
            var realPatchCounts: [Int] = []
            var thwFrames: [THW] = []

            for imageInput in input.images {
                let ciImage = try imageInput.asCIImage()
                let (paddedPatches, _, realCount, gridH, gridW) = preprocessSingleImage(ciImage)
                allPatches.append(paddedPatches)
                realPatchCounts.append(realCount)
                // THW(1, pH, pW): the 48px patch grid — the model re-derives the
                // (col, row) position ids from this grid (T is unused/1).
                thwFrames.append(THW(1, gridH, gridW))
            }

            // Stack → [N_images, 280, 6912]
            let stackedPatches = stacked(allPatches, axis: 0)

            processedImage = LMInput.ProcessedImage(
                pixels: stackedPatches,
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
