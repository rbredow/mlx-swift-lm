// Copyright © 2025 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXVLM
import XCTest

/// Tests for Gemma4UnifiedProcessorConfiguration and image-processing helpers.
///
/// Tests are split into two groups:
///
/// 1. **Pure-logic tests** (no MLXArray): config decoding, resize math, token expansion.
///    These run everywhere (CI, test runner without a GPU).
///
/// 2. **MLX-array tests**: patchify, position ids, padding, pixel scaling, shape checks.
///    These require Metal/GPU and are guarded with `skipIfMLXUnavailable()`.  When Metal
///    is absent the test is marked as skipped rather than failing.
///
/// Full UserInput → LMInput requires a network-loaded tokenizer and is NOT tested here;
/// that path is covered by integration tests.
public class Gemma4UnifiedProcessorTests: XCTestCase {

    // MARK: - Metal guard

    /// Skip this test if MLX cannot initialize (no Metal GPU available, e.g. in the
    /// standard swift-package test runner).
    private func skipIfMLXUnavailable(file: StaticString = #file, line: UInt = #line) throws {
        // Attempt a trivially-cheap MLX operation; if it throws or crashes the test
        // environment doesn't have Metal.  We detect this by checking whether the
        // MLX default device is available via a dummy array creation.
        // A simpler approach: check for the METAL_DEVICE_WRAPPER_TYPE env var absence,
        // but that's fragile.  Instead we gate on a build flag or simply try/catch.
        // The safest guard is to check whether a known-small MLX op panics.
        // In practice, the crash happens at the C level so we can't catch it in Swift.
        // We therefore use a compile-time flag or an explicit env var.
        if ProcessInfo.processInfo.environment["MLXVLM_GPU_TESTS"] != "1" {
            throw XCTSkip("MLX GPU tests skipped — set MLXVLM_GPU_TESTS=1 to enable")
        }
    }

    // MARK: - Shared config defaults

    static let defaultConfig = Gemma4UnifiedProcessorConfiguration(
        processorClass: "Gemma4UnifiedProcessor",
        patchSize: 16,
        poolingKernelSize: 3,
        modelPatchSize: 48,
        maxSoftTokens: 280,
        rescaleFactor: Float(1.0 / 255.0),
        doNormalize: false,
        imageMean: [0.0, 0.0, 0.0],
        imageStd: [1.0, 1.0, 1.0],
        imageSeqLength: 280,
        imageTokenId: 258_880,
        boiTokenId: 255_999,
        eoiTokenId: 258_882
    )

    // MARK: - Config decoding (no MLX — always runs)

    private static let processorConfigJSON = """
    {
        "processor_class": "Gemma4UnifiedProcessor",
        "image_processor": {
            "do_convert_rgb": true,
            "do_normalize": false,
            "do_rescale": true,
            "do_resize": true,
            "image_mean": [0.0, 0.0, 0.0],
            "image_processor_type": "Gemma4UnifiedImageProcessor",
            "image_std": [1.0, 1.0, 1.0],
            "max_soft_tokens": 280,
            "model_patch_size": 48,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "resample": 3,
            "rescale_factor": 0.00392156862745098,
            "size": {"height": 224, "width": 224}
        },
        "audio_ms_per_token": 40
    }
    """

    func testConfigDecoding() throws {
        let data = Self.processorConfigJSON.data(using: .utf8)!
        let config = try JSONDecoder().decode(
            Gemma4UnifiedProcessorConfiguration.self, from: data)
        XCTAssertEqual(config.processorClass, "Gemma4UnifiedProcessor")
        XCTAssertEqual(config.patchSize, 16)
        XCTAssertEqual(config.poolingKernelSize, 3)
        XCTAssertEqual(config.modelPatchSize, 48)
        XCTAssertEqual(config.maxSoftTokens, 280)
        XCTAssertFalse(config.doNormalize)
        XCTAssertEqual(config.imageTokenId, 258_880)
        XCTAssertEqual(config.boiTokenId, 255_999)
    }

    func testConfigDecodingMissingImageProcessor() throws {
        let minimalJSON = """
        {"processor_class": "Gemma4UnifiedProcessor"}
        """
        let data = minimalJSON.data(using: .utf8)!
        let config = try JSONDecoder().decode(
            Gemma4UnifiedProcessorConfiguration.self, from: data)
        XCTAssertEqual(config.modelPatchSize, 48)
        XCTAssertEqual(config.maxSoftTokens, 280)
        XCTAssertEqual(config.maxPatches, 280 * 9)  // 280 × 3² = 2520
    }

    func testMaxPatchesComputed() {
        let config = Self.defaultConfig
        // maxPatches = maxSoftTokens × poolingKernelSize² = 280 × 9 = 2520
        XCTAssertEqual(config.maxPatches, 2520)
    }

    // MARK: - Aspect-ratio resize (pure math — always runs)

    // Budget: maxPatches × patchSize² = 2520 × 16² = 645,120 px → ≤ 280 model
    // patches of 48px (2520 / 3² ). Expected values computed from the Python
    // formula in transformers get_aspect_ratio_preserving_size.

    func testResizeLargeImageFitsInBudget() {
        // 6000×4000 (W×H): factor √(645120/24e6)=0.164 → H 624, W 960 → 13×20=260.
        let (h, w) = gemma4UnifiedAspectRatioResize(
            height: 4000, width: 6000, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
        XCTAssertEqual(h, 624)
        XCTAssertEqual(w, 960)
        XCTAssertLessThanOrEqual((h / 48) * (w / 48), 280)
    }

    func testResizeLargeImageApproximateAspectRatio() {
        // 6000×4000 has aspect ratio 1.5:1
        let (h, w) = gemma4UnifiedAspectRatioResize(
            height: 4000, width: 6000, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
        let ratio = Double(w) / Double(h)
        XCTAssertEqual(ratio, 1.5, accuracy: 0.1, "Aspect ratio should be approximately preserved")
    }

    func testResizeSquareImagePreservesAspectAndFitsBudget() {
        // 96×96 upscales toward the budget: ideal 803.2 → 768×768 → 16×16 = 256.
        let (h, w) = gemma4UnifiedAspectRatioResize(
            height: 96, width: 96, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
        XCTAssertEqual(h, 768)
        XCTAssertEqual(w, 768)
    }

    func testResizeAspectRatioPreserved2to1() {
        // 200×400 (H×W): factor 2.840 → H 568→528 (11), W 1136→1104 (23) → 253 patches.
        let (h, w) = gemma4UnifiedAspectRatioResize(
            height: 200, width: 400, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
        XCTAssertEqual(h, 528)
        XCTAssertEqual(w, 1104)
        let ratio = Double(w) / Double(h)
        XCTAssertEqual(ratio, 2.0, accuracy: 0.25, "2:1 aspect should be approximately preserved")
    }

    func testResizeGoldenImageDims() {
        // The parity test image (1206×2110 W×H) → 576×1056 → 12×22 = 264 patches,
        // matching the Python mlx-vlm golden run exactly.
        let (h, w) = gemma4UnifiedAspectRatioResize(
            height: 2110, width: 1206, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
        XCTAssertEqual(h, 1056)
        XCTAssertEqual(w, 576)
        XCTAssertEqual((h / 48) * (w / 48), 264)
    }

    func testResizeResultDivisibleByModelPatchSize() {
        // Various unusual dimensions: dims multiple of 48, ≤ 280 model patches,
        // and the area budget (645,120 px) is never exceeded.
        let testCases: [(Int, Int)] = [
            (1000, 750), (3000, 4000), (100, 100), (7680, 4320),
        ]
        for (inH, inW) in testCases {
            let (h, w) = gemma4UnifiedAspectRatioResize(
                height: inH, width: inW, patchSize: 16, maxPatches: 2520, poolingKernelSize: 3)
            XCTAssertEqual(h % 48, 0, "H=\(h) not divisible by 48 for input \(inH)×\(inW)")
            XCTAssertEqual(w % 48, 0, "W=\(w) not divisible by 48 for input \(inH)×\(inW)")
            XCTAssertLessThanOrEqual((h / 48) * (w / 48), 280,
                "Patch count exceeds 280 model-patch budget for input \(inH)×\(inW)")
            XCTAssertLessThanOrEqual(h * w, 645_120,
                "Pixel area exceeds budget for input \(inH)×\(inW)")
        }
    }

    // MARK: - Token expansion (pure logic — always runs)

    /// Token expansion helper — mirrors the expand loop in Gemma4UnifiedProcessor.prepare.
    private func expandTokens(
        base: [Int],
        realPatchCounts: [Int],
        imageTokenId: Int = 258_880,
        boiTokenId: Int = 255_999,
        eoiTokenId: Int? = 258_882
    ) -> [Int] {
        var imageIdx = 0
        var result: [Int] = []
        for token in base {
            if token == imageTokenId {
                guard imageIdx < realPatchCounts.count else {
                    result.append(token)
                    continue
                }
                let realCount = realPatchCounts[imageIdx]
                imageIdx += 1
                result.append(boiTokenId)
                result.append(contentsOf: Array(repeating: imageTokenId, count: realCount))
                if let eoi = eoiTokenId {
                    result.append(eoi)
                }
            } else {
                result.append(token)
            }
        }
        return result
    }

    func testTokenExpansionSingleImage() {
        // Prompt [textA, <image>, textB] with realPatchCount=4
        let imageTokenId = 258_880
        let boiTokenId = 255_999
        let eoiTokenId = 258_882
        let base = [1, 2, imageTokenId, 3, 4]
        let expanded = expandTokens(
            base: base, realPatchCounts: [4],
            imageTokenId: imageTokenId, boiTokenId: boiTokenId, eoiTokenId: eoiTokenId)

        // Expected: [1, 2, boi, img, img, img, img, eoi, 3, 4]
        XCTAssertEqual(expanded.count, 10)
        XCTAssertEqual(expanded[2], boiTokenId, "Token after text should be boi")
        XCTAssertEqual(expanded[3], imageTokenId, "First image token")
        XCTAssertEqual(expanded[6], imageTokenId, "Last image token (4th)")
        XCTAssertEqual(expanded[7], eoiTokenId, "After image tokens should be eoi")
        XCTAssertEqual(expanded.filter { $0 == imageTokenId }.count, 4)
    }

    func testTokenExpansionTwoImages() {
        let imageTokenId = 258_880
        let boiTokenId = 255_999
        let eoiTokenId = 258_882
        // Prompt: [text, <img1>, text, <img2>, text]  realPatchCounts = [3, 5]
        let base = [1, imageTokenId, 2, imageTokenId, 3]
        let expanded = expandTokens(
            base: base, realPatchCounts: [3, 5],
            imageTokenId: imageTokenId, boiTokenId: boiTokenId, eoiTokenId: eoiTokenId)

        // Image 1: boi + 3×img + eoi (5 tokens)
        // Image 2: boi + 5×img + eoi (7 tokens)
        // Total: 1 + 5 + 1 + 7 + 1 = 15
        XCTAssertEqual(expanded.count, 15)
        XCTAssertEqual(expanded[1], boiTokenId)   // start of image 1
        XCTAssertEqual(expanded[5], eoiTokenId)   // end of image 1
        XCTAssertEqual(expanded[7], boiTokenId)   // start of image 2
        XCTAssertEqual(expanded[13], eoiTokenId)  // end of image 2
        XCTAssertEqual(expanded.filter { $0 == imageTokenId }.count, 8)  // 3 + 5
    }

    func testTokenExpansionNoEoi() {
        let imageTokenId = 258_880
        let boiTokenId = 255_999
        let base = [imageTokenId]
        let expanded = expandTokens(
            base: base, realPatchCounts: [2],
            imageTokenId: imageTokenId, boiTokenId: boiTokenId, eoiTokenId: nil)
        // No eoi: [boi, img, img]
        XCTAssertEqual(expanded.count, 3)
        XCTAssertEqual(expanded[0], boiTokenId)
        XCTAssertEqual(expanded[1], imageTokenId)
        XCTAssertEqual(expanded[2], imageTokenId)
    }

    func testTokenExpansionPerImageCount() {
        // Each image must use its own real count, not a shared imageSeqLength
        let imageTokenId = 258_880
        let base = [imageTokenId, imageTokenId]
        // Image 0: 2 patches, Image 1: 7 patches
        let expanded = expandTokens(
            base: base, realPatchCounts: [2, 7],
            imageTokenId: imageTokenId, boiTokenId: 111, eoiTokenId: 222)
        // [boi, img×2, eoi, boi, img×7, eoi] = 4 + 9 = 13
        XCTAssertEqual(expanded.count, 13)
        XCTAssertEqual(expanded.filter { $0 == imageTokenId }.count, 9)
    }

    // MARK: - Patchify flatten order (MLX — skipped without GPU)

    /// Build a synthetic (C, H, W) channel-first image whose pixel values encode their
    /// (channel, row, col) coordinates.
    private func syntheticCHWMLXImage(c: Int, h: Int, w: Int) throws -> MLXArray {
        var data = [Float](repeating: 0, count: c * h * w)
        for ch in 0 ..< c {
            for r in 0 ..< h {
                for co in 0 ..< w {
                    data[ch * h * w + r * w + co] = Float(ch * 1000 + r * 100 + co)
                }
            }
        }
        return MLXArray(data, [c, h, w])
    }

    func testPatchifyFlattenOrder() throws {
        try skipIfMLXUnavailable()
        // Image: 3 channels, 1 row × 2 cols of patches (pS=48)
        let c = 3
        let pS = 48
        let image = try syntheticCHWMLXImage(c: c, h: pS, w: pS * 2)
        let (patches, _) = gemma4UnifiedPatchify(image: image, patchSize: pS)

        // Shape: [2, 6912]
        XCTAssertEqual(patches.dim(0), 2)
        XCTAssertEqual(patches.dim(1), pS * pS * c)

        // Flatten order (pH, pW, pS, pS, C): within each patch, innermost = channel.
        // Element [patch=0, idx=0]: ch=0, row=0, col=0 → value = 0*1000+0*100+0 = 0
        // Element [patch=0, idx=1]: ch=1, row=0, col=0 → value = 1000
        // Element [patch=0, idx=2]: ch=2, row=0, col=0 → value = 2000
        // Element [patch=0, idx=3]: ch=0, row=0, col=1 → value = 1
        // Element [patch=1, idx=0]: ch=0, row=0, col=pS → value = pS = 48
        let data = patches.asArray(Float.self)
        XCTAssertEqual(data[0], 0.0, accuracy: 1e-3, "patch[0][0]: ch=0, r=0, c=0")
        XCTAssertEqual(data[1], 1000.0, accuracy: 1e-3, "patch[0][1]: ch=1, r=0, c=0")
        XCTAssertEqual(data[2], 2000.0, accuracy: 1e-3, "patch[0][2]: ch=2, r=0, c=0")
        XCTAssertEqual(data[3], 1.0, accuracy: 1e-3, "patch[0][3]: ch=0, r=0, c=1")
        XCTAssertEqual(data[pS * pS * c], 48.0, accuracy: 1e-3, "patch[1][0]: ch=0, r=0, c=pS")
    }

    func testPositionIdsSingleRowGrid() throws {
        try skipIfMLXUnavailable()
        // pH=1, pW=2 → positions (col=0,row=0) and (col=1,row=0)
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS, w: pS * 2)
        let (_, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)

        XCTAssertEqual(positions.dim(0), 2)
        XCTAssertEqual(positions.dim(1), 2)

        let posData = positions.asArray(Int64.self)
        // patch 0: (col=0, row=0)
        XCTAssertEqual(posData[0], 0, "patch[0] col")
        XCTAssertEqual(posData[1], 0, "patch[0] row")
        // patch 1: (col=1, row=0)
        XCTAssertEqual(posData[2], 1, "patch[1] col")
        XCTAssertEqual(posData[3], 0, "patch[1] row")
    }

    func testPositionIds2x2Grid() throws {
        try skipIfMLXUnavailable()
        // pH=2, pW=2 → 4 patches in row-major (pH outer, pW inner)
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS * 2, w: pS * 2)
        let (_, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)

        XCTAssertEqual(positions.dim(0), 4)
        let p = positions.asArray(Int64.self)
        // meshgrid(x=0..1, y=0..1, indexing='xy'), row-major:
        XCTAssertEqual(p[0], 0); XCTAssertEqual(p[1], 0)  // (col,row)=(0,0)
        XCTAssertEqual(p[2], 1); XCTAssertEqual(p[3], 0)  // (col,row)=(1,0)
        XCTAssertEqual(p[4], 0); XCTAssertEqual(p[5], 1)  // (col,row)=(0,1)
        XCTAssertEqual(p[6], 1); XCTAssertEqual(p[7], 1)  // (col,row)=(1,1)
    }

    func testPaddingFillsToMaxSoftTokens() throws {
        try skipIfMLXUnavailable()
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS, w: pS)
        let (patches, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)
        XCTAssertEqual(patches.dim(0), 1)

        let (paddedPatches, paddedPositions) = gemma4UnifiedPadPatches(
            patches: patches, positions: positions, targetLength: 280)
        XCTAssertEqual(paddedPatches.dim(0), 280)
        XCTAssertEqual(paddedPositions.dim(0), 280)
    }

    func testPaddingRowsAreZeroForPatches() throws {
        try skipIfMLXUnavailable()
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS, w: pS)
        let (patches, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)
        let (paddedPatches, _) = gemma4UnifiedPadPatches(
            patches: patches, positions: positions, targetLength: 5)

        let data = paddedPatches.asArray(Float.self)
        let patchDim = pS * pS * 1
        for i in patchDim ..< data.count {
            XCTAssertEqual(data[i], 0.0, "Padding rows in patches should be zero at flat index \(i)")
        }
    }

    func testPaddingRowsAreMinusOneForPositions() throws {
        try skipIfMLXUnavailable()
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS, w: pS)
        let (patches, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)
        let (_, paddedPositions) = gemma4UnifiedPadPatches(
            patches: patches, positions: positions, targetLength: 5)

        let data = paddedPositions.asArray(Int64.self)
        // Rows 1..4 (indices 2..9) should be all -1
        for i in 2 ..< data.count {
            XCTAssertEqual(data[i], -1, "Padding row position at index \(i) should be -1")
        }
    }

    func testPaddingTruncatesWhenTooLong() throws {
        try skipIfMLXUnavailable()
        let pS = 48
        let image = try syntheticCHWMLXImage(c: 1, h: pS, w: pS * 5)
        let (patches, positions) = gemma4UnifiedPatchify(image: image, patchSize: pS)
        XCTAssertEqual(patches.dim(0), 5)

        let (tp, tpos) = gemma4UnifiedPadPatches(
            patches: patches, positions: positions, targetLength: 3)
        XCTAssertEqual(tp.dim(0), 3)
        XCTAssertEqual(tpos.dim(0), 3)
    }

    // MARK: - Pixel scaling (MLX — skipped without GPU)

    func testWhitePixelScalesToOne() throws {
        try skipIfMLXUnavailable()
        let whiteImage = CIImage(color: CIColor.white)
            .cropped(to: CGRect(x: 0, y: 0, width: 48, height: 48))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (patches, _, _, _, _) = processor.preprocessSingleImage(whiteImage)
        let data = patches.asArray(Float.self)
        for v in data.prefix(10) {
            XCTAssertEqual(v, 1.0, accuracy: 0.02, "White pixel should scale to ≈ 1.0")
        }
    }

    func testBlackPixelScalesToZero() throws {
        try skipIfMLXUnavailable()
        let blackImage = CIImage(color: CIColor.black)
            .cropped(to: CGRect(x: 0, y: 0, width: 48, height: 48))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (patches, _, _, _, _) = processor.preprocessSingleImage(blackImage)
        let data = patches.asArray(Float.self)
        for v in data.prefix(10) {
            XCTAssertEqual(v, 0.0, accuracy: 0.02, "Black pixel should scale to ≈ 0.0")
        }
    }

    func testNoRecentering() throws {
        try skipIfMLXUnavailable()
        // 0.5 grey maps to ≈ 0.5, NOT to 0.0 (SigLIP-style 2*(x-0.5)=0 would fail)
        let greyColor = CIColor(red: 0.5, green: 0.5, blue: 0.5)
        let greyImage = CIImage(color: greyColor)
            .cropped(to: CGRect(x: 0, y: 0, width: 48, height: 48))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (patches, _, _, _, _) = processor.preprocessSingleImage(greyImage)
        let data = patches.asArray(Float.self)
        for v in data.prefix(5) {
            XCTAssertGreaterThan(v, 0.3, "Grey should not recentre to 0")
            XCTAssertLessThan(v, 0.7, "Grey pixel should be around 0.5")
        }
    }

    // MARK: - Shape checks (MLX — skipped without GPU)

    func testPreprocessOutputShapes48x48() throws {
        try skipIfMLXUnavailable()
        // Python always rescales toward the pixel budget (max_patches·16² px),
        // UPSCALING small images: 48×48 → factor √(645120/2304) ≈ 16.73 →
        // floor(803/48)·48 = 768×768 → 16×16 = 256 patches.
        let image = CIImage(color: CIColor.white)
            .cropped(to: CGRect(x: 0, y: 0, width: 48, height: 48))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (patches, positions, realCount, gridH, gridW) = processor.preprocessSingleImage(image)

        XCTAssertEqual(patches.dim(0), config.maxSoftTokens)
        XCTAssertEqual(patches.dim(1), 48 * 48 * 3)
        XCTAssertEqual(positions.dim(0), config.maxSoftTokens)
        XCTAssertEqual(positions.dim(1), 2)
        XCTAssertEqual(realCount, 256)
        XCTAssertEqual(gridH, 16)
        XCTAssertEqual(gridW, 16)
    }

    func testPreprocessOutputShapes96x48() throws {
        try skipIfMLXUnavailable()
        // 96×48 (W×H): factor √(645120/4608) ≈ 11.83 → H 48·11.83=567.9 →
        // floor→528 (11 patches); W 96·11.83=1135.9 → floor→1104 (23 patches)
        // → 11×23 = 253 patches.
        let image = CIImage(color: CIColor.white)
            .cropped(to: CGRect(x: 0, y: 0, width: 96, height: 48))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (_, _, realCount, gridH, gridW) = processor.preprocessSingleImage(image)
        XCTAssertEqual(gridH, 11)
        XCTAssertEqual(gridW, 23)
        XCTAssertEqual(realCount, 253)
    }

    func testPreprocessGoldenImageDims() throws {
        try skipIfMLXUnavailable()
        // Golden parity case (reference/parity): a 1206×2110 (W×H) photo resizes
        // to 576×1056 → 12×22 grid = 264 real patches. The Python mlx-vlm run on
        // the same image produced exactly 264 image tokens.
        let image = CIImage(color: CIColor.white)
            .cropped(to: CGRect(x: 0, y: 0, width: 1206, height: 2110))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (_, _, realCount, gridH, gridW) = processor.preprocessSingleImage(image)
        XCTAssertEqual(gridH, 22)
        XCTAssertEqual(gridW, 12)
        XCTAssertEqual(realCount, 264)
    }

    func testGridDimensionsMatchPatchCount() throws {
        try skipIfMLXUnavailable()
        // 144×96 → 3 patches wide × 2 patches tall.
        let image = CIImage(color: CIColor.white)
            .cropped(to: CGRect(x: 0, y: 0, width: 144, height: 96))
        let config = Self.defaultConfig
        let processor = Gemma4UnifiedProcessor(config, tokenizer: TestTokenizer())
        let (patches, _, realCount, gridH, gridW) = processor.preprocessSingleImage(image)
        XCTAssertEqual(realCount, gridH * gridW,
            "real patch count must equal the grid the model derives position ids from")
        XCTAssertEqual(patches.dim(1), 6912, "pixels carry patch data only (no packed ids)")
    }

    // MARK: - Processor config file name (documentation test — always runs)

    /// Documents the file-name discovery contract for registration (Chunk D):
    ///   - VLMModelFactory probes `preprocessor_config.json` first, then `processor_config.json`.
    ///   - The Gemma 4 Unified HF repo ships as `processor_config.json` (second probe).
    ///   - The registration key in VLMProcessorTypeRegistry must be "Gemma4UnifiedProcessor".
    func testDocumentProcessorConfigFileName() {
        let config = Self.defaultConfig
        XCTAssertEqual(config.processorClass, "Gemma4UnifiedProcessor",
            "processor_class must match the VLMProcessorTypeRegistry key")
    }
}
