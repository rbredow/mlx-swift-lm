import Foundation
import MLXLMCommon

// Configuration structs for the gemma4_unified model architecture (Google Gemma 4 12B).
// The text stack reuses Gemma4TextConfiguration from Gemma4.swift verbatim — all 48-layer
// text_config fields decode cleanly into the existing struct (see decision note in Gemma4.swift
// for the one added field: useBidirectionalAttention).
//
// Reference: mlx_vlm/models/gemma4_unified/config.py

// MARK: - Vision configuration (encoder-free)

/// Vision configuration for the gemma4_unified encoder-free vision path.
/// Unlike gemma4 (which has a full ViT tower with many fields), the unified model's
/// vision_config only describes the projection/pooling bridge from raw patches to the
/// language model's embedding space. There is NO hidden_size / num_hidden_layers tower.
public struct Gemma4UnifiedVisionConfiguration: Codable, Sendable {
    /// Always "gemma4_unified_vision".
    public let modelType: String
    /// Pixel patch size fed into the patchifier (16x16 pixels → one patch token).
    public let patchSize: Int
    /// Kernel size of the average-pool that downsamples patch tokens (default 3).
    public let poolingKernelSize: Int
    /// Effective patch size after pooling: patchSize * poolingKernelSize = 48.
    public let modelPatchSize: Int
    /// Output projection dimension; matches the LM hidden_size (3840 for 12B).
    public let mmEmbedDim: Int
    /// Square root of the position-embedding table size (1120 → ~33x33 positions).
    public let mmPosembSize: Int
    /// Number of soft vision tokens per image produced by the vision bridge (280).
    public let numSoftTokens: Int
    /// RMS-norm epsilon used in vision projection layers.
    public let rmsNormEps: Float
    /// Output projection dimension (same as mmEmbedDim; exposed separately by config).
    public let outputProjDims: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case patchSize = "patch_size"
        case poolingKernelSize = "pooling_kernel_size"
        case modelPatchSize = "model_patch_size"
        case mmEmbedDim = "mm_embed_dim"
        case mmPosembSize = "mm_posemb_size"
        case numSoftTokens = "num_soft_tokens"
        case rmsNormEps = "rms_norm_eps"
        case outputProjDims = "output_proj_dims"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_unified_vision"
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        poolingKernelSize = try c.decodeIfPresent(Int.self, forKey: .poolingKernelSize) ?? 3
        modelPatchSize = try c.decodeIfPresent(Int.self, forKey: .modelPatchSize) ?? 48
        mmEmbedDim = try c.decodeIfPresent(Int.self, forKey: .mmEmbedDim) ?? 3840
        mmPosembSize = try c.decodeIfPresent(Int.self, forKey: .mmPosembSize) ?? 1120
        numSoftTokens = try c.decodeIfPresent(Int.self, forKey: .numSoftTokens) ?? 280
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        outputProjDims = try c.decodeIfPresent(Int.self, forKey: .outputProjDims) ?? 3840
    }
}

// MARK: - Audio configuration (stub)

/// Audio configuration for the gemma4_unified audio path.
/// In practice only a projection embedding is used; this struct captures enough
/// fields to successfully decode the config.json without failing on unknown keys.
public struct Gemma4UnifiedAudioConfiguration: Codable, Sendable {
    public let modelType: String
    /// Number of audio samples consumed per audio token.
    public let audioSamplesPerToken: Int
    /// Embedding dimension for audio features.
    public let audioEmbedDim: Int
    /// Hidden size (same as audioEmbedDim for the 12B: 640).
    public let hiddenSize: Int
    /// Output projection dimension (640 for 12B).
    public let outputProjDims: Int
    public let rmsNormEps: Float

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case audioSamplesPerToken = "audio_samples_per_token"
        case audioEmbedDim = "audio_embed_dim"
        case hiddenSize = "hidden_size"
        case outputProjDims = "output_proj_dims"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_unified_audio"
        audioSamplesPerToken =
            try c.decodeIfPresent(Int.self, forKey: .audioSamplesPerToken) ?? 640
        audioEmbedDim = try c.decodeIfPresent(Int.self, forKey: .audioEmbedDim) ?? 640
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 640
        outputProjDims = try c.decodeIfPresent(Int.self, forKey: .outputProjDims) ?? 640
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
    }
}

// MARK: - Top-level configuration

/// Top-level configuration for the gemma4_unified model (Gemma 4 12B multimodal).
///
/// The text stack is fully reused via `Gemma4TextConfiguration` — all 48-layer text
/// fields decode cleanly. The vision and audio configs are new structs specific to
/// the encoder-free unified architecture.
public struct Gemma4UnifiedConfiguration: Codable, Sendable {
    /// Always "gemma4_unified".
    public let modelType: String

    /// Text (language model) configuration — reuses Gemma4TextConfiguration.
    public let textConfiguration: Gemma4TextConfiguration

    /// Encoder-free vision bridge configuration.
    public let visionConfiguration: Gemma4UnifiedVisionConfiguration

    /// Audio embedding configuration (stub).
    public let audioConfiguration: Gemma4UnifiedAudioConfiguration?

    /// Quantization configuration (present for quantized checkpoints).
    public let quantization: BaseConfiguration.Quantization?

    // MARK: Special token IDs
    public let imageTokenId: Int
    public let boiTokenId: Int
    public let eoiTokenId: Int
    public let audioTokenId: Int?
    public let videoTokenId: Int?
    /// Index used to mark the end of an audio segment in the token stream.
    /// Note: the 12B config has `eoa_token_index` (not `eoa_token_id`).
    public let eoaTokenIndex: Int?

    public let tieWordEmbeddings: Bool

    // Convenience accessors that mirror Gemma4Configuration.
    private let _vocabularySize: Int?
    private let _hiddenSize: Int?
    private let _padTokenId: Int?

    public var vocabularySize: Int { _vocabularySize ?? textConfiguration.vocabularySize }
    public var hiddenSize: Int { _hiddenSize ?? textConfiguration.hiddenSize }
    public var padTokenId: Int { _padTokenId ?? 0 }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case audioConfiguration = "audio_config"
        case quantization
        case imageTokenId = "image_token_id"
        case boiTokenId = "boi_token_id"
        case eoiTokenId = "eoi_token_id"
        case audioTokenId = "audio_token_id"
        case videoTokenId = "video_token_id"
        case eoaTokenIndex = "eoa_token_index"
        case tieWordEmbeddings = "tie_word_embeddings"
        case _vocabularySize = "vocab_size"
        case _hiddenSize = "hidden_size"
        case _padTokenId = "pad_token_id"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_unified"
        textConfiguration = try c.decode(Gemma4TextConfiguration.self, forKey: .textConfiguration)
        visionConfiguration = try c.decode(
            Gemma4UnifiedVisionConfiguration.self, forKey: .visionConfiguration)
        audioConfiguration = try c.decodeIfPresent(
            Gemma4UnifiedAudioConfiguration.self, forKey: .audioConfiguration)
        quantization = try c.decodeIfPresent(
            BaseConfiguration.Quantization.self, forKey: .quantization)
        imageTokenId =
            try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 258_880
        boiTokenId =
            try c.decodeIfPresent(Int.self, forKey: .boiTokenId) ?? 255_999
        eoiTokenId =
            try c.decodeIfPresent(Int.self, forKey: .eoiTokenId) ?? 258_882
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: .audioTokenId)
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId)
        eoaTokenIndex = try c.decodeIfPresent(Int.self, forKey: .eoaTokenIndex)
        tieWordEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? textConfiguration.tieWordEmbeddings
        _vocabularySize = try c.decodeIfPresent(Int.self, forKey: ._vocabularySize)
        _hiddenSize = try c.decodeIfPresent(Int.self, forKey: ._hiddenSize)
        _padTokenId = try c.decodeIfPresent(Int.self, forKey: ._padTokenId)
    }
}
