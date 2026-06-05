// Copyright © 2025 Apple Inc.

import Foundation
import MLXVLM
import XCTest

/// Tests that Gemma4UnifiedConfiguration decodes correctly from the real 12B config.json.
/// The JSON is embedded as a literal to keep the test self-contained and CI-friendly
/// (no dependency on reference/ files at test runtime).
///
/// Key choices verified:
/// - Gemma4TextConfiguration is REUSED for the text_config (not a new struct), so these
///   tests exercise that exact decode path.
/// - use_bidirectional_attention decodes as String? = "vision" via the new optional field
///   added to Gemma4TextConfiguration.
/// - Vision config maps to Gemma4UnifiedVisionConfiguration (encoder-free, no tower fields).
/// - Audio config maps to Gemma4UnifiedAudioConfiguration (stub for projection embed).
public class Gemma4UnifiedConfigTests: XCTestCase {

    // Embedded JSON derived from reference/gemma4_unified/g4_12b_config.json.
    // The large per-layer quantization table is replaced with a compact summary to keep
    // the file size manageable; all semantically-tested fields are present verbatim.
    private static let configJSON = """
    {
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "audio_config": {
            "_name_or_path": "",
            "architectures": null,
            "audio_embed_dim": 640,
            "audio_samples_per_token": 640,
            "chunk_size_feed_forward": 0,
            "dtype": null,
            "hidden_size": 640,
            "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
            "initializer_range": 0.02,
            "is_encoder_decoder": false,
            "label2id": {"LABEL_0": 0, "LABEL_1": 1},
            "model_type": "gemma4_unified_audio",
            "output_attentions": false,
            "output_hidden_states": false,
            "output_proj_dims": 640,
            "problem_type": null,
            "return_dict": true,
            "rms_norm_eps": 1e-06
        },
        "audio_token_id": 258881,
        "boa_token_id": 256000,
        "boi_token_id": 255999,
        "dtype": "bfloat16",
        "eoa_token_index": 258883,
        "eoi_token_id": 258882,
        "eos_token_id": [1, 106, 50],
        "image_token_id": 258880,
        "initializer_range": 0.02,
        "model_type": "gemma4_unified",
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attention_k_eq_v": true,
            "bos_token_id": 2,
            "enable_moe_block": false,
            "eos_token_id": 1,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 3840,
            "hidden_size_per_layer_input": 0,
            "initializer_range": 0.02,
            "intermediate_size": 15360,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
            "max_position_embeddings": 131072,
            "model_type": "gemma4_unified_text",
            "moe_intermediate_size": null,
            "num_attention_heads": 16,
            "num_experts": null,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": 48,
            "num_key_value_heads": 8,
            "num_kv_shared_layers": 0,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            },
            "sliding_window": 1024,
            "tie_word_embeddings": true,
            "top_k_experts": null,
            "use_bidirectional_attention": "vision",
            "use_cache": true,
            "use_double_wide_mlp": false,
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144
        },
        "tie_word_embeddings": true,
        "transformers_version": "5.10.0.dev0",
        "video_token_id": 258884,
        "vision_config": {
            "_name_or_path": "",
            "architectures": null,
            "chunk_size_feed_forward": 0,
            "dtype": null,
            "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
            "initializer_range": 0.02,
            "is_encoder_decoder": false,
            "label2id": {"LABEL_0": 0, "LABEL_1": 1},
            "mm_embed_dim": 3840,
            "mm_posemb_size": 1120,
            "model_patch_size": 48,
            "model_type": "gemma4_unified_vision",
            "num_soft_tokens": 280,
            "output_attentions": false,
            "output_hidden_states": false,
            "output_proj_dims": 3840,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "problem_type": null,
            "return_dict": true,
            "rms_norm_eps": 1e-06
        }
    }
    """

    private func decodeConfig() throws -> Gemma4UnifiedConfiguration {
        let data = Self.configJSON.data(using: .utf8)!
        return try JSONDecoder().decode(Gemma4UnifiedConfiguration.self, from: data)
    }

    // MARK: - Top-level assertions

    func testModelType() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.modelType, "gemma4_unified")
    }

    func testSpecialTokenIds() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.imageTokenId, 258_880)
        XCTAssertEqual(config.boiTokenId, 255_999)
        XCTAssertEqual(config.eoiTokenId, 258_882)
        XCTAssertEqual(config.audioTokenId, 258_881)
        XCTAssertEqual(config.videoTokenId, 258_884)
        XCTAssertEqual(config.eoaTokenIndex, 258_883)
    }

    func testTieWordEmbeddings() throws {
        let config = try decodeConfig()
        XCTAssertTrue(config.tieWordEmbeddings)
    }

    // MARK: - Text config (Gemma4TextConfiguration reuse path)

    func testTextConfigHiddenLayers() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.hiddenLayers, 48)
    }

    func testTextConfigAttentionKEqV() throws {
        let config = try decodeConfig()
        XCTAssertTrue(config.textConfiguration.attentionKEqV)
    }

    func testTextConfigNumGlobalKVHeads() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.globalKVHeads, 1)
    }

    func testTextConfigSlidingWindow() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.slidingWindow, 1024)
    }

    func testTextConfigFinalLogitSoftcapping() throws {
        let config = try decodeConfig()
        let capping = try XCTUnwrap(config.textConfiguration.finalLogitSoftcapping)
        XCTAssertEqual(capping, 30.0, accuracy: Float(1e-6))
    }

    func testTextConfigRopeParametersFullAttention() throws {
        let config = try decodeConfig()
        let fullAttn = config.textConfiguration.ropeParameters["full_attention"]
        XCTAssertNotNil(fullAttn, "rope_parameters must contain full_attention key")
        let partialFactor = fullAttn?["partial_rotary_factor"]?.asFloat()
        XCTAssertNotNil(partialFactor)
        XCTAssertEqual(partialFactor!, 0.25, accuracy: 1e-6)
        // rope_type is a string — extract via pattern match (StringOrNumber has no asString())
        if case .string(let ropeType) = fullAttn?["rope_type"] {
            XCTAssertEqual(ropeType, "proportional")
        } else {
            XCTFail("rope_type should be a string value 'proportional'")
        }
    }

    func testTextConfigRopeParametersSlidingAttention() throws {
        let config = try decodeConfig()
        let slidingAttn = config.textConfiguration.ropeParameters["sliding_attention"]
        XCTAssertNotNil(slidingAttn, "rope_parameters must contain sliding_attention key")
        let theta = slidingAttn?["rope_theta"]?.asFloat()
        XCTAssertNotNil(theta)
        XCTAssertEqual(theta!, 10_000.0, accuracy: 1.0)
    }

    func testTextConfigLayerTypes() throws {
        let config = try decodeConfig()
        let layerTypes = config.textConfiguration.layerTypes
        XCTAssertEqual(layerTypes.count, 48)
        // First 5 are sliding, 6th is full (0-indexed)
        XCTAssertEqual(layerTypes[0], "sliding_attention")
        XCTAssertEqual(layerTypes[1], "sliding_attention")
        XCTAssertEqual(layerTypes[2], "sliding_attention")
        XCTAssertEqual(layerTypes[3], "sliding_attention")
        XCTAssertEqual(layerTypes[4], "sliding_attention")
        XCTAssertEqual(layerTypes[5], "full_attention")
        // Last entry is also full_attention (index 47)
        XCTAssertEqual(layerTypes[47], "full_attention")
    }

    func testTextConfigUseBidirectionalAttention() throws {
        let config = try decodeConfig()
        // use_bidirectional_attention is a STRING ("vision"), not a bool.
        // It must decode via the new optional String? field in Gemma4TextConfiguration.
        XCTAssertEqual(config.textConfiguration.useBidirectionalAttention, "vision")
    }

    func testTextConfigModelType() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.modelType, "gemma4_unified_text")
    }

    func testTextConfigHiddenSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.hiddenSize, 3840)
    }

    func testTextConfigKVSharedLayersIsZero() throws {
        // The 12B is dense: num_kv_shared_layers = 0 (no MoE shared KV trick)
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.numKVSharedLayers, 0)
    }

    func testTextConfigHiddenSizePerLayerInputIsZero() throws {
        // 12B does not use per-layer inputs; hidden_size_per_layer_input = 0
        let config = try decodeConfig()
        XCTAssertEqual(config.textConfiguration.hiddenSizePerLayerInput, 0)
    }

    func testTextConfigDenseNotMoE() throws {
        // 12B is dense: num_experts is null in JSON, enable_moe_block is false
        let config = try decodeConfig()
        XCTAssertNil(config.textConfiguration.numExperts)
        XCTAssertFalse(config.textConfiguration.enableMoEBlock)
    }

    // MARK: - Vision config (Gemma4UnifiedVisionConfiguration)

    func testVisionConfigModelPatchSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.modelPatchSize, 48)
    }

    func testVisionConfigNumSoftTokens() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.numSoftTokens, 280)
    }

    func testVisionConfigMmPosembSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.mmPosembSize, 1120)
    }

    func testVisionConfigMmEmbedDim() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.mmEmbedDim, 3840)
    }

    func testVisionConfigPoolingKernelSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.poolingKernelSize, 3)
    }

    func testVisionConfigPatchSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.patchSize, 16)
    }

    func testVisionConfigModelType() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.visionConfiguration.modelType, "gemma4_unified_vision")
    }

    // MARK: - Audio config (Gemma4UnifiedAudioConfiguration)

    func testAudioConfigDecodes() throws {
        let config = try decodeConfig()
        XCTAssertNotNil(config.audioConfiguration)
    }

    func testAudioConfigValues() throws {
        let config = try decodeConfig()
        let audio = try XCTUnwrap(config.audioConfiguration)
        XCTAssertEqual(audio.modelType, "gemma4_unified_audio")
        XCTAssertEqual(audio.hiddenSize, 640)
        XCTAssertEqual(audio.audioEmbedDim, 640)
        XCTAssertEqual(audio.audioSamplesPerToken, 640)
        XCTAssertEqual(audio.outputProjDims, 640)
    }

    // MARK: - Convenience accessors

    func testVocabSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.vocabularySize, config.textConfiguration.vocabularySize)
    }

    func testHiddenSize() throws {
        let config = try decodeConfig()
        XCTAssertEqual(config.hiddenSize, config.textConfiguration.hiddenSize)
        XCTAssertEqual(config.hiddenSize, 3840)
    }
}
