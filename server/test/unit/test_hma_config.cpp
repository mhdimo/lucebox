// CPU unit tests for HMA manifest & binary weight overlay round-trip.

#include "common/hma_config.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static int test_manifest_roundtrip_hybrid() {
    fs::path tmp = fs::temp_directory_path() / "luce_test_hma_manifest";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Hybrid 4-layer architecture: L0 dense (0 hot), L1 MoE (3 hot), L2 no-FFN (0 hot), L3 MoE (2 hot)
    const char * manifest_json = R"({
      "version": 1,
      "arch": "nemochonk",
      "n_layer": 4,
      "n_expert": 8,
      "n_expert_used": 2,
      "target_budget_mb": 12288,
      "disable_prefetch": true,
      "disable_ahead": true,
      "surrogate_redirect": false,
      "prefix_safe_cap": true,
      "max_auto_chunk": 4096,
      "renorm_beta": 0.0,
      "weights_overlay": "hma_weights.bin",
      "layers": [
        {"layer": 0, "hot_experts": [], "theta_cold": 0.0, "theta_hot": 0.0, "cap_base": 0, "cap_per_tok": 0},
        {"layer": 1, "hot_experts": [2, 5, 7], "surrogate_slot": [0, 1, -1, 2, 0, -1, 1, -1], "theta_cold": 0.085, "theta_hot": 0.0, "cap_base": 1, "cap_per_tok": 1},
        {"layer": 2, "hot_experts": [], "theta_cold": 0.0, "theta_hot": 0.0, "cap_base": 0, "cap_per_tok": 0},
        {"layer": 3, "hot_experts": [1, 4], "theta_cold": 0.09, "theta_hot": 0.02, "cap_base": 2, "cap_per_tok": 1}
      ]
    })";
    {
        std::ofstream f(tmp / "hma_manifest.json");
        f << manifest_json;
    }

    luce::common::HmaManifest m;
    std::string err;
    CHECK(luce::common::HmaManifest::load_from_dir(tmp.string(), m, &err));
    CHECK(m.arch == "nemochonk");
    CHECK(m.n_layer == 4);
    CHECK(m.n_expert == 8);
    CHECK(m.n_expert_used == 2);
    CHECK(m.target_budget_mb == 12288);
    CHECK(m.route_flags() == 2); // surrogate_redirect=false (0) | prefix_safe_cap=true (2)
    CHECK(m.weights_overlay == "hma_weights.bin");
    CHECK(m.layers.size() == 4);
    CHECK(m.layers[0].hot_experts.empty());
    CHECK(m.layers[1].hot_experts.size() == 3);
    CHECK(m.layers[1].hot_experts[0] == 2 && m.layers[1].hot_experts[2] == 7);
    CHECK(m.layers[1].surrogate_slot.size() == 8 && m.layers[1].surrogate_slot[3] == 2);
    CHECK(m.layers[1].cap_base == 1 && m.layers[1].cap_per_tok == 1);
    CHECK(m.layers[2].hot_experts.empty());
    CHECK(m.layers[3].hot_experts.size() == 2);
    CHECK(m.layers[3].theta_hot > 0.019f && m.layers[3].theta_hot < 0.021f);
    CHECK(m.layers[3].surrogate_slot.size() == 8 && m.layers[3].surrogate_slot[0] == -1);

    // Invalid directory must fail cleanly
    luce::common::HmaManifest bad;
    CHECK(!luce::common::HmaManifest::load_from_dir((tmp / "nonexistent").string(), bad, &err));

    fs::remove_all(tmp);
    return 0;
}

static int test_overlay_roundtrip() {
    fs::path tmp = fs::temp_directory_path() / "luce_test_hma_overlay";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    std::string ov_path = (tmp / "hma_weights.bin").string();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    ggml_init_params p{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr);

    ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr);

    std::vector<float> init0(32, 0.0f), init1(16, 0.0f);
    ggml_backend_tensor_set(t0, init0.data(), 0, init0.size() * sizeof(float));
    ggml_backend_tensor_set(t1, init1.data(), 0, init1.size() * sizeof(float));

    std::vector<float> expected0(32), expected1(16);
    for (size_t i = 0; i < expected0.size(); ++i) expected0[i] = (float) i * 0.25f - 2.0f;
    for (size_t i = 0; i < expected1.size(); ++i) expected1[i] = (float) (i + 1) * 1.5f;

    std::vector<luce::common::HmaWeightOverlayEntry> entries(2);
    entries[0].name = "blk.1.ffn_down_shexp.weight";
    entries[0].ggml_type = (int32_t) GGML_TYPE_F32;
    entries[0].data.resize(expected0.size() * sizeof(float));
    std::memcpy(entries[0].data.data(), expected0.data(), entries[0].data.size());

    entries[1].name = "blk.3.ffn_latent_up.weight";
    entries[1].ggml_type = (int32_t) GGML_TYPE_F32;
    entries[1].data.resize(expected1.size() * sizeof(float));
    std::memcpy(entries[1].data.data(), expected1.data(), entries[1].data.size());

    std::string err;
    CHECK(luce::common::hma_save_weights_overlay(ov_path, entries, &err));

    int applied = 0;
    CHECK(luce::common::hma_apply_weights_overlay(
        ov_path,
        [&](const std::string & name) -> ggml_tensor * {
            if (name == "blk.1.ffn_down_shexp.weight") return t0;
            if (name == "blk.3.ffn_latent_up.weight") return t1;
            return nullptr;
        },
        &applied, &err));
    CHECK(applied == 2);

    std::vector<float> got0(32), got1(16);
    ggml_backend_tensor_get(t0, got0.data(), 0, got0.size() * sizeof(float));
    ggml_backend_tensor_get(t1, got1.data(), 0, got1.size() * sizeof(float));
    CHECK(got0 == expected0);
    CHECK(got1 == expected1);

    // Byte-size mismatch must fail cleanly
    entries[0].data.resize(4);
    CHECK(luce::common::hma_save_weights_overlay(ov_path, entries, &err));
    CHECK(!luce::common::hma_apply_weights_overlay(
        ov_path, [&](const std::string & name) { return name == "blk.1.ffn_down_shexp.weight" ? t0 : nullptr; },
        &applied, &err));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    fs::remove_all(tmp);
    return 0;
}

int main() {
    if (test_manifest_roundtrip_hybrid() != 0) return 1;
    if (test_overlay_roundtrip() != 0) return 1;
    std::printf("test_hma_config: ALL PASSED\n");
    return 0;
}
