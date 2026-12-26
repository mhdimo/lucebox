// Model-agnostic Heterogeneous Model Adaptation (HMA) manifest and weight-overlay loader.
//
// An HMA directory (`--hma-dir <dir>`) contains:
//   - hma_manifest.json : per-layer non-uniform hot expert lists, cold-to-hot surrogate slots,
//                         confidence gates (theta_cold), speculative batch-union cold caps,
//                         and runtime scheduling flags.
//   - hma_weights.bin   : optional compact binary weight overlay overwritten in-place into
//                         existing GPU tensor buffers at load time (0% serving overhead).

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace luce::common {

struct HmaLayerManifest {
    int layer = 0;
    std::vector<int32_t> hot_experts;     // [H_l] expert ids resident on fast target GPU (non-uniform!)
    std::vector<int32_t> surrogate_slot;  // [n_expert] hot slot [0..H_l-1] for pruned cold expert e, or -1
    float theta_cold = 0.0f;              // confidence gate: cold picks with w < theta_cold are pruned/redirected
    float theta_hot  = 0.0f;              // optional dual-chip tail gate: hot picks (k>0) with w < theta_hot are pruned
    int cap_base     = 0;                 // speculative batch-union cold cap: cap = cap_base + cap_per_tok * T
    int cap_per_tok  = 0;
};

struct HmaManifest {
    int version       = 1;
    std::string arch;
    int n_layer       = 0;
    int n_expert      = 0;
    int n_expert_used = 0;
    uint64_t target_budget_mb = 0;
    bool disable_prefetch   = true;
    bool disable_ahead      = true;
    bool surrogate_redirect = true;
    bool prefix_safe_cap    = true;
    int  max_auto_chunk     = 4096;
    float renorm_beta       = 0.0f;       // damped surviving-weight renorm [0..1] (0=off, 0% overhead)       // caps auto prefill chunk so fast GPU keeps VRAM for hot experts
    std::string weights_overlay;          // relative filename inside hma_dir (e.g. "hma_weights.bin")
    std::vector<HmaLayerManifest> layers;

    int route_flags() const {
        return (surrogate_redirect ? 1 : 0) | (prefix_safe_cap ? 2 : 0);
    }

    static bool load_from_dir(const std::string & dir, HmaManifest & out, std::string * err = nullptr);
};

// Binary overlay entry for hma_weights.bin (magic "HMAW", version 1).
struct HmaWeightOverlayEntry {
    std::string name;
    int32_t ggml_type = 0;
    std::vector<uint8_t> data;
};

bool hma_save_weights_overlay(const std::string & path,
                              const std::vector<HmaWeightOverlayEntry> & entries,
                              std::string * err = nullptr);

// Stream-load hma_weights.bin and invoke `resolver(name)` for each entry, overwriting matching
// GPU tensors in-place with ggml_backend_tensor_set (0% extra VRAM, 0% serving overhead).
bool hma_apply_weights_overlay(const std::string & path,
                               const std::function<ggml_tensor *(const std::string &)> & resolver,
                               int * applied_count = nullptr,
                               std::string * err = nullptr);

}  // namespace luce::common
