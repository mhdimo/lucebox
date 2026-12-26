// Qwen4Exp Heterogeneous Model Adaptation (HMA) runtime state:
//   - Non-uniform per-layer hot expert stacks [ne0, ne1, H_l] resident on target GPU (R9700)
//   - Per-layer [n_expert, 2] I32 LUT + cold-to-hot surrogate table on target GPU
//   - Per-layer confidence gate theta_cold and speculative batch-union cold cap parameters
//   - In-place application of compact adapted weight overlays (0% extra serving overhead)

#pragma once

#include "common/hma_config.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace luce::common {

struct Qwen4ExpWeights;

class Qwen4ExpHmaState {
public:
    ~Qwen4ExpHmaState();

    // Load manifest from `hma_dir`, allocate non-uniform per-layer hot expert stacks on `target`,
    // copy selected experts from `w`'s expert device into `target`, and apply any in-place
    // weight overlay (`hma_weights.bin`) to `w` and the hot stacks.
    bool init(ggml_backend_t target, Qwen4ExpWeights & w, const std::string & hma_dir,
              uint64_t max_budget_bytes = UINT64_MAX);

    // Per-layer hot expert stacks on target GPU (nullptr if layer has 0 hot experts or isn't split)
    std::vector<ggml_tensor *> gate, up, down;
    // Per-layer [n_expert, 2] I32 table on target GPU: row 0 = hot_lut, row 1 = surrogate_slot
    std::vector<ggml_tensor *> lut_surr;
    std::vector<int>   hot_counts;
    std::vector<float> theta_cold;
    std::vector<float> theta_hot;
    std::vector<int>   cap_base;
    std::vector<int>   cap_per_tok;

    bool disable_prefetch = true;
    bool disable_ahead    = true;
    int  route_flags      = 3;  // bit 0: surrogate redirect, bit 1: prefix-safe t=0 cap
    int  max_auto_chunk   = 4096;
    float renorm_beta     = 0.0f;
    size_t total_hot_experts = 0;
    size_t hot_bytes         = 0;

private:
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
};

}  // namespace luce::common
