// Standalone HMA offline tool for DeepSeek V4.1 Flash (LuceDS41-128G):
//   --eval-ppl <text> : Held-out Prose PPL / KL / top-1 via exact fused verify graph
//   --adapt-dir <dir> : O(1)-VRAM streaming closed-form CV ridge into Q8_0 ffn_down_shexp (hma_weights.bin)

#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> [--eval-ppl FILE | --adapt-dir DIR]\n"
            "  [--calib-text FILE] [--hma-dir DIR] [--tokens 4096] [--batch 4] [--verify-width 4]\n"
            "  [--min-alpha 0.03] [--update-manifest] [--save-ref FILE] [--cmp-ref FILE] [--out-json FILE]\n"
            "  [--placement FILE] [--router-bias FILE] [--protected-experts FILE] [--verify-expert-budget N]\n"
            "  [--target-gpu 0] [--expert-gpu 1]\n", argv[0]);
        return 1;
    }

    luce::common::DeepSeek4BackendConfig cfg;
    cfg.model_path = argv[1];
    cfg.device.backend = luce::common::PlacementBackend::Hip;
    cfg.device.gpu = 0;
    cfg.device.peer_access = true;
    cfg.device.max_ctx = 8192;
    cfg.max_ctx = 8192;
    cfg.chunk = 4096;

    int expert_gpu = 1;
    std::string eval_file, adapt_dir, calib_text, save_ref, cmp_ref, out_json;
    int tokens = 4096;
    int eval_tokens = -1;
    int batch = 4;
    int verify_width = 4;
    float min_alpha = 0.03f;
    bool update_manifest = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--eval-ppl") eval_file = next();
        else if (a == "--adapt-dir") { adapt_dir = next(); if (cfg.hma_dir.empty()) cfg.hma_dir = adapt_dir; }
        else if (a == "--calib-text") calib_text = next();
        else if (a == "--hma-dir") cfg.hma_dir = next();
        else if (a == "--tokens") tokens = std::atoi(next().c_str());
        else if (a == "--eval-tokens") eval_tokens = std::atoi(next().c_str());
        else if (a == "--batch") batch = std::atoi(next().c_str());
        else if (a == "--verify-width") verify_width = std::atoi(next().c_str());
        else if (a == "--min-alpha") min_alpha = std::atof(next().c_str());
        else if (a == "--update-manifest") update_manifest = true;
        else if (a == "--save-ref") save_ref = next();
        else if (a == "--cmp-ref") cmp_ref = next();
        else if (a == "--out-json") out_json = next();
        else if (a == "--placement") cfg.expert_placement_path = next();
        else if (a == "--router-bias") cfg.router_bias_path = next();
        else if (a == "--protected-experts") cfg.protected_experts_path = next();
        else if (a == "--verify-expert-budget") cfg.verify_expert_budget = std::atoi(next().c_str());
        else if (a == "--target-gpu") cfg.device.gpu = std::atoi(next().c_str());
        else if (a == "--expert-gpu") expert_gpu = std::atoi(next().c_str());
    }

    // Match server_main.cpp --expert-device hip:<expert_gpu> + luceds41-128g device join
    setenv("LUCE_DS4_MOE_TP", "1", 1);
    setenv("LUCE_DS4_MOE_TP_INPROC", "1", 1);
    setenv("LUCE_DS4_MOE_TP_GPU", std::to_string(expert_gpu).c_str(), 1);
    setenv("LUCE_DS4_MOE_TP_BACKEND", "hip", 1);
    if (!std::getenv("LUCE_EXPERT_BUDGET_MB")) setenv("LUCE_EXPERT_BUDGET_MB", "12000", 1);
    if (!std::getenv("LUCE_DS4_SPLIT_DEVICE_JOIN")) setenv("LUCE_DS4_SPLIT_DEVICE_JOIN", "1", 1);
    // Enable the exact luceds41-128g fused verify + hybrid decode + device join flags
    const char * ds4_envs[] = {
        "LUCE_DS4_FUSED_VERIFY", "LUCE_DS4_FUSED_HYBRID_DECODE",
        "LUCE_DS4_TP_DEVICE_JOIN", "LUCE_DS4_TP_DEVICE_JOIN_SPLIT",
        "LUCE_DS4_TP_FUSED_HC_JOIN", "LUCE_DS4_TP_MAIN_ROUTE_WEIGHTS",
        "LUCE_DS4_TP_COARSE_OWNER", "LUCE_DS4_TP_NATIVE_ROUTE_WIDTH",
        "LUCE_DS4_TP_MASKED_ROUTES", "LUCE_DS4_TP_ROUTE_PREFORK",
        "LUCE_DS4_EXPLICIT_SPLIT", "LUCE_DS4_FUSE_ROUTER", "LUCE_DS4_FUSE_COLLAPSE",
        "LUCE_DS4_MASK_F16_ONCE", "LUCE_DS4_DEVICE_TOPK", "LUCE_MOE_SIDE_COPY",
        "LUCE_MOE_FULL_COLD_PARALLEL", "GGML_CUDA_BATCH_PEER_COPIES"
    };
    for (const char * k : ds4_envs) {
        if (!std::getenv(k)) setenv(k, "1", 1);
    }

    luce::common::DeepSeek4Backend backend(std::move(cfg));
    if (!backend.init()) {
        std::fprintf(stderr, "[hma_ds4] DeepSeek4Backend init failed\n");
        return 1;
    }
    if (!adapt_dir.empty()) {
        if (!backend.run_hma_adapt(calib_text, adapt_dir, tokens, verify_width, min_alpha, update_manifest)) {
            return 1;
        }
    }
    if (!eval_file.empty()) {
        if (!backend.run_hma_eval_ppl(eval_file, eval_tokens > 0 ? eval_tokens : tokens, batch, save_ref, cmp_ref, out_json)) {
            return 1;
        }
    }
    return 0;
}
