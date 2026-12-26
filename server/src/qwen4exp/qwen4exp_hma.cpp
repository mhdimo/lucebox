#include "qwen4exp_hma.h"
#include "qwen4exp_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace luce::common {

Qwen4ExpHmaState::~Qwen4ExpHmaState() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

bool Qwen4ExpHmaState::init(ggml_backend_t target, Qwen4ExpWeights & w, const std::string & hma_dir,
                            uint64_t max_budget_bytes) {
    auto t0 = std::chrono::steady_clock::now();
    HmaManifest manifest;
    std::string err;
    if (!HmaManifest::load_from_dir(hma_dir, manifest, &err)) {
        std::fprintf(stderr, "[qwen4exp-hma] failed to load manifest from %s: %s\n", hma_dir.c_str(), err.c_str());
        return false;
    }
    if (manifest.n_layer != w.n_layer || manifest.n_expert != w.n_expert ||
        manifest.n_expert_used != w.n_expert_used) {
        std::fprintf(stderr, "[qwen4exp-hma] manifest shape mismatch (%dx%dx%d vs model %dx%dx%d)\n",
                     manifest.n_layer, manifest.n_expert, manifest.n_expert_used,
                     w.n_layer, w.n_expert, w.n_expert_used);
        return false;
    }

    disable_prefetch = manifest.disable_prefetch;
    disable_ahead    = manifest.disable_ahead;
    route_flags      = manifest.route_flags();
    max_auto_chunk   = manifest.max_auto_chunk;
    renorm_beta      = manifest.renorm_beta;

    const int nl = w.n_layer;
    const int ne = w.n_expert;
    gate.assign((size_t) nl, nullptr);
    up.assign((size_t) nl, nullptr);
    down.assign((size_t) nl, nullptr);
    lut_surr.assign((size_t) nl, nullptr);
    hot_counts.assign((size_t) nl, 0);
    theta_cold.assign((size_t) nl, 0.0f);
    theta_hot.assign((size_t) nl, 0.0f);
    cap_base.assign((size_t) nl, 0);
    cap_per_tok.assign((size_t) nl, 0);

    // Trim hot lists cleanly if max_budget_bytes is tighter than manifest (graceful safety net)
    std::vector<std::vector<int32_t>> hot_ids((size_t) nl);
    uint64_t req_bytes = 0;
    size_t max_slice_bytes = 0;
    for (int il = 0; il < nl; ++il) {
        const auto & lm = manifest.layers[(size_t) il];
        theta_cold[(size_t) il]  = lm.theta_cold;
        theta_hot[(size_t) il]   = lm.theta_hot;
        cap_base[(size_t) il]    = lm.cap_base;
        cap_per_tok[(size_t) il] = lm.cap_per_tok;
        const Qwen4ExpLayer & L = w.layers[(size_t) il];
        if (!w.on_expert_device(L.ffn_gate_exps) || !L.ffn_up_exps || !L.ffn_down_exps) continue;
        const uint64_t one_exp_b = L.ffn_gate_exps->nb[2] + L.ffn_up_exps->nb[2] + L.ffn_down_exps->nb[2];
        max_slice_bytes = std::max({max_slice_bytes, (size_t) L.ffn_gate_exps->nb[2],
                                    (size_t) L.ffn_up_exps->nb[2], (size_t) L.ffn_down_exps->nb[2]});
        for (int32_t e : lm.hot_experts) {
            if (e >= 0 && e < ne) {
                hot_ids[(size_t) il].push_back(e);
                req_bytes += one_exp_b;
            }
        }
    }

    if (req_bytes > max_budget_bytes && req_bytes > 0) {
        const double ratio = (double) max_budget_bytes / (double) req_bytes;
        std::fprintf(stderr, "[qwen4exp-hma] trimming hot experts to fit %.2f GiB budget (scale %.3f)\n",
                     (double) max_budget_bytes / (1ull << 30), ratio);
        for (int il = 0; il < nl; ++il) {
            const size_t keep = std::max<size_t>(1, (size_t) (hot_ids[(size_t) il].size() * ratio));
            if (hot_ids[(size_t) il].size() > keep) hot_ids[(size_t) il].resize(keep);
        }
    }

    // Create tensor descriptors for non-uniform per-layer hot stacks + lut_surr tables
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (4 * (size_t) nl + 4);
    ip.no_alloc = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) return false;

    total_hot_experts = 0;
    for (int il = 0; il < nl; ++il) {
        const Qwen4ExpLayer & L = w.layers[(size_t) il];
        if (!w.on_expert_device(L.ffn_gate_exps)) continue;
        lut_surr[(size_t) il] = ggml_new_tensor_2d(ctx_, GGML_TYPE_I32, ne, 2);
        const int h = (int) hot_ids[(size_t) il].size();
        hot_counts[(size_t) il] = h;
        total_hot_experts += (size_t) h;
        if (h > 0) {
            gate[(size_t) il] = ggml_new_tensor_3d(ctx_, L.ffn_gate_exps->type, L.ffn_gate_exps->ne[0], L.ffn_gate_exps->ne[1], h);
            up[(size_t) il]   = ggml_new_tensor_3d(ctx_, L.ffn_up_exps->type,   L.ffn_up_exps->ne[0],   L.ffn_up_exps->ne[1],   h);
            down[(size_t) il] = ggml_new_tensor_3d(ctx_, L.ffn_down_exps->type, L.ffn_down_exps->ne[0], L.ffn_down_exps->ne[1], h);
        }
    }

    buf_ = ggml_backend_alloc_ctx_tensors(ctx_, target);
    if (!buf_) {
        std::fprintf(stderr, "[qwen4exp-hma] failed to allocate target GPU buffer for %zu hot experts\n", total_hot_experts);
        return false;
    }
    hot_bytes = ggml_backend_buffer_get_size(buf_);

    // Copy selected hot expert slices from expert device to target GPU via small host staging buffer
    std::vector<uint8_t> stage(std::max<size_t>(max_slice_bytes, 4096));
    std::vector<int32_t> table((size_t) ne * 2, -1);

    for (int il = 0; il < nl; ++il) {
        if (!lut_surr[(size_t) il]) continue;
        const Qwen4ExpLayer & L = w.layers[(size_t) il];
        const auto & hids = hot_ids[(size_t) il];
        const auto & lm   = manifest.layers[(size_t) il];
        const int h = (int) hids.size();

        std::fill(table.begin(), table.end(), -1);
        for (int slot = 0; slot < h; ++slot) {
            const int32_t e = hids[(size_t) slot];
            table[(size_t) e] = slot;
            // Copy gate, up, down slices
            const ggml_tensor * src[3] = { L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };
            ggml_tensor * dst[3]       = { gate[(size_t) il], up[(size_t) il], down[(size_t) il] };
            for (int m = 0; m < 3; ++m) {
                const size_t sb = (size_t) src[m]->nb[2];
                ggml_backend_tensor_get(const_cast<ggml_tensor *>(src[m]), stage.data(), (size_t) e * sb, sb);
                ggml_backend_tensor_set(dst[m], stage.data(), (size_t) slot * sb, sb);
            }
        }
        // Populate surrogate row (row 1): clamp to valid hot slot [0..h-1] or -1
        for (int e = 0; e < ne; ++e) {
            int32_t s = lm.surrogate_slot[(size_t) e];
            if (s < 0 || s >= h) s = (h > 0 && table[(size_t) e] < 0) ? -1 : -1;
            table[(size_t) ne + (size_t) e] = s;
        }
        ggml_backend_tensor_set(lut_surr[(size_t) il], table.data(), 0, table.size() * sizeof(int32_t));
    }

    // Apply optional compact in-place weight overlay (0% extra VRAM, 0% serving overhead!)
    int applied = 0;
    if (!manifest.weights_overlay.empty()) {
        namespace fs = std::filesystem;
        const std::string ov_path = (fs::path(hma_dir) / manifest.weights_overlay).string();
        auto resolver = [&](const std::string & name) -> ggml_tensor * {
            // Support blk.<il>.ffn_down_shexp.weight, blk.<il>.ffn_gate_inp.weight, and blk.<il>.hma_hot_down
            int il = -1;
            char suffix[128] = {};
            if (std::sscanf(name.c_str(), "blk.%d.%127s", &il, suffix) == 2 && il >= 0 && il < nl) {
                const Qwen4ExpLayer & L = w.layers[(size_t) il];
                if (std::strcmp(suffix, "ffn_down_shexp.weight") == 0) return L.ffn_down_shexp;
                if (std::strcmp(suffix, "ffn_gate_shexp.weight") == 0) return L.ffn_gate_shexp;
                if (std::strcmp(suffix, "ffn_up_shexp.weight")   == 0) return L.ffn_up_shexp;
                if (std::strcmp(suffix, "ffn_gate_inp.weight")   == 0) return L.ffn_gate_inp;
                if (std::strcmp(suffix, "hma_hot_down")          == 0) return down[(size_t) il];
            }
            return nullptr;
        };
        if (!hma_apply_weights_overlay(ov_path, resolver, &applied, &err)) {
            std::fprintf(stderr, "[qwen4exp-hma] failed to apply weight overlay %s: %s\n", ov_path.c_str(), err.c_str());
            return false;
        }
    }

    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int min_h = ne, max_h = 0;
    float max_th = 0.0f, max_th_h = 0.0f;
    int n_skip = 0;
    for (int il = 0; il < nl; ++il) {
        min_h = std::min(min_h, hot_counts[(size_t) il]);
        max_h = std::max(max_h, hot_counts[(size_t) il]);
        max_th = std::max(max_th, theta_cold[(size_t) il]);
        max_th_h = std::max(max_th_h, theta_hot[(size_t) il]);
        if (cap_base[(size_t) il] < 0) n_skip++;
    }
    std::fprintf(stderr,
                 "[qwen4exp-hma] loaded %s in %.2fs: %zu hot experts (min=%d avg=%.1f max=%d / %d, %.2f GiB on target), "
                 "max_th_c=%.3f max_th_h=%.3f cold_skip=%d renorm=%.2f flags=%d prefetch=%s ahead=%s overlay_tensors=%d\n",
                 hma_dir.c_str(), el, total_hot_experts, min_h, (double) total_hot_experts / nl, max_h, ne,
                 (double) hot_bytes / (1ull << 30), max_th, max_th_h, n_skip, renorm_beta, route_flags,
                 disable_prefetch ? "off" : "on", disable_ahead ? "off" : "on", applied);
    return true;
}

}  // namespace luce::common
