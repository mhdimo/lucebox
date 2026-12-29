// Heterogeneous Model Adaptation (HMA) for DeepSeek V4.1 Flash (LuceDS41-128G):
//   - DeepSeek4Backend::apply_hma()       : loads hma_manifest.json + applies Q8_0 ffn_down_shexp overlay in-place (0% overhead)
//   - DeepSeek4Backend::run_hma_eval_ppl(): held-out Prose PPL / KL / top-1 evaluator using real fused verify graph
//   - DeepSeek4Backend::run_hma_adapt()   : O(1)-VRAM streaming closed-form CV ridge folded in-place into Q8_0 ffn_down_shexp

#include "deepseek4_backend.h"
#include "deepseek4_internal.h"
#include "common/hma_config.h"
#include "server/tokenizer.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace luce::common {

namespace {

struct TopKRecord {
    int32_t ids[10];
    float   probs[10];
    float   tail_mass;
};

static std::string read_text_file(const std::string & path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void compute_row_stats(const float * logits, int V, int32_t target_id,
                              double & out_nll, TopKRecord & out_rec) {
    float max_v = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_v) max_v = logits[i];
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) sum_exp += std::exp((double) (logits[i] - max_v));
    const double lse = (double) max_v + std::log(sum_exp);
    out_nll = lse - (double) logits[target_id];

    int32_t top_i[10];
    float   top_v[10];
    for (int k = 0; k < 10; ++k) { top_i[k] = -1; top_v[k] = -1e30f; }
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (v <= top_v[9]) continue;
        int pos = 9;
        while (pos > 0 && v > top_v[pos - 1]) {
            top_v[pos] = top_v[pos - 1];
            top_i[pos] = top_i[pos - 1];
            --pos;
        }
        top_v[pos] = v;
        top_i[pos] = i;
    }
    double top_mass = 0.0;
    for (int k = 0; k < 10; ++k) {
        out_rec.ids[k] = top_i[k];
        const float p = (float) std::exp((double) top_v[k] - lse);
        out_rec.probs[k] = p;
        top_mass += (double) p;
    }
    out_rec.tail_mass = (float) std::max(0.0, 1.0 - top_mass);
}

static double row_kl_vs_ref(const float * logits, int V, const TopKRecord & ref,
                            bool & top1_match, int & top10_overlap) {
    float max_v = logits[0];
    int32_t argmax = 0;
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_v) { max_v = logits[i]; argmax = i; }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) sum_exp += std::exp((double) (logits[i] - max_v));
    const double lse = (double) max_v + std::log(sum_exp);
    top1_match = (argmax == ref.ids[0]);

    TopKRecord cur{};
    double dummy = 0.0;
    compute_row_stats(logits, V, 0, dummy, cur);
    top10_overlap = 0;
    for (int a = 0; a < 10; ++a)
        for (int b = 0; b < 10; ++b)
            if (cur.ids[a] == ref.ids[b]) { top10_overlap++; break; }

    double kl = 0.0;
    double q_top_sum = 0.0;
    for (int k = 0; k < 10; ++k) {
        const double p = (double) ref.probs[k];
        if (p <= 1e-12) continue;
        const double log_q = (double) logits[ref.ids[k]] - lse;
        kl += p * (std::log(p) - log_q);
        q_top_sum += std::exp(log_q);
    }
    const double p_tail = (double) ref.tail_mass;
    const double q_tail = std::max(1e-12, 1.0 - q_top_sum);
    if (p_tail > 1e-9) kl += p_tail * std::log(p_tail / q_tail);
    return std::max(0.0, kl);
}

struct Q8_0Blk {
    ggml_fp16_t d;
    int8_t      qs[32];
};
static_assert(sizeof(Q8_0Blk) == 34, "Q8_0 block size");

static void dequantize_q8_0(const uint8_t * src, float * dst, int64_t n_elems) {
    const int64_t nb = n_elems / 32;
    const auto * b = reinterpret_cast<const Q8_0Blk *>(src);
    for (int64_t i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(b[i].d);
        for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * (float) b[i].qs[j];
    }
}

static void quantize_q8_0(const float * src, uint8_t * dst, int64_t n_elems) {
    const int64_t nb = n_elems / 32;
    auto * b = reinterpret_cast<Q8_0Blk *>(dst);
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[i * 32 + j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        b[i].d = ggml_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lrintf(src[i * 32 + j] * id);
            b[i].qs[j] = (int8_t) std::clamp(q, -127, 127);
        }
    }
}

// Solve (A + alpha*I) X = B in double precision via Cholesky; A is [d, d], B is [d, m], X is [d, m].
static bool solve_ridge_cholesky(const std::vector<float> & A_f, const std::vector<float> & B_f,
                                 int d, int m, double alpha, std::vector<float> & X_out) {
    std::vector<double> L((size_t) d * (size_t) d, 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = (double) A_f[(size_t) i * (size_t) d + (size_t) j];
            if (i == j) s += alpha;
            const double * Li = L.data() + (size_t) i * (size_t) d;
            const double * Lj = L.data() + (size_t) j * (size_t) d;
            for (int k = 0; k < j; ++k) s -= Li[k] * Lj[k];
            if (i == j) {
                if (!(s > 1e-12)) return false;
                L[(size_t) i * (size_t) d + (size_t) j] = std::sqrt(s);
            } else {
                L[(size_t) i * (size_t) d + (size_t) j] = s / L[(size_t) j * (size_t) d + (size_t) j];
            }
        }
    }
    // Forward & backward substitution across all m right-hand sides
    std::vector<double> Y((size_t) d * (size_t) m, 0.0);
    for (int i = 0; i < d; ++i) {
        const double diag = L[(size_t) i * (size_t) d + (size_t) i];
        const double * Li = L.data() + (size_t) i * (size_t) d;
        double * Yi = Y.data() + (size_t) i * (size_t) m;
        for (int c = 0; c < m; ++c) Yi[c] = (double) B_f[(size_t) i * (size_t) m + (size_t) c];
        for (int k = 0; k < i; ++k) {
            const double lik = Li[k];
            const double * Yk = Y.data() + (size_t) k * (size_t) m;
            for (int c = 0; c < m; ++c) Yi[c] -= lik * Yk[c];
        }
        const double inv = 1.0 / diag;
        for (int c = 0; c < m; ++c) Yi[c] *= inv;
    }
    for (int i = d - 1; i >= 0; --i) {
        const double diag = L[(size_t) i * (size_t) d + (size_t) i];
        double * Yi = Y.data() + (size_t) i * (size_t) m;
        for (int k = i + 1; k < d; ++k) {
            const double lki = L[(size_t) k * (size_t) d + (size_t) i];
            const double * Yk = Y.data() + (size_t) k * (size_t) m;
            for (int c = 0; c < m; ++c) Yi[c] -= lki * Yk[c];
        }
        const double inv = 1.0 / diag;
        for (int c = 0; c < m; ++c) Yi[c] *= inv;
    }
    X_out.resize((size_t) d * (size_t) m);
    for (size_t i = 0; i < X_out.size(); ++i) X_out[i] = (float) Y[i];
    return true;
}

} // namespace

bool DeepSeek4Backend::apply_hma() {
    w_.hma_enabled = false;
    w_.hma_theta_cold.clear();
    w_.hma_cap_base.clear();
    w_.hma_cap_per_tok.clear();
    if (cfg_.hma_dir.empty()) return true;

    HmaManifest manifest;
    std::string err;
    if (!HmaManifest::load_from_dir(cfg_.hma_dir, manifest, &err)) {
        std::fprintf(stderr, "[deepseek4-hma] failed to load manifest from %s: %s\n",
                     cfg_.hma_dir.c_str(), err.c_str());
        return false;
    }
    w_.hma_theta_cold.assign((size_t) w_.n_layer, 0.0f);
    w_.hma_cap_base.assign((size_t) w_.n_layer, 0);
    w_.hma_cap_per_tok.assign((size_t) w_.n_layer, 0);
    float max_th = 0.0f;
    for (const auto & L : manifest.layers) {
        if (L.layer < 0 || L.layer >= w_.n_layer) continue;
        w_.hma_theta_cold[(size_t) L.layer]  = L.theta_cold;
        w_.hma_cap_base[(size_t) L.layer]    = L.cap_base;
        w_.hma_cap_per_tok[(size_t) L.layer] = L.cap_per_tok;
        if (L.theta_cold > max_th) max_th = L.theta_cold;
    }
    w_.hma_enabled = true;

    int applied = 0;
    if (!manifest.weights_overlay.empty()) {
        const std::string ov_path = (fs::path(cfg_.hma_dir) / manifest.weights_overlay).string();
        if (fs::exists(ov_path)) {
            auto resolver = [&](const std::string & name) -> ggml_tensor * {
                for (int il = 0; il < w_.n_layer; ++il) {
                    const std::string expect = "blk." + std::to_string(il) + ".ffn_down_shexp.weight";
                    if (name == expect) return w_.layers[(size_t) il].ffn_down_shexp;
                }
                return nullptr;
            };
            if (!hma_apply_weights_overlay(ov_path, resolver, &applied, &err)) {
                std::fprintf(stderr, "[deepseek4-hma] overlay failed: %s\n", err.c_str());
                return false;
            }
        }
    }
    std::fprintf(stderr,
                 "[deepseek4-hma] loaded %s: layers=%d max_th_c=%.3f (scaled=%.3f) overlay_tensors=%d\n",
                 cfg_.hma_dir.c_str(), w_.n_layer, max_th, max_th * w_.expert_weight_scale, applied);
    return true;
}

bool DeepSeek4Backend::run_hma_eval_ppl(const std::string & text_path, int max_tokens, int batch,
                                        const std::string & save_ref, const std::string & cmp_ref,
                                        const std::string & out_json) {
    Tokenizer tok;
    if (!tok.load_from_gguf(cfg_.model_path.c_str())) {
        std::fprintf(stderr, "[hma_ds4] tokenizer load failed\n");
        return false;
    }
    std::string txt = read_text_file(text_path);
    std::vector<int32_t> ids = tok.encode(txt);
    const int N = std::min((int) ids.size() - 1, max_tokens);
    if (N <= 0) return false;

    std::vector<TopKRecord> ref_recs, save_recs;
    if (!cmp_ref.empty()) {
        std::ifstream rf(cmp_ref, std::ios::binary);
        int32_t nr = 0;
        rf.read(reinterpret_cast<char *>(&nr), sizeof(nr));
        if (!rf || nr != N) {
            std::fprintf(stderr, "[hma_ds4] ref count mismatch %d vs %d\n", nr, N);
            return false;
        }
        ref_recs.resize((size_t) N);
        rf.read(reinterpret_cast<char *>(ref_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
    }
    if (!save_ref.empty()) save_recs.resize((size_t) N);

    const int V = w_.n_vocab;
    const int seq_window = 2048;
    const std::vector<int> empty_cap;
    std::vector<float> embed, last_logits, all_logits, hc_state;
    double sum_nll = 0.0, sum_kl = 0.0, sum_t10 = 0.0;
    int t1_ok = 0, counted = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int s0 = 0; s0 < N; s0 += seq_window) {
        reset_deepseek4_cache(cache_);
        const int s_end = std::min(N, s0 + seq_window);
        for (int p = s0; p < s_end; p += batch) {
            const int n = std::min(batch, s_end - p);
            embed.resize((size_t) n * (size_t) w_.n_embd);
            w_.embedder.embed(ids.data() + p, n, embed.data());

            Ds4VerifyHooks hooks{};
            hooks.capture_layer_ids = &empty_cap;
            hooks.all_logits_out = &all_logits;
            hc_state.clear();
            if (!deepseek4_step_layer_range(
                    backend_, cfg_.device.gpu, w_, cache_, hc_state,
                    embed.data(), n, p - s0, 0, w_.n_layer, &last_logits,
                    ids.data() + p, nullptr, /*allow_decode_graph_reuse=*/true,
                    &hooks, moe_hybrid_.get(),
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get())) {
                std::fprintf(stderr, "[hma_ds4] eval step failed at p=%d n=%d\n", p, n);
                return false;
            }
            const float * logits_ptr = (n == 1 && all_logits.empty()) ? last_logits.data() : all_logits.data();
            for (int r = 0; r < n; ++r) {
                const float * row = logits_ptr + (size_t) r * (size_t) V;
                const int idx = p + r;
                double nll = 0.0;
                TopKRecord rec{};
                compute_row_stats(row, V, ids[(size_t) idx + 1], nll, rec);
                sum_nll += nll;
                if (!save_ref.empty()) save_recs[(size_t) idx] = rec;
                if (!cmp_ref.empty()) {
                    bool t1 = false;
                    int t10 = 0;
                    sum_kl += row_kl_vs_ref(row, V, ref_recs[(size_t) idx], t1, t10);
                    t1_ok += (int) t1;
                    sum_t10 += (double) t10;
                }
                counted++;
            }
        }
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mnll = sum_nll / std::max(1, counted);
    const double ppl = std::exp(mnll);
    const double top1 = cmp_ref.empty() ? 100.0 : (100.0 * t1_ok / std::max(1, counted));
    const double top10 = cmp_ref.empty() ? 10.0 : (sum_t10 / std::max(1, counted));
    const double kl = cmp_ref.empty() ? 0.0 : (sum_kl / std::max(1, counted));

    if (!save_ref.empty()) {
        std::ofstream sf(save_ref, std::ios::binary);
        int32_t nr = N;
        sf.write(reinterpret_cast<const char *>(&nr), sizeof(nr));
        sf.write(reinterpret_cast<const char *>(save_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
    }
    std::fprintf(stderr,
                 "[hma_ds4] Prose PPL=%.4f (NLL=%.5f over %d tokens, batch=%d, %.1fs) | vs_ref: top1=%.2f%% top10=%.2f/10 kl=%.6f\n",
                 ppl, mnll, counted, batch, el, top1, top10, kl);
    if (!out_json.empty()) {
        nlohmann::json j = {{"ppl", ppl}, {"nll", mnll}, {"tokens", counted}, {"batch", batch},
                            {"elapsed_s", el}, {"top1_pct", top1}, {"top10_overlap", top10}, {"kl", kl}};
        std::ofstream(out_json) << j.dump(2) << "\n";
    }
    return true;
}

bool DeepSeek4Backend::run_hma_adapt(const std::string & calib_text, const std::string & hma_dir,
                                     int max_tokens, int verify_width, float min_alpha,
                                     bool update_manifest) {
    if (!w_.hma_enabled) {
        std::fprintf(stderr, "[hma_ds4] run_hma_adapt requires --hma-dir manifest loaded\n");
        return false;
    }
    Tokenizer tok;
    if (!tok.load_from_gguf(cfg_.model_path.c_str())) return false;
    std::string txt = read_text_file(calib_text);
    std::vector<int32_t> ids = tok.encode(txt);
    const int N = std::min((int) ids.size() - 1, max_tokens);
    const int q = std::clamp(verify_width, 2, 5);
    const int nl = w_.n_layer;
    const int d_sh = (int) w_.layers[0].ffn_down_shexp->ne[0]; // 2304
    const int d_em = (int) w_.layers[0].ffn_down_shexp->ne[1]; // 5120
    std::fprintf(stderr,
                 "[hma_ds4] Adapting %d Q8_0 shared experts [%d x %d] on %d Prose tokens (q=%d, O(1) extra VRAM)...\n",
                 nl, d_sh, d_em, N, q);

    // O(1) extra VRAM: streaming normal equations in host RAM (~137 MB/layer * 40 = 5.5 GB out of 61 GB RAM)
    struct LayerAcc {
        std::vector<float> A_tr, B_tr, A_va, B_va;
        double r2_va_denom = 0.0;
        int n_tr = 0, n_va = 0;
        double dropped_norm_sum = 0.0;
    };
    std::vector<LayerAcc> acc((size_t) nl);
    for (int il = 0; il < nl; ++il) {
        acc[(size_t) il].A_tr.assign((size_t) d_sh * (size_t) d_sh, 0.0f);
        acc[(size_t) il].B_tr.assign((size_t) d_sh * (size_t) d_em, 0.0f);
        acc[(size_t) il].A_va.assign((size_t) d_sh * (size_t) d_sh, 0.0f);
        acc[(size_t) il].B_va.assign((size_t) d_sh * (size_t) d_em, 0.0f);
    }

    int step_idx = 0;
    Ds4VerifyHooks::HmaAdaptCapture cap;
    cap.on_layer = [&](int il, int nt, const float * sh_gu, int ds, const float * dr, int de) {
        if (il < 0 || il >= nl || ds != d_sh || de != d_em) return;
        const bool is_va = ((step_idx % 5) == 4); // 80/20 train/val split
        auto & L = acc[(size_t) il];
        float * A = is_va ? L.A_va.data() : L.A_tr.data();
        float * B = is_va ? L.B_va.data() : L.B_tr.data();
        for (int t = 0; t < nt; ++t) {
            const float * x = sh_gu + (size_t) t * (size_t) d_sh;
            const float * y = dr    + (size_t) t * (size_t) d_em;
            double y2 = 0.0;
            for (int c = 0; c < d_em; ++c) y2 += (double) y[c] * (double) y[c];
            L.dropped_norm_sum += std::sqrt(y2);
            if (is_va) { L.r2_va_denom += y2; L.n_va++; } else { L.n_tr++; }
            if (y2 <= 1e-12) {
                // Still accumulate A (x*x^T) so ridge learns zero residual when nothing was dropped!
                for (int i = 0; i < d_sh; ++i) {
                    const float xi = x[i];
                    if (xi == 0.0f) continue;
                    float * Ai = A + (size_t) i * (size_t) d_sh;
                    for (int j = i; j < d_sh; ++j) Ai[j] += xi * x[j];
                }
                continue;
            }
            for (int i = 0; i < d_sh; ++i) {
                const float xi = x[i];
                if (xi == 0.0f) continue;
                float * Ai = A + (size_t) i * (size_t) d_sh;
                for (int j = i; j < d_sh; ++j) Ai[j] += xi * x[j];
                float * Bi = B + (size_t) i * (size_t) d_em;
                for (int c = 0; c < d_em; ++c) Bi[c] += xi * y[c];
            }
        }
    };

    const int seq_window = 2048;
    const std::vector<int> empty_cap;
    std::vector<float> embed, last_logits, all_logits, hc_state;
    auto t0 = std::chrono::steady_clock::now();
    int done_tok = 0;

    for (int s0 = 0; s0 < N; s0 += seq_window) {
        reset_deepseek4_cache(cache_);
        const int s_end = std::min(N, s0 + seq_window);
        for (int p = s0; p < s_end; p += q) {
            const int n = std::min(q, s_end - p);
            if (n < 2) break; // keep exact verify width q
            embed.resize((size_t) n * (size_t) w_.n_embd);
            w_.embedder.embed(ids.data() + p, n, embed.data());

            Ds4VerifyHooks hooks{};
            hooks.capture_layer_ids = &empty_cap;
            hooks.all_logits_out = &all_logits;
            hooks.hma_adapt_capture = &cap;
            hc_state.clear();
            if (!deepseek4_step_layer_range(
                    backend_, cfg_.device.gpu, w_, cache_, hc_state,
                    embed.data(), n, p - s0, 0, w_.n_layer, &last_logits,
                    ids.data() + p, nullptr, /*allow_decode_graph_reuse=*/true,
                    &hooks, moe_hybrid_.get(),
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get())) {
                std::fprintf(stderr, "[hma_ds4] adapt stream failed at p=%d\n", p);
                return false;
            }
            step_idx++;
            done_tok += n;
            if ((step_idx % 64) == 0 || done_tok >= N - q) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[hma_ds4] streamed %d/%d tok (%.1f tok/s)\n", done_tok, N, done_tok / std::max(1e-3, el));
            }
        }
    }
    const double stream_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Symmetrize upper-triangular A_tr / A_va and solve CV ridge across 16 CPU threads
    auto ts0 = std::chrono::steady_clock::now();
    std::vector<HmaWeightOverlayEntry> entries((size_t) nl);
    std::vector<bool> updated((size_t) nl, false);
    std::vector<double> r2_vals((size_t) nl, 0.0);
    std::vector<double> best_alphas((size_t) nl, 0.0);

    // First read original Q8_0 weights from GPU on main thread (safe single-threaded HIP D2H)
    std::vector<std::vector<uint8_t>> orig_q8((size_t) nl);
    for (int il = 0; il < nl; ++il) {
        ggml_tensor * tw = w_.layers[(size_t) il].ffn_down_shexp;
        if (!tw || tw->type != GGML_TYPE_Q8_0) {
            std::fprintf(stderr, "[hma_ds4] L%02d ffn_down_shexp not Q8_0!\n", il);
            return false;
        }
        orig_q8[(size_t) il].resize(ggml_nbytes(tw));
        ggml_backend_tensor_get(tw, orig_q8[(size_t) il].data(), 0, orig_q8[(size_t) il].size());
    }

    const double alphas[] = {0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0};
    std::atomic<int> next_l{0};
    const int n_threads = std::min(16, nl);
    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&]() {
            while (true) {
                const int il = next_l.fetch_add(1);
                if (il >= nl) break;
                auto & L = acc[(size_t) il];
                if (L.n_tr < 32 || L.r2_va_denom <= 1e-9) continue;
                for (int i = 0; i < d_sh; ++i) {
                    for (int j = i + 1; j < d_sh; ++j) {
                        L.A_tr[(size_t) j * d_sh + i] = L.A_tr[(size_t) i * d_sh + j];
                        L.A_va[(size_t) j * d_sh + i] = L.A_va[(size_t) i * d_sh + j];
                    }
                }
                double trace = 0.0;
                for (int i = 0; i < d_sh; ++i) trace += (double) L.A_tr[(size_t) i * d_sh + i];
                const double scale_a = std::max(1e-6, trace / (double) d_sh);

                double best_r2 = 0.003; // require positive val R^2
                double best_a = 0.0;
                std::vector<float> best_dW;
                std::vector<float> cand;
                for (double a_rel : alphas) {
                    if (a_rel < (double) min_alpha) continue;
                    if (!solve_ridge_cholesky(L.A_tr, L.B_tr, d_sh, d_em, a_rel * scale_a, cand)) continue;
                    // Val SSE = r2_va_denom - 2*<dW, B_va> + <dW, A_va dW>
                    double cross = 0.0, quad = 0.0;
                    for (size_t k = 0; k < cand.size(); ++k) cross += (double) cand[k] * (double) L.B_va[k];
                    // Compute A_va * dW efficiently: sum_i (A_va[i,:] . dW[:,c]) * dW[i,c]
                    std::vector<float> AdW((size_t) d_sh * (size_t) d_em, 0.0f);
                    for (int i = 0; i < d_sh; ++i) {
                        const float * Ai = L.A_va.data() + (size_t) i * d_sh;
                        float * out_i = AdW.data() + (size_t) i * d_em;
                        for (int k = 0; k < d_sh; ++k) {
                            const float aik = Ai[k];
                            if (aik == 0.0f) continue;
                            const float * ck = cand.data() + (size_t) k * d_em;
                            for (int c = 0; c < d_em; ++c) out_i[c] += aik * ck[c];
                        }
                    }
                    for (size_t k = 0; k < cand.size(); ++k) quad += (double) cand[k] * (double) AdW[k];
                    const double r2 = (2.0 * cross - quad) / L.r2_va_denom;
                    if (r2 > best_r2) {
                        best_r2 = r2;
                        best_a = a_rel;
                        best_dW = cand;
                    }
                }
                if (best_dW.empty()) continue;

                // Fold dW (layout [d_sh, d_em]) into W_orig (ggml Q8_0 layout [ne0=d_sh, ne1=d_em])
                std::vector<float> W((size_t) d_sh * (size_t) d_em);
                dequantize_q8_0(orig_q8[(size_t) il].data(), W.data(), (int64_t) d_sh * d_em);
                for (int c = 0; c < d_em; ++c) {
                    float * Wc = W.data() + (size_t) c * d_sh;
                    for (int i = 0; i < d_sh; ++i) Wc[i] += best_dW[(size_t) i * d_em + c];
                }
                HmaWeightOverlayEntry e;
                e.name = "blk." + std::to_string(il) + ".ffn_down_shexp.weight";
                e.ggml_type = (int32_t) GGML_TYPE_Q8_0;
                e.data.resize(orig_q8[(size_t) il].size());
                quantize_q8_0(W.data(), e.data.data(), (int64_t) d_sh * d_em);
                entries[(size_t) il] = std::move(e);
                updated[(size_t) il] = true;
                r2_vals[(size_t) il] = best_r2;
                best_alphas[(size_t) il] = best_a;
            }
        });
    }
    for (auto & th : workers) th.join();
    const double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

    std::vector<HmaWeightOverlayEntry> out_entries;
    double sum_r2 = 0.0;
    size_t ov_bytes = 0;
    for (int il = 0; il < nl; ++il) {
        if (!updated[(size_t) il]) continue;
        sum_r2 += r2_vals[(size_t) il];
        ov_bytes += entries[(size_t) il].data.size();
        if (il % 8 == 0 || il == nl - 1) {
            std::fprintf(stderr, "[hma_ds4] L%02d: alpha=%.2g R2_val=%.4f UPDATED\n",
                         il, best_alphas[(size_t) il], r2_vals[(size_t) il]);
        }
        out_entries.push_back(std::move(entries[(size_t) il]));
    }

    const std::string ov_path = (fs::path(hma_dir) / "hma_weights.bin").string();
    std::string err;
    if (!hma_save_weights_overlay(ov_path, out_entries, &err)) {
        std::fprintf(stderr, "[hma_ds4] failed saving overlay: %s\n", err.c_str());
        return false;
    }
    if (update_manifest) {
        const std::string mf_path = (fs::path(hma_dir) / "hma_manifest.json").string();
        nlohmann::json mj;
        { std::ifstream in(mf_path); in >> mj; }
        mj["weights_overlay"] = "hma_weights.bin";
        std::ofstream(mf_path) << mj.dump(2) << "\n";
    }
    std::fprintf(stderr,
                 "[hma_ds4] ADAPT DONE in %.1fs (stream=%.1fs, solve+quant=%.1fs) | updated=%zu/%d layers | mean_R2=%.4f | overlay=%s (%.1f MiB)\n",
                 stream_s + solve_s, stream_s, solve_s, out_entries.size(), nl,
                 sum_r2 / std::max<size_t>(1, out_entries.size()), ov_path.c_str(),
                 (double) ov_bytes / (1024.0 * 1024.0));
    return apply_hma();
}

} // namespace luce::common
