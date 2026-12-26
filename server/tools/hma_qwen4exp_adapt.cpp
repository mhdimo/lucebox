// Streaming O(1)-VRAM closed-form Heterogeneous Model Adaptation (HMA) weight adapter for Qwen4Exp.
//
// Calibrates strictly on Prose text (--calib-text), streaming fixed-size chunks through the exact
// main forward pass (O(1) VRAM independent of calibration token count N), computing the exact
// dropped-expert residual under HMA routing (matching moe_hma_routes_kernel for both B=verify_width
// and B=1 AR), solving per-layer trace-normalized cross-validated ridge regression onto the
// always-on gated shared expert down-projection (blk.<il>.ffn_down_shexp.weight), re-quantizing
// back to each layer`s exact original GGUF quantization format, and saving compact hma_weights.bin
// (loaded in-place at startup -> 0.00% extra serving overhead!).

#include "common/hma_config.h"
#include "server/tokenizer.h"
#include "qwen4exp/qwen4exp_backend.h"
#include "qwen4exp/qwen4exp_graph.h"
#include "qwen4exp/qwen4exp_internal.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace luce::common;
namespace fs = std::filesystem;

static std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool cholesky_factor(const std::vector<double> & A, std::vector<double> & L, int n) {
    L.assign((size_t) n * (size_t) n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t) i * n + j];
            const double * Li = &L[(size_t) i * n];
            const double * Lj = &L[(size_t) j * n];
            for (int k = 0; k < j; ++k) s -= Li[k] * Lj[k];
            if (i == j) {
                if (!(s > 1e-18)) return false;
                L[(size_t) i * n + j] = std::sqrt(s);
            } else {
                L[(size_t) i * n + j] = s / L[(size_t) j * n + j];
            }
        }
    }
    return true;
}

// Solve L L^T X = B where L is [n, n] lower-triangular, B is [n, m], X is [n, m] (row-major).
static void cholesky_solve_multi(const std::vector<double> & L, const std::vector<double> & B,
                                 std::vector<double> & X, int n, int m, int n_threads) {
    X.assign((size_t) n * (size_t) m, 0.0);
    auto worker = [&](int tid) {
        const int c0 = (m * tid) / n_threads;
        const int c1 = (m * (tid + 1)) / n_threads;
        std::vector<double> y((size_t) n);
        for (int col = c0; col < c1; ++col) {
            // Forward solve L y = B[:, col]
            for (int i = 0; i < n; ++i) {
                double s = B[(size_t) i * m + col];
                const double * Li = &L[(size_t) i * n];
                for (int k = 0; k < i; ++k) s -= Li[k] * y[(size_t) k];
                y[(size_t) i] = s / Li[i];
            }
            // Back solve L^T x = y
            for (int i = n - 1; i >= 0; --i) {
                double s = y[(size_t) i];
                for (int k = i + 1; k < n; ++k) s -= L[(size_t) k * n + i] * X[(size_t) k * m + col];
                X[(size_t) i * m + col] = s / L[(size_t) i * n + i];
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
    for (auto & th : ts) th.join();
}

// Compute exact validation MSE: tr(X^T G_va X) - 2 tr(X^T B_va) + val_res_sq
static double eval_val_mse(const std::vector<double> & X, const std::vector<double> & G_va,
                           const std::vector<double> & B_va, double val_res_sq,
                           int n, int m, int n_threads) {
    std::vector<double> partial((size_t) n_threads, 0.0);
    auto worker = [&](int tid) {
        const int i0 = (n * tid) / n_threads;
        const int i1 = (n * (tid + 1)) / n_threads;
        double acc = 0.0;
        std::vector<double> gx((size_t) m);
        for (int i = i0; i < i1; ++i) {
            std::fill(gx.begin(), gx.end(), 0.0);
            const double * gi = &G_va[(size_t) i * n];
            for (int k = 0; k < n; ++k) {
                const double gik = gi[k];
                const double * xk = &X[(size_t) k * m];
                for (int o = 0; o < m; ++o) gx[(size_t) o] += gik * xk[o];
            }
            const double * xi = &X[(size_t) i * m];
            const double * bi = &B_va[(size_t) i * m];
            for (int o = 0; o < m; ++o) {
                acc += xi[o] * (gx[(size_t) o] - 2.0 * bi[o]);
            }
        }
        partial[(size_t) tid] = acc;
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
    for (auto & th : ts) th.join();
    double tot = val_res_sq;
    for (double v : partial) tot += v;
    return tot;
}

struct LayerAccum {
    std::vector<double> G_tr;   // [d_sh, d_sh]
    std::vector<double> B_tr;   // [d_sh, n_embd]
    std::vector<double> G_va;   // [d_sh, d_sh]
    std::vector<double> B_va;   // [d_sh, n_embd]
    double tr_res_sq = 0.0;
    double va_res_sq = 0.0;
    int64_t tr_tokens = 0;
    int64_t va_tokens = 0;
    int64_t total_picks = 0;
    int64_t dropped_hot = 0;
    int64_t dropped_cold = 0;
    double  dropped_mass = 0.0;
};

// Exact CPU mirror of moe_hma_routes_kernel for one micro-batch of B tokens.
static void simulate_hma_dropped(
        const int32_t * sel, const float * wsel,
        const std::vector<int32_t> & hot_lut,
        int n_expert, int n_used, int B,
        float theta_cold, float theta_hot, int cap_base, int cap_per_tok, bool prefix_safe,
        std::vector<uint8_t> & out_dropped,
        int64_t & cnt_drop_hot, int64_t & cnt_drop_cold, double & sum_drop_mass) {
    const int np = n_used * B;
    out_dropped.assign((size_t) np, 0);
    std::vector<int32_t> cold_id((size_t) np, -1);
    const bool skip_cold = (cap_base < 0);

    for (int t = 0; t < B; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int idx = t * n_used + k;
            const int32_t e = sel[idx];
            const float   w = wsel[idx];
            const bool valid = (e >= 0 && e < n_expert);
            const int32_t slot = valid ? hot_lut[(size_t) e] : -1;
            if (slot >= 0) {
                if (k > 0 && theta_hot > 0.0f && w < theta_hot) {
                    out_dropped[(size_t) idx] = 1;
                    cnt_drop_hot++;
                    sum_drop_mass += (double) w;
                }
            } else if (!valid || skip_cold || (k > 0 && theta_cold > 0.0f && w < theta_cold)) {
                out_dropped[(size_t) idx] = 1;
                if (valid) {
                    cnt_drop_cold++;
                    sum_drop_mass += (double) w;
                }
            } else {
                cold_id[(size_t) idx] = e;
            }
        }
    }

    const int cap = (cap_base >= 0 && (cap_base > 0 || cap_per_tok > 0))
        ? (cap_base + cap_per_tok * B) : 0;
    if (cap > 0) {
        int32_t uid[128];
        float   uscore[128];
        uint8_t ukeep[128];
        int nu = 0;
        for (int idx = 0; idx < np; ++idx) {
            const int32_t e = cold_id[(size_t) idx];
            if (e < 0) continue;
            const int t = idx / n_used;
            const int k = idx % n_used;
            const float rank_bonus = (k == 0) ? 10.0f : ((k == 1) ? 2.0f : 0.0f);
            const float contrib = wsel[idx] + rank_bonus + ((prefix_safe && t == 0) ? 0.05f : 0.0f);
            int found = -1;
            for (int u = 0; u < nu; ++u) {
                if (uid[u] == e) { found = u; break; }
            }
            if (found >= 0) {
                uscore[found] += contrib;
            } else if (nu < 128) {
                uid[nu] = e;
                uscore[nu] = contrib;
                ukeep[nu] = 0;
                nu++;
            }
        }
        if (nu > cap) {
            for (int c = 0; c < cap; ++c) {
                int best = -1;
                float best_s = -1.0f;
                for (int u = 0; u < nu; ++u) {
                    if (!ukeep[u] && uscore[u] > best_s) {
                        best_s = uscore[u];
                        best = u;
                    }
                }
                if (best >= 0) ukeep[best] = 1;
            }
            for (int idx = 0; idx < np; ++idx) {
                const int32_t e = cold_id[(size_t) idx];
                if (e < 0) continue;
                bool keep = false;
                for (int u = 0; u < nu; ++u) {
                    if (uid[u] == e) { keep = ukeep[u] != 0; break; }
                }
                if (!keep) {
                    out_dropped[(size_t) idx] = 1;
                    cnt_drop_cold++;
                    sum_drop_mass += (double) wsel[idx];
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <model_shard1.gguf> --hma-dir <dir> --calib-text <prose.txt>\n"
            "  [--tokens 24576] [--chunk 64] [--verify-width 4] [--min-alpha 0.01]\n"
            "  [--target-gpu 0] [--expert-gpu 1] [--out-overlay hma_weights.bin] [--update-manifest]\n",
            argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    std::string hma_dir;
    std::string calib_text;
    std::string out_overlay = "hma_weights.bin";
    int n_tokens_target = 24576;
    int chunk = 64;
    int verify_width = 4;
    double min_alpha = 0.01;
    int target_gpu = 0;
    int expert_gpu = 1;
    bool update_manifest = false;
    int n_threads = std::min(16, (int) std::max(1u, std::thread::hardware_concurrency()));

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * fl) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", fl); std::exit(1); }
            return argv[++i];
        };
        if      (a == "--hma-dir")         hma_dir = need("--hma-dir");
        else if (a == "--calib-text")      calib_text = need("--calib-text");
        else if (a == "--tokens")          n_tokens_target = std::atoi(need("--tokens").c_str());
        else if (a == "--chunk")           chunk = std::atoi(need("--chunk").c_str());
        else if (a == "--verify-width")    verify_width = std::atoi(need("--verify-width").c_str());
        else if (a == "--min-alpha")       min_alpha = std::atof(need("--min-alpha").c_str());
        else if (a == "--target-gpu")      target_gpu = std::atoi(need("--target-gpu").c_str());
        else if (a == "--expert-gpu")      expert_gpu = std::atoi(need("--expert-gpu").c_str());
        else if (a == "--out-overlay")     out_overlay = need("--out-overlay");
        else if (a == "--update-manifest") update_manifest = true;
        else if (a == "--threads")         n_threads = std::atoi(need("--threads").c_str());
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (hma_dir.empty() || calib_text.empty()) {
        std::fprintf(stderr, "[hma_adapt] --hma-dir and --calib-text are required\n");
        return 1;
    }

    auto t_start = std::chrono::steady_clock::now();

    HmaManifest manifest;
    std::string err;
    if (!HmaManifest::load_from_dir(hma_dir, manifest, &err)) {
        std::fprintf(stderr, "[hma_adapt] Failed to load manifest from %s: %s\n", hma_dir.c_str(), err.c_str());
        return 1;
    }

    Tokenizer tok;
    if (!tok.load_from_gguf(model_path.c_str())) {
        std::fprintf(stderr, "[hma_adapt] Failed to load tokenizer from %s\n", model_path.c_str());
        return 1;
    }
    std::string raw_text = read_file_text(calib_text);
    if (raw_text.empty()) {
        std::fprintf(stderr, "[hma_adapt] Failed to read %s\n", calib_text.c_str());
        return 1;
    }
    std::vector<int32_t> ids = tok.encode(raw_text);
    const int N = std::min((int) ids.size(), n_tokens_target);
    std::fprintf(stderr, "[hma_adapt] Calib text=%s -> using %d / %zu Prose tokens (chunk=%d, verify_width=%d, threads=%d)\n",
                 calib_text.c_str(), N, ids.size(), chunk, verify_width, n_threads);

    ggml_backend_t backend = ggml_backend_cuda_init(target_gpu);
    ggml_backend_t expert_backend = (expert_gpu >= 0 && expert_gpu != target_gpu)
        ? ggml_backend_cuda_init(expert_gpu) : nullptr;
    if (!backend) {
        std::fprintf(stderr, "[hma_adapt] Failed to init target GPU %d\n", target_gpu);
        return 1;
    }

    Qwen4ExpWeights w;
    w.expert_backend = expert_backend;
    if (!load_qwen4exp_gguf(model_path, backend, w, /*mtp_override=*/"")) {
        std::fprintf(stderr, "[hma_adapt] Failed to load Qwen4Exp weights\n");
        return 1;
    }

    const int nl = w.n_layer;
    const int ne = w.n_expert;
    const int n_used = w.n_expert_used;
    const int n_embd = w.n_embd;
    const int d_sh   = (int) w.layers[0].ffn_down_shexp->ne[0];
    std::fprintf(stderr, "[hma_adapt] Loaded model: layers=%d experts=%d used=%d n_embd=%d d_sh=%d\n",
                 nl, ne, n_used, n_embd, d_sh);

    // Prebuild per-layer hot LUTs from manifest
    std::vector<std::vector<int32_t>> hot_luts((size_t) nl, std::vector<int32_t>((size_t) ne, -1));
    for (int il = 0; il < nl; ++il) {
        const auto & h = manifest.layers[(size_t) il].hot_experts;
        for (int s = 0; s < (int) h.size(); ++s) {
            if (h[(size_t) s] >= 0 && h[(size_t) s] < ne) hot_luts[(size_t) il][(size_t) h[(size_t) s]] = s;
        }
    }

    // Allocate strictly fixed-size O(1)-in-N normal equation accumulators per layer
    std::vector<LayerAccum> accs((size_t) nl);
    for (int il = 0; il < nl; ++il) {
        accs[(size_t) il].G_tr.assign((size_t) d_sh * d_sh, 0.0);
        accs[(size_t) il].B_tr.assign((size_t) d_sh * n_embd, 0.0);
        accs[(size_t) il].G_va.assign((size_t) d_sh * d_sh, 0.0);
        accs[(size_t) il].B_va.assign((size_t) d_sh * n_embd, 0.0);
    }

    const int total_chunks = (N + chunk - 1) / chunk;
    const int train_chunks = (total_chunks * 4) / 5;  // strictly disjoint last 20% Prose articles = validation!
    int cur_chunk_idx = 0;

    std::vector<float> res_buf;
    std::vector<uint8_t> drop_mask;

    Qwen4ExpRouteCapture cap;
    cap.capture_adapt = true;
    cap.on_adapt_layer = [&](int il, const int32_t * sel, const float * wsel,
                             const float * sh_z, const float * exp_down,
                             int nu, int d_ff_sh, int d_e, int n_t) {
        if (il < 0 || il >= nl || d_ff_sh != d_sh || d_e != n_embd) return;
        const auto & lm = manifest.layers[(size_t) il];
        LayerAccum & A = accs[(size_t) il];
        const bool is_val = (cur_chunk_idx >= train_chunks);

        res_buf.assign((size_t) n_t * (size_t) n_embd, 0.0f);
        double chunk_res_sq = 0.0;

        // Mix 75% B=verify_width (MTP verify) + 25% B=1 (single-token AR) micro-batches
        int t0 = 0;
        int mb_idx = 0;
        while (t0 < n_t) {
            const int B_req = ((mb_idx % 4) == 3) ? 1 : verify_width;
            const int B = std::min(B_req, n_t - t0);
            simulate_hma_dropped(
                sel + (size_t) t0 * nu, wsel + (size_t) t0 * nu,
                hot_luts[(size_t) il], ne, nu, B,
                lm.theta_cold, lm.theta_hot, lm.cap_base, lm.cap_per_tok, manifest.prefix_safe_cap,
                drop_mask, A.dropped_hot, A.dropped_cold, A.dropped_mass);
            for (int bt = 0; bt < B; ++bt) {
                const int t = t0 + bt;
                float * rrow = &res_buf[(size_t) t * n_embd];
                float scale = 1.0f;
                if (manifest.renorm_beta > 0.0f) {
                    float kept = 0.0f;
                    for (int k = 0; k < nu; ++k) {
                        if (!drop_mask[(size_t) bt * nu + k]) kept += wsel[(size_t) t * nu + k];
                    }
                    if (kept > 0.0f && kept < 0.9999f) {
                        const float inv = 1.0f / std::max(kept, 0.25f);
                        scale = std::min(1.5f, 1.0f + manifest.renorm_beta * (inv - 1.0f));
                    }
                }
                const float neg_excess = -(scale - 1.0f);
                for (int k = 0; k < nu; ++k) {
                    const float wk = wsel[(size_t) t * nu + k];
                    const float coeff = drop_mask[(size_t) bt * nu + k] ? wk : (neg_excess * wk);
                    if (coeff == 0.0f) continue;
                    const float * dcol = exp_down + ((size_t) t * nu + k) * n_embd;
                    for (int o = 0; o < n_embd; ++o) rrow[o] += coeff * dcol[o];
                }
                double s = 0.0;
                for (int o = 0; o < n_embd; ++o) s += (double) rrow[o] * (double) rrow[o];
                chunk_res_sq += s;
            }
            t0 += B;
            mb_idx++;
        }
        A.total_picks += (int64_t) n_t * nu;

        auto & G = is_val ? A.G_va : A.G_tr;
        auto & Bmat = is_val ? A.B_va : A.B_tr;
        if (is_val) { A.va_res_sq += chunk_res_sq; A.va_tokens += n_t; }
        else        { A.tr_res_sq += chunk_res_sq; A.tr_tokens += n_t; }

        // Multi-threaded accumulation of G += Z^T Z and B += Z^T R (O(1) memory!)
        auto worker = [&](int tid) {
            const int i0 = (d_sh * tid) / n_threads;
            const int i1 = (d_sh * (tid + 1)) / n_threads;
            for (int i = i0; i < i1; ++i) {
                double * gi = &G[(size_t) i * d_sh];
                double * bi = &Bmat[(size_t) i * n_embd];
                for (int t = 0; t < n_t; ++t) {
                    const double zti = (double) sh_z[(size_t) t * d_sh + i];
                    if (zti == 0.0) continue;
                    const float * zrow = sh_z + (size_t) t * d_sh;
                    const float * rrow = &res_buf[(size_t) t * n_embd];
                    for (int p = i; p < d_sh; ++p) gi[p] += zti * (double) zrow[p];
                    for (int o = 0; o < n_embd; ++o) bi[o] += zti * (double) rrow[o];
                }
            }
        };
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
        for (auto & th : ts) th.join();
    };
    w.route_capture = &cap;

    const int seq_window = 1024;
    Qwen4ExpCache cache;
    if (!create_qwen4exp_cache(backend, w, seq_window + 32, cache, /*mtp=*/false, 1)) {
        std::fprintf(stderr, "[hma_adapt] create_qwen4exp_cache failed\n");
        return 1;
    }

    auto t_stream0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    for (int s0 = 0; s0 < N; s0 += seq_window) {
        reset_qwen4exp_state(backend, cache);
        const int s_end = std::min(N, s0 + seq_window);
        for (int p = s0; p < s_end; p += chunk) {
            const int n = std::min(chunk, s_end - p);
            auto fr = qwen4exp_forward(backend, w, cache, ids.data() + p, n, p - s0, logits,
                                       nullptr, /*verify=*/false);
            if (!fr.ok) {
                std::fprintf(stderr, "[hma_adapt] forward failed at p=%d\n", p);
                return 1;
            }
            cur_chunk_idx++;
            if ((cur_chunk_idx % 32) == 0 || cur_chunk_idx == total_chunks) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stream0).count();
                std::fprintf(stderr, "[hma_adapt] streamed chunk %d/%d (%d/%d tok, %.1f tok/s)\n",
                             cur_chunk_idx, total_chunks, std::min(N, p + n), N, std::min(N, p + n) / std::max(0.01, el));
            }
        }
    }
    w.route_capture = nullptr;
    double stream_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stream0).count();

    // Symmetrize G_tr and G_va, solve per-layer CV ridge, update & re-quantize ffn_down_shexp!
    auto t_solve0 = std::chrono::steady_clock::now();
    const std::vector<double> alpha_grid = {0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0};
    std::vector<HmaWeightOverlayEntry> entries;
    nlohmann::json layer_stats = nlohmann::json::array();

    double sum_r2 = 0.0;
    int updated_layers = 0;
    double tot_drop_rate = 0.0, tot_drop_mass = 0.0;

    for (int il = 0; il < nl; ++il) {
        LayerAccum & A = accs[(size_t) il];
        for (int i = 0; i < d_sh; ++i) {
            for (int p = i + 1; p < d_sh; ++p) {
                A.G_tr[(size_t) p * d_sh + i] = A.G_tr[(size_t) i * d_sh + p];
                A.G_va[(size_t) p * d_sh + i] = A.G_va[(size_t) i * d_sh + p];
            }
        }
        double tr_trace = 0.0;
        for (int i = 0; i < d_sh; ++i) tr_trace += A.G_tr[(size_t) i * d_sh + i];
        const double sc = std::max(1e-12, tr_trace / (double) d_sh);

        const double drop_rate = (double) (A.dropped_hot + A.dropped_cold) / std::max<int64_t>(1, A.total_picks);
        const double drop_mass = A.dropped_mass / std::max<int64_t>(1, A.tr_tokens + A.va_tokens);
        tot_drop_rate += drop_rate;
        tot_drop_mass += drop_mass;

        double best_mse = A.va_res_sq;
        double best_alpha = -1.0;
        std::vector<double> best_X;
        std::vector<double> Reg((size_t) d_sh * d_sh), L, X;

        if (A.va_res_sq > 1e-12 && A.tr_tokens > 0) {
            for (double alpha : alpha_grid) {
                if (alpha < min_alpha) continue;
                Reg = A.G_tr;
                const double lam = alpha * sc;
                for (int i = 0; i < d_sh; ++i) Reg[(size_t) i * d_sh + i] += lam;
                if (!cholesky_factor(Reg, L, d_sh)) continue;
                cholesky_solve_multi(L, A.B_tr, X, d_sh, n_embd, n_threads);
                const double mse = eval_val_mse(X, A.G_va, A.B_va, A.va_res_sq, d_sh, n_embd, n_threads);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_alpha = alpha;
                    best_X = X;
                }
            }
        }

        const double r2_val = (A.va_res_sq > 1e-12) ? (1.0 - best_mse / A.va_res_sq) : 0.0;
        bool updated = false;
        double rel_dw = 0.0;

        if (r2_val > 0.005 && !best_X.empty()) {
            ggml_tensor * W_t = w.layers[(size_t) il].ffn_down_shexp;
            const ggml_type wt = W_t->type;
            const size_t nbytes = ggml_nbytes(W_t);
            std::vector<uint8_t> raw(nbytes);
            ggml_backend_tensor_get(W_t, raw.data(), 0, nbytes);

            std::vector<float> wf32((size_t) n_embd * d_sh);
            const auto * traits = ggml_get_type_traits(wt);
            if (wt == GGML_TYPE_F32) {
                std::memcpy(wf32.data(), raw.data(), wf32.size() * sizeof(float));
            } else if (traits && traits->to_float) {
                traits->to_float(raw.data(), wf32.data(), (int64_t) wf32.size());
            } else {
                std::fprintf(stderr, "[hma_adapt] Unsupported dequant type %s at L%d\n", ggml_type_name(wt), il);
                return 1;
            }

            double w_sq = 0.0, dw_sq = 0.0;
            for (int o = 0; o < n_embd; ++o) {
                float * wrow = &wf32[(size_t) o * d_sh];
                for (int i = 0; i < d_sh; ++i) {
                    const double dw = best_X[(size_t) i * n_embd + o];
                    w_sq  += (double) wrow[i] * (double) wrow[i];
                    dw_sq += dw * dw;
                    wrow[i] += (float) dw;
                }
            }
            rel_dw = std::sqrt(dw_sq / std::max(1e-12, w_sq));

            std::vector<uint8_t> qout(nbytes);
            if (wt == GGML_TYPE_F32) {
                std::memcpy(qout.data(), wf32.data(), nbytes);
            } else {
                const size_t qsz = ggml_quantize_chunk(wt, wf32.data(), qout.data(), 0, n_embd, d_sh, nullptr);
                if (qsz != nbytes) {
                    std::fprintf(stderr, "[hma_adapt] Quantized size mismatch at L%d (%zu vs %zu)\n", il, qsz, nbytes);
                    return 1;
                }
            }

            HmaWeightOverlayEntry ent;
            ent.name = "blk." + std::to_string(il) + ".ffn_down_shexp.weight";
            ent.ggml_type = (int32_t) wt;
            ent.data = std::move(qout);
            entries.push_back(std::move(ent));
            updated = true;
            updated_layers++;
            sum_r2 += r2_val;
        }

        layer_stats.push_back({
            {"layer", il},
            {"drop_pick_pct", 100.0 * drop_rate},
            {"drop_mass_pct", 100.0 * drop_mass},
            {"best_alpha", best_alpha},
            {"r2_val", r2_val},
            {"rel_dw", rel_dw},
            {"updated", updated},
            {"type", ggml_type_name(w.layers[(size_t) il].ffn_down_shexp->type)},
        });
        if ((il % 8) == 0 || il == nl - 1) {
            std::fprintf(stderr, "[hma_adapt] L%02d: drop=%.1f%% picks (%.1f%% mass) alpha=%.4g R2_val=%.3f rel_dw=%.3f %s\n",
                         il, 100.0 * drop_rate, 100.0 * drop_mass, best_alpha, r2_val, rel_dw,
                         updated ? "UPDATED" : "SKIP");
        }
    }
    double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_solve0).count();

    const std::string ov_full = (fs::path(hma_dir) / out_overlay).string();
    if (!hma_save_weights_overlay(ov_full, entries, &err)) {
        std::fprintf(stderr, "[hma_adapt] Failed to save overlay %s: %s\n", ov_full.c_str(), err.c_str());
        return 1;
    }

    if (update_manifest) {
        const std::string mpath = (fs::path(hma_dir) / "hma_manifest.json").string();
        std::ifstream mf(mpath);
        nlohmann::json mj;
        mf >> mj;
        mj["weights_overlay"] = out_overlay;
        std::ofstream mfo(mpath);
        mfo << mj.dump(2) << "\n";
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    size_t ov_bytes = fs::file_size(ov_full);
    nlohmann::json report = {
        {"tokens_used", N},
        {"train_tokens", accs[0].tr_tokens},
        {"val_tokens", accs[0].va_tokens},
        {"stream_s", stream_s},
        {"solve_s", solve_s},
        {"total_s", total_s},
        {"updated_layers", updated_layers},
        {"mean_r2_val", sum_r2 / std::max(1, updated_layers)},
        {"mean_drop_pick_pct", 100.0 * tot_drop_rate / nl},
        {"mean_drop_mass_pct", 100.0 * tot_drop_mass / nl},
        {"overlay_file", out_overlay},
        {"overlay_mb", (double) ov_bytes / (1024.0 * 1024.0)},
        {"layers", layer_stats},
    };
    std::ofstream rf((fs::path(hma_dir) / "adapt_stats.json").string());
    rf << report.dump(2) << "\n";

    std::fprintf(stderr,
                 "[hma_adapt] DONE in %.1fs (stream=%.1fs, solve+quant=%.1fs) | updated=%d/%d layers | "
                 "mean_R2_val=%.3f | mean_drop=%.1f%% picks (%.1f%% mass) | overlay=%s (%.1f MiB)\n",
                 total_s, stream_s, solve_s, updated_layers, nl,
                 sum_r2 / std::max(1, updated_layers),
                 100.0 * tot_drop_rate / nl, 100.0 * tot_drop_mass / nl,
                 ov_full.c_str(), (double) ov_bytes / (1024.0 * 1024.0));

    ggml_backend_free(backend);
    if (expert_backend) ggml_backend_free(expert_backend);
    return 0;
}
