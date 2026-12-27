// Offline HMA Prose profiler, streaming O(1)-VRAM closed-form latent-space weight adapter,
// and held-out Prose PPL/KL evaluator for NemoChonk (Mistral 5 Nano 95B-A7B).
//
// Modes:
//   --profile-prose <text> --tokens N --chunk 64 --out-csv <routes.csv> --out-stats <stats.json>
//   --adapt-dir <hma_dir>  --calib-text <text> --tokens N --chunk 64 --verify-width 4 --min-alpha 0.03 --update-manifest
//   --eval-ppl <text>      --tokens N --batch 1 [--hma-dir <dir>] [--save-ref <f> | --cmp-ref <f>] [--out-json <j>]

#include "common/hma_config.h"
#include "common/moe_hybrid_routing_stats.h"
#include "nemochonk/nemochonk_cache.h"
#include "nemochonk/nemochonk_graph.h"
#include "nemochonk/nemochonk_hma.h"
#include "nemochonk/nemochonk_internal.h"
#include "nemochonk/nemochonk_loader.h"
#include "server/tokenizer.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace luce::common;
namespace fs = std::filesystem;

static std::string read_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void reset_cache_state(ggml_backend_t backend, const NemoChonkWeights & w, NemochonkCache & cache) {
    if (backend) ggml_backend_synchronize(backend);
    for (int il = 0; il < w.n_layer; ++il) {
        if (cache.state[(size_t) il]) {
            std::vector<uint8_t> z(ggml_nbytes(cache.state[(size_t) il]), 0);
            ggml_backend_tensor_set(cache.state[(size_t) il], z.data(), 0, z.size());
        }
        if (cache.conv[(size_t) il]) {
            std::vector<uint8_t> z(ggml_nbytes(cache.conv[(size_t) il]), 0);
            ggml_backend_tensor_set(cache.conv[(size_t) il], z.data(), 0, z.size());
        }
    }
    cache.cur_pos = 0;
}

static ggml_backend_sched_t make_sched(ggml_backend_t target, ggml_backend_t expert, ggml_backend_t cpu) {
    ggml_backend_t backends[3];
    int nb = 0;
    backends[nb++] = target;
    if (expert) backends[nb++] = expert;
    backends[nb++] = cpu;
    ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, nb, 32768, /*parallel=*/true, /*op_offload=*/false);
    if (s) {
        ggml_backend_sched_set_n_copies(s, 1);
        ggml_backend_sched_set_anchored_copies(s, true);
        ggml_backend_sched_set_late_cross_input_split(s, true);
    }
    return s;
}

struct TopKRecord {
    int32_t ids[64];
    float   probs[64];
    float   tail_mass;
};

static void compute_row_stats(const float * row, int V, int32_t target_id, double & out_nll, TopKRecord & rec) {
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) if (row[i] > mx) mx = row[i];
    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp((double) (row[i] - mx));
    const double lse = (double) mx + std::log(std::max(1e-30, sum));
    out_nll = lse - (double) row[target_id];

    std::vector<int32_t> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                      [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    double top_sum = 0.0;
    for (int k = 0; k < 64; ++k) {
        rec.ids[k] = idx[(size_t) k];
        double p = std::exp((double) row[idx[(size_t) k]] - lse);
        rec.probs[k] = (float) p;
        top_sum += p;
    }
    rec.tail_mass = (float) std::max(0.0, 1.0 - top_sum);
}

static double row_kl_vs_ref(const float * row, int V, const TopKRecord & ref, bool & top1_match, int & top10_overlap) {
    float mx = -INFINITY;
    int argmax = 0;
    for (int i = 0; i < V; ++i) {
        if (row[i] > mx) { mx = row[i]; argmax = i; }
    }
    top1_match = (argmax == ref.ids[0]);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp((double) (row[i] - mx));
    const double lse = (double) mx + std::log(std::max(1e-30, sum));
    double kl = 0.0;
    for (int k = 0; k < 64; ++k) {
        const double p = (double) ref.probs[k];
        if (p <= 1e-12) continue;
        const double logq = (double) row[ref.ids[k]] - lse;
        kl += p * (std::log(p) - logq);
    }
    std::vector<int32_t> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                      [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    top10_overlap = 0;
    for (int k = 0; k < 10; ++k) {
        for (int j = 0; j < 10; ++j) if (idx[(size_t) k] == ref.ids[j]) { top10_overlap++; break; }
    }
    return std::max(0.0, kl);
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

static void cholesky_solve_multi(const std::vector<double> & L, const std::vector<double> & B,
                                 std::vector<double> & X, int n, int m, int n_threads) {
    X.assign((size_t) n * (size_t) m, 0.0);
    auto worker = [&](int tid) {
        const int c0 = (m * tid) / n_threads;
        const int c1 = (m * (tid + 1)) / n_threads;
        std::vector<double> y((size_t) n);
        for (int col = c0; col < c1; ++col) {
            for (int i = 0; i < n; ++i) {
                double s = B[(size_t) i * m + col];
                const double * Li = &L[(size_t) i * n];
                for (int k = 0; k < i; ++k) s -= Li[k] * y[(size_t) k];
                y[(size_t) i] = s / Li[i];
            }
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
            for (int o = 0; o < m; ++o) acc += xi[o] * (gx[(size_t) o] - 2.0 * bi[o]);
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

static void simulate_hma_dropped_rankfair(
        const int32_t * sel, const float * wsel,
        const std::vector<int32_t> & hot_lut,
        int n_expert, int n_used, int B,
        float theta_cold_scaled, float theta_hot_scaled,
        int cap_base, int cap_per_tok, bool prefix_safe,
        std::vector<uint8_t> & out_dropped,
        int64_t & cnt_drop_hot, int64_t & cnt_drop_cold) {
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
                if (k > 0 && theta_hot_scaled > 0.0f && w < theta_hot_scaled) {
                    out_dropped[(size_t) idx] = 1;
                    cnt_drop_hot++;
                }
            } else if (!valid || skip_cold || (k > 0 && theta_cold_scaled > 0.0f && w < theta_cold_scaled)) {
                out_dropped[(size_t) idx] = 1;
                if (valid) cnt_drop_cold++;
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
            for (int u = 0; u < nu; ++u) if (uid[u] == e) { found = u; break; }
            if (found >= 0) uscore[found] += contrib;
            else if (nu < 128) { uid[nu] = e; uscore[nu] = contrib; ukeep[nu] = 0; nu++; }
        }
        if (nu > cap) {
            for (int c = 0; c < cap; ++c) {
                int best = -1;
                float best_s = -1.0f;
                for (int u = 0; u < nu; ++u) {
                    if (!ukeep[u] && uscore[u] > best_s) { best_s = uscore[u]; best = u; }
                }
                if (best >= 0) ukeep[best] = 1;
            }
            for (int idx = 0; idx < np; ++idx) {
                const int32_t e = cold_id[(size_t) idx];
                if (e < 0) continue;
                bool keep = false;
                for (int u = 0; u < nu; ++u) if (uid[u] == e) { keep = ukeep[u] != 0; break; }
                if (!keep) { out_dropped[(size_t) idx] = 1; cnt_drop_cold++; }
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> [--profile-prose FILE | --adapt-dir DIR | --eval-ppl FILE]\n"
            "  [--calib-text FILE] [--tokens 16384] [--chunk 64] [--batch 1] [--verify-width 4]\n"
            "  [--min-alpha 0.03] [--hma-dir DIR] [--out-csv FILE] [--out-stats FILE]\n"
            "  [--save-ref FILE] [--cmp-ref FILE] [--out-json FILE] [--update-manifest]\n"
            "  [--target-gpu 0] [--expert-gpu 1]\n", argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    std::string profile_file, adapt_dir, calib_text, eval_file;
    std::string hma_dir, out_csv, out_stats, save_ref, cmp_ref, out_json;
    std::string out_overlay = "hma_weights.bin";
    int n_tokens_target = 16384;
    int chunk = 64;
    int batch = 1;
    int verify_width = 4;
    double min_alpha = 0.03;
    int target_gpu = 0, expert_gpu = 1;
    bool update_manifest = false;
    int n_threads = std::min(16, (int) std::max(1u, std::thread::hardware_concurrency()));

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * fl) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", fl); std::exit(1); }
            return argv[++i];
        };
        if      (a == "--profile-prose")   profile_file = need("--profile-prose");
        else if (a == "--adapt-dir")       adapt_dir = need("--adapt-dir");
        else if (a == "--calib-text")      calib_text = need("--calib-text");
        else if (a == "--eval-ppl")        eval_file = need("--eval-ppl");
        else if (a == "--hma-dir")         hma_dir = need("--hma-dir");
        else if (a == "--tokens")          n_tokens_target = std::atoi(need("--tokens").c_str());
        else if (a == "--chunk")           chunk = std::atoi(need("--chunk").c_str());
        else if (a == "--batch")           batch = std::atoi(need("--batch").c_str());
        else if (a == "--verify-width")    verify_width = std::atoi(need("--verify-width").c_str());
        else if (a == "--min-alpha")       min_alpha = std::atof(need("--min-alpha").c_str());
        else if (a == "--out-csv")         out_csv = need("--out-csv");
        else if (a == "--out-stats")       out_stats = need("--out-stats");
        else if (a == "--save-ref")        save_ref = need("--save-ref");
        else if (a == "--cmp-ref")         cmp_ref = need("--cmp-ref");
        else if (a == "--out-json")        out_json = need("--out-json");
        else if (a == "--out-overlay")     out_overlay = need("--out-overlay");
        else if (a == "--update-manifest") update_manifest = true;
        else if (a == "--target-gpu")      target_gpu = std::atoi(need("--target-gpu").c_str());
        else if (a == "--expert-gpu")      expert_gpu = std::atoi(need("--expert-gpu").c_str());
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }

    auto t0_all = std::chrono::steady_clock::now();
    Tokenizer tok;
    if (!tok.load_from_gguf(model_path.c_str())) {
        std::fprintf(stderr, "[hma_nemo] Failed to load tokenizer from %s\n", model_path.c_str());
        return 1;
    }

    ggml_backend_t target = ggml_backend_cuda_init(target_gpu);
    ggml_backend_t expert = (expert_gpu >= 0 && expert_gpu != target_gpu)
        ? ggml_backend_cuda_init(expert_gpu) : nullptr;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!target || !cpu) {
        std::fprintf(stderr, "[hma_nemo] Backend init failed\n");
        return 1;
    }

    const int seq_window = 1024;
    NemoChonkWeights w;
    // Always load in pure EP split mode (all routed experts on expert_backend) so offline profiling/adapt/eval are clean!
    if (!load_nemochonk_model(model_path, target, expert, seq_window + 64, w, false, /*force_ep_no_hot=*/true)) {
        std::fprintf(stderr, "[hma_nemo] load_nemochonk_model failed\n");
        return 1;
    }

    NemochonkCache cache;
    if (!create_nemochonk_cache(target, w, seq_window + 64, cache)) {
        std::fprintf(stderr, "[hma_nemo] create_nemochonk_cache failed\n");
        return 1;
    }

    if (!hma_dir.empty()) {
        size_t free_b = 0, total_b = 0;
        if (ggml_backend_dev_t dev = ggml_backend_get_device(target)) ggml_backend_dev_memory(dev, &free_b, &total_b);
        const uint64_t headroom = (uint64_t) 1536 << 20;
        auto hma = std::make_shared<NemochonkHmaState>();
        if (!hma->init(target, w, hma_dir, free_b > headroom ? free_b - headroom : 0)) {
            std::fprintf(stderr, "[hma_nemo] NemochonkHmaState init failed\n");
            return 1;
        }
        w.hma = std::move(hma);
    }

    ggml_backend_sched_t sched = make_sched(target, expert, cpu);
    if (!sched) {
        std::fprintf(stderr, "[hma_nemo] make_sched failed\n");
        return 1;
    }

    // ── MODE 1: Profile Prose routing ──────────────────────────────────────────
    if (!profile_file.empty()) {
        std::string txt = read_text(profile_file);
        std::vector<int32_t> ids = tok.encode(txt);
        const int N = std::min((int) ids.size(), n_tokens_target);
        std::fprintf(stderr, "[hma_nemo] Profiling %d Prose tokens (chunk=%d, n_layer=%d, n_expert=%d, used=%d)...\n",
                     N, chunk, w.n_layer, w.n_expert, w.n_expert_used);

        MoeHybridRoutingStats stats;
        stats.init(w.n_layer, w.n_expert, w.n_expert_used);
        std::vector<std::vector<double>> mass((size_t) w.n_layer, std::vector<double>((size_t) w.n_expert, 0.0));

        NemochonkRouteCapture rc;
        rc.on_layer = [&](int il, const int32_t * sel, const float * wsel, int nu, int nt) {
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < nu; ++k) {
                    const int32_t e = sel[(size_t) t * nu + k];
                    const float   wv = wsel[(size_t) t * nu + k];
                    if (e >= 0 && e < w.n_expert) {
                        stats.counts[(size_t) il * (size_t) w.n_expert + (size_t) e]++;
                        mass[(size_t) il][(size_t) e] += (double) wv;
                    }
                }
            }
        };
        w.route_capture = &rc;

        auto tp0 = std::chrono::steady_clock::now();
        std::vector<float> embed, logits, hidden;
        for (int s0 = 0; s0 < N; s0 += seq_window) {
            reset_cache_state(target, w, cache);
            const int s_end = std::min(N, s0 + seq_window);
            for (int p = s0; p < s_end; p += chunk) {
                const int n = std::min(chunk, s_end - p);
                embed.resize((size_t) n * (size_t) w.n_embd);
                if (!w.embedder.embed(ids.data() + p, n, embed.data())) return 1;
                if (!nemochonk_graph_forward_ex(target, expert, sched, w, cache, p - s0, n, embed.data(),
                                                false, false, false, logits, hidden)) {
                    std::fprintf(stderr, "[hma_nemo] forward failed at p=%d\n", p);
                    return 1;
                }
            }
        }
        w.route_capture = nullptr;
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "[hma_nemo] Profiled %d tokens in %.1fs (%.1f tok/s)\n", N, el, N / std::max(0.01, el));

        if (!out_csv.empty()) {
            std::ofstream cf(out_csv);
            cf << "# n_layer=" << w.n_layer << " n_expert=" << w.n_expert << " n_expert_used=" << w.n_expert_used << "\n";
            for (int il = 0; il < w.n_layer; ++il) {
                for (int e = 0; e < w.n_expert; ++e) {
                    if (e) cf << ",";
                    cf << stats.counts[(size_t) il * (size_t) w.n_expert + (size_t) e];
                }
                cf << "\n";
            }
            std::fprintf(stderr, "[hma_nemo] Wrote %s\n", out_csv.c_str());
        }
        if (!out_stats.empty()) {
            nlohmann::json j = {{"arch", "nemochonk"}, {"n_layer", w.n_layer}, {"n_expert", w.n_expert},
                                {"n_expert_used", w.n_expert_used}, {"tokens_profiled", N}, {"profile_time_s", el}};
            nlohmann::json lj = nlohmann::json::array();
            for (int il = 0; il < w.n_layer; ++il) {
                uint64_t tot = 0;
                std::vector<uint64_t> row((size_t) w.n_expert);
                for (int e = 0; e < w.n_expert; ++e) {
                    row[(size_t) e] = stats.counts[(size_t) il * (size_t) w.n_expert + (size_t) e];
                    tot += row[(size_t) e];
                }
                if (tot == 0) continue;
                std::sort(row.begin(), row.end(), std::greater<uint64_t>());
                auto cov = [&](int k) {
                    uint64_t s = 0;
                    for (int i = 0; i < std::min(k, w.n_expert); ++i) s += row[(size_t) i];
                    return (double) s / (double) tot;
                };
                lj.push_back({{"layer", il}, {"cov64", cov(64)}, {"cov128", cov(128)}, {"cov192", cov(192)}});
            }
            j["moe_layers"] = lj;
            std::ofstream sf(out_stats);
            sf << j.dump(2) << "\n";
        }
    }

    // ── MODE 2: Streaming O(1)-VRAM Latent Ridge Weight Adaptation ─────────────
    if (!adapt_dir.empty()) {
        if (calib_text.empty()) { std::fprintf(stderr, "[hma_nemo] --calib-text required\n"); return 1; }
        HmaManifest manifest;
        std::string err;
        if (!HmaManifest::load_from_dir(adapt_dir, manifest, &err)) {
            std::fprintf(stderr, "[hma_nemo] manifest load failed: %s\n", err.c_str());
            return 1;
        }
        std::string txt = read_text(calib_text);
        std::vector<int32_t> ids = tok.encode(txt);
        const int N = std::min((int) ids.size(), n_tokens_target);
        const int nl = w.n_layer, ne = w.n_expert, d_lat = w.moe_latent_size;
        const float w_scale = (w.expert_weights_scale != 0.0f) ? w.expert_weights_scale : 1.0f;

        std::vector<std::vector<int32_t>> hot_luts((size_t) nl, std::vector<int32_t>((size_t) ne, -1));
        std::vector<std::vector<float>> routed_norms((size_t) nl);
        std::vector<bool> is_moe((size_t) nl, false);
        int n_moe = 0;
        for (int il = 0; il < nl; ++il) {
            const NemoChonkLayer & L = w.layers[(size_t) il];
            if (L.ffn_kind == NemoChonkFfnKind::Moe && L.ffn_latent_up && L.ffn_routed_norm) {
                is_moe[(size_t) il] = true;
                n_moe++;
                routed_norms[(size_t) il].resize((size_t) d_lat);
                ggml_backend_tensor_get(L.ffn_routed_norm, routed_norms[(size_t) il].data(), 0,
                                        (size_t) d_lat * sizeof(float));
                const auto & h = manifest.layers[(size_t) il].hot_experts;
                for (int s = 0; s < (int) h.size(); ++s) {
                    if (h[(size_t) s] >= 0 && h[(size_t) s] < ne) hot_luts[(size_t) il][(size_t) h[(size_t) s]] = s;
                }
            }
        }
        std::fprintf(stderr, "[hma_nemo] Adapting %d MoE layers on %d Prose tokens (d_lat=%d, chunk=%d, w_scale=%.2f)...\n",
                     n_moe, N, d_lat, chunk, w_scale);

        struct LatAcc {
            std::vector<double> G_tr, B_tr, G_va, B_va;
            double va_res_sq = 0.0;
            int64_t tr_tok = 0, va_tok = 0, tot_picks = 0, drop_hot = 0, drop_cold = 0;
        };
        std::vector<LatAcc> accs((size_t) nl);
        for (int il = 0; il < nl; ++il) {
            if (!is_moe[(size_t) il]) continue;
            accs[(size_t) il].G_tr.assign((size_t) d_lat * d_lat, 0.0);
            accs[(size_t) il].B_tr.assign((size_t) d_lat * d_lat, 0.0);
            accs[(size_t) il].G_va.assign((size_t) d_lat * d_lat, 0.0);
            accs[(size_t) il].B_va.assign((size_t) d_lat * d_lat, 0.0);
        }

        const int total_chunks = (N + chunk - 1) / chunk;
        const int train_chunks = (total_chunks * 4) / 5;
        int cur_chunk = 0;
        std::vector<float> u_hma_buf, r_buf;
        std::vector<uint8_t> drop_mask;

        NemochonkRouteCapture rc;
        rc.capture_adapt = true;
        rc.on_adapt_layer = [&](int il, const int32_t * sel, const float * wsel,
                                const float * exp_down, int nu, int ld, int nt) {
            if (!is_moe[(size_t) il] || ld != d_lat) return;
            const auto & lm = manifest.layers[(size_t) il];
            LatAcc & A = accs[(size_t) il];
            const bool is_val = (cur_chunk >= train_chunks);
            const float * rn = routed_norms[(size_t) il].data();

            u_hma_buf.assign((size_t) nt * d_lat, 0.0f);
            r_buf.assign((size_t) nt * d_lat, 0.0f);
            double chunk_res_sq = 0.0;
            std::vector<float> y_ref((size_t) d_lat), y_hma((size_t) d_lat);

            int t0 = 0, mb = 0;
            while (t0 < nt) {
                const int B = std::min(((mb % 4) == 3) ? 1 : verify_width, nt - t0);
                simulate_hma_dropped_rankfair(
                    sel + (size_t) t0 * nu, wsel + (size_t) t0 * nu,
                    hot_luts[(size_t) il], ne, nu, B,
                    lm.theta_cold * w_scale, lm.theta_hot * w_scale,
                    lm.cap_base, lm.cap_per_tok, manifest.prefix_safe_cap,
                    drop_mask, A.drop_hot, A.drop_cold);
                for (int bt = 0; bt < B; ++bt) {
                    const int t = t0 + bt;
                    std::fill(y_ref.begin(), y_ref.end(), 0.0f);
                    std::fill(y_hma.begin(), y_hma.end(), 0.0f);
                    for (int k = 0; k < nu; ++k) {
                        const float wk = wsel[(size_t) t * nu + k];
                        const float * dcol = exp_down + ((size_t) t * nu + k) * d_lat;
                        const bool dropped = drop_mask[(size_t) bt * nu + k] != 0;
                        for (int j = 0; j < d_lat; ++j) {
                            const float v = wk * dcol[j];
                            y_ref[(size_t) j] += v;
                            if (!dropped) y_hma[(size_t) j] += v;
                        }
                    }
                    // Exact rms_norm(y) * ffn_routed_norm matching finish_moe!
                    double sq_ref = 0.0, sq_hma = 0.0;
                    for (int j = 0; j < d_lat; ++j) {
                        sq_ref += (double) y_ref[(size_t) j] * (double) y_ref[(size_t) j];
                        sq_hma += (double) y_hma[(size_t) j] * (double) y_hma[(size_t) j];
                    }
                    const float inv_ref = 1.0f / std::sqrt((float) (sq_ref / d_lat) + w.rms_eps);
                    const float inv_hma = 1.0f / std::sqrt((float) (sq_hma / d_lat) + w.rms_eps);
                    float * uh = &u_hma_buf[(size_t) t * d_lat];
                    float * rr = &r_buf[(size_t) t * d_lat];
                    for (int j = 0; j < d_lat; ++j) {
                        const float ur = y_ref[(size_t) j] * inv_ref * rn[j];
                        const float um = y_hma[(size_t) j] * inv_hma * rn[j];
                        uh[j] = um;
                        rr[j] = ur - um;
                        chunk_res_sq += (double) rr[j] * (double) rr[j];
                    }
                }
                t0 += B;
                mb++;
            }
            A.tot_picks += (int64_t) nt * nu;
            auto & G = is_val ? A.G_va : A.G_tr;
            auto & Bm = is_val ? A.B_va : A.B_tr;
            if (is_val) { A.va_res_sq += chunk_res_sq; A.va_tok += nt; }
            else        { A.tr_tok += nt; }

            auto worker = [&](int tid) {
                const int i0 = (d_lat * tid) / n_threads;
                const int i1 = (d_lat * (tid + 1)) / n_threads;
                for (int i = i0; i < i1; ++i) {
                    double * gi = &G[(size_t) i * d_lat];
                    double * bi = &Bm[(size_t) i * d_lat];
                    for (int t = 0; t < nt; ++t) {
                        const double ui = (double) u_hma_buf[(size_t) t * d_lat + i];
                        if (ui == 0.0) continue;
                        const float * urow = &u_hma_buf[(size_t) t * d_lat];
                        const float * rrow = &r_buf[(size_t) t * d_lat];
                        for (int p = i; p < d_lat; ++p) gi[p] += ui * (double) urow[p];
                        for (int o = 0; o < d_lat; ++o) bi[o] += ui * (double) rrow[o];
                    }
                }
            };
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
            for (auto & th : ts) th.join();
        };
        w.route_capture = &rc;

        auto ts0 = std::chrono::steady_clock::now();
        std::vector<float> embed, logits, hidden;
        for (int s0 = 0; s0 < N; s0 += seq_window) {
            reset_cache_state(target, w, cache);
            const int s_end = std::min(N, s0 + seq_window);
            for (int p = s0; p < s_end; p += chunk) {
                const int n = std::min(chunk, s_end - p);
                embed.resize((size_t) n * (size_t) w.n_embd);
                if (!w.embedder.embed(ids.data() + p, n, embed.data())) return 1;
                if (!nemochonk_graph_forward_ex(target, expert, sched, w, cache, p - s0, n, embed.data(),
                                                false, false, false, logits, hidden)) return 1;
                cur_chunk++;
                if ((cur_chunk % 32) == 0 || cur_chunk == total_chunks) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
                    std::fprintf(stderr, "[hma_nemo] streamed chunk %d/%d (%d/%d tok, %.1f tok/s)\n",
                                 cur_chunk, total_chunks, std::min(N, p + n), N, std::min(N, p + n) / std::max(0.01, el));
                }
            }
        }
        w.route_capture = nullptr;
        double stream_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

        auto tsol0 = std::chrono::steady_clock::now();
        const std::vector<double> alpha_grid = {0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0};
        std::vector<HmaWeightOverlayEntry> entries;
        double sum_r2 = 0.0, sum_drop = 0.0;
        int updated_layers = 0;

        for (int il = 0; il < nl; ++il) {
            if (!is_moe[(size_t) il]) continue;
            LatAcc & A = accs[(size_t) il];
            for (int i = 0; i < d_lat; ++i) {
                for (int p = i + 1; p < d_lat; ++p) {
                    A.G_tr[(size_t) p * d_lat + i] = A.G_tr[(size_t) i * d_lat + p];
                    A.G_va[(size_t) p * d_lat + i] = A.G_va[(size_t) i * d_lat + p];
                }
            }
            double tr_trace = 0.0;
            for (int i = 0; i < d_lat; ++i) tr_trace += A.G_tr[(size_t) i * d_lat + i];
            const double sc = std::max(1e-12, tr_trace / (double) d_lat);
            const double drop_pct = 100.0 * (double) (A.drop_hot + A.drop_cold) / std::max<int64_t>(1, A.tot_picks);
            sum_drop += drop_pct;

            double best_mse = A.va_res_sq, best_alpha = -1.0;
            std::vector<double> best_M, Reg((size_t) d_lat * d_lat), L, X;
            if (A.va_res_sq > 1e-12 && A.tr_tok > 0) {
                for (double alpha : alpha_grid) {
                    if (alpha < min_alpha) continue;
                    Reg = A.G_tr;
                    const double lam = alpha * sc;
                    for (int i = 0; i < d_lat; ++i) Reg[(size_t) i * d_lat + i] += lam;
                    if (!cholesky_factor(Reg, L, d_lat)) continue;
                    cholesky_solve_multi(L, A.B_tr, X, d_lat, d_lat, n_threads);
                    const double mse = eval_val_mse(X, A.G_va, A.B_va, A.va_res_sq, d_lat, d_lat, n_threads);
                    if (mse < best_mse) { best_mse = mse; best_alpha = alpha; best_M = X; }
                }
            }
            const double r2 = (A.va_res_sq > 1e-12) ? (1.0 - best_mse / A.va_res_sq) : 0.0;
            if (r2 > 0.005 && !best_M.empty()) {
                // Fold (I + M^T) directly into blk.<il>.ffn_latent_up.weight [ne0=d_lat, ne1=n_embd]!
                // W_new[o, i] = W[o, i] + sum_j W[o, j] * M[i, j]
                ggml_tensor * W_t = w.layers[(size_t) il].ffn_latent_up;
                const ggml_type wt = W_t->type;
                const int n_out = (int) W_t->ne[1];
                const size_t nb = ggml_nbytes(W_t);
                std::vector<uint8_t> raw(nb);
                ggml_backend_tensor_get(W_t, raw.data(), 0, nb);
                std::vector<float> wf32((size_t) n_out * d_lat), wnew((size_t) n_out * d_lat);
                const auto * traits = ggml_get_type_traits(wt);
                if (wt == GGML_TYPE_F32) std::memcpy(wf32.data(), raw.data(), nb);
                else traits->to_float(raw.data(), wf32.data(), (int64_t) wf32.size());

                auto worker = [&](int tid) {
                    const int o0 = (n_out * tid) / n_threads;
                    const int o1 = (n_out * (tid + 1)) / n_threads;
                    for (int o = o0; o < o1; ++o) {
                        const float * wrow = &wf32[(size_t) o * d_lat];
                        float * orow = &wnew[(size_t) o * d_lat];
                        for (int i = 0; i < d_lat; ++i) {
                            double acc = (double) wrow[i];
                            const double * mi = &best_M[(size_t) i * d_lat];
                            for (int j = 0; j < d_lat; ++j) acc += (double) wrow[j] * mi[j];
                            orow[i] = (float) acc;
                        }
                    }
                };
                std::vector<std::thread> ts;
                for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
                for (auto & th : ts) th.join();

                std::vector<uint8_t> qout(nb);
                if (wt == GGML_TYPE_F32) std::memcpy(qout.data(), wnew.data(), nb);
                else {
                    size_t qsz = ggml_quantize_chunk(wt, wnew.data(), qout.data(), 0, n_out, d_lat, nullptr);
                    if (qsz != nb) { std::fprintf(stderr, "[hma_nemo] quant size mismatch\n"); return 1; }
                }
                entries.push_back({"blk." + std::to_string(il) + ".ffn_latent_up.weight", (int32_t) wt, std::move(qout)});
                updated_layers++;
                sum_r2 += r2;
            }
            if ((il % 7) == 0 || il == nl - 3) {
                std::fprintf(stderr, "[hma_nemo] L%02d: drop=%.1f%% picks alpha=%.4g R2_val=%.3f\n",
                             il, drop_pct, best_alpha, r2);
            }
        }
        double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsol0).count();
        const std::string ov_full = (fs::path(adapt_dir) / out_overlay).string();
        if (!hma_save_weights_overlay(ov_full, entries, &err)) {
            std::fprintf(stderr, "[hma_nemo] save overlay failed: %s\n", err.c_str());
            return 1;
        }
        if (update_manifest) {
            const std::string mpath = (fs::path(adapt_dir) / "hma_manifest.json").string();
            std::ifstream mf(mpath);
            nlohmann::json mj;
            mf >> mj;
            mj["weights_overlay"] = out_overlay;
            std::ofstream mfo(mpath);
            mfo << mj.dump(2) << "\n";
        }
        double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
        size_t ov_b = fs::file_size(ov_full);
        nlohmann::json rep = {
            {"arch", "nemochonk"}, {"tokens_used", N}, {"stream_s", stream_s}, {"solve_s", solve_s},
            {"total_s", tot_s}, {"updated_layers", updated_layers}, {"n_moe_layers", n_moe},
            {"mean_r2_val", sum_r2 / std::max(1, updated_layers)},
            {"mean_drop_pick_pct", sum_drop / std::max(1, n_moe)},
            {"overlay_file", out_overlay}, {"overlay_mb", (double) ov_b / (1024.0 * 1024.0)}
        };
        std::ofstream((fs::path(adapt_dir) / "adapt_stats.json").string()) << rep.dump(2) << "\n";
        std::fprintf(stderr, "[hma_nemo] ADAPT DONE in %.1fs (stream=%.1fs, solve=%.1fs) | updated=%d/%d MoE layers | mean_R2=%.3f | drop=%.1f%% | overlay=%.1f MiB\n",
                     tot_s, stream_s, solve_s, updated_layers, n_moe,
                     sum_r2 / std::max(1, updated_layers), sum_drop / std::max(1, n_moe), (double) ov_b / (1024.0 * 1024.0));
    }

    // ── MODE 3: Held-out Prose PPL / KL Evaluation ─────────────────────────────
    if (!eval_file.empty()) {
        std::string txt = read_text(eval_file);
        std::vector<int32_t> ids = tok.encode(txt);
        const int N = std::min((int) ids.size() - 1, n_tokens_target);
        std::vector<TopKRecord> ref_recs, save_recs;
        if (!cmp_ref.empty()) {
            std::ifstream rf(cmp_ref, std::ios::binary);
            int32_t nr = 0;
            rf.read(reinterpret_cast<char *>(&nr), sizeof(nr));
            if (nr != N) { std::fprintf(stderr, "[hma_nemo] ref count mismatch %d vs %d\n", nr, N); return 1; }
            ref_recs.resize((size_t) N);
            rf.read(reinterpret_cast<char *>(ref_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
        }
        if (!save_ref.empty()) save_recs.resize((size_t) N);

        double sum_nll = 0.0, sum_kl = 0.0, sum_t10 = 0.0;
        int t1_ok = 0, counted = 0;
        const int V = w.n_vocab;
        auto te0 = std::chrono::steady_clock::now();
        std::vector<float> embed, logits, hidden;

        for (int s0 = 0; s0 < N; s0 += seq_window) {
            reset_cache_state(target, w, cache);
            const int s_end = std::min(N, s0 + seq_window);
            for (int p = s0; p < s_end; p += batch) {
                const int n = std::min(batch, s_end - p);
                embed.resize((size_t) n * (size_t) w.n_embd);
                if (!w.embedder.embed(ids.data() + p, n, embed.data())) return 1;
                if (!nemochonk_graph_forward_ex(target, expert, sched, w, cache, p - s0, n, embed.data(),
                                                /*all_logits=*/true, false, /*verify=*/false, logits, hidden)) {
                    std::fprintf(stderr, "[hma_nemo] eval forward failed at p=%d\n", p);
                    return 1;
                }
                for (int r = 0; r < n; ++r) {
                    const float * row = logits.data() + (size_t) r * (size_t) V;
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
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        const double mnll = sum_nll / std::max(1, counted);
        const double ppl  = std::exp(mnll);
        const double top1 = cmp_ref.empty() ? 100.0 : (100.0 * t1_ok / std::max(1, counted));
        const double top10 = cmp_ref.empty() ? 10.0 : (sum_t10 / std::max(1, counted));
        const double kl = cmp_ref.empty() ? 0.0 : (sum_kl / std::max(1, counted));
        if (!save_ref.empty()) {
            std::ofstream sf(save_ref, std::ios::binary);
            int32_t nr = N;
            sf.write(reinterpret_cast<const char *>(&nr), sizeof(nr));
            sf.write(reinterpret_cast<const char *>(save_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
        }
        std::fprintf(stderr, "[hma_nemo] Prose PPL=%.4f (NLL=%.5f over %d tokens, batch=%d, %.1fs) | vs_ref: top1=%.2f%% top10=%.2f/10 kl=%.6f\n",
                     ppl, mnll, counted, batch, el, top1, top10, kl);
        if (!out_json.empty()) {
            nlohmann::json j = {{"ppl", ppl}, {"nll", mnll}, {"tokens", counted}, {"batch", batch},
                                {"elapsed_s", el}, {"top1_pct", top1}, {"top10_overlap", top10}, {"kl", kl}};
            std::ofstream(out_json) << j.dump(2) << "\n";
        }
    }

    ggml_backend_sched_free(sched);
    free_nemochonk_cache(cache, target);
    free_nemochonk_weights(w);
    ggml_backend_free(cpu);
    if (expert) ggml_backend_free(expert);
    ggml_backend_free(target);
    return 0;
}
