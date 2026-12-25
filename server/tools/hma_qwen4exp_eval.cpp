// HMA offline Prose routing profiler + held-out Prose Perplexity / KL evaluator for Qwen3.8-Flash-Next.
//
// Modes:
//   --profile-prose <text_file>  --tokens N --chunk 512 --out-csv <routes.csv> --out-stats <stats.json>
//   --eval-ppl      <text_file>  --tokens N --batch 4 [--save-ref <ref.bin> | --cmp-ref <ref.bin>] [--out-json <out.json>]
//
// Optional device / placement flags:
//   --target-gpu 0 --expert-gpu 1 --expert-placement <routes.csv> --budget-mb 8192

#include "qwen4exp_internal.h"
#include "qwen4exp_graph.h"
#include "qwen4exp_cache.h"
#include "qwen4exp_hot.h"
#include "common/moe_hybrid_routing_stats.h"
#include "server/tokenizer.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace luce::common;

namespace {

static constexpr int kRefTopK = 64;

struct TopKRecord {
    int32_t ids[kRefTopK];
    float   probs[kRefTopK];  // exact full-vocab softmax probabilities for top-k ids
    float   tail_mass;        // 1 - sum(probs)
};

static std::string read_text_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void compute_row_stats(const float * logits, int V, int32_t target_tok,
                              double & nll_out, TopKRecord & rec_out) {
    float mx = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        sum_exp += std::exp((double) logits[i] - (double) mx);
    }
    const double log_z = (double) mx + std::log(sum_exp);
    nll_out = log_z - (double) logits[target_tok];

    // Partial sort top-K indices
    std::vector<int32_t> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + kRefTopK, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    double top_sum = 0.0;
    for (int k = 0; k < kRefTopK; ++k) {
        rec_out.ids[k] = idx[(size_t) k];
        double p = std::exp((double) logits[idx[(size_t) k]] - log_z);
        rec_out.probs[k] = (float) p;
        top_sum += p;
    }
    rec_out.tail_mass = (float) std::max(0.0, 1.0 - top_sum);
}

static double row_kl_vs_ref(const float * logits, int V, const TopKRecord & ref,
                            bool & top1_agree, int & top10_overlap) {
    float mx = logits[0];
    int32_t argm = 0;
    for (int i = 1; i < V; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            argm = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) sum_exp += std::exp((double) logits[i] - (double) mx);
    const double log_z = (double) mx + std::log(sum_exp);

    top1_agree = (argm == ref.ids[0]);

    // Top-10 overlap
    std::vector<int32_t> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    top10_overlap = 0;
    for (int a = 0; a < 10; ++a) {
        for (int b = 0; b < 10; ++b) {
            if (idx[(size_t) a] == ref.ids[b]) {
                top10_overlap++;
                break;
            }
        }
    }

    // KL(P_ref || P_cur) over ref's top-K support + lumped tail bucket
    double kl = 0.0;
    double cur_top_sum = 0.0;
    for (int k = 0; k < kRefTopK; ++k) {
        const double p = (double) ref.probs[k];
        const double q = std::exp((double) logits[ref.ids[k]] - log_z);
        cur_top_sum += q;
        if (p > 1e-12) {
            kl += p * std::log(p / std::max(q, 1e-30));
        }
    }
    const double p_tail = (double) ref.tail_mass;
    const double q_tail = std::max(1e-30, 1.0 - cur_top_sum);
    if (p_tail > 1e-12) {
        kl += p_tail * std::log(p_tail / q_tail);
    }
    return std::max(0.0, kl);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage: %s <model_shard1.gguf> [--profile-prose FILE | --eval-ppl FILE]\n"
            "  [--tokens N] [--chunk 512] [--batch 4] [--target-gpu 0] [--expert-gpu 1]\n"
            "  [--expert-placement CSV] [--budget-mb 8192]\n"
            "  [--out-csv FILE] [--out-stats FILE] [--save-ref FILE] [--cmp-ref FILE] [--out-json FILE]\n",
            argv[0]);
        return 2;
    }

    const std::string model_path = argv[1];
    std::string profile_path, eval_path, out_csv, out_stats, save_ref, cmp_ref, out_json, placement_csv, hma_dir;
    int profile_tokens = 32768;
    int eval_tokens = 1024;
    int chunk = 512;
    int batch = 1;
    int target_gpu = 0;
    int expert_gpu = 1;
    uint64_t budget_mb = 8192;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--profile-prose") profile_path = next();
        else if (a == "--eval-ppl") eval_path = next();
        else if (a == "--tokens") { int v = std::atoi(next().c_str()); profile_tokens = v; eval_tokens = v; }
        else if (a == "--profile-tokens") profile_tokens = std::atoi(next().c_str());
        else if (a == "--eval-tokens") eval_tokens = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--batch") batch = std::atoi(next().c_str());
        else if (a == "--target-gpu") target_gpu = std::atoi(next().c_str());
        else if (a == "--expert-gpu") expert_gpu = std::atoi(next().c_str());
        else if (a == "--expert-placement") placement_csv = next();
        else if (a == "--hma-dir") hma_dir = next();
        else if (a == "--budget-mb") budget_mb = (uint64_t) std::stoull(next());
        else if (a == "--out-csv") out_csv = next();
        else if (a == "--out-stats") out_stats = next();
        else if (a == "--save-ref") save_ref = next();
        else if (a == "--cmp-ref") cmp_ref = next();
        else if (a == "--out-json") out_json = next();
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    // Load tokenizer from GGUF
    Tokenizer tok;
    if (!tok.load_from_gguf(model_path.c_str())) {
        std::fprintf(stderr, "[hma_eval] Failed to load tokenizer from %s\n", model_path.c_str());
        return 1;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(target_gpu);
    if (!backend) {
        std::fprintf(stderr, "[hma_eval] Failed to init target GPU %d\n", target_gpu);
        return 1;
    }
    ggml_backend_t exp_backend = (expert_gpu >= 0 && expert_gpu != target_gpu)
        ? ggml_backend_cuda_init(expert_gpu) : nullptr;

    Qwen4ExpWeights w;
    w.expert_backend = exp_backend;
    auto t0 = std::chrono::steady_clock::now();
    if (!load_qwen4exp_gguf(model_path, backend, w, /*mtp_override=*/"")) {
        std::fprintf(stderr, "[hma_eval] load_qwen4exp_gguf failed\n");
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[hma_eval] Loaded Qwen4Exp in %.2fs (layers=%d experts=%d used=%d vocab=%d split=%d)\n",
                 load_s, w.n_layer, w.n_expert, w.n_expert_used, w.n_vocab, (int) w.experts_offloaded());

    if (!hma_dir.empty() && w.experts_offloaded()) {
        w.hma = std::make_unique<Qwen4ExpHmaState>();
        if (!w.hma->init(backend, w, hma_dir)) {
            std::fprintf(stderr, "[hma_eval] Qwen4ExpHmaState::init failed\n");
            return 1;
        }
    }
    // Optional hot-expert placement (for comparing main + --expert-placement)
    if (!placement_csv.empty() && w.experts_offloaded()) {
        MoeHybridRoutingStats rstats;
        std::string err;
        if (!MoeHybridRoutingStats::load_csv(placement_csv.c_str(), rstats, &err)) {
            std::fprintf(stderr, "[hma_eval] Failed to load placement CSV %s: %s\n", placement_csv.c_str(), err.c_str());
            return 1;
        }
        w.hot = std::make_unique<Qwen4ExpHotSet>();
        if (!w.hot->init(backend, w, budget_mb << 20, &rstats)) {
            std::fprintf(stderr, "[hma_eval] load_qwen4exp_hot_experts failed\n");
            return 1;
        }
        std::fprintf(stderr, "[hma_eval] Loaded hot experts: slots=%d lanes=%d\n",
                     w.hot ? w.hot->slots : 0, w.hot ? w.hot->lanes : 0);
    }

    // ── Mode 1: Profile Prose routing statistics ──
    if (!profile_path.empty()) {
        std::string txt = read_text_file(profile_path);
        if (txt.empty()) { std::fprintf(stderr, "[hma_eval] Empty/missing file: %s\n", profile_path.c_str()); return 1; }
        std::vector<int32_t> ids = tok.encode(txt, /*match_control=*/false);
        if ((int) ids.size() > profile_tokens) ids.resize((size_t) profile_tokens);
        const int N = (int) ids.size();
        std::fprintf(stderr, "[hma_eval] Profiling %d Prose tokens in chunks of %d (seq_len=2048 resets)...\n", N, chunk);

        const int seq_window = 2048;
        Qwen4ExpCache cache;
        if (!create_qwen4exp_cache(backend, w, seq_window + 16, cache)) {
            std::fprintf(stderr, "[hma_eval] create_qwen4exp_cache failed\n");
            return 1;
        }

        MoeHybridRoutingStats stats;
        stats.init(w.n_layer, w.n_expert, w.n_expert_used);
        std::vector<double> mass((size_t) w.n_layer * (size_t) w.n_expert, 0.0);
        std::vector<uint64_t> weight_hist((size_t) w.n_layer * 20, 0); // 0.00..1.00 in 0.05 bins

        Qwen4ExpRouteCapture cap;
        cap.on_layer = [&](int il, const int32_t * sel, const float * wsel, int n_u, int n_t) {
            const size_t base = (size_t) il * (size_t) w.n_expert;
            stats.observe(il, sel, n_u * n_t);
            for (int i = 0; i < n_u * n_t; ++i) {
                int e = sel[i];
                float wt = wsel[i];
                if (e >= 0 && e < w.n_expert) {
                    mass[base + (size_t) e] += (double) wt;
                }
                int bin = std::min(19, std::max(0, (int) (wt * 20.0f)));
                weight_hist[(size_t) il * 20 + (size_t) bin]++;
            }
        };
        w.route_capture = &cap;

        auto tp0 = std::chrono::steady_clock::now();
        std::vector<float> logits;
        for (int s0 = 0; s0 < N; s0 += seq_window) {
            reset_qwen4exp_state(backend, cache);
            const int s_end = std::min(N, s0 + seq_window);
            for (int p = s0; p < s_end; p += chunk) {
                const int n = std::min(chunk, s_end - p);
                auto fr = qwen4exp_forward(backend, w, cache, ids.data() + p, n, p - s0, logits);
                if (!fr.ok) {
                    std::fprintf(stderr, "[hma_eval] forward failed at tok=%d\n", p);
                    return 1;
                }
            }
            if (((s0 / seq_window) + 1) % 4 == 0 || s_end == N) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                std::fprintf(stderr, "  profiled %d/%d tokens (%.1f tok/s)\n", s_end, N, s_end / std::max(el, 1e-6));
            }
        }
        w.route_capture = nullptr;
        double prof_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "[hma_eval] Done profiling %d tokens in %.2fs (%.1f tok/s)\n", N, prof_s, N / std::max(prof_s, 1e-6));

        if (!out_csv.empty()) {
            std::string err;
            if (!stats.save_csv(out_csv, &err)) {
                std::fprintf(stderr, "[hma_eval] save_csv failed: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "[hma_eval] Saved routes CSV -> %s\n", out_csv.c_str());
        }

        if (!out_stats.empty()) {
            std::ofstream jf(out_stats);
            jf << "{\n";
            jf << "  \"n_layer\": " << w.n_layer << ",\n";
            jf << "  \"n_expert\": " << w.n_expert << ",\n";
            jf << "  \"n_expert_used\": " << w.n_expert_used << ",\n";
            jf << "  \"tokens_profiled\": " << N << ",\n";
            jf << "  \"profile_time_s\": " << prof_s << ",\n";
            jf << "  \"layers\": [\n";
            const int ks[] = {16, 32, 48, 64, 96, 128, 160, 192, 256};
            for (int il = 0; il < w.n_layer; ++il) {
                const size_t base = (size_t) il * (size_t) w.n_expert;
                std::vector<int> ord((size_t) w.n_expert);
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return stats.count(il, a) > stats.count(il, b);
                });
                double tot_c = 0.0, tot_m = 0.0;
                for (int e = 0; e < w.n_expert; ++e) {
                    tot_c += (double) stats.count(il, e);
                    tot_m += mass[base + (size_t) e];
                }
                double ent = 0.0;
                for (int e = 0; e < w.n_expert; ++e) {
                    double p = (double) stats.count(il, e) / std::max(tot_c, 1.0);
                    if (p > 0.0) ent -= p * std::log(p);
                }
                double norm_ent = ent / std::log((double) w.n_expert);
                jf << "    {\"layer\": " << il << ", \"entropy_norm\": " << norm_ent << ", \"cov_picks\": {";
                for (size_t ki = 0; ki < sizeof(ks)/sizeof(ks[0]); ++ki) {
                    double s = 0.0;
                    for (int j = 0; j < std::min(ks[ki], w.n_expert); ++j) s += (double) stats.count(il, ord[(size_t) j]);
                    if (ki > 0) jf << ", ";
                    jf << "\"" << ks[ki] << "\": " << (s / std::max(tot_c, 1.0));
                }
                jf << "}, \"cov_mass\": {";
                for (size_t ki = 0; ki < sizeof(ks)/sizeof(ks[0]); ++ki) {
                    double s = 0.0;
                    for (int j = 0; j < std::min(ks[ki], w.n_expert); ++j) s += mass[base + (size_t) ord[(size_t) j]];
                    if (ki > 0) jf << ", ";
                    jf << "\"" << ks[ki] << "\": " << (s / std::max(tot_m, 1e-9));
                }
                jf << "}}" << (il + 1 < w.n_layer ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
            std::fprintf(stderr, "[hma_eval] Saved per-layer stats JSON -> %s\n", out_stats.c_str());
        }
        free_qwen4exp_cache(cache);
    }

    // ── Mode 2: Held-out Prose Perplexity + exact Top-64 KL vs reference ──
    if (!eval_path.empty()) {
        std::string txt = read_text_file(eval_path);
        if (txt.empty()) { std::fprintf(stderr, "[hma_eval] Empty/missing file: %s\n", eval_path.c_str()); return 1; }
        std::vector<int32_t> ids = tok.encode(txt, /*match_control=*/false);
        if ((int) ids.size() > eval_tokens + 1) ids.resize((size_t) eval_tokens + 1);
        const int N = (int) ids.size() - 1;  // number of next-token predictions
        if (N <= 0) { std::fprintf(stderr, "[hma_eval] Too few tokens\n"); return 1; }

        std::vector<TopKRecord> ref_recs;
        if (!cmp_ref.empty()) {
            std::ifstream rf(cmp_ref, std::ios::binary);
            if (!rf) { std::fprintf(stderr, "[hma_eval] Cannot open ref %s\n", cmp_ref.c_str()); return 1; }
            int32_t n_ref = 0;
            rf.read(reinterpret_cast<char *>(&n_ref), sizeof(n_ref));
            if (n_ref != N) {
                std::fprintf(stderr, "[hma_eval] Ref token count mismatch (%d vs %d)\n", n_ref, N);
                return 1;
            }
            ref_recs.resize((size_t) N);
            rf.read(reinterpret_cast<char *>(ref_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
        }
        std::vector<TopKRecord> save_recs;
        if (!save_ref.empty()) save_recs.resize((size_t) N);

        const int seq_window = 1024;
        Qwen4ExpCache cache;
        if (!create_qwen4exp_cache(backend, w, seq_window + 32, cache, /*mtp=*/true, std::max(batch - 1, 1))) {
            std::fprintf(stderr, "[hma_eval] create_qwen4exp_cache failed\n");
            return 1;
        }

        double sum_nll = 0.0;
        double sum_kl = 0.0;
        int top1_ok = 0;
        double sum_top10 = 0.0;
        int counted = 0;

        auto te0 = std::chrono::steady_clock::now();
        std::vector<float> logits;
        const int V = w.n_vocab;

        for (int s0 = 0; s0 < N; s0 += seq_window) {
            reset_qwen4exp_state(backend, cache);
            const int s_end = std::min(N, s0 + seq_window);
            int p = s0;
            while (p < s_end) {
                const int n = std::min(batch, s_end - p);
                const bool use_verify = (n >= 2);
                auto fr = qwen4exp_forward(backend, w, cache, ids.data() + p, n, p - s0, logits,
                                           nullptr, /*verify=*/use_verify);
                if (!fr.ok) {
                    std::fprintf(stderr, "[hma_eval] eval forward failed at p=%d\n", p);
                    return 1;
                }
                if (use_verify) {
                    if (!qwen4exp_verify_rollback(backend, w, cache, p - s0, n)) {
                        std::fprintf(stderr, "[hma_eval] verify rollback/commit failed at p=%d\n", p);
                        return 1;
                    }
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
                        top1_ok += (int) t1;
                        sum_top10 += (double) t10;
                    }
                    counted++;
                }
                p += n;
            }
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        const double mean_nll = sum_nll / std::max(1, counted);
        const double ppl = std::exp(mean_nll);
        const double mean_kl = !cmp_ref.empty() ? (sum_kl / std::max(1, counted)) : 0.0;
        const double top1_pct = !cmp_ref.empty() ? (100.0 * top1_ok / std::max(1, counted)) : 100.0;
        const double top10_avg = !cmp_ref.empty() ? (sum_top10 / std::max(1, counted)) : 10.0;

        if (!save_ref.empty()) {
            std::ofstream sf(save_ref, std::ios::binary);
            int32_t n32 = N;
            sf.write(reinterpret_cast<const char *>(&n32), sizeof(n32));
            sf.write(reinterpret_cast<const char *>(save_recs.data()), (std::streamsize) ((size_t) N * sizeof(TopKRecord)));
            std::fprintf(stderr, "[hma_eval] Saved reference top-%d logits -> %s\n", kRefTopK, save_ref.c_str());
        }

        std::printf("[hma_eval] Prose PPL=%.4f (NLL=%.5f over %d tokens, batch=%d, %.1fs) | vs_ref: top1=%.2f%% top10=%.2f/10 kl=%.6f\n",
                    ppl, mean_nll, counted, batch, el, top1_pct, top10_avg, mean_kl);
        if (!out_json.empty()) {
            std::ofstream jf(out_json);
            jf << "{\n"
               << "  \"tokens\": " << counted << ",\n"
               << "  \"batch\": " << batch << ",\n"
               << "  \"mean_nll\": " << mean_nll << ",\n"
               << "  \"perplexity\": " << ppl << ",\n"
               << "  \"elapsed_s\": " << el << ",\n"
               << "  \"vs_ref_top1_pct\": " << top1_pct << ",\n"
               << "  \"vs_ref_top10_overlap\": " << top10_avg << ",\n"
               << "  \"vs_ref_kl_top64\": " << mean_kl << "\n"
               << "}\n";
        }
        free_qwen4exp_cache(cache);
    }

    free_qwen4exp_weights(w);
    if (exp_backend) ggml_backend_free(exp_backend);
    ggml_backend_free(backend);
    return 0;
}
