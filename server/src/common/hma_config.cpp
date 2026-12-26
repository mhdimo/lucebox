#include "hma_config.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace luce::common {

bool HmaManifest::load_from_dir(const std::string & dir, HmaManifest & out, std::string * err) {
    namespace fs = std::filesystem;
    const fs::path manifest_path = fs::path(dir) / "hma_manifest.json";
    std::ifstream f(manifest_path);
    if (!f) {
        if (err) *err = "cannot open " + manifest_path.string();
        return false;
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception & e) {
        if (err) *err = std::string("JSON parse error: ") + e.what();
        return false;
    }

    out = HmaManifest{};
    out.version            = j.value("version", 1);
    out.arch               = j.value("arch", "");
    out.n_layer            = j.value("n_layer", 0);
    out.n_expert           = j.value("n_expert", 0);
    out.n_expert_used      = j.value("n_expert_used", 0);
    out.target_budget_mb   = j.value("target_budget_mb", (uint64_t) 0);
    out.disable_prefetch   = j.value("disable_prefetch", true);
    out.disable_ahead      = j.value("disable_ahead", true);
    out.surrogate_redirect = j.value("surrogate_redirect", true);
    out.prefix_safe_cap    = j.value("prefix_safe_cap", true);
    out.max_auto_chunk     = j.value("max_auto_chunk", 4096);
    out.renorm_beta        = j.value("renorm_beta", 0.0f);
    out.weights_overlay    = j.value("weights_overlay", "");

    if (out.n_layer <= 0 || out.n_expert <= 0 || out.n_expert_used <= 0) {
        if (err) *err = "invalid n_layer/n_expert/n_expert_used in manifest";
        return false;
    }
    if (!j.contains("layers") || !j["layers"].is_array() || (int) j["layers"].size() != out.n_layer) {
        if (err) *err = "layers array missing or length != n_layer";
        return false;
    }

    out.layers.resize((size_t) out.n_layer);
    for (int il = 0; il < out.n_layer; ++il) {
        const auto & lj = j["layers"][(size_t) il];
        HmaLayerManifest lm;
        lm.layer       = lj.value("layer", il);
        lm.theta_cold  = lj.value("theta_cold", 0.0f);
        lm.theta_hot   = lj.value("theta_hot",  0.0f);
        lm.cap_base    = lj.value("cap_base", 0);
        lm.cap_per_tok = lj.value("cap_per_tok", 0);
        if (lj.contains("hot_experts") && lj["hot_experts"].is_array()) {
            lm.hot_experts = lj["hot_experts"].get<std::vector<int32_t>>();
        }
        if (lj.contains("surrogate_slot") && lj["surrogate_slot"].is_array()) {
            lm.surrogate_slot = lj["surrogate_slot"].get<std::vector<int32_t>>();
        }
        if (lm.surrogate_slot.empty()) {
            lm.surrogate_slot.assign((size_t) out.n_expert, -1);
        } else if ((int) lm.surrogate_slot.size() != out.n_expert) {
            if (err) *err = "surrogate_slot length mismatch at layer " + std::to_string(il);
            return false;
        }
        out.layers[(size_t) il] = std::move(lm);
    }
    return true;
}

bool hma_save_weights_overlay(const std::string & path,
                              const std::vector<HmaWeightOverlayEntry> & entries,
                              std::string * err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path + " for write";
        return false;
    }
    const char magic[4] = {'H', 'M', 'A', 'W'};
    const uint32_t ver = 1;
    const uint32_t n = (uint32_t) entries.size();
    f.write(magic, 4);
    f.write(reinterpret_cast<const char *>(&ver), sizeof(ver));
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    for (const auto & e : entries) {
        const uint32_t nlen = (uint32_t) e.name.size();
        const int32_t gtype = e.ggml_type;
        const uint64_t nb = (uint64_t) e.data.size();
        f.write(reinterpret_cast<const char *>(&nlen), sizeof(nlen));
        f.write(e.name.data(), nlen);
        f.write(reinterpret_cast<const char *>(&gtype), sizeof(gtype));
        f.write(reinterpret_cast<const char *>(&nb), sizeof(nb));
        if (nb > 0) f.write(reinterpret_cast<const char *>(e.data.data()), (std::streamsize) nb);
    }
    if (!f) {
        if (err) *err = "write error on " + path;
        return false;
    }
    return true;
}

bool hma_apply_weights_overlay(const std::string & path,
                               const std::function<ggml_tensor *(const std::string &)> & resolver,
                               int * applied_count,
                               std::string * err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open overlay " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0, n = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char *>(&ver), sizeof(ver));
    f.read(reinterpret_cast<char *>(&n), sizeof(n));
    if (!f || std::memcmp(magic, "HMAW", 4) != 0 || ver != 1) {
        if (err) *err = "invalid HMAW header in " + path;
        return false;
    }
    int count = 0;
    std::vector<uint8_t> buf;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t nlen = 0;
        int32_t gtype = 0;
        uint64_t nb = 0;
        f.read(reinterpret_cast<char *>(&nlen), sizeof(nlen));
        std::string name(nlen, '\0');
        f.read(name.data(), nlen);
        f.read(reinterpret_cast<char *>(&gtype), sizeof(gtype));
        f.read(reinterpret_cast<char *>(&nb), sizeof(nb));
        if (!f) {
            if (err) *err = "truncated overlay entry " + std::to_string(i);
            return false;
        }
        buf.resize((size_t) nb);
        if (nb > 0) f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) nb);
        if (!f) {
            if (err) *err = "truncated overlay payload " + name;
            return false;
        }
        ggml_tensor * t = resolver(name);
        if (!t) {
            std::fprintf(stderr, "[hma] warning: overlay tensor '%s' not found in model, skipping\n", name.c_str());
            continue;
        }
        if ((int32_t) t->type != gtype || ggml_nbytes(t) != nb) {
            if (err) *err = "overlay shape/type mismatch for " + name +
                            " (expected type=" + std::to_string((int) t->type) +
                            " bytes=" + std::to_string(ggml_nbytes(t)) +
                            ", got type=" + std::to_string(gtype) +
                            " bytes=" + std::to_string(nb) + ")";
            return false;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, (size_t) nb);
        count++;
    }
    if (applied_count) *applied_count = count;
    return true;
}

}  // namespace luce::common
