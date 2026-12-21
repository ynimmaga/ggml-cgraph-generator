// Offline tool: dump llama.cpp's cgraph for a model to a declarative JSON artifact that
// OpenVINO can replay, so the OV side needs neither llama.cpp nor its own architecture builder.
//
// WHY THIS SHAPE
// OpenVINO's GGUF frontend already consumes a flat, topologically-ordered list of nodes in the
// GGML op vocabulary (GgufOp: op_type, name, input_names, shapes, strides, typed attributes).
// That structure is pointer-free, so it serialises directly. A ggml_cgraph is NOT -- it is
// ggml_tensor* with src[] and data pointers -- and ggml removed ggml_graph_export, so there is
// nothing off the shelf. This tool writes the GgufOp-shaped form.
//
// HOW IT HOOKS IN
// Entirely through llama.cpp's PUBLIC API: llama_context_params::cb_eval. The scheduler calls it
// once per node with ask=true before computing, handing over the tensor with full metadata (op,
// srcs, ne, nb, type, op_params). We record and return false, so no node is split out for
// isolated evaluation and the run stays fast. No llama.cpp patch, no custom ggml backend.
//
// SCOPE
// Captures TOPOLOGY, not weights -- weights stay in the .gguf and are resolved by name at load
// time. The artifact is therefore small. It is also SHAPE-STATIC: the graph is dumped for one
// concrete (n_tokens, n_kv), which is baked into every node's dimensions. That is the central
// trade of this approach versus OpenVINO's own builder.
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <algorithm>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "cgraph_capture.hpp"

using namespace cgraph;

namespace {

// GGUF metadata of the dumped model, for recipe parameters (llama.cpp's public API has no array getter).
class GgufMeta {
public:
    explicit GgufMeta(const std::string& path) {
        gguf_init_params p = {true, nullptr};
        m_g = gguf_init_from_file(path.c_str(), p);
    }
    ~GgufMeta() {
        if (m_g) gguf_free(m_g);
    }
    GgufMeta(const GgufMeta&) = delete;
    GgufMeta& operator=(const GgufMeta&) = delete;

    bool has(const std::string& key) const {
        return m_g && gguf_find_key(m_g, key.c_str()) >= 0;
    }
    bool get_i64(const std::string& key, int64_t& out) const {
        const int64_t k = m_g ? gguf_find_key(m_g, key.c_str()) : -1;
        if (k < 0) return false;
        switch (gguf_get_kv_type(m_g, k)) {
            case GGUF_TYPE_UINT8: out = gguf_get_val_u8(m_g, k); return true;
            case GGUF_TYPE_INT8: out = gguf_get_val_i8(m_g, k); return true;
            case GGUF_TYPE_UINT16: out = gguf_get_val_u16(m_g, k); return true;
            case GGUF_TYPE_INT16: out = gguf_get_val_i16(m_g, k); return true;
            case GGUF_TYPE_UINT32: out = gguf_get_val_u32(m_g, k); return true;
            case GGUF_TYPE_INT32: out = gguf_get_val_i32(m_g, k); return true;
            case GGUF_TYPE_UINT64: out = static_cast<int64_t>(gguf_get_val_u64(m_g, k)); return true;
            case GGUF_TYPE_INT64: out = gguf_get_val_i64(m_g, k); return true;
            default: return false;
        }
    }
    bool get_f64(const std::string& key, double& out) const {
        const int64_t k = m_g ? gguf_find_key(m_g, key.c_str()) : -1;
        if (k < 0) return false;
        switch (gguf_get_kv_type(m_g, k)) {
            case GGUF_TYPE_FLOAT32: out = gguf_get_val_f32(m_g, k); return true;
            case GGUF_TYPE_FLOAT64: out = gguf_get_val_f64(m_g, k); return true;
            default: {
                int64_t i = 0;
                if (!get_i64(key, i)) return false;
                out = static_cast<double>(i);
                return true;
            }
        }
    }
    bool get_u64_array(const std::string& key, std::vector<uint64_t>& out) const {
        const int64_t k = m_g ? gguf_find_key(m_g, key.c_str()) : -1;
        if (k < 0 || gguf_get_kv_type(m_g, k) != GGUF_TYPE_ARRAY) return false;
        const size_t n = gguf_get_arr_n(m_g, k);
        const void* d = gguf_get_arr_data(m_g, k);
        out.resize(n);
        for (size_t i = 0; i < n; i++) {
            switch (gguf_get_arr_type(m_g, k)) {
                case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t*>(d)[i]; break;
                case GGUF_TYPE_INT32: out[i] = static_cast<uint64_t>(static_cast<const int32_t*>(d)[i]); break;
                case GGUF_TYPE_UINT64: out[i] = static_cast<const uint64_t*>(d)[i]; break;
                case GGUF_TYPE_INT64: out[i] = static_cast<uint64_t>(static_cast<const int64_t*>(d)[i]); break;
                default: return false;
            }
        }
        return true;
    }

private:
    gguf_context* m_g = nullptr;
};

// Sliding-window attention: llama.cpp fills the full-window and sliding-window masks through
// two input tensors that share the ggml name "attn_inp_kq_mask" and (with swa_full=true) the
// same shape, so the topology alone cannot tell them apart. Read their FILLED values from the
// final decode instead: a STANDARD-window mask shows exactly min(position+1, window) visible
// cells per row, so the deepest row's trailing finite run is the window. The result gives each
// SWA mask leaf the window of its "causal_mask" input recipe; a mask that cannot be classified
// confidently gets window 0, and the recipe check then rejects it if it is not full causal.
std::map<std::string, int> classify_swa_masks(const Capture& cap, llama_model* model,
                                              const std::string& arch, int n_kv, bool filled) {
    std::map<std::string, int> out;  // leaf id -> window
    if (!filled) return out;         // position-0 dump: the window is not observable
    for (const auto& [t, vals] : cap.mask_values) {
        // rows are read with stride n_kv below; a mask of another width (n_kv not a multiple of
        // llama.cpp's 256 padding) is left unmarked and the recipe check reports it
        if (t->ne[0] != n_kv || t->ne[1] < 1) {
            continue;
        }
        const int64_t rows = t->ne[1];
        // The deepest row sits at position n_kv-1 (the fill decode runs n_kv-n_tokens BOS
        // tokens first); its trailing finite run is the window.
        const float* last = vals.data() + (rows - 1) * n_kv;
        int64_t window = 0;
        for (int64_t c = n_kv - 1; c >= 0 && std::isfinite(last[c]); c--) window++;
        if (window <= 0 || window >= n_kv) continue;  // full-causal in this dump
        // STANDARD-window consistency: row at position p shows exactly min(p+1, window)
        // visible cells ENDING AT p -- columns past p belong to later rows of this batch and
        // are -inf, so the run must be measured from p, not from the end of the row.
        // A chunked or symmetric window breaks the identity; leave such masks unmarked.
        bool standard = true;
        for (int64_t r = 0; r < rows && standard; r++) {
            const int64_t p = static_cast<int64_t>(n_kv) - rows + r;  // rows are consecutive
            const int64_t expected = std::min<int64_t>(p + 1, window);
            const float* row = vals.data() + r * n_kv;
            int64_t s = 0;
            for (int64_t c = p; c >= 0 && std::isfinite(row[c]); c--) s++;
            standard = s == expected;
        }
        if (!standard) {
            fprintf(stderr, "swa: mask '%s' is windowed but not a STANDARD window; left unmarked (rows",
                    ggml_get_name(t));
            for (int64_t r = 0; r < rows; r++) {
                const int64_t p = static_cast<int64_t>(n_kv) - rows + r;
                const float* row = vals.data() + r * n_kv;
                int64_t s = 0;
                for (int64_t c = p; c >= 0 && std::isfinite(row[c]); c--) s++;
                fprintf(stderr, " %lld:%lld", static_cast<long long>(p), static_cast<long long>(s));
            }
            fprintf(stderr, ")\n");
            continue;
        }
        // The window must agree with the GGUF's sliding window when the file records one.
        char buf[64] = {0};
        llama_model_meta_val_str(model, (arch + ".attention.sliding_window").c_str(), buf, sizeof(buf));
        if (buf[0] && atoi(buf) != static_cast<int>(window)) {
            fprintf(stderr,
                    "swa: mask '%s' window %lld disagrees with GGUF sliding_window %s; left unmarked\n",
                    ggml_get_name(t), static_cast<long long>(window), buf);
            continue;
        }
        const auto id = cap.ids.find(t);
        if (id != cap.ids.end()) out[id->second] = static_cast<int>(window);
    }
    return out;
}

// Keep only the token embedding lookup and the leaves it reads (DUMP_TOKEN_EMBD).
bool keep_token_embd(Capture& cap) {
    for (size_t i = 0; i < cap.nodes.size(); i++) {
        const Node& n = cap.nodes[i];
        auto w = n.inputs.empty() ? cap.weight_names.end() : cap.weight_names.find(n.inputs[0]);
        if (n.op != "GGML_OP_GET_ROWS" || w == cap.weight_names.end() || w->second != "token_embd.weight") {
            continue;
        }
        Node lookup = n;
        cap.nodes = {lookup};
        std::map<std::string, Capture::Leaf> leaves;
        std::map<std::string, std::string> weights, weight_names;
        for (const auto& id : lookup.inputs) {
            if (auto l = cap.leaves.find(id); l != cap.leaves.end()) leaves.insert(*l);
            if (auto t = cap.weights.find(id); t != cap.weights.end()) weights.insert(*t);
            if (auto g = cap.weight_names.find(id); g != cap.weight_names.end()) weight_names.insert(*g);
        }
        cap.leaves = std::move(leaves);
        cap.weights = std::move(weights);
        cap.weight_names = std::move(weight_names);
        return true;
    }
    return false;
}

// ---- input recipes -------------------------------------------------------------------------
// Each per-step graph input gets a recipe: what the runtime must write into it and with which
// parameters. An input is CLASSIFIED by how the graph uses it (ROPE[1] is positions, SET_ROWS[1] a
// cache slot index, ...) or by its llama.cpp name, then CHECKED: the recipe is evaluated for the
// captured batch and must reproduce, value for value, what llama.cpp itself filled in. A recipe
// that does not is a dump error, so an upstream change to an input's meaning stops the export
// instead of producing an artifact the runtime fills wrongly.

// The captured pass: n_tokens rows at sequence positions base_pos.. of sequence 0, after the
// fill decode put history[0 .. base_pos) into the cache.
struct DumpBatch {
    int n_tokens = 0;
    int base_pos = 0;
    std::vector<llama_token> history;  // tokens at positions 0 .. base_pos + n_tokens; empty for embeddings
    bool encoder = false;              // DUMP_EMBEDDINGS: bidirectional encoder graph
};

int64_t nelem(const Capture::Leaf& l) {
    return l.ne[0] * l.ne[1] * l.ne[2] * l.ne[3];
}

// The filled value as integers (i32 / i64) or floats (f32 / f16); empty for other types.
std::vector<int64_t> int_values(const Capture::Leaf& l) {
    std::vector<int64_t> v;
    if (l.type == "i32") {
        for (size_t i = 0; i + 4 <= l.value.size(); i += 4) {
            int32_t x;
            std::memcpy(&x, l.value.data() + i, 4);
            v.push_back(x);
        }
    } else if (l.type == "i64") {
        for (size_t i = 0; i + 8 <= l.value.size(); i += 8) {
            int64_t x;
            std::memcpy(&x, l.value.data() + i, 8);
            v.push_back(x);
        }
    }
    return v;
}

std::vector<float> float_values(const Capture::Leaf& l) {
    std::vector<float> v;
    if (l.type == "f32") {
        v.resize(l.value.size() / 4);
        std::memcpy(v.data(), l.value.data(), v.size() * 4);
    } else if (l.type == "f16") {
        for (size_t i = 0; i + 2 <= l.value.size(); i += 2) {
            ggml_fp16_t h;
            std::memcpy(&h, l.value.data() + i, 2);
            v.push_back(ggml_fp16_to_fp32(h));
        }
    }
    return v;
}

// Round through the input's storage type, so an expected mask value compares exactly.
float as_stored(float x, const std::string& type) {
    return type == "f16" ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)) : x;
}

std::string jnum(double x) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.9g", x);
    return buf;
}

std::string ju64_array(const std::vector<uint64_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        s += (i ? ", " : "") + std::to_string(v[i]);
    }
    return s + "]";
}

// llama.cpp's llama_relative_position_bucket(x, y, n_buckets, bidirectional = true).
int32_t t5_bucket(int32_t x, int32_t y, int32_t n_buckets, int64_t max_distance) {
    n_buckets >>= 1;
    const int64_t max_exact = n_buckets >> 1;
    int32_t rel = x - y;
    int32_t bucket = (rel > 0) * n_buckets;
    rel = std::abs(rel);
    if (rel < max_exact) return bucket + rel;  // before the log: log(0) is -inf, and casting it to int is UB
    int32_t large = static_cast<int32_t>(std::floor(
        max_exact + std::log(1.0 * rel / max_exact) * (n_buckets - max_exact) / std::log(1.0 * max_distance / max_exact)));
    large = std::min<int32_t>(large, n_buckets - 1);
    return bucket + large;
}

struct Use {
    std::string op;
    size_t src;        // which input of the consuming node
    const Node* node;  // the consumer
};

class RecipeClassifier {
public:
    RecipeClassifier(const Capture& cap, const GgufMeta& meta, const std::string& arch, const DumpBatch& batch,
                     const std::map<std::string, int>& mask_windows)
        : m_cap(cap), m_meta(meta), m_arch(arch), m_batch(batch), m_windows(mask_windows) {
        // VIEW / RESHAPE / PERMUTE / TRANSPOSE chains resolve to the leaf they read.
        for (const auto& [id, l] : cap.leaves) {
            m_root[id] = id;
        }
        for (const auto& n : cap.nodes) {
            const bool meta_op = n.op == "GGML_OP_VIEW" || n.op == "GGML_OP_RESHAPE" ||
                                 n.op == "GGML_OP_PERMUTE" || n.op == "GGML_OP_TRANSPOSE";
            if (!meta_op) continue;
            const std::string& src = !n.view_src.empty() ? n.view_src : (n.inputs.empty() ? "" : n.inputs[0]);
            if (auto it = m_root.find(src); it != m_root.end()) m_root[n.id] = it->second;
        }
        for (const auto& n : cap.nodes) {
            for (size_t i = 0; i < n.inputs.size(); i++) {
                if (auto it = m_root.find(n.inputs[i]); it != m_root.end()) {
                    m_uses[it->second].push_back({n.op, i, &n});
                }
            }
        }
    }

    // Recipes for every non-constant input leaf; false (with the reasons on stderr) when any input
    // cannot be classified or its recipe does not reproduce llama.cpp's value.
    bool run(std::map<std::string, InputRecipe>& out) {
        for (const auto& [id, l] : m_cap.leaves) {
            if (!l.is_input || !l.data.empty()) continue;
            InputRecipe r;
            std::string why;
            if (!classify(l, r, why)) {
                fail(l, why);
                continue;
            }
            if (!check(l, r, why)) {
                fail(l, "recipe '" + r.kind + "' does not reproduce llama.cpp's value: " + why);
                continue;
            }
            out[id] = r;
        }
        return m_ok;
    }

private:
    void fail(const Capture::Leaf& l, const std::string& why) {
        fprintf(stderr, "input recipe: leaf %s (name '%s', %s, ne [%lld, %lld, %lld, %lld]): %s\n", l.id.c_str(),
                l.name.c_str(), l.type.c_str(), (long long)l.ne[0], (long long)l.ne[1], (long long)l.ne[2],
                (long long)l.ne[3], why.c_str());
        m_ok = false;
    }

    const Use* used_as(const std::string& id, const char* op, size_t src) const {
        auto it = m_uses.find(id);
        if (it == m_uses.end()) return nullptr;
        for (const auto& u : it->second) {
            if (u.op == op && u.src == src) return &u;
        }
        return nullptr;
    }

    const Capture::Leaf* leaf_of(const std::string& node_id) const {
        auto r = m_root.find(node_id);
        if (r == m_root.end()) return nullptr;
        auto l = m_cap.leaves.find(r->second);
        return l == m_cap.leaves.end() ? nullptr : &l->second;
    }

    static float max_bias(const Node& n) {
        float f;
        std::memcpy(&f, &n.op_params[1], sizeof(f));  // FLASH_ATTN_EXT and SOFT_MAX: [scale, max_bias, ...]
        return f;
    }

    bool classify(const Capture::Leaf& l, InputRecipe& r, std::string& why) {
        const std::string& n = l.name;
        if (n == "attn_scale" || n == "inp_attn_scale") return attn_temp(r, why);
        if (n.rfind("inp_mixed", 0) == 0) {
            // llama.cpp's mixed token/embedding path, built into every graph but selected away for a
            // batch of only tokens; its indices just need to stay in range.
            r.kind = "zeros";
            return true;
        }
        if (n == "inp_embd" || n == "embd") {
            r.kind = "embeddings";
            r.params = "{\"hidden\": " + std::to_string(l.ne[0]) + "}";
            return true;
        }
        // llama.cpp 64a155d24 leaves the encoder's bucket input unnamed, so also match it by its use:
        // GET_ROWS rows of the relative-position bias table (enc.blk.N.attn_rel_b.weight).
        const Use* rel_b = used_as(l.id, "GGML_OP_GET_ROWS", 1);
        if (rel_b && (!m_cap.weights.count(rel_b->node->inputs[0]) ||
                      m_cap.weight_names.at(rel_b->node->inputs[0]).find("attn_rel_b") == std::string::npos)) {
            rel_b = nullptr;
        }
        if (n == "pos_bucket_enc" || rel_b) {
            int64_t buckets = 0;
            if (!m_meta.get_i64(m_arch + ".attention.relative_buckets_count", buckets) || buckets <= 0) {
                why = "T5 relative-position buckets, but the GGUF has no " + m_arch + ".attention.relative_buckets_count";
                return false;
            }
            r.kind = "t5_rel_pos_bucket";
            r.params = "{\"n_buckets\": " + std::to_string(buckets) + ", \"max_distance\": 128}";
            return true;
        }
        if (used_as(l.id, "GGML_OP_ROPE", 1)) {
            if (l.ne[0] % m_batch.n_tokens != 0) {
                why = "RoPE positions are not a whole number per token";
                return false;
            }
            r.kind = "positions";
            r.params = "{\"streams\": " + std::to_string(nelem(l) / m_batch.n_tokens) + "}";
            return true;
        }
        if (used_as(l.id, "GGML_OP_SET_ROWS", 1)) {
            r.kind = "kv_idx";
            return true;
        }
        const Use* mask = used_as(l.id, "GGML_OP_FLASH_ATTN_EXT", 3);
        if (!mask) mask = used_as(l.id, "GGML_OP_SOFT_MAX", 1);  // ggml_soft_max_ext, non-flash attention
        if (mask) return attn_mask(l, *mask, r, why);
        if (const Use* g = used_as(l.id, "GGML_OP_GET_ROWS", 1)) {
            const Capture::Leaf* table = leaf_of(g->node->inputs[0]);
            if (table && (table->name.rfind("cache_r_", 0) == 0 || table->name.rfind("cache_s_", 0) == 0)) {
                r.kind = "recurrent_state_copy";  // row of the sequence's recurrent state
                return true;
            }
            if (!m_cap.weights.count(g->node->inputs[0])) {
                r.kind = "out_ids";  // GET_ROWS over activations: the rows that produce outputs
                return true;
            }
            if (m_cap.weight_names.at(g->node->inputs[0]) == "position_embd.weight") {
                r.kind = "learned_positions";  // rows of a learned absolute-position table (BERT)
                return true;
            }
            int64_t ngram = 0;
            if (m_meta.get_i64(m_arch + ".ple.ngram_size", ngram) && ngram > 1 && nelem(l) != m_batch.n_tokens) {
                return ngram_ple(l, ngram, r, why);
            }
            if (m_batch.history.empty()) {
                // An embedding batch still builds the token lookup, but llama.cpp selects it away
                // (inp_mixed) and never fills its ids; they only have to stay in range.
                r.kind = "zeros";
                return true;
            }
            r.kind = "token_ids";  // GET_ROWS over an embedding table
            return true;
        }
        why = "no recipe matches this input (not consumed by ROPE, SET_ROWS, an attention mask or GET_ROWS, "
              "and its name is not a known llama.cpp input)";
        return false;
    }

    bool attn_temp(InputRecipe& r, std::string& why) {
        double scale = 0, offset = 0;
        int64_t floor = 0;
        if (m_arch == "llama4") {
            // llama.cpp hard-codes these for Llama-4 (src/models/llama4.cpp), they are not in the GGUF
            scale = 0.1, offset = 1.0, floor = 8192;
        } else {
            m_meta.get_f64(m_arch + ".attention.temperature_scale", scale);
            // Mistral-3 uses the YaRN original context; DeepSeek-2 the temperature length
            const std::string floor_key = m_arch == "mistral3" ? ".rope.scaling.original_context_length"
                                                               : ".attention.temperature_length";
            m_meta.get_i64(m_arch + floor_key, floor);
        }
        if (scale == 0 || floor <= 0) {
            why = "attention temperature input, but no scale/length is known for architecture '" + m_arch + "'";
            return false;
        }
        r.kind = "attn_temp_scale";
        r.params = "{\"scale\": " + jnum(scale) + ", \"offset\": " + jnum(offset) + ", \"floor\": " +
                   std::to_string(floor) + "}";
        m_temp = {scale, offset, floor};
        return true;
    }

    bool attn_mask(const Capture::Leaf& l, const Use& use, InputRecipe& r, std::string& why) {
        const bool alibi = max_bias(*use.node) > 0.0f;
        int64_t window = 0;
        if (m_batch.encoder) {
            // A local-attention layer's mask hides keys beyond the symmetric window; the full one hides none.
            const auto v = float_values(l);
            const bool windowed = std::any_of(v.begin(), v.end(), [](float x) { return !std::isfinite(x); });
            if (windowed && (!m_meta.get_i64(m_arch + ".attention.sliding_window", window) || window <= 0)) {
                why = "windowed encoder mask, but the GGUF has no " + m_arch + ".attention.sliding_window";
                return false;
            }
            r.kind = "bidir_mask";
        } else {
            if (auto w = m_windows.find(l.id); w != m_windows.end()) window = w->second;
            r.kind = "causal_mask";
        }
        r.params = "{\"window\": " + std::to_string(window) + ", \"alibi\": " + (alibi ? "true" : "false") + "}";
        m_mask[l.id] = {window, alibi};
        return true;
    }

    bool ngram_ple(const Capture::Leaf& l, int64_t ngram, InputRecipe& r, std::string& why) {
        Ple p;
        p.ngram = ngram;
        m_meta.get_i64(m_arch + ".ple.heads_per_ngram", p.per_gram);
        m_meta.get_i64(m_arch + ".ple.eos_token_id", p.eos);
        if (!m_meta.get_u64_array(m_arch + ".ple.layer_multipliers", p.multipliers) ||
            !m_meta.get_u64_array(m_arch + ".ple.head_offsets", p.offsets) ||
            !m_meta.get_u64_array(m_arch + ".ple.head_vocab_sizes", p.vocab)) {
            why = "the GGUF declares n-gram embeddings but not their hash tables";
            return false;
        }
        const int64_t n_heads = (ngram - 1) * p.per_gram;
        if (p.per_gram <= 0 || nelem(l) != n_heads * m_batch.n_tokens || p.multipliers.size() < static_cast<size_t>(ngram) ||
            p.offsets.size() < static_cast<size_t>(n_heads) || p.vocab.size() < static_cast<size_t>(n_heads)) {
            why = "n-gram embedding index input does not match the GGUF's n-gram tables";
            return false;
        }
        p.multipliers.resize(ngram);
        p.offsets.resize(n_heads);
        p.vocab.resize(n_heads);
        r.kind = "ngram_ple_hash";
        r.params = "{\"ngram\": " + std::to_string(ngram) + ", \"per_gram\": " + std::to_string(p.per_gram) +
                   ", \"eos\": " + std::to_string(p.eos) + ", \"multipliers\": " + ju64_array(p.multipliers) +
                   ", \"offsets\": " + ju64_array(p.offsets) + ", \"vocab\": " + ju64_array(p.vocab) + "}";
        m_ple = p;
        return true;
    }

    // The value the recipe gives for the captured batch must equal what llama.cpp filled in.
    bool check(const Capture::Leaf& l, const InputRecipe& r, std::string& why) {
        const int n = m_batch.n_tokens;
        const auto pos = [&](int64_t i) { return static_cast<int64_t>(m_batch.base_pos) + i; };
        auto expect_ints = [&](const std::vector<int64_t>& want) {
            const auto got = int_values(l);
            if (got.size() != want.size()) {
                why = "holds " + std::to_string(got.size()) + " integers, expected " + std::to_string(want.size());
                return false;
            }
            for (size_t i = 0; i < got.size(); i++) {
                if (got[i] != want[i]) {
                    why = "element " + std::to_string(i) + " is " + std::to_string(got[i]) + ", the recipe gives " +
                          std::to_string(want[i]);
                    return false;
                }
            }
            return true;
        };
        if (r.kind == "zeros" || r.kind == "embeddings") {
            return true;  // nothing to reproduce: zeros by construction, embeddings are the caller's data
        }
        if (r.kind == "token_ids") {
            if (m_batch.history.empty()) {
                why = "token ids in a graph dumped from embeddings";
                return false;
            }
            std::vector<int64_t> want(n);
            for (int i = 0; i < n; i++) want[i] = m_batch.history[pos(i)];
            return expect_ints(want);
        }
        if (r.kind == "positions") {
            const int64_t streams = nelem(l) / n;
            if (streams != 1 && streams != 4) {
                why = std::to_string(streams) + " position streams per token (1 or 4 supported)";
                return false;
            }
            // M-RoPE: section-major, a text token is [p, p, p, 0]
            std::vector<int64_t> want(nelem(l));
            for (int64_t s = 0; s < streams; s++) {
                for (int i = 0; i < n; i++) want[s * n + i] = (streams == 4 && s == 3) ? 0 : pos(i);
            }
            return expect_ints(want);
        }
        if (r.kind == "learned_positions") {
            std::vector<int64_t> want(n);
            for (int i = 0; i < n; i++) want[i] = pos(i);
            return expect_ints(want);
        }
        if (r.kind == "kv_idx") {
            const auto got = int_values(l);
            if (l.type != "i64" || static_cast<int64_t>(got.size()) != n) {
                why = "a cache slot index must be i64 with one entry per token";
                return false;
            }
            return true;  // the runtime chooses its own slots
        }
        if (r.kind == "out_ids") {
            // the last k rows produce outputs (k = 1, or every row with ALL_LOGITS / an encoder)
            const int64_t k = nelem(l);
            std::vector<int64_t> want(k);
            for (int64_t i = 0; i < k; i++) want[i] = n - k + i;
            return expect_ints(want);
        }
        if (r.kind == "recurrent_state_copy") {
            return expect_ints(std::vector<int64_t>(nelem(l), 0));  // sequence 0 owns state row 0
        }
        if (r.kind == "attn_temp_scale") {
            const auto got = float_values(l);
            if (static_cast<int64_t>(got.size()) != n) {
                why = "holds " + std::to_string(got.size()) + " values, expected one per token";
                return false;
            }
            bool exercised = false;
            for (int i = 0; i < n; i++) {
                const double steps = std::floor((pos(i) + m_temp.offset) / static_cast<double>(m_temp.floor));
                exercised = exercised || steps > 0;
                const float want = static_cast<float>(std::log(steps + 1.0) * m_temp.scale + 1.0);
                if (std::fabs(got[i] - want) > 1e-6f * std::max(1.0f, std::fabs(want))) {
                    why = "row " + std::to_string(i) + " is " + jnum(got[i]) + ", the recipe gives " + jnum(want);
                    return false;
                }
            }
            if (!exercised) {
                fprintf(stderr,
                        "input recipe: note: leaf %s attn_temp_scale is 1 for every captured position (< %lld); "
                        "its scale is unchecked (dump with n_kv > %lld to check it)\n",
                        l.id.c_str(), (long long)m_temp.floor, (long long)m_temp.floor);
            }
            return true;
        }
        if (r.kind == "causal_mask") {
            const auto [window, alibi] = m_mask.at(l.id);
            const auto got = float_values(l);
            const int64_t cells = l.ne[0];
            const int64_t used = pos(n);  // cells 0 .. used-1 hold positions 0 .. used-1 of sequence 0
            if (l.ne[1] < n || static_cast<int64_t>(got.size()) < cells * n) {
                why = "mask has fewer rows than tokens";
                return false;
            }
            for (int i = 0; i < n; i++) {
                const int64_t p = pos(i);
                for (int64_t c = 0; c < cells; c++) {
                    const bool visible = c <= p && c < used && (window <= 0 || p - c < window);
                    const float g = got[i * cells + c];
                    const float want = as_stored(alibi ? -static_cast<float>(p - c) : 0.0f, l.type);
                    if (visible ? g != want : (std::isfinite(g) || g > 0)) {
                        why = "row " + std::to_string(i) + " cell " + std::to_string(c) + " is " + jnum(g) +
                              ", the recipe gives " + (visible ? jnum(want) : std::string("-inf"));
                        return false;
                    }
                }
            }
            return true;
        }
        if (r.kind == "bidir_mask") {
            const auto [window, alibi] = m_mask.at(l.id);
            const auto got = float_values(l);
            const int64_t cols = l.ne[0];
            if (cols < n || l.ne[1] < n) {
                why = "mask is smaller than tokens x tokens";
                return false;
            }
            for (int q = 0; q < n; q++) {
                for (int k = 0; k < n; k++) {
                    const int64_t d = std::abs(pos(q) - pos(k));
                    const bool visible = window <= 0 || d <= window / 2;
                    const float g = got[q * cols + k];
                    const float want = as_stored(alibi ? -static_cast<float>(d) : 0.0f, l.type);
                    if (visible ? g != want : (std::isfinite(g) || g > 0)) {
                        why = "row " + std::to_string(q) + " column " + std::to_string(k) + " is " + jnum(g);
                        return false;
                    }
                }
            }
            return true;
        }
        if (r.kind == "t5_rel_pos_bucket") {
            int64_t buckets = 0;
            m_meta.get_i64(m_arch + ".attention.relative_buckets_count", buckets);
            std::vector<int64_t> want(static_cast<size_t>(n) * n);
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < n; i++) {
                    want[j * n + i] = t5_bucket(static_cast<int32_t>(pos(i)), static_cast<int32_t>(pos(j)),
                                                static_cast<int32_t>(buckets), 128);
                }
            }
            return expect_ints(want);
        }
        if (r.kind == "ngram_ple_hash") {
            // llama.cpp's llm_graph_input_ple::set_input: hash each token with its predecessors (an
            // EOS, or the start of the sequence, cuts the context) for each n-gram size and head
            const Ple& p = m_ple;
            const int64_t n_heads = (p.ngram - 1) * p.per_gram;
            std::vector<int64_t> want(static_cast<size_t>(n_heads) * n);
            for (int i = 0; i < n; i++) {
                const int64_t at = pos(i);
                std::vector<int64_t> ctx(p.ngram);
                ctx[0] = m_batch.history[at];
                bool cut = false;
                for (int64_t s = 1; s < p.ngram; s++) {
                    const int64_t t = (cut || at - s < 0) ? -1 : m_batch.history[at - s];
                    cut = cut || t < 0 || t == p.eos;
                    ctx[s] = cut ? p.eos : t;
                }
                for (int64_t g = 2; g <= p.ngram; g++) {
                    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.multipliers[0];
                    for (int64_t j = 1; j < g; j++) mixed ^= static_cast<uint64_t>(ctx[j]) * p.multipliers[j];
                    for (int64_t h = 0; h < p.per_gram; h++) {
                        const size_t hi = static_cast<size_t>((g - 2) * p.per_gram + h);
                        want[i * n_heads + hi] = static_cast<int32_t>(mixed % p.vocab[hi] + p.offsets[hi]);
                    }
                }
            }
            return expect_ints(want);
        }
        why = "no check for this kind";
        return false;
    }

    struct Ple {
        int64_t ngram = 0, per_gram = 0, eos = 0;
        std::vector<uint64_t> multipliers, offsets, vocab;
    };
    struct Temp {
        double scale = 0, offset = 0;
        int64_t floor = 0;
    };

    const Capture& m_cap;
    const GgufMeta& m_meta;
    const std::string m_arch;
    const DumpBatch& m_batch;
    const std::map<std::string, int>& m_windows;
    std::map<std::string, std::string> m_root;     // node or leaf id -> the leaf it reads through views
    std::map<std::string, std::vector<Use>> m_uses;  // leaf id -> its consumers
    std::map<std::string, std::pair<int64_t, bool>> m_mask;  // leaf id -> (window, alibi)
    Ple m_ple;
    Temp m_temp;
    bool m_ok = true;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: dump_cgraph <model.gguf> [out.json] [n_kv]\n");
        return 1;
    }
    const std::string path = argv[1];
    const std::string out = argc > 2 ? argv[2] : "cgraph.json";
    const int n_kv = argc > 3 ? atoi(argv[3]) : 256;
    // Encoder models (BERT-family embedding and reranking) build a different graph: non-causal
    // attention and a pooling head instead of an LM head. llama.cpp only emits that graph when
    // the context is created in embedding mode, so it has to be requested up front.
    const bool embd_mode = getenv("DUMP_EMBEDDINGS") != nullptr;
    // VLM decoders: a batch built with llama_batch_init(n, n_embd, ...) feeds embeddings
    // (llama_batch.embd) in place of token ids, so the graph gets an "inp_embd" input instead
    // of GET_ROWS(token_embd, inp_tokens). This is what the vision projector's output plugs
    // into; dumped separately because it is a structurally different graph, not a flag on the
    // normal one.
    const bool vlm_embd_input = getenv("DUMP_VLM_DECODER") != nullptr;
    // Batched-prefill probe: dump the plain token-id decoder for N tokens in one forward pass
    // instead of 1, so a caller can feed a whole prompt in one graph invocation rather than
    // stepping it. Every node's ne[]/nb[] is then baked in for exactly N, same as n_kv.
    const int n_tokens = getenv("N_TOKENS") ? atoi(getenv("N_TOKENS")) : 1;
    // N_CTX=<n>: the llama.cpp context size (cparams.n_ctx), when it must differ from the graph's KV
    // window n_kv. Context-dependent choices follow n_ctx -- e.g. LongRoPE's rope_factors_long/short
    // (llama_model::get_rope_factors) -- while the fill, the mask width and the JSON n_kv still
    // follow n_kv. A small decode window sharing the KV cache of a wider main graph must be dumped
    // with N_CTX = that main graph's n_kv, or it can bind a different RoPE factor table.
    int n_ctx = n_kv;
    if (const char* nc = getenv("N_CTX")) {
        char* end = nullptr;
        errno = 0;
        const long v = strtol(nc, &end, 10);
        if (end == nc || *end != '\0' || errno == ERANGE || v <= 0 || v > INT_MAX) {
            fprintf(stderr, "N_CTX='%s' is not a positive integer\n", nc);
            return 1;
        }
        n_ctx = static_cast<int>(v);
        if (n_ctx < n_kv || n_kv < n_tokens) {
            fprintf(stderr, "N_CTX=%d needs N_CTX >= n_kv (%d) >= N_TOKENS (%d)\n", n_ctx, n_kv, n_tokens);
            return 1;
        }
    }
    // NON_CAUSAL=1 (below): no input recipe describes a decoder mask that sees later rows of its own batch.
    if (getenv("NON_CAUSAL") && !embd_mode && n_tokens > 1) {
        fprintf(stderr, "NON_CAUSAL=1 with N_TOKENS > 1 is not supported: no input recipe kind describes a "
                        "non-causal decoder mask\n");
        return 1;
    }
    // Continuous-batching decode: llama_batch_get_one only requests logits for the LAST row,
    // so the dumped graph's lm_head only ever produces one row. ALL_LOGITS requests every row's
    // logits, so N independent sequences occupying the N rows can each sample their own next
    // token from one forward pass.
    const bool all_logits = getenv("ALL_LOGITS") != nullptr;
    // Token embedding lookup only: GET_ROWS(token_embd.weight, inp_tokens) for one token, cut out
    // of the decoder graph. A VLM runtime needs it as a model of its own (text embeddings) to
    // embed prompt tokens next to image features; dequantization stays in ggml, so it works for
    // any weight type.
    const bool token_embd_only = getenv("DUMP_TOKEN_EMBD") != nullptr;
    // Quantized KV cache: KV_TYPE=q8_0 / q4_0 / ... (any ggml type name; default f16). The cache
    // leaves are then recorded with that type, SET_ROWS quantizes on store and FLASH_ATTN_EXT
    // reads the quantized K/V -- nothing changes on the replay side.
    ggml_type kv_type = GGML_TYPE_F16;
    if (const char* kt = getenv("KV_TYPE")) {
        int i = 0;
        for (; i < GGML_TYPE_COUNT; i++) {
            const char* name = ggml_type_name(static_cast<ggml_type>(i));
            if (name && strcmp(name, kt) == 0) break;
        }
        if (i == GGML_TYPE_COUNT) {
            fprintf(stderr, "unknown KV_TYPE '%s' (expected a ggml type name, e.g. q8_0)\n", kt);
            return 1;
        }
        kv_type = static_cast<ggml_type>(i);
    }

    llama_backend_init();
    ggml_backend_load_all();

    Capture cap;
    // llama.cpp fills these rotation matrices once (quantized-KV-cache Hadamard rotation of Q/K/V);
    // they are constants of the model + cache type, not per-step inputs. So is inp_scale_rows, the
    // per-row embedding scale (e.g. Gemma's sqrt(n_embd)), for a batch of only tokens or only embeddings.
    cap.is_constant_input = [](const ggml_tensor* t) {
        const std::string n = ggml_get_name(t);
        return n == "inp_scale_rows" ||
               (n.rfind("attn_inp_", 0) == 0 && n.size() > 4 && n.compare(n.size() - 4, 4, "_rot") == 0);
    };

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;  // CPU: we want the topology, not performance
    // Pin the model to the CPU device: at N_TOKENS >= 16 the scheduler would otherwise
    // offload weight-bearing MUL_MATs to Vulkan (op_offload_min_batch_size = 32, and the MLP
    // matmul has ne[1] = 2*N_TOKENS) and insert repacked-weight copy leaves whose "%s#%s#%d"
    // names the capture misclassifies as .gguf weights. With only the CPU in the device list
    // the scheduler has no other backend to split to.
    static ggml_backend_dev_t cpu_devs[2] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    if (cpu_devs[0] == nullptr) {
        fprintf(stderr, "no CPU backend available\n");
        return 2;
    }
    mp.devices = cpu_devs;
    llama_model* model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path.c_str());
        return 2;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_kv;
    cp.n_ubatch = std::max<uint32_t>(cp.n_ubatch, n_tokens);
    // REF_OUT=<file>: also write llama.cpp's value of every node (see write_ref). Use NO_FILL=1 with it:
    // the captured decode is then the first token at position 0 of an empty cache, which a replay
    // can reproduce exactly.
    const char* ref_out = getenv("REF_OUT");
    const bool no_fill = getenv("NO_FILL") != nullptr;
    cp.cb_eval = ref_out ? eval_cb_values : eval_cb;
    cp.cb_eval_user_data = &cap;
    cp.op_offload = false;  // second layer of the CPU pin: never push CPU ops to a GPU
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // match the OV builder's topology
    // A quantized V cache requires flash attention, which is on for every decoder dump.
    cp.type_k = kv_type;
    cp.type_v = kv_type;
    if (embd_mode) {
        cp.embeddings = true;
        // DUMP_EMBEDDINGS=none dumps per-token hidden states (with ALL_LOGITS=1) for hosts that pool themselves,
        // e.g. OpenVINO GenAI's TextEmbeddingPipeline; any other value keeps the in-graph mean pooling.
        const char* pool = getenv("DUMP_EMBEDDINGS");
        cp.pooling_type = !strcmp(pool, "none") ? LLAMA_POOLING_TYPE_NONE : LLAMA_POOLING_TYPE_MEAN;
        // Encoders attend bidirectionally, so flash attention with a causal mask is wrong here.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    llama_context* ctx = llama_init_from_model(model, cp);
    // NON_CAUSAL=1: full bidirectional attention over the batch, as diffusion language models use.
    if (ctx && getenv("NON_CAUSAL")) {
        llama_set_causal_attn(ctx, false);
    }
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 3;
    }

    // One decode is enough: it builds and schedules the full graph, which is all cb_eval needs.
    const llama_vocab* vocab = llama_model_get_vocab(model);
    // Token VALUES don't change the topology, but they are what the input recipes are checked
    // against: distinct ids (not one id repeated) make a token-id or n-gram-hash input that holds
    // the wrong thing show up as a mismatch.
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    auto synth_token = [&](int64_t i) { return static_cast<llama_token>(1 + (i * 7919 + 101) % (n_vocab - 1)); };
    DumpBatch dump_batch;
    dump_batch.n_tokens = n_tokens;
    dump_batch.encoder = embd_mode;
    // llama.cpp sizes the attention window to the used KV cells (padded to 256), not the whole
    // cache: decoding into an empty cache would bake in a 256-slot window whatever n_kv is. Fill
    // the cells the captured batch does not occupy first, so the graph spans all n_kv of them.
    int32_t base_pos = 0;  // position of the captured batch's first row
    if (!embd_mode && !token_embd_only && !no_fill && n_kv > n_tokens) {
        static std::vector<llama_token> fill(n_kv - n_tokens);
        for (size_t i = 0; i < fill.size(); i++) fill[i] = synth_token(static_cast<int64_t>(i));
        dump_batch.history = fill;
        base_pos = static_cast<int32_t>(fill.size());
        if (llama_decode(ctx, llama_batch_get_one(fill.data(), static_cast<int32_t>(fill.size()))) != 0) {
            fprintf(stderr, "KV fill decode failed\n");
            return 4;
        }
        cap.reset();
    }
    // A VLM decoder graph needs SOME embedding values to shape n_embd correctly; the actual
    // values do not matter, we are capturing topology, not running inference. llama_batch_init
    // already allocates b.embd -- fill it in place, do not repoint it at another buffer, or
    // llama_batch_free() will free memory it never allocated (this crashed with "double free or
    // corruption" the first time, from freeing a std::vector's internal buffer via C free()).
    llama_batch b;
    if (vlm_embd_input) {
        const int n_embd = llama_model_n_embd(model);
        // N_TOKENS rows give batched-prefill buckets for the embedding-input decoder too; only
        // the last row produces logits, as in the token-id path.
        b = llama_batch_init(n_tokens, n_embd, 1);
        b.n_tokens = n_tokens;
        std::fill(b.embd, b.embd + static_cast<size_t>(n_tokens) * n_embd, 0.0f);
        for (int i = 0; i < n_tokens; i++) {
            b.pos[i] = base_pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i == n_tokens - 1;
        }
    } else if (all_logits && getenv("PROMPT_IDS")) {
        // PROMPT_IDS="1 2 3 ...": real token ids instead of BOS repeated (needs N_TOKENS to match)
        std::vector<llama_token> ids;
        { char* e = strdup(getenv("PROMPT_IDS")); for (char* p = strtok(e, " ,"); p; p = strtok(nullptr, " ,")) ids.push_back(atoi(p)); free(e); }
        if (static_cast<int>(ids.size()) != n_tokens) { fprintf(stderr, "PROMPT_IDS has %zu ids, N_TOKENS is %d\n", ids.size(), n_tokens); return 1; }
        b = llama_batch_init(n_tokens, 0, 1);
        b.n_tokens = n_tokens;
        for (int i = 0; i < n_tokens; i++) {
            b.token[i] = ids[i];
            b.pos[i] = base_pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
    } else if (all_logits) {
        // Manual batch: llama_batch_get_one only flags the last row for logits, so build one
        // by hand and set every row's flag.
        b = llama_batch_init(n_tokens, 0, 1);
        b.n_tokens = n_tokens;
        for (int i = 0; i < n_tokens; i++) {
            b.token[i] = synth_token(base_pos + i);
            b.pos[i] = base_pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
    } else {
        // llama_batch_get_one lays n_tokens sequential tokens into one sequence starting at
        // whatever position the context is currently at (base_pos, here).
        static std::vector<llama_token> toks(n_tokens);
        for (int i = 0; i < n_tokens; i++) toks[i] = synth_token(base_pos + i);
        b = llama_batch_get_one(toks.data(), n_tokens);
    }
    if (!vlm_embd_input) {
        for (int i = 0; i < n_tokens; i++) dump_batch.history.push_back(b.token[i]);
    } else {
        dump_batch.history.clear();  // an embedding batch has no token ids to check against
    }
    dump_batch.base_pos = base_pos;
    if (embd_mode) {
        // An encoder has no autoregressive step: llama_encode builds and runs the whole graph.
        if (llama_encode(ctx, b) != 0) {
            fprintf(stderr, "encode failed\n");
            return 4;
        }
    } else if (llama_decode(ctx, b) != 0) {
        fprintf(stderr, "decode failed\n");
        return 4;
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    // Belt and braces: the scheduler names cross-backend copies "%s#%s#%d"; the capture would
    // misclassify them as .gguf weight leaves. The CPU pin makes them impossible -- fail loudly
    // if one ever appears again instead of writing a broken artifact.
    for (const auto& [id, name] : cap.weight_names) {
        if (name.find('#') != std::string::npos) {
            fprintf(stderr,
                    "decorated weight leaf '%s' (id %s): a scheduler copy was misclassified as a "
                    "weight -- the dump was not CPU-pinned\n",
                    name.c_str(), id.c_str());
            return 7;
        }
    }

    if (token_embd_only && !keep_token_embd(cap)) {
        fprintf(stderr, "no GET_ROWS(token_embd.weight, ...) in the graph\n");
        return 5;
    }
    // The deepest row must sit at position n_kv-1 to observe the sliding window: after the fill
    // decode above, or when the batch itself spans the whole context (n_kv == n_tokens).
    const bool filled = !embd_mode && !token_embd_only && !no_fill && n_kv >= n_tokens;
    const auto mask_windows = classify_swa_masks(cap, model, arch_buf, n_kv, filled);
    std::map<std::string, InputRecipe> recipes;
    {
        GgufMeta meta(path);
        RecipeClassifier classifier(cap, meta, arch_buf, dump_batch, mask_windows);
        if (!classifier.run(recipes)) {
            fprintf(stderr,
                    "cannot write %s: some graph inputs have no input recipe that reproduces llama.cpp's values\n",
                    out.c_str());
            return 8;
        }
    }
    ProducerMeta producer;
    producer.project = "llama.cpp";
    producer.source = "llama.cpp cb_eval";
    producer.flags["kv_type"] = ggml_type_name(kv_type);
    if (no_fill) producer.flags["no_fill"] = "1";
    if (n_ctx != n_kv) producer.flags["n_ctx"] = std::to_string(n_ctx);
    if (getenv("NON_CAUSAL")) producer.flags["non_causal"] = "1";
    if (all_logits) producer.flags["all_logits"] = "1";
    if (vlm_embd_input) producer.flags["vlm_embd_input"] = "1";
    if (token_embd_only) producer.flags["token_embd_only"] = "1";
    if (embd_mode) {
        const char* pool = getenv("DUMP_EMBEDDINGS");
        producer.flags["embeddings"] = pool ? pool : "mean";
    }
    write_json(cap, out, path, arch_buf, n_tokens, n_kv, recipes, producer);
    if (ref_out) {
        write_ref(cap, ref_out);
        write_ref_inputs(std::string(ref_out) + ".inputs");
    }
    if (vlm_embd_input || all_logits) {
        llama_batch_free(b);
    }

    std::map<std::string, int> hist;
    for (const auto& n : cap.nodes) {
        hist[n.op]++;
    }
    printf("mode         : %s\n", embd_mode ? "encoder (embeddings)" :
                                  vlm_embd_input ? "decoder (embedding-input, for VLM)" : "decoder");
    printf("architecture : %s\n", arch_buf);
    if (n_ctx != n_kv) {
        printf("n_kv / n_ctx : %d / %d\n", n_kv, n_ctx);
    }
    printf("nodes        : %zu\n", cap.nodes.size());
    printf("weight leaves: %zu\n", cap.weights.size());
    size_t n_in = 0, n_cache = 0;
    for (const auto& kv : cap.leaves) {
        if (kv.second.is_input) n_in++;
        else if (kv.second.has_buffer && !cap.weights.count(kv.first)) n_cache++;
    }
    printf("graph inputs : %zu\n", n_in);
    printf("kv caches    : %zu (%s)\n", n_cache, ggml_type_name(kv_type));
    printf("total leaves : %zu\n", cap.leaves.size());
    printf("op types     : %zu\n", hist.size());
    for (const auto& h : hist) {
        printf("  %-28s %4d\n", h.first.c_str(), h.second);
    }
    for (const auto& [id, r] : recipes) {
        printf("input recipe : %-28s %s %s\n", id.c_str(), r.kind.c_str(), r.params.c_str());
    }
    printf("wrote %s\n", out.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
