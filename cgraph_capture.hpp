// Shared cgraph capture: turns a live ggml graph into the declarative "ov-cgraph-v2" artifact.
// Used by dump_cgraph (llama_context::cb_eval) and dump_vision (mtmd_context_params::cb_eval),
// both of which hand over each node once, with full metadata, before it is computed.
#pragma once

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

namespace cgraph {

struct Node {
    std::string op;                        // "GGML_OP_MUL_MAT" / "GGML_GLU_OP_SWIGLU"
    std::string id;                        // unique; ggml names are NOT (see Capture::intern)
    std::string name;                      // the raw ggml name, for readability only
    std::vector<std::string> inputs;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t nb[4] = {0, 0, 0, 0};
    std::string type;
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)] = {0};
    std::string view_src;
    size_t view_offs = 0;
    bool is_input = false;
    bool is_output = false;  // GGML_TENSOR_FLAG_OUTPUT: a named result besides the last node
    // Per-input shape/type, which the OV translators query and cannot re-derive once the
    // producing tensor is gone.
    std::vector<std::vector<int64_t>> input_ne;
    std::vector<std::string> input_type;
};

struct Capture {
    std::vector<Node> nodes;
    // A ggml graph identifies nodes by POINTER, not by name: llama.cpp calls cb() again after
    // each transform, so e.g. the mul_mat producing Qcur-0 and the rope consuming it are BOTH
    // named "Qcur-0". Keying on names silently drops nodes -- it cost us every ROPE node and
    // half the norms before this was caught. So intern pointers to unique ids and make
    // input references point at those.
    std::map<const ggml_tensor*, std::string> ids;
    std::map<std::string, std::string> weights;  // id -> ggml type
    std::map<std::string, std::string> weight_names;  // id -> gguf tensor name to resolve
    size_t counter = 0;
    // See eval_cb: a second IM2COL normally means a vision model started encoding another tile.
    // Graphs with more than one convolution in a single pass (e.g. whisper's two-conv audio
    // stem) must turn this off or the first convolution is discarded.
    bool reset_on_im2col = true;

    // Attention-mask VALUES, captured in eval_cb while the tensors are live. llama.cpp names
    // the full-window and sliding-window masks identically and gives them the same shape when
    // swa_full=true, so the artifact alone cannot tell them apart; dump_cgraph derives each
    // mask's window from these values. Keyed by tensor pointer because ggml's arena reuses the
    // freed fill-pass addresses for the final pass's tensors -- reading through saved pointers
    // after llama_decode would see a recycled slot, so values must be copied DURING the pass.
    std::map<const ggml_tensor*, std::vector<float>> mask_values;

    // Model init routinely runs its own graph passes before we get control back --
    // clip_init's flash-attention auto-probe (reserve_compute_meta) and, if requested, an
    // explicit warmup encode both drive the SAME cb_eval. Their tensors then get freed, and
    // ggml's arena allocator hands the same addresses to the NEXT (real) pass, which corrupts
    // a pointer-keyed identity map: a later node can appear to reference itself, or two
    // distinct tensors can collide onto one id. Call this right before the pass you actually
    // want to capture, discarding anything seen so far.
    void reset() {
        nodes.clear();
        ids.clear();
        weights.clear();
        weight_names.clear();
        leaves.clear();
        mask_values.clear();
        counter = 0;
    }

    // Leaves are NOT nodes, so cb_eval never hands them over -- they surface only as src[] of
    // something else. Without recording them the artifact has dangling references: the KV
    // caches and the real graph inputs (tokens, positions, mask, kv index) would be named but
    // never described, and ggml's auto-named ones ("leaf_5") would be indistinguishable.
    struct Leaf {
        std::string id, name, type;
        int64_t ne[4] = {1, 1, 1, 1};
        size_t nb[4] = {0, 0, 0, 0};
        bool is_input = false;   // GGML_TENSOR_FLAG_INPUT: caller writes it each step
        bool has_buffer = false; // preallocated by llama.cpp: a weight or a KV cache
        // Value of a constant input (see is_constant_input), written into the artifact so the
        // runtime does not need the producer's code to recreate it.
        std::vector<uint8_t> data;
        // Value the producer filled into a per-step input for the captured pass. Not written to
        // the artifact; the dumper checks each input recipe against it (see dump_cgraph).
        std::vector<uint8_t> value;
    };
    // Some graph inputs are not per-step data but constants the producer fills once -- e.g.
    // llama.cpp's Hadamard rotation matrices (attn_inp_k_rot / attn_inp_v_rot) used with a
    // quantized KV cache. A dumper that knows its producer marks those here; their values are
    // captured (inputs are already filled when cb_eval fires) and embedded in the artifact.
    std::function<bool(const ggml_tensor*)> is_constant_input;
    std::map<std::string, Leaf> leaves;

    void record_leaf(const ggml_tensor* t, const std::string& id) {
        if (leaves.count(id)) {
            return;
        }
        Leaf l;
        l.id = id;
        l.name = ggml_get_name(t);
        l.type = ggml_type_name(t->type);
        for (int i = 0; i < 4; i++) {
            l.ne[i] = t->ne[i];
            l.nb[i] = t->nb[i];
        }
        l.is_input = (t->flags & GGML_TENSOR_FLAG_INPUT) != 0;
        l.has_buffer = t->buffer != nullptr;
        // PrismML's Hadamard rotation matrices and sign vectors are generated at model load, not read
        // from the .gguf: carry their values in the artifact.
        const bool generated = t->buffer && !l.is_input && l.name.rfind("prism.hadamard", 0) == 0;
        if (generated || (l.is_input && t->buffer && is_constant_input && is_constant_input(t))) {
            l.data.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, l.data.data(), 0, l.data.size());
        } else if (l.is_input && t->buffer) {
            // Inputs are filled before the scheduler hands over the first node that reads them.
            l.value.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, l.value.data(), 0, l.value.size());
        }
        leaves.emplace(id, std::move(l));
    }

    const std::string& intern(const ggml_tensor* t) {
        auto it = ids.find(t);
        if (it != ids.end()) {
            return it->second;
        }
        std::string nm = ggml_get_name(t);
        // Keep the ggml name in the id where it helps a human read the artifact, but always
        // suffix it so uniqueness never depends on llama.cpp's naming.
        for (char& c : nm) {
            if (c == ' ' || c == '(' || c == ')') c = '_';
        }
        return ids.emplace(t, "n" + std::to_string(counter++) + (nm.empty() ? "" : "_" + nm))
            .first->second;
    }
};

// The GGUF frontend spells ops "GGML_OP_<NAME>"; ggml_op_name gives "<NAME>". GLU is a family:
// the concrete function lives in op_params[0], and the frontend names those "GGML_GLU_OP_<NAME>".
inline std::string op_string(const ggml_tensor* t) {
    if (t->op == GGML_OP_GLU) {
        return std::string("GGML_GLU_OP_") + ggml_glu_op_name(static_cast<ggml_glu_op>(t->op_params[0]));
    }
    if (t->op == GGML_OP_UNARY) {
        return std::string("GGML_UNARY_OP_") + ggml_unary_op_name(static_cast<ggml_unary_op>(t->op_params[0]));
    }
    // ggml_view_tensor() makes a view WITHOUT setting op (it stays GGML_OP_NONE); only view_src
    // marks it. It is metadata-only exactly like GGML_OP_VIEW, so record it as one.
    if (t->op == GGML_OP_NONE && t->view_src) {
        return "GGML_OP_VIEW";
    }
    return std::string("GGML_OP_") + ggml_op_name(t->op);
}

inline bool eval_cb(ggml_tensor* t, bool ask, void* user_data) {
    auto* cap = static_cast<Capture*>(user_data);
    if (!ask) {
        return true;  // we never request isolated evaluation, so this branch is unused
    }
    // IM2COL is always the first compute op of an image encode (the patch embedding
    // convolution). Vision models tile one image into several sub-images and re-run the SAME
    // graph shape per tile, freeing and rebuilding the scratch ggml_context each time -- so
    // pointers from an earlier tile get reused by the next one, corrupting a pointer-keyed
    // identity map (a later node can appear to reference itself). Seeing IM2COL again after we
    // already have nodes means a new pass started; keep only the most recent one.
    if (t->op == GGML_OP_IM2COL && cap->reset_on_im2col && !cap->nodes.empty()) {
        cap->reset();
    }
    // The scheduler can revisit a node across splits; intern() makes the first sighting win.
    if (cap->ids.count(t)) {
        return false;
    }
    // Copy the attention-mask VALUES while the tensor is live (see mask_values): llama.cpp
    // fills them before compute, and after llama_decode the arena may have recycled the
    // address. The last sighting per tensor is the final pass, which is what classification
    // wants.
    if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[3] && t->src[3]->op == GGML_OP_NONE &&
        !t->src[3]->view_src && (t->src[3]->flags & GGML_TENSOR_FLAG_INPUT) && t->src[3]->buffer) {
        const ggml_tensor* m = t->src[3];
        if (m->type == GGML_TYPE_F32 || m->type == GGML_TYPE_F16) {
            std::vector<float> vals(static_cast<size_t>(m->ne[0]) * m->ne[1]);
            if (m->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(m, vals.data(), 0, vals.size() * sizeof(float));
            } else {
                std::vector<ggml_fp16_t> h(vals.size());
                ggml_backend_tensor_get(m, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
                for (size_t i = 0; i < vals.size(); i++) vals[i] = ggml_fp16_to_fp32(h[i]);
            }
            cap->mask_values[m] = std::move(vals);
        }
    }
    Node n;
    n.id = cap->intern(t);
    n.op = op_string(t);
    n.name = ggml_get_name(t);
    n.type = ggml_type_name(t->type);
    for (int i = 0; i < 4; i++) {
        n.ne[i] = t->ne[i];
        n.nb[i] = t->nb[i];
    }
    std::memcpy(n.op_params, t->op_params, sizeof(n.op_params));
    n.is_input = (t->flags & GGML_TENSOR_FLAG_INPUT) != 0;
    n.is_output = (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    if (t->view_src) {
        const bool vs_new = !cap->ids.count(t->view_src);
        n.view_src = cap->intern(t->view_src);
        n.view_offs = t->view_offs;
        if (vs_new && t->view_src->op == GGML_OP_NONE) {
            const ggml_tensor* vs = t->view_src;
            cap->record_leaf(vs, n.view_src);  // e.g. cache_k_l0 behind its view
            // A weight can be reached only through a view (whisper slices its positional
            // embedding this way). A view_src is usually a KV cache, so only its buffer's usage
            // can tell them apart -- model loaders tag weight buffers WEIGHTS, caches are not.
            if (vs->buffer && !(vs->flags & GGML_TENSOR_FLAG_INPUT) &&
                ggml_backend_buffer_get_usage(vs->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                cap->weights[n.view_src] = ggml_type_name(vs->type);
                cap->weight_names[n.view_src] = ggml_get_name(vs);
            }
        }
    }
    for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++) {
        ggml_tensor* s = t->src[i];
        // An op-less view (see op_string) is never handed to cb_eval on its own, and it is not a
        // leaf either -- treating it as one would turn e.g. whisper's view of the conv output into
        // an empty graph input. Capture it as a node, ahead of this one.
        if (!cap->ids.count(s) && s->op == GGML_OP_NONE && s->view_src) {
            eval_cb(s, true, user_data);
        }
        const bool is_leaf = !cap->ids.count(s) && s->op == GGML_OP_NONE;
        const std::string sid = cap->intern(s);
        n.inputs.emplace_back(sid);
        n.input_ne.push_back({s->ne[0], s->ne[1], s->ne[2], s->ne[3]});
        n.input_type.emplace_back(ggml_type_name(s->type));
        // A source with no producing op and a backing buffer is a weight leaf; the loader
        // resolves it from the .gguf by its ORIGINAL ggml name, so record that mapping.
        if (is_leaf) {
            cap->record_leaf(s, sid);
            // A leaf with a buffer, no op and no INPUT flag is either a .gguf weight or a KV
            // cache. Weights are resolvable by name in the file; caches are not, so the
            // distinction is left to the loader, which has the file open.
            if (s->buffer && !(s->flags & GGML_TENSOR_FLAG_INPUT) && strncmp(ggml_get_name(s), "prism.hadamard", 14) != 0) {
                cap->weights[sid] = ggml_type_name(s->type);
                cap->weight_names[sid] = ggml_get_name(s);
            }
        }
    }
    cap->nodes.push_back(std::move(n));
    return false;  // do not ask the scheduler to break this node out
}

// ---- reference values (REF_OUT) ------------------------------------------------------------
// Besides the topology, record the value every node had when llama.cpp computed it, so a replay
// can be checked node by node and the first divergence points at the faulty op. Only contiguous
// f32/f16 nodes are kept; the scheduler is asked to break each node out so its result can be read.
inline std::map<std::string, std::vector<float>> g_ref_values;  // node id -> values

// The graph's input tensors as llama.cpp set them for this pass, so a replay can feed the identical
// values whatever the architecture's inputs are (tokens, positions, masks, pooling matrices, ...).
struct RefInput {
    int32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    std::vector<uint8_t> data;
};
// Kept in capture order, deduped by TENSOR: the full and sliding-window masks share the ggml
// name "attn_inp_kq_mask", so a name key would silently keep only one of them.
inline std::vector<std::pair<std::string, RefInput>> g_ref_inputs;
inline std::set<const ggml_tensor*> g_ref_inputs_seen;

inline bool eval_cb_values(ggml_tensor* t, bool ask, void* user_data) {
    auto* cap = static_cast<Capture*>(user_data);
    if (ask) {
        for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++) {
            const ggml_tensor* s = t->src[i];
            if ((s->flags & GGML_TENSOR_FLAG_INPUT) && s->buffer && g_ref_inputs_seen.insert(s).second) {
                RefInput in;
                in.type = static_cast<int32_t>(s->type);
                for (int d = 0; d < 4; d++) in.ne[d] = s->ne[d];
                in.data.resize(ggml_nbytes(s));
                ggml_backend_tensor_get(s, in.data.data(), 0, in.data.size());
                g_ref_inputs.emplace_back(ggml_get_name(s), std::move(in));
            }
        }
        eval_cb(t, true, user_data);
        return true;
    }
    auto it = cap->ids.find(t);
    if (it == cap->ids.end() || !ggml_is_contiguous(t) ||
        (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_I32)) {
        return true;
    }
    const size_t n = ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_I32) {  // integer tensors (expert ids, ...) are kept as exact floats
        std::vector<int32_t> iv(n);
        ggml_backend_tensor_get(t, iv.data(), 0, n * sizeof(int32_t));
        for (size_t i = 0; i < n; i++) v[i] = static_cast<float>(iv[i]);
    } else {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n; i++) v[i] = ggml_fp16_to_fp32(h[i]);
    }
    g_ref_values[it->second] = std::move(v);
    return true;
}

// Per node, in artifact order: u32 name length, name, i64 ne[4], u64 count (0 = no values), floats.
inline void write_ref(const Capture& cap, const std::string& path) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    size_t kept = 0;
    for (const auto& n : cap.nodes) {
        const uint32_t len = static_cast<uint32_t>(n.name.size());
        fwrite(&len, sizeof(len), 1, f);
        fwrite(n.name.data(), 1, len, f);
        fwrite(n.ne, sizeof(int64_t), 4, f);
        auto it = g_ref_values.find(n.id);
        const uint64_t count = it == g_ref_values.end() ? 0 : it->second.size();
        fwrite(&count, sizeof(count), 1, f);
        if (count) {
            fwrite(it->second.data(), sizeof(float), count, f);
            kept++;
        }
    }
    fclose(f);
    printf("reference values: %zu of %zu nodes -> %s\n", kept, cap.nodes.size(), path.c_str());
}

// Per input: u32 name length, name, i32 type, i64 ne[4], u64 byte count, bytes.
inline void write_ref_inputs(const std::string& path) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    for (const auto& [name, in] : g_ref_inputs) {
        const uint32_t len = static_cast<uint32_t>(name.size());
        const uint64_t n = in.data.size();
        fwrite(&len, sizeof(len), 1, f);
        fwrite(name.data(), 1, len, f);
        fwrite(&in.type, sizeof(in.type), 1, f);
        fwrite(in.ne, sizeof(int64_t), 4, f);
        fwrite(&n, sizeof(n), 1, f);
        fwrite(in.data.data(), 1, n, f);
    }
    fclose(f);
    printf("reference inputs: %zu -> %s\n", g_ref_inputs.size(), path.c_str());
}

inline void base64(FILE* f, const std::vector<uint8_t>& d) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < d.size(); i += 3) {
        const uint32_t v = (uint32_t(d[i]) << 16) | (i + 1 < d.size() ? uint32_t(d[i + 1]) << 8 : 0) |
                           (i + 2 < d.size() ? uint32_t(d[i + 2]) : 0);
        fputc(tbl[(v >> 18) & 63], f);
        fputc(tbl[(v >> 12) & 63], f);
        fputc(i + 1 < d.size() ? tbl[(v >> 6) & 63] : '=', f);
        fputc(i + 2 < d.size() ? tbl[v & 63] : '=', f);
    }
}

inline void json_escape(FILE* f, const std::string& s) {
    for (char c : s) {
        if (c == '"' || c == '\\') {
            fprintf(f, "\\%c", c);
        } else {
            fputc(c, f);
        }
    }
}

struct ProducerMeta {
    std::string project = "unknown";
    std::string source = "llama.cpp cb_eval";
    std::string commit =
#ifdef OV_CGRAPH_PRODUCER_COMMIT
        OV_CGRAPH_PRODUCER_COMMIT;
#else
        "unknown";
#endif
    std::string ggml_version =
#ifdef OV_CGRAPH_GGML_VERSION
        OV_CGRAPH_GGML_VERSION;
#else
        "unknown";
#endif
    std::string generator_commit =
#ifdef OV_CGRAPH_GENERATOR_COMMIT
        OV_CGRAPH_GENERATOR_COMMIT;
#else
        "unknown";
#endif
    std::map<std::string, std::string> flags;
};

// How the runtime must fill one per-step graph input: a kind the runtime implements, plus the
// kind's parameters as a JSON object (written verbatim). Every non-constant input leaf of an
// artifact has exactly one; the loader rejects an artifact with an input it cannot fill.
struct InputRecipe {
    std::string kind;
    std::string params = "{}";
};

// Recipes for a dumper whose producer names each per-step input itself (whisper.cpp through
// dump_whisper, the mtmd vision tower, stable-diffusion.cpp's DiT): `by_name` maps an input's ggml
// name to its recipe. Returns false, naming the input on stderr, when the graph has a per-step
// input the table does not cover.
inline bool recipes_by_name(const Capture& cap, const std::map<std::string, InputRecipe>& by_name,
                            std::map<std::string, InputRecipe>& out) {
    bool ok = true;
    for (const auto& [id, l] : cap.leaves) {
        if (!l.is_input || !l.data.empty()) continue;
        const auto r = by_name.find(l.name);
        if (r == by_name.end()) {
            fprintf(stderr, "input recipe: leaf %s (name '%s', %s): no recipe for this input\n", id.c_str(),
                    l.name.c_str(), l.type.c_str());
            ok = false;
            continue;
        }
        out[id] = r->second;
    }
    return ok;
}

inline void write_json(const Capture& cap, const std::string& path, const std::string& model,
                const std::string& arch, int n_tokens, int n_kv,
                const std::map<std::string, InputRecipe>& recipes,
                const ProducerMeta& producer = {}) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    fprintf(f, "{\n  \"format\": \"ov-cgraph-v2\",\n");
    fprintf(f, "  \"producer\": {\n");
    fprintf(f, "    \"project\": \"");
    json_escape(f, producer.project);
    fprintf(f, "\",\n    \"commit\": \"");
    json_escape(f, producer.commit);
    fprintf(f, "\",\n    \"ggml_version\": \"");
    json_escape(f, producer.ggml_version);
    fprintf(f, "\",\n    \"generator_commit\": \"");
    json_escape(f, producer.generator_commit);
    fprintf(f, "\"");
    if (!producer.flags.empty()) {
        fprintf(f, ",\n    \"flags\": {");
        bool first_flag = true;
        for (const auto& [k, v] : producer.flags) {
            fprintf(f, "%s\"", first_flag ? "" : ", ");
            json_escape(f, k);
            fprintf(f, "\": \"");
            json_escape(f, v);
            fputc('"', f);
            first_flag = false;
        }
        fputc('}', f);
    }
    fprintf(f, "\n  },\n");
    fprintf(f, "  \"source\": \"");
    json_escape(f, producer.source);
    fprintf(f, "\",\n  \"model\": \"");
    json_escape(f, model);
    fprintf(f, "\",\n  \"architecture\": \"%s\",\n", arch.c_str());
    // Shapes are baked in, so the artifact is only valid for this configuration. Record it so a
    // loader can refuse a mismatch rather than produce silent nonsense.
    fprintf(f, "  \"n_tokens\": %d,\n  \"n_kv\": %d,\n", n_tokens, n_kv);
    // Leaf id -> how the runtime fills that input each step (see InputRecipe).
    fprintf(f, "  \"input_recipes\": {");
    bool first = true;
    for (const auto& [id, r] : recipes) {
        fprintf(f, "%s\n    \"", first ? "" : ",");
        json_escape(f, id);
        fprintf(f, "\": {\"kind\": \"");
        json_escape(f, r.kind);
        fprintf(f, "\", \"params\": %s}", r.params.c_str());
        first = false;
    }
    fprintf(f, "%s},\n", first ? "" : "\n  ");
    fprintf(f, "  \"weights\": {\n");
    first = true;
    for (const auto& w : cap.weights) {
        fprintf(f, "%s    \"", first ? "" : ",\n");
        json_escape(f, w.first);
        fprintf(f, "\": {\"type\": \"%s\", \"gguf_name\": \"", w.second.c_str());
        json_escape(f, cap.weight_names.at(w.first));
        fprintf(f, "\"}");
        first = false;
    }
    fprintf(f, "\n  },\n  \"leaves\": [\n");
    first = true;
    for (const auto& kv : cap.leaves) {
        const auto& l = kv.second;
        fprintf(f, "%s    {\"id\": \"", first ? "" : ",\n");
        json_escape(f, l.id);
        fprintf(f, "\", \"name\": \"");
        json_escape(f, l.name);
        fprintf(f, "\", \"type\": \"%s\", \"ne\": [%" PRId64 ", %" PRId64 ", %" PRId64
                   ", %" PRId64 "], \"nb\": [%zu, %zu, %zu, %zu], \"is_input\": %s, "
                   "\"has_buffer\": %s",
                l.type.c_str(), l.ne[0], l.ne[1], l.ne[2], l.ne[3], l.nb[0], l.nb[1], l.nb[2],
                l.nb[3], l.is_input ? "true" : "false", l.has_buffer ? "true" : "false");
        if (!l.data.empty()) {
            fprintf(f, ", \"data_b64\": \"");
            base64(f, l.data);
            fputc('"', f);
        }
        fputc('}', f);
        first = false;
    }
    fprintf(f, "\n  ],\n  \"nodes\": [\n");

    for (size_t i = 0; i < cap.nodes.size(); i++) {
        const Node& n = cap.nodes[i];
        fprintf(f, "    {\"op\": \"%s\", \"id\": \"", n.op.c_str());
        json_escape(f, n.id);
        fprintf(f, "\", \"name\": \"");
        json_escape(f, n.name);
        fprintf(f, "\", \"type\": \"%s\"", n.type.c_str());
        fprintf(f, ", \"ne\": [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "]", n.ne[0],
                n.ne[1], n.ne[2], n.ne[3]);
        fprintf(f, ", \"nb\": [%zu, %zu, %zu, %zu]", n.nb[0], n.nb[1], n.nb[2], n.nb[3]);
        if (n.is_output) {
            fprintf(f, ", \"is_output\": true");
        }
        if (n.is_input) {
            fprintf(f, ", \"is_input\": true");
        }
        if (!n.view_src.empty()) {
            fprintf(f, ", \"view_src\": \"");
            json_escape(f, n.view_src);
            fprintf(f, "\", \"view_offs\": %zu", n.view_offs);
        }
        fprintf(f, ", \"inputs\": [");
        for (size_t j = 0; j < n.inputs.size(); j++) {
            fprintf(f, "%s\"", j ? ", " : "");
            json_escape(f, n.inputs[j]);
            fputc('"', f);
        }
        fprintf(f, "]");
        fprintf(f, ", \"input_ne\": [");
        for (size_t j = 0; j < n.input_ne.size(); j++) {
            fprintf(f, "%s[%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "]", j ? ", " : "",
                    n.input_ne[j][0], n.input_ne[j][1], n.input_ne[j][2], n.input_ne[j][3]);
        }
        fprintf(f, "]");
        fprintf(f, ", \"input_type\": [");
        for (size_t j = 0; j < n.input_type.size(); j++) {
            fprintf(f, "%s\"%s\"", j ? ", " : "", n.input_type[j].c_str());
        }
        fprintf(f, "]");
        // op_params is the raw ggml blob. Emit all GGML_MAX_OP_PARAMS / 4 words verbatim (never
        // trim trailing zeros) so a genuine trailing zero is replayed as 0 rather than a loader default.
        constexpr int n_op_params = static_cast<int>(GGML_MAX_OP_PARAMS / sizeof(int32_t));
        fprintf(f, ", \"op_params\": [");
        for (int k = 0; k < n_op_params; k++) {
            fprintf(f, "%s%d", k ? ", " : "", n.op_params[k]);
        }
        fprintf(f, "]");
        fprintf(f, "}%s\n", i + 1 == cap.nodes.size() ? "" : ",");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
}
// One-line summary for the console: op histogram plus the leaf breakdown.
inline void report(const Capture& cap, const char* what) {
    std::map<std::string, int> hist;
    for (const auto& n : cap.nodes) {
        hist[n.op]++;
    }
    size_t n_in = 0;
    for (const auto& kv : cap.leaves) {
        if (kv.second.is_input) n_in++;
    }
    printf("captured     : %s\n", what);
    printf("nodes        : %zu\n", cap.nodes.size());
    printf("weight leaves: %zu\n", cap.weights.size());
    printf("graph inputs : %zu\n", n_in);
    printf("total leaves : %zu\n", cap.leaves.size());
    printf("op types     : %zu\n", hist.size());
    for (const auto& h : hist) {
        printf("  %-28s %4d\n", h.first.c_str(), h.second);
    }
}

}  // namespace cgraph
