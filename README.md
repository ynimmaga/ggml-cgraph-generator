# ggml-cgraph-generator

Dumps a llama.cpp model's computation graph (a `ggml_cgraph`) to a portable,
declarative JSON artifact, offline. The resulting file describes the graph's ops,
shapes, and data flow well enough that another runtime can rebuild and execute it
**without linking llama.cpp at all** — llama.cpp is only ever used here, at dump time,
as a build-time tool.

This exists because a `ggml_cgraph` is not something you can serialize off the shelf:
it's a graph of `ggml_tensor*` with raw `src[]`/`data` pointers, and ggml itself
dropped `ggml_graph_export`. This tool captures the graph through llama.cpp's public
`cb_eval` callback (the same mechanism llama.cpp itself uses for tensor-level
debugging) and writes out everything a consumer needs to rebuild it: op type, every
input's identity, shape (`ne`)/stride (`nb`), element type, and the raw per-op
parameter blob (`op_params`).

One example consumer — an OpenVINO component that replays this format and executes it
on a ggml backend (Vulkan/CPU) with no llama.cpp present at runtime — is at
[`ynimmaga/openvino@ggml_cgraph_loader`](https://github.com/ynimmaga/openvino/tree/ggml_cgraph_loader)
(see `src/ggml_cgraph_loader/src/cgraph_loader.cpp`), driven from OpenVINO GenAI by
[`ynimmaga/openvino.genai@ggml_cgraph_loader`](https://github.com/ynimmaga/openvino.genai/tree/ggml_cgraph_loader).
This repo doesn't depend on either; the artifact format is the only contract between them.
See [END_TO_END.md](END_TO_END.md) for the whole flow: dump → build → run.

## Build

Requirements: CMake ≥ 3.16 and a C++17 compiler. The build links llama.cpp; point
`LLAMA_CPP_DIR` at a llama.cpp checkout (default `../llama.cpp`, relative to this repo).
Two modes, chosen automatically at configure time:

- **Prebuilt** — `<LLAMA_CPP_DIR>/build` already contains llama.cpp libraries (any
  generator); they are linked directly. Build this project in the same configuration
  llama.cpp was built in (e.g. `Release`) — its libraries are only usable from that
  configuration.
- **From source** — no prebuilt libraries found: llama.cpp is configured as a
  subproject and only the needed targets are built (first build takes several
  minutes).

Windows (Visual Studio 17 2022):

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -DLLAMA_CPP_DIR=..\llama.cpp
cmake --build build --config Release
```

Produces `build\Release\dump_cgraph.exe` and `dump_vision.exe`; the llama.cpp DLLs
are copied next to them automatically (nothing is installed system-wide).

Linux:

```sh
cmake -S . -B build -G Ninja -DLLAMA_CPP_DIR=../llama.cpp
cmake --build build
```

Produces `build/dump_cgraph` and `build/dump_vision`; the executables carry an rpath
to the llama.cpp bin directory.

`dump_vision` additionally needs llama.cpp's `mtmd` library (`LLAMA_BUILD_TOOLS=ON`,
llama.cpp's default — or the from-source mode, which builds it). A prebuilt tree
without it skips `dump_vision` with a configure-time warning.

To also build `dump_whisper`, point `WHISPER_CPP_DIR` at a built
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) tree (prebuilt-only — build
whisper.cpp first):

```sh
cmake -S . -B build -DLLAMA_CPP_DIR=../llama.cpp -DWHISPER_CPP_DIR=/path/to/whisper.cpp
cmake --build build
```

`dump_whisper` lands in `build/whisper/` — deliberately separate, because whisper.cpp's
vendored ggml DLLs share names with llama.cpp's (`ggml.dll`, …) but come from a
different fork.

`./build.sh` remains as a convenience wrapper around the CMake build
(`LLAMA_CPP_DIR`/`WHISPER_CPP_DIR` are passed through):

```sh
LLAMA_CPP_DIR=/path/to/llama.cpp ./build.sh
```

## `dump_cgraph` — text decoder graphs

```sh
./dump_cgraph <model.gguf> [out.json] [n_kv]
```

- `model.gguf` — any llama.cpp-compatible GGUF model.
- `out.json` — output path (default `cgraph.json`).
- `n_kv` — KV cache size to build the graph for (default 256). Every tensor shape
  touching the cache is baked in at this size — see **Shape-static, read before
  relying on this** below.

Four environment variables switch which graph gets dumped:

| Variable | Effect |
|---|---|
| `N_TOKENS=<n>` | Dump a graph accepting `n` tokens in one forward pass instead of 1 (default). Every node's shape is baked in for exactly `n` — useful for batched prefill, or for building a fixed-size multi-sequence decode graph (see `ALL_LOGITS` below). |
| `ALL_LOGITS=1` | By default only the *last* token's logits are computed (llama.cpp's own default when decoding a batch). This forces every row's logits to be computed, so with `N_TOKENS=n` set too, the graph produces independent next-token predictions for all `n` rows — e.g. for `n` concurrently-decoding, unrelated sequences sharing one forward pass, not just `n` prefill positions of one sequence. |
| `DUMP_EMBEDDINGS=1` | Dump an embedding/encoder graph instead of a causal decoder: non-causal (bidirectional) attention and a pooling head, as llama.cpp builds when the context is created in embedding mode. For BERT-family models (embedding, reranking). |
| `DUMP_VLM_DECODER=1` | Dump a decoder that takes embeddings (`llama_batch.embd`) as input instead of token ids — i.e. `GET_ROWS(token_embd, ids)` is replaced by a graph input. This is what a vision encoder's projected output, or any other externally-supplied embedding, plugs into. |

`N_CTX=<n>` (optional, `n >= n_kv`) sets llama.cpp's context size separately from the KV window `n_kv`. Without it the context is `n_kv`. Use it for a small decode window that shares the KV cache of a wider main graph: set `N_CTX` to the main graph's `n_kv`, so context-dependent choices match the main graph — e.g. LongRoPE models (Phi-3/Phi-4) pick `rope_factors_long` only when the context exceeds `rope.scaling.original_context_length`. The fill, the attention mask width and the JSON `n_kv` still follow `n_kv`; the KV cache leaves get `n` rows. The value is recorded as `producer.flags["n_ctx"]` when it differs from `n_kv`.

Examples:

```sh
# Ordinary single-token decoder, the common case
./dump_cgraph llama.gguf decoder.json 256

# Batched prefill: one forward pass for a 4-token prompt chunk
N_TOKENS=4 ./dump_cgraph llama.gguf prefill4.json 256

# 4-way concurrent decode: 4 independent sequences, each producing its own next-token
# logits from one shared forward pass
N_TOKENS=4 ALL_LOGITS=1 ./dump_cgraph llama.gguf decode_batch4.json 256

# BERT-family embedding model
DUMP_EMBEDDINGS=1 ./dump_cgraph bge-small.gguf embed.json 512

# VLM text decoder, embedding-input
DUMP_VLM_DECODER=1 ./dump_cgraph llava.gguf vlm_decoder.json 256
```

`DUMP_EMBEDDINGS` and `DUMP_VLM_DECODER` are mutually exclusive with each other and
with `N_TOKENS`/`ALL_LOGITS` (both of those apply to the plain causal-decoder path).

Console output on success is a topology summary: node count, weight-leaf count, graph
input count, KV cache tensor count, and an op histogram — useful for sanity-checking
that a new architecture or a new flag combination produced the shape you expected
before trusting the file.

## `dump_vision` — VLM vision tower graphs

```sh
./dump_vision <mmproj.gguf> <text-model.gguf> [out.json] [px]
```

Dumps the vision encoder + projector graph from a VLM's mmproj file, via
`mtmd_context_params::cb_eval` — the same public hook mechanism, just on llama.cpp's
multimodal path instead of the plain text path. `px` is the square image resolution to
build the graph for (default 512) — this determines the patch count and therefore
every shape in the dump, same caveat as `n_kv` above.

The image fed through at dump time is a synthetic mid-grey placeholder — only the
resolution matters for capturing topology, not pixel content. A real consumer needs to
run its own image preprocessing (resize + per-channel normalize) matching the
values in the mmproj's own `clip.vision.image_size`/`image_mean`/`image_std` GGUF
metadata; this tool does not do that for you, it only captures the compute graph that
runs *after* preprocessing.

```sh
./dump_vision mmproj-model.gguf text-model.gguf vision.json 512
```

## `dump_whisper` — whisper.cpp speech-recognition models

```sh
./dump_whisper <ggml-model.bin> [out_prefix]
```

Takes a whisper.cpp model (`ggml-*.bin`, e.g. `ggml-base.bin`) and writes three files:

| File | Contents |
|---|---|
| `<prefix>.encoder.json` | log-mel → conv stem → audio encoder → cross-attention K/V. whisper.cpp runs these as three separately scheduled graphs; they are captured as one, chained through the tensors that connect them. Input `mel` (`[n_mels][2·n_audio_ctx]`); outputs are the `cache_k_cross`/`cache_v_cross` tensors. |
| `<prefix>.decoder.json` | One text token per forward pass over the full self-attention cache (`n_kv` = whisper.cpp's padded text context, 512). Inputs `embd`, `position`, `KQ_mask` (f32), `inp_kv_idx` (i64); reads `cache_{k,v}_cross`. |
| `<prefix>.gguf` | Every weight under whisper.cpp's tensor names, plus `whisper.*` metadata: hparams, special token ids (`whisper.token.*`), language codes (`whisper.languages`) and the vocabulary as raw bytes (`whisper.vocab.bytes` + `whisper.vocab.offsets`, since byte-level tokens can contain NUL). A runtime needs no whisper.cpp files beyond this. |

How it differs from the llama.cpp dumpers, and why:

- **It compiles whisper.cpp's source in.** whisper.cpp has no public `cb_eval`, and its graph
  builders are file-static, so including its source is the only way to reach them without patching
  it. The graphs are built exactly as whisper.cpp builds them (flash attention on, CPU weights) and
  walked directly; no inference runs.
- **One rewrite, in the decoder.** whisper.cpp stores each token's K/V with `ggml_cpy` into a
  cache view whose byte offset bakes in the write position, which a shape-static replay would
  freeze to one slot. Those copies are re-expressed as `SET_ROWS` into a per-layer cache view,
  indexed by an `inp_kv_idx` input — the form llama.cpp graphs already use. The console prints how
  many stores were rewritten (2 × decoder layers).

## Output format (`"ov-cgraph-v2"`)

Field rules, the supported producer/ggml versions, and how the format may change are in
[docs/ARTIFACT_VERSIONING.md](docs/ARTIFACT_VERSIONING.md).

Top-level JSON object:

```jsonc
{
  "format": "ov-cgraph-v2",
  "producer": {"project": "llama.cpp", "commit": "...", "ggml_version": "...",
               "generator_commit": "...", "flags": {"kv_type": "f16"}},
  "source": "llama.cpp cb_eval",
  "model": "...", "architecture": "...",
  "n_tokens": 4, "n_kv": 256,           // baked-in shape parameters, see below
  "input_recipes": { "<leaf id>": {"kind": "...", "params": {...}} },
  "weights": { "<id>": {"type": "...", "gguf_name": "..."} },
  "leaves":  [ {"id", "name", "type", "ne", "nb", "is_input", "has_buffer"} ],
  "nodes":   [ {"op", "id", "name", "type", "ne", "nb",
                "inputs": ["<id>", ...], "input_ne", "input_type",
                "op_params": [16 words], "view_src", "view_offs"} ]
}
```

Two design choices a consumer needs to know about:

- **Node identity is by `id`, not `name`.** ggml reuses tensor *names* across a
  transform chain — the `mul_mat` producing `Qcur-0` and the `rope` consuming it are
  *both* named `Qcur-0` in the live graph. A name-keyed rebuild silently drops nodes.
  `id` is a synthetic, always-unique identifier this tool assigns by interning tensor
  *pointers*, not names; `name` is kept alongside purely for human readability.
- **Every per-step graph input carries an input recipe.** `input_recipes` maps each
  non-constant `is_input` leaf, by its unique `id`, to a `kind` (what the runtime writes
  into it each step) and the kind's `params`. `dump_cgraph` checks every recipe against
  the values llama.cpp itself filled in and refuses to write the artifact if one does not
  match. A consumer fills inputs from the recipes, not by guessing roles from the ops
  that consume them. `leaves[].is_input` marks which leaves are genuine runtime inputs
  (as opposed to weights or KV caches).
- `weights` maps a node `id` to the literal tensor name inside the original `.gguf` —
  a consumer resolves the weight by re-reading that file, rather than this tool
  embedding weight *values* into the JSON (which would make every dump as large as the
  model itself). The artifact captures topology only.

## Shape-static — read before relying on this

Every dump is valid for exactly the `(n_tokens, n_kv)` — or, for `dump_vision`, `px` —
it was built with. There is no symbolic/dynamic shape support: a consumer that needs a
different prompt length, context size, or image resolution needs a fresh dump at that
size, not a reshape of an existing one. This is a fundamental property of a ggml graph
(shapes are concrete at construction time), not a limitation of this tool specifically.

## Backend note (formerly the "N_TOKENS >= 16" known bug)

Dumping the plain decoder with `N_TOKENS >= 16` used to produce weight references in
the output like `Vulkan0#blk.2.attn_norm.weight#0`, which don't correspond to any real
tensor in the source `.gguf`: ggml's backend scheduler offloads weight-bearing MUL_MATs
to Vulkan once a batch is large enough (the MLP matmul's `ne[1] = 2*N_TOKENS` crosses
Vulkan's offload threshold at 16) and inserts repacked-weight copy leaves, which the
capture misclassified as `.gguf` weights.

The dumper now **pins the model to the CPU device** (`llama_model_params.devices`) and
disables op offloading (`cp.op_offload = false`), so the scheduler has no other backend
to split to and no copy can be inserted -- any `N_TOKENS` is dumpable on any llama.cpp
build, GPU-enabled or not. A post-dump guard fails loudly if a scheduler copy ever
leaks into the artifact again. GPU-executed dumps are deliberately unsupported; the
artifact is a topology snapshot and the CPU graph is the portable one.

## How it hooks into llama.cpp

Entirely through public API — `llama_context_params::cb_eval` /
`mtmd_context_params::cb_eval`. The scheduler calls the callback once per node with
`ask=true` before computing it, handing over the tensor with full metadata; this tool
records it and returns `false`, so no node is split out for isolated evaluation and the
dump costs about as much as one ordinary decode. No llama.cpp source changes, no custom
ggml backend.
