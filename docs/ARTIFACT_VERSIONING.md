# `ov-cgraph` artifact versioning and compatibility policy

This document is the single source of truth for which artifacts the OpenVINO GGML runtime
(`src/ggml_cgraph_loader` + `src/plugins/ggml` in OpenVINO) supports, how the format may change, and
who owns those changes. Other documents link here instead of copying the tables.

Current format: **`ov-cgraph-v2`**.

## 1. Contract overview

`cgraph_capture.hpp: write_json` writes one JSON object per artifact. The OpenVINO loader
(`cgraph_loader.cpp: read_artifact`, `parse_producer`, `build`, `Loader::apply_input_recipes`) checks it.

| Field | Written by the generator | Checked by the loader |
| :-- | :-- | :-- |
| `format` | always `"ov-cgraph-v2"` | must equal `"ov-cgraph-v2"`; `"ov-cgraph-v1"` gets a dedicated re-dump error |
| `producer.project`, `.commit`, `.ggml_version` | from build-time defines (`OV_CGRAPH_PRODUCER_COMMIT`, `OV_CGRAPH_GGML_VERSION`); `"unknown"` when not set | required, non-empty strings |
| `producer.generator_commit` | generator commit | optional |
| `producer.flags` | string-to-string map, e.g. `{"kv_type": "f16"}`; `"n_ctx"` is present when the dump's llama.cpp context (`N_CTX`) differs from `n_kv` | optional |
| `source`, `model`, `architecture` | descriptive strings | not checked |
| `n_tokens`, `n_kv` | shape the graph was built for | optional; when present, must be an integer `>= 0` |
| `input_recipes` | object keyed by leaf `id`: `{"kind": ..., "params": {...}}` | required; every non-constant `is_input` leaf must have one |
| `weights` | node `id` to `{type, gguf_name}` | required object |
| `leaves` | `id`, `name`, `type`, `ne`, `nb`, `is_input`, `has_buffer`, optional `data_b64` (constant leaves) | required array |
| `nodes` | `op`, `id`, `name`, `type`, `ne`, `nb`, `inputs`, `input_ne`, `input_type`, `op_params`, optional `view_src`/`view_offs`, `is_input`, `is_output` | required array |

Rules a consumer relies on:

- **`op_params` is always the full `GGML_MAX_OP_PARAMS / 4` = 16-word array.** Trailing zeros are
  never trimmed, so a real zero is replayed as zero and not as a loader default.
- **Every per-step input has an input recipe.** Inputs are keyed by leaf `id` (unique), not by ggml
  name. `dump_cgraph` evaluates each recipe at dump time and compares it, value for value, with what
  llama.cpp filled in. If any input has no matching recipe, it does not write the artifact (exit code 8).
- **Artifacts are shape-static.** One artifact serves one `(n_tokens, n_kv)` (or one image size for
  `dump_vision`). See "Shape-static" in [README.md](../README.md).

## 2. Supported producer and ggml matrix

The runtime links one ggml version. **An artifact is supported only when its
`producer.ggml_version` equals that version and it comes from a producer listed as supported below.**
All other artifacts load with a warning (section 3) and are best-effort.

| Component | Version | Status | Notes |
| :-- | :-- | :-- | :-- |
| Runtime ggml (`OV_GGML_GIT_TAG` in OpenVINO `thirdparty/ggml/CMakeLists.txt`) | `v0.29.0` | pinned | Since 2026-12-17 (`v0.23.0` before). Linked statically into `openvino_ggml_cgraph_loader`, with the patches in `thirdparty/ggml/patches/` (`ggml-max-name.patch`: `GGML_MAX_NAME >= 128`; `ggml-ptq1_0.patch`: `GGML_TYPE_PTQ1_0`; `ggml-vk-host-read-barrier.patch`), rebased onto `v0.29.0`. |
| llama.cpp (`dump_cgraph`, `dump_vision`) | `dd6b945be` (ggml `0.29.0`) | candidate | Since 2026-12-17; the `ov_ggml` reference tree. The generator builds against it without source changes. Decoder graphs verified on the Intel iGPU (Vulkan) for Llama-3.2-1B, Qwen3.5-0.8B (recurrent), Gemma-4-E2B and Gemma-4-E4B: KLD at 512 context matches llama.cpp, and the performance runs load all bucket and KV-window graphs. Not verified: embedding, VLM decoder, vision tower, other architectures. Known issue: Gemma-4 beyond the 512-token SWA window (4K context) differs from llama.cpp (mean KLD 0.003 to 0.006), cause not found. The dump runs on CPU only (`op_offload = false`). |
| llama.cpp `64a155d24` (ggml `0.23.0`) | `64a155d24` | warning-only | The supported producer for the `v0.23.0` runtime until 2026-12-17. Its artifacts now load with the ggml version warning; re-dump them with `dd6b945be`. |
| llama.cpp, other commits | any | warning-only | Loads with the ggml version warning when its ggml differs; not verified. |
| whisper.cpp (`dump_whisper`) | `d2c6f05a` (ggml `0.29.0`) | warning-only | Encoder, decoder, optional split cross-attention. Tested at this commit against the `v0.23.0` runtime; its ggml version now matches the runtime, but it has not been re-tested with the `v0.29.0` runtime. |
| stable-diffusion.cpp (`stable-diffusion.cpp/capture-cgraph.patch`) | patched DiT capture | warning-only | The patch calls `write_json` without producer metadata, so `project`, `commit` and `ggml_version` are `"unknown"` and the loader always warns. |

Building against a prebuilt ggml (`-Dggml_DIR=...`): OpenVINO's CMake configure step checks for
`GGML_MAX_NAME >= 128` and `GGML_TYPE_PTQ1_0` and fails without them. `-DOV_GGML_ALLOW_UNPATCHED=ON`
turns the failure into a warning. A build without these patches is outside this matrix.

## 3. Runtime compatibility behavior

**Fail-fast** (the loader or plugin throws `ov::Exception`, and loading stops):

- `format` is `"ov-cgraph-v1"` (message asks to re-dump), or any other value than `"ov-cgraph-v2"`
  (`unrecognised cgraph artifact format`).
- The `producer` object is missing, or `project` / `commit` / `ggml_version` is missing or empty.
- `weights`, `leaves` or `nodes` is missing or has the wrong JSON type; malformed JSON.
- `input_recipes` is missing, or a non-constant `is_input` leaf has no recipe.
- A recipe `kind` that this plugin does not implement (`input_recipes.cpp: InputPlan::InputPlan`:
  `the artifact needs a newer GGML plugin`), a kind the current runner cannot fill, or invalid params.
- A ggml op the loader does not support, or a malformed tensor / view / op precondition. These
  messages include the producer summary.

**Warning-only** (message on `stderr`, loading continues):

- `producer.ggml_version` differs from the runtime's `ggml_version()`:
  `[GGML] warning: artifact '...' was produced with ggml <X> (...), but this plugin links ggml <Y>; op or op_params mismatches may occur`.

Cross-version execution is best-effort. Only the "supported" rows of section 2 are supported.

## 4. Format evolution and deprecation

**Additive changes** keep the format at `ov-cgraph-v2`:

- New optional metadata, e.g. a new key in `producer.flags`.
- A new input recipe `kind`. An older plugin rejects it with the unknown-kind error, so it fails
  cleanly instead of computing wrong values.
- Loader support for a new ggml op, as long as the `op_params` layout of existing ops is unchanged.

**Breaking changes** require a new format string, `ov-cgraph-v3`:

- Changing the meaning or the required params of an existing recipe `kind`.
- Changing the `op_params` encoding.
- Removing or renaming a required top-level field (`producer`, `input_recipes`, `weights`, `leaves`, `nodes`).
- Changing how leaves and nodes are addressed (`id`, `inputs`, `view_src`).

**Deprecation:**

- Only the current format, `ov-cgraph-v2`, is supported. `ov-cgraph-v1` artifacts are rejected and
  must be re-dumped.
- When `ov-cgraph-v3` is introduced, the release notes must announce the deprecation and removal of
  `v2` with re-dump instructions. The loader does not fall back silently to an older format.

## 5. Bumping `OV_GGML_GIT_TAG` or a producer commit

1. Update `OV_GGML_GIT_TAG` in OpenVINO `thirdparty/ggml/CMakeLists.txt`, and check that every patch
   in `thirdparty/ggml/patches/` still applies.
2. Rebuild `dump_cgraph` against the new producer commit, whose bundled ggml must match the new tag.
   Rebuild `openvino_ggml_cgraph_loader` and `openvino_ggml_plugin`.
3. Run `ov_ggml/scripts/check_artifact_compat.py` with the new `--expected-ggml-version`. It dumps a
   test model with a llama.cpp reference (`REF_OUT`, `NO_FILL`), checks the schema, replays the
   artifact with `GGML_REF` (no `[GGML] warning:`, cosine `>= 0.999`), and checks the fail-fast and
   warning cases of section 3. All 7 checks must pass.
4. Update the matrix in section 2.

## 6. Contract ownership

- The `ov-cgraph` contract is owned jointly by this repository (`ggml-cgraph-generator`) and OpenVINO
  (`src/ggml_cgraph_loader` and `src/plugins/ggml`).
- Every contract change (new recipe kind, new schema field, new format version) lands as companion
  PRs in both repositories, merged together.
- Running the compatibility check automatically in CI for each release is tracked under `L15` / `P4.1`.
