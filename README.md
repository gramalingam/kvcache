# Logical KV caches, runtime-owned storage

This is a small, runnable entry point to an **experimental ONNX + ONNX Runtime
(ORT) prototype**. The model describes attention over a logical token history;
the application chooses contiguous, paged, or ring storage without changing
the converted model. Start with a synthetic CPU example that downloads no
models, then optionally export Qwen or Gemma using the pinned Mobius utilities.

This is **CPU float32 correctness work**, not a production serving stack, an
adopted ONNX standard, a portable C/plugin ABI, or a GPU/performance claim.
It requires dedicated `kv_cache` types, experimental IR 15/opset 29, and
matching source-built forks. **Stock `pip install onnx onnxruntime` will not
work.** There are no hosted wheels in this repository.

```mermaid
flowchart LR
    M["Mobius: tensor-cache decoder"] --> C["Convert: one logical cache per layer"]
    C --> G["Same ONNX graph: AttentionWithCache"]
    A["Application creates native cache OrtValues"] --> R["ORT storage: contiguous / paged / ring"]
    G --> K["CPU attention streams logical blocks"]
    R --> K
    K --> O["Logits + next immutable cache values"]
    O --> A
```

## 1. What changes in the model?

| Before, per attention layer | After conversion |
| --- | --- |
| Separate past-key/past-value tensor inputs and present-key/present-value tensor outputs | One native `past_cache` input and `present_cache` output |
| Attention reads extended dense K/V tensors | `AttentionWithCache` reads new Q/K/V plus a logical cache |
| Model exposes physical history tensors | Cache type describes element type, batch/head geometry, and sliding window, not pages or slots |

The [pinned Mobius converter](https://github.com/onnxruntime/mobius/blob/e7f35a3ed8eb0c98558680bd7523f4318f522343/examples/kvcache/convert_to_kv_cache.py)
preserves projections, Qwen's Q/K normalization, RoPE, masks, grouped-query
head mapping, scale, softcap, and causal semantics. It reshapes Q/K/V to BNSD
and replaces each layer's tensor-cache plumbing with
`AttentionWithCache(Q, K_new, V_new, cache, mask, absolute_positions)`.
The dedicated `TypeProto.kv_cache_type` is not an opaque value or a tensor
containing a page table.

Masks still address the **complete logical history**, including evicted
positions. Positions never restart when physical ring slots wrap. A Gemma
local layer with window 512 at computed end 524 retains `[12,524)`; a full
attention layer retains `[0,524)`. Chunk attention sees the required union of
previous retained history and the entire new chunk before eviction.

## 2. What changes inside ORT?

The runtime has a storage-independent interface. These are actual excerpts
from the executable source revision, not proposed APIs. Excerpts are from
Microsoft's MIT-licensed ONNX Runtime source; links preserve full attribution
and surrounding code.

From [`kv_cache.h:38-57`](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/include/onnxruntime/core/framework/kv_cache.h#L38-L57):

```cpp
  virtual int64_t End() const noexcept = 0;
  virtual int64_t Begin() const noexcept = 0;
  virtual void Visit(const std::function<void(const KVCacheBlock&)>& visitor) const = 0;
```

`Visit` exposes borrowed blocks with absolute positions and head strides.
Contiguous storage rebuilds retained K/V on append; paged storage shares
immutable committed pages; ring storage keeps a bounded committed window bank
with private chunk staging. Bounded committed storage does not mean zero
temporary allocation.

The [attention kernel](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/onnxruntime/core/providers/cpu/llm/attention_with_cache.cc#L126-L169)
streams those blocks using a stable online softmax, not a dense history
gather or a full attention-score matrix. From lines 149-157:

```cpp
              const double next_maximum = std::max(maximum, score);
              const double correction = std::exp(maximum - next_maximum);
              const double weight = std::exp(score - next_maximum);
              normalizer = normalizer * correction + weight;
```

The following loop updates the weighted-value accumulator. Only after attention
does the kernel `Seal()` retention and publish its next cache. Appends never
mutate a published input version, including when a later layer fails.

This also requires [dedicated runtime type registration](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/onnxruntime/core/framework/data_types.cc),
[graph typing](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/onnxruntime/core/graph/graph.cc),
[feed/fetch validation](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/onnxruntime/core/session/inference_session.cc#L3441-L3445),
CPU kernel registrations, and
[native Python bindings](https://github.com/microsoft/onnxruntime/blob/11a522b835ee41b53c6d293a35c7c7135e2dfd5d/onnxruntime/python/onnxruntime_pybind_ortvalue.cc#L23-L28).
It is not just a replacement attention node.

## 3. What changes in the application?

Create a native cache for each layer, then feed the outputs from each
**successful whole invocation** into the next one:

```python
import os
os.environ["ALLOW_RELEASED_ONNX_OPSET_ONLY"] = "0"  # Before session creation.
import onnxruntime as ort

cache = ort.OrtValue.kv_cache(
    batch_size=1, num_kv_heads=1, key_head_size=2, value_head_size=3,
    backend="paged", page_size=2, sliding_window=0,
)
# session is the converted graph; q/k/v/mask are prepared NumPy arrays.
feeds = {name: ort.OrtValue.ortvalue_from_numpy(array)
         for name, array in (("q", q), ("k", k), ("v", v), ("mask_int64", mask))}
feeds["past_cache"] = cache
y, next_cache = session.run_with_ort_values(["y", "present_cache"], feeds)
print(next_cache.kv_cache_describe())
cache = next_cache
```

The snippet illustrates the synthetic graph's names, not a complete script;
run the command below for the executable version. Only tensor outputs such as
`y` or logits become NumPy arrays. Caches remain native OrtValues. Ordinary
`session.run` is not the object-valued interface, and preallocated cache fetch
objects are rejected. Keep old cache references if a run fails; do not advance
any layer's state from partial fetches.

`computed_tokens` counts **executed**, not merely sampled, tokens. Inspection
returns `computed_tokens`, `retained_begin`, and `backend`. Ring requires a
positive window matching the layer contract. Gemma's `mixed` application mode
uses paged full-attention layers and ring local-attention layers.

## 4. Set up the pinned Windows environment

The exercised platform is **Windows x64, CPython 3.13.15**. Other platforms are
not verified and the driver rejects them. Use a short checkout path such as
`C:\src\kvcache` for native builds (MSBuild can exceed Windows path limits).
Prerequisites: Git, Python, VS 2022 C++ tools/MSVC 14.44.35207, and Windows SDK
10.0.26100. Run build commands in a VS Developer PowerShell. Upstream ONNX used
CMake 3.31.6; ORT used CMake 4.4.3 with two compile workers.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python scripts\fetch_sources.py
python scripts\fetch_sources.py --check
python -m unittest discover -s tests -v
```

[`sources.lock.json`](sources.lock.json) records repository URLs, development
branches, immutable revisions, and reference wheel hashes:

| Source | Development branch | Pinned revision |
| --- | --- | --- |
| [ONNX fork](https://github.com/gramalingam/onnx) | `gramalingam-kvcache` | `4443045c53d13a8d3157fcbd2cd5e52450a0784b` |
| [ORT](https://github.com/microsoft/onnxruntime) | `gramalingam-rama/kvcache` | `f72121a57a33779cf8ce6161314bb7dd32d90e30` |
| [Mobius](https://github.com/onnxruntime/mobius) | `gramalingam-kvcache` | `e7f35a3ed8eb0c98558680bd7523f4318f522343` |

ORT's docs-inclusive revision adds documentation over executable revision
`11a522b835ee41b53c6d293a35c7c7135e2dfd5d`, used for the source excerpts and
reference wheel. Fetch uses exact SHAs, not moving branch heads. It creates
detached checkouts under ignored `.deps` using temporary directories, then
renames only after verification. Existing destinations must have the exact
origin/revision and be clean; dirty/mismatched/non-repository or linked
destinations are rejected, never reset, overwritten, or deleted. Existing
external checkouts are not used or modified.

### Build your own wheels

These are orchestrated versions of the pinned
[ONNX build instructions](https://github.com/onnxruntime/mobius/blob/e7f35a3ed8eb0c98558680bd7523f4318f522343/examples/kvcache/README.md#appendix-c-dependencies-and-builds)
and [ORT build wrapper](https://github.com/microsoft/onnxruntime/blob/f72121a57a33779cf8ce6161314bb7dd32d90e30/tools/kvcache/build.py).
They require network access for build dependencies and can be expensive.

```powershell
python -m pip install cmake==3.31.6 ninja
python scripts\demo.py build-onnx
python -m pip install cmake==4.4.3
python scripts\demo.py build-ort
python scripts\demo.py install `
  --onnx-wheel .artifacts\wheels\onnx\onnx-1.24.0-cp312-abi3-win_amd64.whl `
  --ort-wheel .artifacts\wheels\onnxruntime\onnxruntime-1.32.0-cp313-cp313-win_amd64.whl
```

ONNX builds in a private source copy; ORT's wrapper creates its own ONNX copy
at the required revision and source-builds matching Release Protobuf/ONNX,
avoiding installed debug/release Protobuf mismatches. Contrib CPU kernels
remain enabled for Mobius normalization. Outputs and build receipts live
under ignored `.artifacts`; existing wheel output directories are rejected
rather than mixed with a new build. Preserve failed outputs for diagnosis;
retry in a clean short-path worktree. Receipts record the built wheel's hash
and locked source revision; they are local provenance, not signed attestations.

The ORT command also runs the 12 native `KVCacheTest.*` cases after building.
This repo's new orchestration has **not** been validated by repeating a full
fresh source build; the upstream exact artifacts were reused below.

### Or reuse reference artifacts you already possess

If you have the exact reference wheels, supply their local paths to the same
`install` command. They are **not hosted downloads** and no user's local path
is a public prerequisite. The hashes in the lock identify:

| Wheel | Reference SHA256 |
| --- | --- |
| `onnx-1.24.0-cp312-abi3-win_amd64.whl` | `03029ba7a488ee71bc1ad2f4647a695097e1eca95fb56000e52c89218482f744` |
| `onnxruntime-1.32.0-cp313-cp313-win_amd64.whl` | `ab1fc5ef214e69ce17ee566fec58ffe1a4a8bf4d0965cc97513cc1c9cd0205d4` |

Installation accepts only those hashes or a wheel hash recorded by a successful
local pinned build. It verifies installed wheel provenance and experimental
APIs, and generates constraints for optional Mobius installation so pip cannot
silently replace ONNX/ORT with stock packages. Normal auxiliary Python
dependencies resolve through pip and are not a complete transitive lock.

## 5. Run without model downloads

```powershell
python scripts\demo.py doctor
python scripts\demo.py synthetic
```

`synthetic` invokes the exact pinned ORT smoke test, not a Python cache
emulation. It constructs and checks one IR-15/opset-29 graph per window, then
runs the same graph with contiguous/paged storage and ring where valid.
Float32 attention is checked against a dense NumPy reference (`atol=2e-6`),
with GQA, unequal key/value widths, INT64-to-BOOL mask casting, chunk sizes
`3,7,1,2`, and windows `0,1,4`. Eight backend/window combinations check
computed ends `3,10,11,13`, retained ranges, backend selection, and unchanged
input cache state at every transition. Another test checks Swish-24.
The 7-token chunk exceeds the small windows and exercises staging before
eviction. Failures are nonzero exits; a current success report is written only
after success to `.artifacts\synthetic-results.json`, with source pins and
actual installed wheel hashes.

**Verified here:** exact source fetch and re-check, isolated reference-wheel
installation, the stdlib safety tests, and both native Python smoke tests on
Windows/CPython 3.13.15. This is reused-artifact execution, not fresh-build
verification. No pretrained model downloads or new pretrained runs were needed.

## 6. Optional real Qwen and Gemma walkthrough

These thin commands call the pinned Mobius utilities directly; no converter,
exporter, or generation implementation is copied into this repository.
Installation can be large (including PyTorch). Checkpoint access, licensing,
and any required Hugging Face login remain your responsibility. Nothing here
downloads gated weights automatically as part of setup or synthetic tests.

```powershell
python scripts\demo.py install-mobius
python scripts\demo.py export --model Qwen/Qwen3-0.6B --model-dir .artifacts\models\qwen
python scripts\demo.py compare --model Qwen/Qwen3-0.6B --model-dir .artifacts\models\qwen

# Gemma requires appropriate checkpoint access.
python scripts\demo.py export --model google/gemma-3-270m --model-dir .artifacts\models\gemma
python scripts\demo.py compare --model google/gemma-3-270m --model-dir .artifacts\models\gemma
```

Export requires a new or empty directory and retains the external
`model.onnx.data` alongside baseline `model.onnx`, converted
`model.kv_cache.onnx`, and `config.json`. Model revisions are pinned by the
Mobius scripts: Qwen `c1899de289a04d12100db370d81485cdf75e47ca`;
Gemma `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`. Hugging Face's cache is
reused. Comparison may fetch config/tokenizer files if not cached.

Qwen runs 8 prefill tokens and 3 decode steps over contiguous/paged storage.
Gemma runs chunks `500,24,3` and 3 decode steps over contiguous/paged/mixed
storage, checking full logits at `atol=rtol=1e-4`, greedy tokens, previous-state
immutability, and per-layer computed/retained positions. All backends use the
same converted graph. `run_results.json` is written in the model directory;
the standalone wrapper replaces upstream reference provenance constants with
the actual verified installed wheel hashes and corresponding source revisions
(the executable revision for the reference ORT wheel, the locked revision for
a locally built one), alongside the current source lock.

For context only, [historical upstream measurements](https://github.com/onnxruntime/mobius/blob/e7f35a3ed8eb0c98558680bd7523f4318f522343/examples/kvcache/README.md#4-observed-pretrained-results-same-graph-different-storage)
reported maximum absolute errors `9.6321106e-5` (Qwen) and `5.531311e-5`
(Gemma), with greedy agreement. Gemma's ends were
`500,524,527,528,529,530`, local begins `0,12,15,16,17,18`, and full begins
zero. These are **not new runs from this repository**. Qwen multi-chunk prefill
was not measured. The model commands are wired and orchestration-tested here;
optional Mobius installation/export/pretrained comparison have not been
rerun in this environment.

The prototype does not cover ragged/continuous batching, speculative
acceptance, quantized caches, offload, GPU execution, cross-attention, or
non-float32 payloads. See the pinned
[runtime semantics and limits](https://github.com/microsoft/onnxruntime/blob/f72121a57a33779cf8ce6161314bb7dd32d90e30/docs/Experimental_KV_Cache.md#semantics-and-limits)
for the exact rejection rules and native test coverage.