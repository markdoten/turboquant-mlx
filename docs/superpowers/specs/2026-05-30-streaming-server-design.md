# Design: Streaming Expert Support in `turboquant-serve`

**Date:** 2026-05-30  
**Status:** Approved  
**Scope:** `turboquant_mlx/serve.py` only — no new files

---

## Problem

`turboquant-serve` calls `load_turboquant` directly, which loads all weights
into RAM. MoE models (Qwen3-35B, 122B, 235B, Nemotron-120B) exceed available
RAM on 16–48 GB Macs. `stream_generate.py` already solves this via
`load_streaming`, but the HTTP server path has no way to invoke it.

---

## Goal

Add `--cache-budget-gb` (and the full set of streaming flags) to
`turboquant-serve` so that streaming MoE models can be served over the
OpenAI-compatible API.

**Activation:** explicit `--cache-budget-gb` flag only. No auto-detection.

---

## Approach

**`sys.argv` surgery in `main()`** — pre-parse streaming flags, strip them
from `sys.argv`, store in a module-level dict, read in `_tq_aware_load`.

Rejected alternatives:
- Environment variables: non-obvious UX, env-var side-effects
- New `turboquant-serve-stream` entry point: duplicates server machinery

---

## Implementation

### New flags

All added to `turboquant-serve` with the same semantics as `stream_generate.py`:

| Flag | Type | Default | Description |
|---|---|---|---|
| `--cache-budget-gb` | float | `None` (streaming disabled) | Resident expert memory cap (LRU-evicted) |
| `--prefetch-workers` | int | `8` | Threads for parallel expert reads |
| `--prefetch-ahead` | int | `0` | Layers to speculatively prefetch (0 = off) |
| `--pin-file` | str | `None` | JSON of hot experts to keep permanently resident |

### Module-level state

```python
_streaming_config: dict = {
    "cache_budget_gb": None,   # float or None
    "prefetch_workers": 8,
    "prefetch_ahead": 0,
    "pin_file": None,
    "_cache_ref": None,        # keeps ExpertCache alive (prevents GC)
}
```

### `main()` changes

1. `_check_mlx_lm_version()`
2. **Pre-parse streaming flags** using `argparse.ArgumentParser(add_help=False)` +
   `parse_known_args(sys.argv[1:])` → populate `_streaming_config`
3. **Strip streaming flags from `sys.argv`** so `mlx_lm.server` never sees them
4. `_patch_loader()`
5. `_mlx_lm_server_main()`

### `_tq_aware_load` changes

When `is_tq` is True:

```
if _streaming_config["cache_budget_gb"] is not None:
    model, tok, cache = load_streaming(
        model_path,
        cache_budget_gb=_streaming_config["cache_budget_gb"],
        fast=False,
        prefetch_workers=_streaming_config["prefetch_workers"],
        prefetch_ahead=_streaming_config["prefetch_ahead"],
        pin_file=_streaming_config["pin_file"],
    )
    _streaming_config["_cache_ref"] = cache  # prevent GC
    if return_config:
        return model, tok, cfg
    return model, tok
else:
    # existing resident path
    model, tok = load_turboquant(model_path, lazy=lazy)
    ...
```

### Data flow

```
turboquant-serve --model ./qwen3-35b-tq3 --cache-budget-gb 8 --port 8080
        │
        ▼
serve.py:main()
  1. _check_mlx_lm_version()
  2. Pre-parse → _streaming_config = {cache_budget_gb: 8.0, prefetch_workers: 8, ...}
  3. Strip streaming flags from sys.argv
  4. _patch_loader()
  5. _mlx_lm_server_main()   ← sees only --model and --port
        │
        ▼  (on model load)
_tq_aware_load(path, ..., return_config=False)
  1. _download() → local_path
  2. load_config() → cfg; is_tq = True
  3. cache_budget_gb = 8.0 → call load_streaming(...)
  4. _streaming_config["_cache_ref"] = cache
  5. return (model, tok)
```

---

## Error Handling

- `--cache-budget-gb` passed with non-TQ model → `stderr` warning, fall through to
  `_orig_load` (no crash)
- `load_streaming` failures (no MoE experts, bad path) → propagate naturally with
  existing error messages

---

## Testing

**Manual smoke test** (no automated test for the HTTP server layer):

1. `turboquant-serve --model <streaming-moe-path> --cache-budget-gb 8 --port 8080`
2. Verify `[stream] swapped N expert projections` in stderr
3. `curl http://localhost:8080/v1/chat/completions` → valid JSON response

**Unit-testable piece:**

Extract `_parse_streaming_args(argv)` as a standalone function returning
`(namespace, remaining_argv)`. This can be tested without a model.

---

## Usage

```bash
# Streaming MoE model (experts paged from disk)
turboquant-serve \
    --model ./qwen3-35b-a3b-tq3-g32 \
    --cache-budget-gb 8 \
    --port 8080

# With all tuning flags
turboquant-serve \
    --model ./qwen3-35b-a3b-tq3-g32 \
    --cache-budget-gb 8 \
    --prefetch-workers 8 \
    --prefetch-ahead 1 \
    --pin-file ./pin.json \
    --port 8080
```

Resident (non-streaming) models continue to work with no flags changed:

```bash
turboquant-serve --model ./nemotron-120b-tq3 --port 8080
```
