"""OpenAI-compatible HTTP server for TurboQuant-quantized MLX models.

Wraps `mlx_lm.server` and patches its loader so that models whose
config.json declares `quantization.mode == "turboquant"` are loaded
through `turboquant_mlx.generate.load_turboquant` (which knows how to
build PolarQuantizedLinear / PolarQuantizedSwitchLinear modules) rather
than mlx-core's built-in quantizer (which only knows affine/mxfp4/etc.
and crashes on `mode = "turboquant"`).

Non-TurboQuant models pass straight through to the standard mlx-lm
loader, so this server works as a drop-in replacement for
`mlx_lm.server` regardless of model type.

Usage:
    turboquant-serve --model manjunathshiva/Nemotron-3-Super-120B-A12B-tq3
    turboquant-serve --model <path> --host 0.0.0.0 --port 8080

All flags forward to `mlx_lm.server`; see `--help`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request

_MIN_MLX_LM = (0, 31, 3)

_streaming_config: dict = {
    "cache_budget_gb": None,
    "prefetch_workers": 8,
    "prefetch_ahead": 0,
    "pin_file": None,
    "_cache_ref": None,
}


def _parse_streaming_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Pre-parse streaming flags from argv, returning (namespace, remaining_argv).

    Uses parse_known_args so unrecognized flags (mlx_lm.server flags) are
    returned in remaining_argv rather than causing an error.
    """
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--cache-budget-gb", type=float, default=None)
    p.add_argument("--prefetch-workers", type=int, default=8)
    p.add_argument("--prefetch-ahead", type=int, default=0)
    p.add_argument("--pin-file", default=None)
    p.add_argument("--warmup-prompt", default=None,
                   help="Text to pre-cache on startup (avoids cold-start latency on first request).")
    p.add_argument("--warmup-file", default=None,
                   help="File whose contents are used as the warmup prompt.")
    return p.parse_known_args(argv)


def _check_mlx_lm_version() -> None:
    try:
        import mlx_lm
    except ImportError:
        sys.stderr.write(
            "ERROR: mlx-lm is not installed. Install with:\n"
            "    pip install 'mlx-lm>=0.31.3'\n"
        )
        sys.exit(1)

    raw = getattr(mlx_lm, "__version__", "0.0.0")
    parts = raw.split(".")
    try:
        version = tuple(int(p.split("+")[0].split("-")[0]) for p in parts[:3])
    except ValueError:
        return

    if version < _MIN_MLX_LM:
        need = ".".join(str(x) for x in _MIN_MLX_LM)
        sys.stderr.write(
            f"ERROR: mlx-lm {raw} is too old to load TurboQuant weights.\n"
            f"Nemotron-H latent-MoE projections (fc1_latent_proj / fc2_latent_proj)\n"
            f"and the MTP head landed in mlx-lm {need}. Upgrade with:\n"
            f"    pip install -U 'mlx-lm>={need}'\n"
        )
        sys.exit(1)


def _patch_loader() -> None:
    """Replace `mlx_lm.server.load` with a TurboQuant-aware wrapper.

    The server calls the bare name `load(...)` after `from .utils import
    load`, so patching the binding inside `mlx_lm.server` is what we need.
    We also patch `mlx_lm.utils.load` for any other callers that import
    from utils directly.
    """
    import mlx_lm.server as _server_mod
    import mlx_lm.utils as _utils_mod
    from mlx_lm.utils import _download, load_config

    _orig_load = _utils_mod.load

    # Importing turboquant_mlx.compat applies upstream shims (e.g. the
    # NemotronHConfig MLP-block-type patch) before any model loads.
    import turboquant_mlx.compat  # noqa: F401
    from turboquant_mlx.generate import load_turboquant

    def _tq_aware_load(
        path_or_hf_repo,
        tokenizer_config=None,
        model_config=None,
        adapter_path=None,
        lazy=False,
        return_config=False,
        revision=None,
    ):
        model_path = _download(path_or_hf_repo, revision=revision)
        cfg = load_config(model_path)
        is_tq = cfg.get("quantization", {}).get("mode") == "turboquant"

        if not is_tq:
            if _streaming_config["cache_budget_gb"] is not None:
                sys.stderr.write(
                    "WARNING: --cache-budget-gb ignored for non-TurboQuant model\n"
                )
            return _orig_load(
                path_or_hf_repo,
                tokenizer_config=tokenizer_config,
                model_config=model_config,
                adapter_path=adapter_path,
                lazy=lazy,
                return_config=return_config,
                revision=revision,
            )

        if adapter_path is not None:
            sys.stderr.write(
                "WARNING: --adapter-path is not supported for TurboQuant "
                "models; ignoring.\n"
            )

        if _streaming_config["cache_budget_gb"] is not None:
            from turboquant_mlx.stream.loader import load_streaming
            sys.stderr.write(
                f"[turboquant-serve] Loading TurboQuant model (streaming) from {model_path}\n"
            )
            model, tok, cache = load_streaming(
                str(model_path),
                cache_budget_gb=_streaming_config["cache_budget_gb"],
                prefetch_workers=_streaming_config["prefetch_workers"],
                prefetch_ahead=_streaming_config["prefetch_ahead"],
                pin_file=_streaming_config["pin_file"],
            )
            _streaming_config["_cache_ref"] = cache
        else:
            sys.stderr.write(
                f"[turboquant-serve] Loading TurboQuant model from {model_path}\n"
            )
            model, tok = load_turboquant(model_path, lazy=lazy)

        if return_config:
            return model, tok, cfg
        return model, tok

    _server_mod.load = _tq_aware_load
    _utils_mod.load = _tq_aware_load


def _get_server_port(argv: list[str]) -> int:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--port", type=int, default=8080)
    ns, _ = p.parse_known_args(argv)
    return ns.port


def _run_warmup(prompt: str, port: int) -> None:
    url_base = f"http://127.0.0.1:{port}"
    sys.stderr.write("[turboquant-serve] Warmup: waiting for server ready...\n")
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{url_base}/v1/models", timeout=2)
            break
        except Exception:
            time.sleep(1)
    else:
        sys.stderr.write("[turboquant-serve] Warmup aborted: server not ready after 60s\n")
        return

    sys.stderr.write(f"[turboquant-serve] Warming up prompt cache ({len(prompt)} chars)...\n")
    t0 = time.time()
    data = json.dumps({"prompt": prompt, "max_tokens": 1, "temperature": 0.0}).encode()
    req = urllib.request.Request(
        f"{url_base}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(req, timeout=600)
        sys.stderr.write(f"[turboquant-serve] Warmup complete in {time.time() - t0:.1f}s\n")
    except Exception as e:
        sys.stderr.write(f"[turboquant-serve] Warmup failed: {e}\n")


def main() -> None:
    _check_mlx_lm_version()

    # Pre-parse streaming flags before mlx_lm.server sees sys.argv.
    # parse_known_args returns unrecognized flags in `remaining` so mlx_lm.server
    # can handle its own flags without erroring on ours.
    ns, remaining = _parse_streaming_args(sys.argv[1:])
    _streaming_config["cache_budget_gb"] = ns.cache_budget_gb
    _streaming_config["prefetch_workers"] = ns.prefetch_workers
    _streaming_config["prefetch_ahead"] = ns.prefetch_ahead
    _streaming_config["pin_file"] = ns.pin_file
    sys.argv[1:] = remaining

    warmup_prompt = ns.warmup_prompt
    if ns.warmup_file is not None:
        with open(ns.warmup_file) as fh:
            warmup_prompt = fh.read()

    _patch_loader()

    from mlx_lm.server import main as _mlx_lm_server_main

    sys.stderr.write(
        "TurboQuant-MLX serve  ·  OpenAI-compatible HTTP server "
        "(backend: mlx_lm.server, TurboQuant-aware loader)\n"
    )
    if ns.cache_budget_gb is not None:
        sys.stderr.write(
            f"[turboquant-serve] Streaming mode: "
            f"cache_budget_gb={ns.cache_budget_gb:.1f}, "
            f"prefetch_workers={ns.prefetch_workers}, "
            f"prefetch_ahead={ns.prefetch_ahead}"
            + (f", pin_file={ns.pin_file}" if ns.pin_file else "")
            + "\n"
        )
    if warmup_prompt:
        port = _get_server_port(remaining)
        threading.Thread(
            target=_run_warmup, args=(warmup_prompt, port), daemon=True
        ).start()

    _mlx_lm_server_main()


if __name__ == "__main__":
    main()
