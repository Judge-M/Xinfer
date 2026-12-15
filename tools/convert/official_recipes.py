"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from .model import LogicalSource
from .methods import (
    AuxiliaryValue,
    cast_direct,
    fp8_row_maxabs,
    fp8_block_maxabs,
    grouped_mse,
    import_encoded,
    stored_scale_mse,
)
from .recipe import AuxiliaryReference
from .sources.fp8_block import fp8_block_source
from .sources.modelopt_nvfp4 import ModelOptNvfp4
from .sources.safetensors import tensor_source

Q3 = "q3_g64_fp16"
Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"

_Q4_GATE_VALUE_LAYERS = frozenset({59, 35, 63, 51, 55, 39, 19})
_Q4_VALUE_Z_LAYERS = frozenset({
    57, 58, 61, 56, 60, 53, 50, 48, 45, 42, 46, 49,
    37, 54, 9, 0, 30, 16, 34, 41, 17, 20, 18, 40,
})


def _assign(recipe, name, format, *, source=None):
    method = grouped_mse if format in (Q3, Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe, *, mtp_format=Q8):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            fmt = mtp_format if name.startswith("mtp/") else Q8
            _assign(recipe, name, fmt)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def _dense_groupwise_5080(model, recipe):
    """16 GB RTX 5080 mixed Q3/Q4/Q5/Q8 recipe (~3.95 BPW) for Qwen3.6/3.8-27B."""
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe, mtp_format=Q5)
    _assign(recipe, "text/token_embedding", Q5)
    _assign(recipe, "text/output_head", Q4)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/mlp/gate", "/mlp/up")):
            format = Q3
        elif name.endswith(("/mlp/down", "/attention/output", "/gdn/output")):
            format = Q4
        elif name.endswith(("/attention/query", "/attention/key", "/gdn/query", "/gdn/key")):
            format = Q4
        elif layer in _Q4_GATE_VALUE_LAYERS and name.endswith(
            ("/attention/gate", "/attention/value")
        ):
            format = Q4
        elif layer in _Q4_VALUE_Z_LAYERS and name.endswith(("/gdn/value", "/gdn/z")):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)
    # Keep Q4/Q5 projection splits paired as (query, key) + (gate, value) / (value, z) even on
    # layers where both halves use Q4, matching kQ4Q5SplitN7168N7168K5120 / kQ4Q5SplitN4096N12288K5120.
    for layer_idx, kind in enumerate(model.config["layer_types"]):
        p = f"text/layers/{layer_idx}/"
        if kind == "full_attention":
            recipe.group((p + "attention/query", p + "attention/key"))
            recipe.group((p + "attention/gate", p + "attention/value"))
        else:
            recipe.group((p + "gdn/query", p + "gdn/key"))
            recipe.group((p + "gdn/value", p + "gdn/z"))


def qwen3_6_27b_5080(model, recipe, sources):
    _dense_groupwise_5080(model, recipe)


def qwen3_8_27b_5080(model, recipe, sources):
    _dense_groupwise_5080(model, recipe)


def _qwen3_5_small(model, recipe, *, mlp_gate_up, mlp_down, attn_out=None):
    """Compact groupwise recipe for 2B/4B/9B Qwen3.5 models targeting 8-12 GB Blackwell GPUs."""
    attn_out = attn_out or mlp_down
    recipe.place("text/*", (0,))
    _optional(model, recipe, mtp_format=Q5)
    _assign(recipe, "text/token_embedding", Q5)
    _assign(recipe, "text/output_head", Q4)
    role_formats = {
        "/attention/query": Q8,
        "/attention/key": Q8,
        "/attention/gate": Q8,
        "/attention/value": Q8,
        "/attention/output": attn_out,
        "/gdn/query": Q8,
        "/gdn/key": Q8,
        "/gdn/value": Q8,
        "/gdn/z": Q8,
        "/gdn/output": attn_out,
        "/mlp/gate": mlp_gate_up,
        "/mlp/up": mlp_gate_up,
        "/mlp/down": mlp_down,
    }
    for name in model.parameters:
        if not name.startswith("text/layers/"):
            continue
        for suffix, fmt in role_formats.items():
            if name.endswith(suffix):
                _assign(recipe, name, fmt)
                break


def qwen3_5_2b_8gb(model, recipe, sources):
    _qwen3_5_small(model, recipe, mlp_gate_up=Q8, mlp_down=Q8, attn_out=Q8)


def qwen3_5_4b_8gb(model, recipe, sources):
    _qwen3_5_small(model, recipe, mlp_gate_up=Q4, mlp_down=Q5, attn_out=Q5)


def qwen3_5_9b_12gb(model, recipe, sources):
    _qwen3_5_small(model, recipe, mlp_gate_up=Q4, mlp_down=Q5, attn_out=Q5)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_flash_next(model, recipe, sources):
    """Qwen4Exp: NVIDIA NVFP4/FP8 expert banks, Q8 projections and paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        nvidia_mtp="preserve_e4m3fn_codes_bf16_block128x128_scales",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_hidden_layers": 48,
        "num_experts": 512,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [2500012, 160],
        "ple_embed_dim": 2560,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(48)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen3_8_flash_next requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2560, 640, 512
    width = h * intermediate
    nvidia = ModelOptNvfp4(sources["nvidia"])
    controls = []
    covered = set()
    for layer in range(48):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvidia.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvidia.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVIDIA source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (48, 2), b"".join(controls)),
    )
    for layer in range(48):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors",
                        2 * layer + int(role == "down"),
                        2 * layer + int(role == "down") + 1,
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.source_factory is not None:
                recipe.assign(name, source=model.source(name, nvidia.store))
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    nvidia.store,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )


def _bank_expert_slice(source, rows: int, cols: int, offset: int) -> LogicalSource:
    return LogicalSource(
        (rows, cols),
        f"{source.label}[{offset}:{offset + rows * cols}]",
        lambda begin, end, src=source, base=offset: src.values(
            base + begin, base + end
        ),
    )


def _pack_groupwise_moe_banks(
    model,
    recipe,
    prefix: str,
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    gate_up_format: str,
    down_format: str,
    order_prefix: tuple[int, ...],
):
    width = hidden * intermediate
    gate_up_parts, down_parts = [], []
    for expert in range(experts):
        first, last = expert * width, (expert + 1) * width
        for role in ("gate", "up"):
            gate_up_parts.append(
                (
                    prefix + role,
                    first,
                    last,
                    _bank_expert_slice(
                        model.parameters[prefix + role].source,
                        intermediate,
                        hidden,
                        first,
                    ),
                )
            )
        down_parts.append(
            (
                prefix + "down",
                first,
                last,
                _bank_expert_slice(
                    model.parameters[prefix + "down"].source,
                    hidden,
                    intermediate,
                    first,
                ),
            )
        )
    for parts, shape, fmt, idx in (
        (gate_up_parts, (experts * 2 * intermediate, hidden), gate_up_format, 0),
        (down_parts, (experts * hidden, intermediate), down_format, 1),
    ):
        recipe.parent(
            parts,
            shape=shape,
            format=fmt,
            layout="row_split_k128_v1",
            method=grouped_mse,
            order=(*order_prefix, idx),
        )


def qwen4_35b_a3b(model, recipe, sources):
    """Qwen4-35B-A3B: Q4/Q5 routed experts (GPU+RAM offload), Q8 dense/shared, DirectStorage NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_embed_dim": 2048,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(40)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen4_35b_a3b requires {key}={value!r}")

    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))

    # Vision uses the same groupwise-int profile as Qwen3.5/Qwen3.8.
    for name, parameter in model.parameters.items():
        if not name.startswith("vision/") or not parameter.projection:
            continue
        if name == "vision/patch_embedding":
            fmt = Q6
        elif name.startswith("vision/merger/"):
            fmt = Q8
        elif name.endswith(
            ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
        ):
            fmt = Q4
        else:
            fmt = Q5
        _assign(recipe, name, fmt)

    # text/token_embedding remains BF16 as required by Qwen4Exp weight loading.
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/key",
                "/attention/value",
                "/attention/index_query",
                "/attention/index_key",
                "/attention/output",
                "/ple/key",
                "/ple/value",
                "/moe/shared/gate",
                "/moe/shared/up",
                "/moe/shared/down",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2048, 512, 256
    for layer in range(40):
        moe_prefix = f"text/layers/{layer}/moe/"
        recipe.group((moe_prefix + "router", moe_prefix + "shared_score"))
        recipe.group((moe_prefix + "shared/gate", moe_prefix + "shared/up"))
        _pack_groupwise_moe_banks(
            model,
            recipe,
            moe_prefix + "experts/",
            experts=experts,
            hidden=h,
            intermediate=intermediate,
            gate_up_format=Q4,
            down_format=Q5,
            order_prefix=(3, layer),
        )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if not name.startswith("mtp/") or not parameter.projection:
                continue
            if name in ("mtp/fc_embedding", "mtp/fc_hidden") or name.endswith(
                (
                    "/attention/query",
                    "/attention/output_gate",
                    "/attention/key",
                    "/attention/value",
                    "/attention/index_query",
                    "/attention/index_key",
                    "/attention/output",
                    "/moe/shared/gate",
                    "/moe/shared/up",
                    "/moe/shared/down",
                )
            ):
                _assign(recipe, name, Q8)
        mtp_moe = "mtp/layers/0/moe/"
        recipe.group((mtp_moe + "router", mtp_moe + "shared_score"))
        recipe.group((mtp_moe + "shared/gate", mtp_moe + "shared/up"))
        _pack_groupwise_moe_banks(
            model,
            recipe,
            mtp_moe + "experts/",
            experts=experts,
            hidden=h,
            intermediate=intermediate,
            gate_up_format=Q4,
            down_format=Q5,
            order_prefix=(2, 1),
        )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )


def _glm_dflash2(model, recipe, *, quantize: bool = False):
    if "dflash2" not in model.components:
        return
    for role in ("token_embedding", "output_head"):
        recipe.share("dflash2/" + role, "text/" + role)
    recipe.place("dflash2/*", (2, 2))
    config = model.components["dflash2"]["config"]
    if quantize:
        _assign(recipe, "dflash2/feature_projection", Q5)
    for layer in range(config["num_hidden_layers"]):
        prefix = f"dflash2/layers/{layer}/attention/"
        recipe.group(tuple(prefix + role for role in ("key", "value", "query")))
        if quantize:
            for role in ("key", "value", "query", "output"):
                _assign(recipe, prefix + role, Q8)
            mlp_prefix = f"dflash2/layers/{layer}/mlp/"
            _assign(recipe, mlp_prefix + "gate", Q5)
            _assign(recipe, mlp_prefix + "up", Q5)
            _assign(recipe, mlp_prefix + "down", Q8)
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def _glm5next_impl(model, recipe, sources, *, rtx5080: bool = False):
    """NVIDIA Main NVFP4; Q8 (or Q4/Q5 for 16GB RTX 5080) dense/attention projections."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next requires GLM5Next mathematics")
    cfg = model.config
    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    recipe.provenance.update(
        mapping="glm5next_5080" if rtx5080 else "glm5next",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        convolution_order="tap_then_qkv_channels",
        mla_prepare_order="latent_index_key_pool_gate_query_a_index_weight",
        mla_factor_order="head_channel_latent",
    )
    if rtx5080:
        if "text/output_head" in model.parameters:
            _assign(recipe, "text/output_head", Q5)
    for name, parameter in model.parameters.items():
        if name.startswith("text/") and "/mlp/" in name and parameter.projection:
            recipe.assign(
                name, format="nvfp4", method=import_encoded, activation_policy="AllowA4"
            )
        elif name.startswith(("text/", "mtp/")) and (
            name.endswith(
                (
                    "/kda/query",
                    "/kda/key",
                    "/kda/value",
                    "/kda/output",
                    "/attention/output",
                )
            )
            or "/moe/shared/" in name
        ):
            if rtx5080 and name.startswith("text/"):
                fmt = (
                    Q5
                    if name.endswith(("/kda/output", "/attention/output", "/moe/shared/down"))
                    else Q4
                )
            else:
                fmt = Q8
            _assign(recipe, name, fmt)
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe, quantize=rtx5080)
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    nvidia = ModelOptNvfp4(sources["base"])
    for layer, kind in enumerate(cfg["mlp_layer_types"]):
        if kind != "dense":
            continue
        prefix = f"model.language_model.layers.{layer}.mlp."
        if nvidia.scales(prefix + "gate_proj") != nvidia.scales(prefix + "up_proj"):
            raise ValueError(f"layer {layer}: dense gate/up multipliers differ")
    controls = []
    layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    width = h * intermediate
    for ordinal, layer in enumerate(layers):
        p = f"text/layers/{layer}/moe/experts/"
        gate_up_parts, down_parts = [], []
        layer_inputs = None
        for expert in range(experts):
            refs, scalars = {}, {}
            for role in ("gate", "up", "down"):
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                refs[role] = nvidia.matrix(
                    prefix, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(prefix)
            if scalars["gate"] != scalars["up"]:
                raise ValueError(
                    f"layer {layer} expert {expert}: gate/up multipliers differ"
                )
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(f"layer {layer}: expert activation multipliers differ")
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    if layers:
        recipe.auxiliary_tensor(
            "expert_activation_divisors",
            AuxiliaryValue("fp32", (len(layers), 2), b"".join(controls)),
        )
        for ordinal, layer in enumerate(layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_divisor": AuxiliaryReference(
                            "expert_activation_divisors",
                            2 * ordinal + int(role == "down"),
                            2 * ordinal + int(role == "down") + 1,
                        )
                    },
                )
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts, down_parts = [], []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = tensor_source(
                    sources["base"],
                    f"model.language_model.layers.{cfg['num_hidden_layers']}.mlp.experts.{expert}.{role}_proj.weight",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=fp8_block_maxabs,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name, model.parameters[name].inputs[0], activation_policy="AllowA8"
            )


def glm5next(model, recipe, sources):
    """NVIDIA Main NVFP4, Q8 projections/shared FFN and block-FP8 MTP experts."""
    _glm5next_impl(model, recipe, sources, rtx5080=False)


def glm5next_5080(model, recipe, sources):
    """16 GiB Blackwell GLM5Next: Q4/Q5 dense/attention weights + NVFP4 NVMe-mapped experts."""
    _glm5next_impl(model, recipe, sources, rtx5080=True)


def glm5next_fp4_local(model, recipe, sources):
    """Preserve native FP4-Local encodings and their calibrated activation contracts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next_fp4_local requires GLM5Next mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="glm5next",
        source_representation="modelopt_native",
        convolution_order="tap_then_qkv_channels",
    )
    for name, parameter in model.parameters.items():
        format = parameter.source.encoding()
        if format is None:
            continue
        if format not in ("nvfp4_mul", "mxfp8", "fp8_e4m3fn_block128x128_fp32"):
            raise ValueError(f"{name}: expected a native FP4-Local source")
        policy = "AllowA8" if format == "mxfp8" else "A16Only"
        if format == "nvfp4_mul" and name.startswith("text/"):
            policy = "AllowA4"
        recipe.assign(
            name, format=format, method=import_encoded, activation_policy=policy
        )
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component, order in (("vision", 1), ("mtp", 2)):
        if component in model.components:
            recipe.place(component + "/*", (order, 0))

    for layer, kind in enumerate(cfg["layer_types"]):
        if kind != "deepseek_sparse_attention":
            continue
        p = f"text/layers/{layer}/attention/"
        recipe.group(tuple(p + role for role in ("latent", "query_a")))
        recipe.group(
            tuple(p + role for role in ("index_key", "pool_gate", "index_weight"))
        )
        recipe.separate((p + "query_b", p + "index_query"))
    if "mtp" in model.components:
        p = "mtp/layers/0/attention/"
        recipe.group(
            tuple(
                p + role for role in ("latent", "index_key", "query_a", "index_weight")
            )
        )
        recipe.separate(p + "pool_gate")
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    main_layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    layers = [
        (f"text/layers/{layer}/moe/experts/", (3, layer), True) for layer in main_layers
    ]
    if "mtp" in model.components:
        layers.append(("mtp/layers/0/moe/experts/", (2, 1), False))
    controls = []
    for p, placement, calibrated in layers:
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(
                f"{p}: native expert bank must retain individual matrix sources"
            )
        gu, down, inputs = [], [], [[], []]
        for expert in range(experts):
            first, last = expert * intermediate * h, (expert + 1) * intermediate * h
            gate, up = matrices["gate"][expert], matrices["up"][expert]
            if gate.weight_scale() != up.weight_scale():
                raise ValueError(f"{p}{expert}: gate/up weight multipliers differ")
            for role in ("gate", "up"):
                gu.append((p + role, first, last, matrices[role][expert]))
            down.append((p + "down", first, last, matrices["down"][expert]))
            if calibrated:
                value = matrices["down"][expert]
                if any(source.activation_scale is None for source in (gate, up, value)):
                    raise ValueError(
                        f"{p}{expert}: missing native activation multiplier"
                    )
                if gate.activation_scale() != up.activation_scale():
                    raise ValueError(
                        f"{p}{expert}: gate/up activation multipliers differ"
                    )
                inputs[0].append(gate.activation_scale())
                inputs[1].append(value.activation_scale())
        if calibrated:
            controls.extend(inputs[0] + inputs[1])
        for parts, shape, order in (
            (gu, (experts, 2 * intermediate, h), 0),
            (down, (experts, h, intermediate), 1),
        ):
            native = parts[0][3].native_planes
            layout = (
                native.layout
                if native is not None
                else "batched_block_scale_k16_m128x4_v1"
            )
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4_mul",
                method=import_encoded,
                layout=layout,
                order=(*placement, order),
            )
    if main_layers:
        recipe.auxiliary_tensor(
            "expert_activation_multipliers",
            AuxiliaryValue("fp32", (len(main_layers), 2, experts), b"".join(controls)),
        )
        for ordinal, layer in enumerate(main_layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                begin = (2 * ordinal + int(role == "down")) * experts
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_multiplier": AuxiliaryReference(
                            "expert_activation_multipliers", begin, begin + experts
                        )
                    },
                )


def inkling2(model, recipe, sources):
    """Preserve native Inkling-2 BF16/NVFP4_MUL/MXFP8 representations and layouts."""
    if model.config["architectures"] != ["Inkling2ForCausalLM"]:
        raise ValueError("inkling2 requires Inkling2 mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="inkling2_v1",
        moe_w13_order="deinterleaved_gate_then_up",
        vocab_padding="truncated_64_aligned_zero_padded",
        dspark_fold="offline_fp64_unembed_hidden_out",
    )
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1, 0))
    if "dspark" in model.components:
        for role in ("token_embedding", "embed_norm", "output_head"):
            recipe.share("dspark/" + role, "text/" + role)
        recipe.place("dspark/*", (2, 0))

    h = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    experts = cfg["n_routed_experts"]
    width = h * intermediate
    for layer in range(cfg["num_hidden_layers"]):
        p = f"text/layers/{layer}/moe/experts/"
        gate_param = model.parameters[p + "gate"]
        fmt = gate_param.direct_format
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(f"{p}: expert bank must retain individual matrix sources")
        gu_parts, down_parts = [], []
        for expert in range(experts):
            first, last = expert * width, (expert + 1) * width
            for role in ("gate", "up"):
                gu_parts.append((p + role, first, last, matrices[role][expert]))
            down_parts.append((p + "down", first, last, matrices["down"][expert]))
        if fmt == "nvfp4_mul":
            method, layout, policy = (
                import_encoded,
                "batched_block_scale_k16_m128x4_v1",
                "A16Only",
            )
        elif fmt == "mxfp8":
            method, layout, policy = import_encoded, "row_group_scale_v1", "AllowA8"
        elif fmt == "bf16":
            method, layout, policy = cast_direct, "contiguous_le_v1", "A16Only"
        else:
            raise ValueError(f"{p}: unsupported expert format {fmt!r}")
        for parts, shape, order in (
            (gu_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format=fmt,
                method=method,
                layout=layout,
                order=(3, layer, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            for input_name in model.parameters[name].inputs:
                recipe.use(name, input_name, activation_policy=policy)


RECIPES = {
    "glm5next": glm5next,
    "glm5next_5080": glm5next_5080,
    "glm5next_fp4_local": glm5next_fp4_local,
    "inkling2": inkling2,
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_5080": qwen3_6_27b_5080,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_5080": qwen3_8_27b_5080,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_5_2b_8gb": qwen3_5_2b_8gb,
    "qwen3_5_4b_8gb": qwen3_5_4b_8gb,
    "qwen3_5_9b_12gb": qwen3_5_9b_12gb,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_8_flash_next": qwen3_8_flash_next,
    "qwen4_35b_a3b": qwen4_35b_a3b,
}
