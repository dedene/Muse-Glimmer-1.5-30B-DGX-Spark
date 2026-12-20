"""Faster Muse Glimmer prefill in SGLang, same math (only bf16/fp32 rounding differs). Applied at image build time.

1. Marlin row blocks (MARLIN_PREFILL_ROWS, default 1024, 0 = off). The attention projections are NVFP4 weights
   with BF16 activations, run by Marlin. For q_proj and the output gate (N 4096, K 6656) Marlin drops from ~80 to
   ~47 TFLOPS on GB10 above ~2K rows. Splitting a long prefill into blocks of rows keeps it at ~80; every row is
   computed the same way.
2. SiLU*mul fused with the FP4 quantization of the down_proj input (SGLang's own kernel, which Llama and Qwen use;
   SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1 = off). Saves writing and re-reading the 19968-wide activation in BF16.
3. Residual add fused into the next RMSNorm (MUSE_FUSED_ADD_NORM, default 1, 0 = off). Glimmer normalises both
   sublayer outputs before adding them (sandwich norm); the add and the norm that follows become one kernel.
"""
import pathlib
import sys

import sglang

srt = pathlib.Path(sglang.__file__).parent / "srt"


def replace(path, old, new, count=1):
    s = path.read_text()
    if s.count(old) != count:
        sys.exit(f"{path.name}: expected {count}x {old[:60]!r}, found {s.count(old)}")
    path.write_text(s.replace(old, new))


# 1. Marlin row blocks
quant = srt / "layers/quantization/modelopt_quant.py"
s = quant.read_text()
start = s.index("class ModelOptNvFp4A16LinearMethod")
old = """    ) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            input=x,"""
new = """    ) -> torch.Tensor:
        n, k = layer.output_size_per_partition, layer.input_size_per_partition
        rows = _MARLIN_PREFILL_ROWS
        if rows > 0 and x.dim() == 2 and x.shape[0] > 2 * rows and 2048 <= n < k:
            return torch.cat([self.apply(layer, x[i : i + rows], bias) for i in range(0, x.shape[0], rows)])
        return apply_fp4_marlin_linear(
            input=x,"""
i = s.index(old, start)
s = s[:i] + new + s[i + len(old):]
s = s.replace(
    "import logging\n",
    'import logging\nimport os\n\n_MARLIN_PREFILL_ROWS = int(os.environ.get("MARLIN_PREFILL_ROWS", "1024"))\n',
    1,
)
quant.write_text(s)

# 2. + 3. in the model file
model = srt / "models/muse_glimmer.py"
replace(
    model,
    "from sglang.srt.layers.quantization.base_config import QuantizationConfig\n",
    "from sglang.srt.layers.quantization.base_config import QuantizationConfig\n"
    "from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (\n"
    "    can_run_silu_fp4_quant_fusion,\n"
    "    maybe_enable_silu_fp4_quant_fusion,\n"
    "    silu_and_mul_fp4_quant,\n"
    ")\n",
)
replace(
    model,
    "from torch import nn\n",
    'from torch import nn\n\n_MUSE_FUSED_ADD_NORM = os.environ.get("MUSE_FUSED_ADD_NORM", "1") != "0"\n',
)
if "\nimport os\n" not in model.read_text():
    replace(model, "import torch\nfrom torch import nn\n", "import os\n\nimport torch\nfrom torch import nn\n")

replace(
    model,
    """        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
""",
    """        self.act_fn = SiluAndMul()
        self._enable_silu_fp4_quant_fusion = False
        self._masked_m_cache: dict = {}
        self._down_input_scale_inv_1d = None
        maybe_enable_silu_fp4_quant_fusion(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        if can_run_silu_fp4_quant_fusion(self, gate_up):
            x = silu_and_mul_fp4_quant(self, gate_up)
        else:
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
""",
)

replace(
    model,
    """        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = residual + self.post_attn_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.post_ffn_norm(hidden_states)
        return hidden_states
""",
    """        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Returns (hidden_states, residual); their sum is the layer output. residual is None when the add is not
        # fused (MUSE_FUSED_ADD_NORM=0), then hidden_states is the whole output, as before.
        if not _MUSE_FUSED_ADD_NORM:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attn(positions, hidden_states, forward_batch)
            hidden_states = residual + self.post_attn_norm(hidden_states)

            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + self.post_ffn_norm(hidden_states)
            return hidden_states, None

        # The fused kernels add into residual in place: copy the embeddings so they stay intact.
        if residual is None:
            residual = hidden_states.clone()
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states, residual = self.post_attention_layernorm(
            self.post_attn_norm(hidden_states), residual
        )
        hidden_states = self.mlp(hidden_states)
        return self.post_ffn_norm(hidden_states), residual
""",
)

replace(
    model,
    """        aux_hidden_states = []
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                aux_hidden_states.append(hidden_states)
            hidden_states = layer(positions, hidden_states, forward_batch)

        hidden_states = self.norm(hidden_states)
""",
    """        aux_hidden_states = []
        residual = None
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                aux_hidden_states.append(
                    hidden_states if residual is None else hidden_states + residual
                )
            hidden_states, residual = layer(
                positions, hidden_states, forward_batch, residual
            )

        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
""",
)
print("patched", quant, model)
