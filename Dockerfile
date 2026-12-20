# SGLang's Muse Glimmer 1.5 day-0 image (dev-cu13-muse-glimmer-15, PR #59492 at 871b8b40b, linux/arm64, CUDA 13)
# plus two patches, applied at build time:
# - the Muse tool parser keeps string parameters as text when the tool schema says string (tools/patch_muse_parser.py).
#   Without it an id like "546382" comes back as the number 546382.
# - faster prefill with the same math (tools/patch_muse_prefill.py): Marlin row blocks, SiLU*mul fused with the FP4
#   quant, residual add fused into the RMSNorm. Each has an env switch to turn it off.
ARG BASE=lmsysorg/sglang@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587
FROM ${BASE}

COPY tools/patch_muse_parser.py /tmp/patch_muse_parser.py
RUN python3 /tmp/patch_muse_parser.py /sgl-workspace/sglang/python/sglang/srt/function_call/muse_glimmer_detector.py \
 && python3 -c "import sglang.srt.function_call.muse_glimmer_detector as m; assert m._may_be_string({'type': 'string'})" \
 && rm /tmp/patch_muse_parser.py

COPY tools/patch_muse_prefill.py /tmp/patch_muse_prefill.py
RUN python3 /tmp/patch_muse_prefill.py \
 && python3 -c "import sglang.srt.models.muse_glimmer as m; assert m._MUSE_FUSED_ADD_NORM" \
 && rm /tmp/patch_muse_prefill.py
