# SGLang's Muse Glimmer 1.5 day-0 image (dev-cu13-muse-glimmer-15, PR #59492 at 871b8b40b, linux/arm64, CUDA 13)
# plus one fix, applied at build time: the Muse tool parser keeps string parameters as text when the tool schema
# says string (tools/patch_muse_parser.py). Without it an id like "546382" comes back as the number 546382.
ARG BASE=lmsysorg/sglang@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587
FROM ${BASE}

COPY tools/patch_muse_parser.py /tmp/patch_muse_parser.py
RUN python3 /tmp/patch_muse_parser.py /sgl-workspace/sglang/python/sglang/srt/function_call/muse_glimmer_detector.py \
 && python3 -c "import sglang.srt.function_call.muse_glimmer_detector as m; assert m._may_be_string({'type': 'string'})" \
 && rm /tmp/patch_muse_parser.py
