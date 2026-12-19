#!/usr/bin/env bash
# Fetch Meta's pinned NVFP4 checkpoint (17.4 GB) and the NVFP4 DFlash-2 drafter (1.9 GB) into /models. Resumable: the
# hf CLI skips files it already has and checks each LFS file's sha256. A later start is a no-op once both revision
# stamps match.
set -euo pipefail

fetch() {  # fetch <repo> <revision> <dir under /models> <file that must exist>
  local repo=$1 rev=$2 dest=/models/$3 stamp=/models/.$3.revision
  if [[ -f $stamp && $(<"$stamp") == "$repo $rev" && -f $dest/$4 ]]; then
    echo "present $repo@$rev"
    return 0
  fi
  rm -f "$stamp"
  echo "downloading $repo@$rev"
  hf download "$repo" --revision "$rev" --local-dir "$dest"
  printf '%s %s\n' "$repo" "$rev" >"$stamp"
  echo "verified $repo@$rev"
}

# Keep these directory names in step with tools/serve.sh.
fetch "${MODEL_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}" "${MODEL_REVISION:-10be8b0abc62ea899ac715f7d9ad29517b203604}" \
  main model.safetensors.index.json
case ${SPEC:-dflash} in
  dflash) fetch "${DRAFT_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}" \
    "${DRAFT_REVISION:-29586efd3008f8df8f0c6fd573ec283e3cd85e43}" assistant model.safetensors ;;
  none) ;;
  *) echo "SPEC must be dflash or none (got ${SPEC})" >&2; exit 1 ;;
esac
exit 0
