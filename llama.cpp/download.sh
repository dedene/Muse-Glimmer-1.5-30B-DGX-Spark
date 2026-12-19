#!/usr/bin/env bash
# Fetch the pinned Muse Glimmer 1.5 GGUF, plus the DFlash-2 drafter (SPEC=dflash) and the vision projector
# (VISION=on), into /models. Resumable, sha256 checked. A later start is a no-op once the revision stamps match.
set -euo pipefail

dest=/models
model_id=${MODEL_ID:-meta-models/Muse-Glimmer-1.5-30B-GGUF}
revision=${MODEL_REVISION:-916bf4e6737f6e99751310a7d4c569f21da516aa}

# sha256 of each file at the pinned revision (Hugging Face LFS oid).
declare -A SHA=(
  [Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf]=ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
  [dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf]=f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2
  [mmproj-Muse-Glimmer-1.5-30B-INT4.gguf]=7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827
)

curl_fetch() {
  local url=$1 path=$2
  local -a args=(-fL --retry 8 --retry-delay 2 --retry-all-errors -C - --output "$path")
  [[ -n ${HF_TOKEN:-} ]] && args+=(-H "Authorization: Bearer ${HF_TOKEN}")
  curl "${args[@]}" "$url"
}

sum() { sha256sum "$1" | awk 'NR==1 { print $1 }'; }

fetch() {
  local name=$1 expect=${SHA[$1]}
  local path=$dest/$name stamp=$dest/.$name.sha256 url="https://huggingface.co/${model_id}/resolve/${revision}/${name}"
  if [[ -f $stamp && $(<"$stamp") != "$revision $expect" ]]; then
    echo "revision changed, re-downloading $name"
    rm -f "$path" "$stamp"
  fi
  if [[ -f $path && -f $stamp ]]; then
    echo "present $name"
    return
  fi
  mkdir -p "$dest"
  # A complete file without a stamp (copied in, or an interrupted check) is checked rather than fetched again.
  if [[ ! -f $path ]] || [[ $(sum "$path") != "$expect" ]]; then
    echo "downloading $name"
    curl_fetch "$url" "$path"
    if [[ $(sum "$path") != "$expect" ]]; then
      echo "checksum mismatch for $name, downloading again" >&2
      rm -f "$path"
      curl_fetch "$url" "$path"
      [[ $(sum "$path") == "$expect" ]] || { echo "checksum mismatch for $name" >&2; exit 1; }
    fi
  fi
  printf '%s %s\n' "$revision" "$expect" >"$stamp"
  echo "verified $name"
}

# Keep these file names in step with tools/serve.sh.
fetch Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
case ${SPEC:-dflash} in
  dflash | dflash+ngram) fetch dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ;;
  none) ;;
  *) echo "SPEC must be dflash, dflash+ngram or none (got ${SPEC})" >&2; exit 1 ;;
esac
case ${VISION:-on} in
  on) fetch mmproj-Muse-Glimmer-1.5-30B-INT4.gguf ;;
  off) ;;
  *) echo "VISION must be on or off (got ${VISION})" >&2; exit 1 ;;
esac
exit 0
