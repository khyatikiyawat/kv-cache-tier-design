#!/usr/bin/env bash
# Download the 8 public traces into data/raw/ and check them against data/MANIFEST.
# Needs bash, curl, tar and sha256sum (or shasum). Each source is pinned to a commit, so a
# checksum mismatch means a damaged or altered file and is an error.
#
#   Bailian       github.com/alibaba-edu/qwen-bailian-usagetraces-anon  (Git LFS objects)
#   Mooncake      github.com/kvcache-ai/Mooncake, FAST25-release/traces
#   Coding-agent  github.com/cachewise-project/cachewise-coding-traces, raw_traces/
set -euo pipefail
cd "$(dirname "$0")/.."

BAILIAN=0b4273a1d8a83935b9d9356e78f95c31f2ac64cf
MOONCAKE=3cca71daccf2a7afb8fe3f0295358f70e3a69fdb
CACHEWISE=181c435a090d328d00bbbee4c8eeb27d32f3abd2

RAW=data/raw
CODING=$RAW/cachewise-coding-traces
mkdir -p "$RAW/bailian" "$RAW/mooncake" "$CODING"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

fetch() {       # fetch URL FILE: skip a file that exists; never leave a partial one behind
    [ -s "$2" ] && return
    echo "fetching  $2"
    curl -fsSL --retry 3 -o "$2.part" "$1"
    mv "$2.part" "$2"
}

for f in qwen_coder qwen_thinking qwen_traceA qwen_traceB; do
    fetch "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/$BAILIAN/${f}_blksz_16.jsonl" \
          "$RAW/bailian/${f}_blksz_16.jsonl"
done
for f in conversation synthetic toolagent; do
    fetch "https://raw.githubusercontent.com/kvcache-ai/Mooncake/$MOONCAKE/FAST25-release/traces/${f}_trace.jsonl" \
          "$RAW/mooncake/${f}_trace.jsonl"
done
if [ ! -d "$CODING/raw_traces" ]; then
    fetch "https://codeload.github.com/cachewise-project/cachewise-coding-traces/tar.gz/$CACHEWISE" "$CODING/source.tar.gz"
    rm -rf "$CODING/unpack" && mkdir "$CODING/unpack"
    tar -xzf "$CODING/source.tar.gz" -C "$CODING/unpack" "cachewise-coding-traces-$CACHEWISE/raw_traces"
    mv "$CODING/unpack/cachewise-coding-traces-$CACHEWISE/raw_traces" "$CODING/raw_traces"
    rm -rf "$CODING/unpack" "$CODING/source.tar.gz"
fi

# The Coding-agent digest covers the sorted sha256 list of its session files.
cd "$RAW"
status=0
while read -r sum path; do
    case "$sum" in ''|\#*) continue ;; esac
    if [ -d "$path" ]; then
        got=$(cd "$(dirname "$path")" && find "$(basename "$path")" -name 'session_*.jsonl' | LC_ALL=C sort \
              | while read -r f; do sha256 "$f"; done | sha256 | cut -d' ' -f1)
    else
        got=$(sha256 "$path" | cut -d' ' -f1)
    fi
    if [ "$got" = "$sum" ]; then echo "ok        $path"; else echo "MISMATCH  $path"; status=1; fi
done < ../MANIFEST
[ $status -eq 0 ] || echo "Delete the mismatched files under $RAW and run this script again." >&2
exit $status
