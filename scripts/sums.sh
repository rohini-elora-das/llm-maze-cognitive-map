#!/bin/bash
# Rewrite reference/SHA256SUMS. Only for maintainers who deliberately store new reference results.
cd "$(dirname "$0")/../reference" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
