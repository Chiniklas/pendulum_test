#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
exec python tests/test_model_build.py "$@"
