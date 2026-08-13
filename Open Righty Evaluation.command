#!/bin/zsh
set -e
script_dir="${0:A:h}"
cd "$script_dir"
exec python3 evaluation/dashboard/server.py
