#!/bin/zsh
set -e

project_dir="${0:A:h}"
cd "$project_dir"
exec /usr/bin/python3 evaluation/labeler/server.py
