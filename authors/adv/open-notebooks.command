#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export JUPYTER_PATH="$PWD/.jupyter/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
export PATH="$HOME/miniforge3/envs/lfp/bin:$PATH"
exec "$HOME/miniforge3/envs/lfp/bin/jupyter-lab" --ServerApp.ip=127.0.0.1 --ServerApp.root_dir="$PWD" output/jupyter-notebook/rigorous/00_start_here.ipynb
