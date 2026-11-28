#!/usr/bin/env bash
set -e

# Conda environment with the packages of requirements.txt (README, Section 2).
conda_env=sadl_example
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${conda_env}"

cd "$(dirname "$0")/.."

# Frame-extraction arguments. Each variable sets the video2frames.py
# argument of the same name; edit them here to change the run.

video=/path/to/walking_tours/venice.mp4
step=4 # keep every 4th frame: 59.94 fps -> 14.985 fps
height=720 # output height (720 = source resolution)
quality=2 # ffmpeg JPEG quality (2-31, lower is better)

# Output: next to the video, e.g. venice_step4_720p/
output_dir=$(dirname "${video}")/$(basename "${video%.*}")_step${step}_${height}p

[ -e "${video}" ] || { echo "Set video in $0"; exit 1; }

python -u video2frames.py \
    --video "${video}" \
    --step "${step}" \
    --height "${height}" \
    --quality "${quality}" \
    --output_dir "${output_dir}"
