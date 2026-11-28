#!/usr/bin/env bash
set -e

# Conda environment with the packages of requirements.txt (README, Section 2).
conda_env=sadl_example
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${conda_env}"

cd "$(dirname "$0")/.."

# Pretraining arguments. Each variable sets the pretrain_video.py argument
# of the same name; edit them here to change the run.

# Data
frames_dir=/path/to/walking_tours/venice_step4_720p # written by run_video2frames.sh
fps=3.75 # every 4th of the 14.985 fps frames
batch_mode=temporal # [shuffle, temporal]
samples_per_epoch=126689 # ImageNet-100 train size: same number of updates

# Model
vision_model=vit_small_patch16_224
proj_dim=64
num_views=2
lamb=0.01
sadl_coef=0.01 # SADL weight; 0 trains plain LeJEPA

# Optimization
epochs=400
warmup_epochs=10
bs=128 # per GPU; the reported runs use 4 GPUs (global batch 512)
lr=5e-4
wd=5e-2
seed=0

# Hardware
devices=4
strategy=ddp
workers=6

# Output. The tag is the frames folder without underscores plus the batch
# mode, e.g. venicestep4720ptemporal; use it as pretraining_data in
# run_linear.sh. Runs with SADL get a _SADL<coef> suffix.
pretraining_data=$(basename "${frames_dir}" | tr -d '_')${batch_mode}
save_dir=results/LeJEPA_${pretraining_data}_${vision_model}_V${num_views}
if awk "BEGIN {exit !(${sadl_coef} > 0)}"; then
    save_dir=${save_dir}_SADL${sadl_coef}
fi

[ -e "${frames_dir}" ] || { echo "Set frames_dir in $0"; exit 1; }

python -u pretrain_video.py \
    --frames_dir "${frames_dir}" \
    --fps "${fps}" \
    --batch_mode "${batch_mode}" \
    --samples_per_epoch "${samples_per_epoch}" \
    --vision_model "${vision_model}" \
    --proj_dim "${proj_dim}" \
    --num_views "${num_views}" \
    --lamb "${lamb}" \
    --sadl_coef "${sadl_coef}" \
    --epochs "${epochs}" \
    --warmup_epochs "${warmup_epochs}" \
    --bs "${bs}" \
    --lr "${lr}" \
    --wd "${wd}" \
    --seed "${seed}" \
    --devices "${devices}" \
    --strategy "${strategy}" \
    --workers "${workers}" \
    --save_dir "${save_dir}"
