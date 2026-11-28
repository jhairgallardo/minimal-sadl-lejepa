#!/usr/bin/env bash
set -e

# Conda environment with the packages of requirements.txt (README, Section 2).
conda_env=sadl_example
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${conda_env}"

cd "$(dirname "$0")/.."

# Pretraining arguments. Each variable sets the pretrain.py argument of the
# same name; edit them here to change the run.

# Data
dataset=im100
data_path=/path/to/ImageNet-100 # folder with train/ and val/
probe_num_classes=100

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

# Output (runs with SADL get a _SADL<coef> suffix)
save_dir=results/LeJEPA_im100_${vision_model}_V${num_views}
if awk "BEGIN {exit !(${sadl_coef} > 0)}"; then
    save_dir=${save_dir}_SADL${sadl_coef}
fi

[ -e "${data_path}" ] || { echo "Set data_path in $0"; exit 1; }

python -u pretrain.py \
    --dataset "${dataset}" \
    --data_path "${data_path}" \
    --probe_num_classes "${probe_num_classes}" \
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
