#!/usr/bin/env bash
set -e

# Conda environment with the packages of requirements.txt (README, Section 2).
conda_env=sadl_example
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${conda_env}"

cd "$(dirname "$0")/.."

# kNN evaluation arguments; edit them here to change the run. Variables
# named after a transfer_knn.py argument set that argument; the others
# build paths.

# Pretrained encoder
vision_model=vit_small_patch16_224
pretrain_views=2
pretrain_sadl_coef=0.01 # must match the pretraining run's sadl_coef
pretraining_data=im100 # [im100, venicestep4720ptemporal]
pretrain_expt=LeJEPA_${pretraining_data}_${vision_model}_V${pretrain_views}
if awk "BEGIN {exit !(${pretrain_sadl_coef} > 0)}"; then
    pretrain_expt=${pretrain_expt}_SADL${pretrain_sadl_coef}
fi
pretrained_encoder=results/${pretrain_expt}/model_epoch_399.pth

# Features: concat (the last two blocks' CLS tokens) or last (the final CLS
# token). Results with last go to results/knn_last instead of results/knn.
features=concat # [concat, last]
results_root=results/knn
if [ "${features}" != concat ]; then
    results_root=${results_root}_${features}
fi

# kNN grid; k and T are chosen on the validation split
ks="1 3 5 10 20 50 100 200"
temperatures="0.02 0.07 0.2"

# Feature extraction
bs=128
workers=6

# Data
datasets_folder=/path/to/datasets # one folder per dataset (README, Section 6)

# One dataset per line: data_tag data_path metric.
# Comment out a line to skip that dataset.
datasets=(
    "im100      ${datasets_folder}/ImageNet-100    micro"
    "cifar10    ${datasets_folder}/CIFAR10         micro"
    "cifar100   ${datasets_folder}/CIFAR100        micro"
    "food101    ${datasets_folder}/Food-101        micro"
    "pets       ${datasets_folder}/oxford_pets     macro"
    "flowers102 ${datasets_folder}/oxford_flowers  macro"
    "caltech101 ${datasets_folder}/caltech-101     macro"
    "cars       ${datasets_folder}/stanford_cars   micro"
    "aircraft   ${datasets_folder}/fgvc_aircraft   macro"
    "dtd        ${datasets_folder}/dtd             micro"
    "sun397     ${datasets_folder}/sun397          micro"
    "mit67      ${datasets_folder}/MIT67           micro"
    "cub200     ${datasets_folder}/CUB_200_2011    micro"
)

[ -e "${datasets_folder}" ] || { echo "Set datasets_folder in $0"; exit 1; }
[ -e "${pretrained_encoder}" ] || { echo "Missing ${pretrained_encoder}"; exit 1; }

for entry in "${datasets[@]}"; do
    read -r data_tag data_path metric <<< "${entry}"
    echo "kNN evaluation: ${data_tag} (${metric})"
    python -u transfer_knn.py \
        --dataset "${data_tag}" \
        --data_path "${data_path}" \
        --metric "${metric}" \
        --pretrained_encoder "${pretrained_encoder}" \
        --vision_model "${vision_model}" \
        --features "${features}" \
        --ks ${ks} \
        --temperatures ${temperatures} \
        --bs "${bs}" \
        --workers "${workers}" \
        --save_dir "${results_root}/${pretrain_expt}/${data_tag}/${data_tag}_knn"
done
