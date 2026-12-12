#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then
    echo "Usage: scripts/train_all.sh  (full schedule from prepared data)"
    [[ $1 == --help || $1 == -h ]]
    exit
fi

# Each stage must read the weights produced by this run.
unset VAE_CKPT TEACHER_CKPT STUDENT_CKPT
scripts/prepare_data.sh stats
scripts/train_vae.sh
scripts/train_vae.sh exp=refine
scripts/prepare_data.sh latent
for stage in text adapt mix cag ground teacher; do
    scripts/train_teacher.sh exp="$stage"
done
scripts/train_student.sh
