export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:16:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p logs
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m src.train \
  -c config/label/dsd_m2dat_audio_tagging.yaml \
  -w workspace/label/dsd_m2dat \
  -r workspace/label/m2dat_head/checkpoints/epoch=4.ckpt \
  > logs/train_dsd_audio_tagging.log 2>&1

# Dual self-distillation training recipe based on M2D.
