export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:16:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m src.train \
  -c config/label/m2dat_head_blks_sd.yaml \
  -w workspace/label/sd_11_23_2 \
  -r workspace/label/m2dat_head/checkpoints/epoch=4.ckpt \
  > bash/sd_11_23_2.log 2>&1

# Double-distillation training recipe based on M2D.
