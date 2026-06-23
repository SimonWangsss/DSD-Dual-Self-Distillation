#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

# 初始化变量
CONFIG_PATH=""
OUTPUT_DIR=""
AUTHOR=""
AFFILIATION=""
SUBMISSION_NUMBER=""
SNR_ARG=""

# --- 改用纯 Bash 解析参数 (比 getopt 更稳健) ---
while [[ $# -gt 0 ]]; do
  case $1 in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --output_dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --author)
      AUTHOR="$2"
      shift 2
      ;;
    --affiliation)
      AFFILIATION="$2"
      shift 2
      ;;
    --submission_number)
      SUBMISSION_NUMBER="$2"
      shift 2
      ;;
    --snr)
      SNR_VAL="$2"
      SNR_ARG="--snr $2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      shift
      ;;
  esac
done

# 检查必要参数
if [ -z "$CONFIG_PATH" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Error: Missing required arguments."
    exit 1
fi

# Configuration variables
EVAL_SET_DIR="data/eval_set"
SOUNDSCAPE_DIR="$EVAL_SET_DIR/soundscape"

OUTPUT_FOLDER_NAME="${AUTHOR}_${AFFILIATION}_task4_${SUBMISSION_NUMBER}_out"
ZIP_NAME="${OUTPUT_FOLDER_NAME}.zip"
OUTPUT_FOLDER="${EVAL_SET_DIR}/${OUTPUT_FOLDER_NAME}"

echo "=================================================="
echo "Generating waveforms for: $OUTPUT_FOLDER_NAME"
if [ -n "$SNR_ARG" ]; then
    # 改成这个：
    echo ">>> MODE: Robustness Test (Time Masking)"
    echo ">>> Mask Ratio : $SNR_VAL"
else
    echo ">>> MODE: Standard Evaluation (Clean)"
fi
echo "=================================================="

# Generate waveform
python -m src.evaluation.generate_waveform \
  -c "$CONFIG_PATH" \
  --soundscape_dir "$SOUNDSCAPE_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --output_name "$OUTPUT_FOLDER_NAME" \
  $SNR_ARG

# Create zip file for submission
if [ -d "$OUTPUT_FOLDER" ]; then
  echo "Zipping: $OUTPUT_FOLDER_NAME"
  cd "${EVAL_SET_DIR}"
  zip -r "$ZIP_NAME" "$OUTPUT_FOLDER_NAME"
  cd -
  echo "Zipped to $ZIP_NAME"
else
  echo "Error: Output folder $OUTPUT_FOLDER not found."
  exit 1
fi