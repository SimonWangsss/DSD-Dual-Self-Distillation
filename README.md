# DSD: Dual Self-Distillation for Robust Audio Tagging

This repository contains the official implementation of **DSD: Dual Self-Distillation for Robust Audio Tagging**.
The code builds on the [DCASE2025 Challenge Task 4: Spatial Semantic Segmentation of Sound Scenes](https://dcase.community/challenge2025/task-spatial-semantic-segmentation-of-sound-scenes) baseline and improves the M2D-based audio tagging model with dual self-distillation.

[DCASE2025 Challenge](https://dcase.community/challenge2025/index) provides an overview of the challenge tasks.

## Description
### Systems
The system consists of two models, audio tagging (AT) and source separation (SS), which are trained separately.
The AT model consists of a pre-trained feature extractor backbone (M2D) and a head layer.
For SS, we provide two variants: ResUNet and ResUNetK.

### Dataset and folder structure
The data consists of two parts: the Development dataset and the Evaluation dataset.
The Development dataset consists of newly recorded sound events and room impulse responses for DCASE2025 Challenge Task 4, along with sound events, noise, and room impulse responses from other available datasets.
The Evaluation dataset will be released at a later stage.

The structure of the data is follows ("data/dev_set" folder contains the Develompent dataset):
```
data
`-- dev_set
    |-- config
    |   |-- EARS_config.json
    |   `-- FSD50K_config.json
    |-- metadata
    |   |-- valid
    |   `-- valid.json
    |-- noise
    |   |-- train
    |   `-- valid
    |-- room_ir
    |   |-- train
    |   `-- valid
    |-- sound_event
    |   |-- train
    |   `-- valid
    `-- test
        |-- oracle_target
        `-- soundscape
```
The `config`, `metadata`, `noise`, `room_ir`, and `sound_event` folders are used for generating the training data, including the train and validation splits.\
The `test` folder contains the test data for evaluating the model checkpoints, including the pre-mixed soundscapes in `soundscape` and the oracle target sources in `oracle_target`.

The DCASE2025Task4Dataset: A Dataset for Spatial Semantic Segmentation of Sound Scenes is available at [https://zenodo.org/records/15117227](https://zenodo.org/records/15117227).

### Related Repositories
Part of `src/models/resunet` originates from  https://github.com/bytedance/uss/tree/master/uss/models \
Part of `src/models/m2dat` originates from  https://github.com/nttcslab/m2d \
Part of `src/modules/spatialscaper2` originates from  https://github.com/iranroman/SpatialScaper 


## Data Preparation and Environment Configuration
### Setting
Clone repository
```
git clone https://github.com/SimonWangsss/DSD-Dual-Self-Distillation.git
cd DSD-Dual-Self-Distillation
```
Install environment
```
# Using conda
conda env create -f environment.yml
conda activate dsd-audio-tagging

# Or using pip (python=3.11)
python -m venv dsd-audio-tagging
source dsd-audio-tagging/bin/activate
pip install -r requirements.txt
```
`environment.yml` records the conda environment used for the DSD experiments, including Python 3.11, PyTorch 2.5.1, and CUDA 12.1. `requirements.txt` is a lighter pip-oriented dependency list extracted from the same environment.
Install SpatialScaper
```
git clone https://github.com/iranroman/SpatialScaper.git
cd SpatialScaper
pip install -e .
```

SoX may be required for the above environment installation
```
sudo apt-get update && sudo apt-get install -y gcc g++ sox libsox-dev
```

### Data Preparation
The Development dataset can be donwloaded and placed into `data` folder as
```
# Download all files from https://zenodo.org/records/15117227 and unzip
wget -i dev_set_zenodo.txt
zip -s 0 DCASE2025Task4Dataset.zip --out unsplit.zip
unzip unsplit.zip

# Place the dev_set in DSD-Dual-Self-Distillation/data folder
ln -s "$(pwd)/final_0402_1/DCASE2025Task4Dataset/dev_set" /path/to/DSD-Dual-Self-Distillation/data
```
In addition to the recorded data, sound events are also added from other dataset as
```
# Download Semantic Hearing's dataset
# https://github.com/vb000/SemanticHearing
wget -P data https://semantichearing.cs.washington.edu/BinauralCuratedDataset.tar

# Download EARS dataset using bash
# https://github.com/facebookresearch/ears_dataset
mkdir EARS
cd EARS
for X in $(seq -w 001 107); do
  curl -L https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p${X}.zip -o p${X}.zip
  unzip p${X}.zip
  rm p${X}.zip
done

# Add data
cd DSD-Dual-Self-Distillation
bash add_data.sh --semhear_path /path/to/BinauralCuratedDataset --ears_path /path/to/EARS
```

Verifying data folder structure
```
cd DSD-Dual-Self-Distillation
python verify.py --source_dir .
```

## Training

All the TensorBoard log and model checkpoint will be saved to `workspace`.
### M2D Dual Self-Distillation Audio Tagging Model
This repository adds a dual self-distillation training recipe for the M2D-based audio tagging model. The main recipe is:
```
bash scripts/train_dsd_audio_tagging.sh
```

The script launches:
```
python -m src.train \
  -c config/label/dsd_m2dat_audio_tagging.yaml \
  -w workspace/label/dsd_m2dat \
  -r workspace/label/m2dat_head/checkpoints/epoch=4.ckpt
```

The corresponding implementation is mainly in:
- `src/models/m2dat/m2dat.py`
- `src/training/lightningmodule/audio_tagging.py`
- `src/training/callbacks/kd_schedule.py`
- `config/label/dsd_m2dat_audio_tagging.yaml`

Large local artifacts such as datasets, checkpoints, TensorBoard logs, generated audio, and experiment workspaces are intentionally excluded from git. Put released checkpoints in GitHub Releases, Hugging Face, or Zenodo, and link them here.

### Audio Tagging Model
Before training, checkpoint of the M2D model should be downloaded as
```
cd DSD-Dual-Self-Distillation
wget -P checkpoint https://github.com/nttcslab/m2d/releases/download/v0.3.0/m2d_as_vit_base-80x1001p16x16p32k-240413_AS-FT_enconly.zip
unzip checkpoint/m2d_as_vit_base-80x1001p16x16p32k-240413_AS-FT_enconly.zip -d checkpoint
```

AT model is fine-tuned in two steps:
```
# Train only the head
python -m src.train -c config/label/m2dat_head.yaml -w workspace/label

# Continue fine-tuning the last blocks of the M2D backbone, replace the BEST_EPOCH_NUMBER with the appropriate epoch number
python -m src.train -c config/label/m2dat_head_blks.yaml -w workspace/label -r workspace/label/m2dat_head/checkpoints/epoch=BEST_EPOCH_NUMBER.ckpt
```

### Separation Model
Two variants of the separation model, ResUNet and ResUNetK, are trained using:
```
# ResUNet
python -m src.train -c config/separation/resunet.yaml -w workspace/separation

# ResUNetK
python -m src.train -c config/separation/resunetk.yaml -w workspace/separation
```


## Evaluating Baseline Checkpoints
There are three checkpoints for the two baseline systems, corresponding to the ATg model and two variants of the SS models described above.
These can be downloaded from the release [version e.g., v1.0.0] and placed in the `checkpoint` folder as
```
cd DSD-Dual-Self-Distillation
wget -P checkpoint https://github.com/nttcslab/dcase2025_task4_baseline/releases/download/v1.0.0/baseline_checkpoint.zip
unzip checkpoint/baseline_checkpoint.zip -d checkpoint
```

Class-aware Signal-to-Distortion Ratio (CA-SDRi) and label prediction accuracy can be calculated on the data/dev_set/test data using the baseline checkpoints as
```
# ResUNetK
python -m src.evaluation.evaluate -c src/evaluation/eval_configs/m2d_resunetk.yaml
"""
CA-SDRi: 11.088
Label prediction accuracy: 59.80
"""

# ResUNet
python -m src.evaluation.evaluate -c src/evaluation/eval_configs/m2d_resunet.yaml
"""
CA-SDRi: 11.032
Label prediction accuracy: 59.80
"""

# Evaluate and generate estimated waveforms
python -m src.evaluation.evaluate -c src/evaluation/eval_configs/m2d_resunetk.yaml --generate_waveform
python -m src.evaluation.evaluate -c src/evaluation/eval_configs/m2d_resunet.yaml --generate_waveform
```
To evaluate other model checkpoints, specify their paths under `tagger_ckpt` and `separator_ckpt` in the corresponding config files located in `src/evaluation/eval_configs`.
## Acknowledgements

This codebase is based on the official DCASE 2025 Task 4 baseline system. We thank the baseline authors and the DCASE 2025 Task 4 organizers for releasing the dataset, evaluation protocol, and reference implementation.

## Citation

If you use this repository, please cite our DSD paper and the DCASE 2025 Task 4 baseline papers:

+ Sen Wang, Feng Zhou, Zhicheng Zhang, Zehao Wang, Jianqin Yin, "DSD: Dual Self-Distillation for Robust Audio Tagging," 2026.

+ Binh Thien Nguyen, Masahiro Yasuda, Daiki Takeuchi, Daisuke Niizumi, Yasunori Ohishi, Noboru Harada, "Baseline Systems and Evaluation Metrics for Spatial Semantic Segmentation of Sound Scenes," arXiv preprint arXiv:2503.22088, 2025, available at [https://arxiv.org/abs/2503.22088](https://arxiv.org/abs/2503.22088).

+ Masahiro Yasuda, Binh Thien Nguyen, Noboru Harada, Romain Serizel, Mayank Mishra, Marc Delcroix, Shoko Araki, Daiki Takeuchi, Daisuke Niizumi, Yasunori Ohishi, Tomohiro Nakatani, Takao Kawamura, Nobutaka Ono, "Description and discussion on DCASE 2025 challenge task 4: Spatial Semantic Segmentation of Sound Scenes," arXiv preprint arXiv:2506.10676, 2025, available at [https://arxiv.org/pdf/2506.10676v1](https://arxiv.org/pdf/2506.10676v1).

BibTeX:

```bibtex
@misc{wang2026dsd,
  title  = {DSD: Dual Self-Distillation for Robust Audio Tagging},
  author = {Wang, Sen and Zhou, Feng and Zhang, Zhicheng and Wang, Zehao and Yin, Jianqin},
  year   = {2026},
  note   = {Manuscript}
}

@article{nguyen2025baseline,
  title   = {Baseline Systems and Evaluation Metrics for Spatial Semantic Segmentation of Sound Scenes},
  author  = {Nguyen, Binh Thien and Yasuda, Masahiro and Takeuchi, Daiki and Niizumi, Daisuke and Ohishi, Yasunori and Harada, Noboru},
  journal = {arXiv preprint arXiv:2503.22088},
  year    = {2025}
}

@article{yasuda2025description,
  title   = {Description and discussion on DCASE 2025 challenge task 4: Spatial Semantic Segmentation of Sound Scenes},
  author  = {Yasuda, Masahiro and Nguyen, Binh Thien and Harada, Noboru and Serizel, Romain and Mishra, Mayank and Delcroix, Marc and Araki, Shoko and Takeuchi, Daiki and Niizumi, Daisuke and Ohishi, Yasunori and Nakatani, Tomohiro and Kawamura, Takao and Ono, Nobutaka},
  journal = {arXiv preprint arXiv:2506.10676},
  year    = {2025}
}
```
