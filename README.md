# Text-Anchored Alignment Network for Weakly Supervised Person Search

**TAN** · *Pattern Recognition* (2026)

## Usage

### Requirements

TAN uses PyTorch for training and GPU-enabled FAISS for clustering. The following versions are installed in the training environment.

| Component | Version |
| --- | --- |
| Python | 3.10 |
| PyTorch | 2.5.0+cu124 |
| torchvision | 0.20.0+cu124 |
| NumPy | 1.26.4 |
| scikit-learn | 1.7.2 |
| faiss-gpu-cu12 | 1.10.0 |

With Python, NumPy, PyTorch, and torchvision installed, install the remaining packages from the repository root.

```bash
python -m pip install -r requirements-pc.txt
python -m pip install Pillow PyYAML regex scipy scikit-learn tensorboard tqdm
```

### Prepare Datasets

Download the CUHK-PEDES dataset from [here](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description), the ICFG-PEDES dataset from [here](https://github.com/zifyloo/SSAN), and the RSTPReid dataset from [here](https://github.com/NjtechCVLab/RSTPReid-Dataset).

Organize the datasets under your dataset root directory as follows.

```text
your dataset root dir/
├── CUHK-PEDES/
│   ├── imgs/
│   │   ├── cam_a/
│   │   ├── cam_b/
│   │   └── ...
│   └── reid_raw.json
├── ICFG-PEDES/
│   ├── imgs/
│   │   ├── test/
│   │   └── train/
│   └── ICFG-PEDES.json
└── RSTPReid/
    ├── imgs/
    └── data_captions.json
```

## Pretrain Model

Download the pretrained checkpoint from [MLLM4Text-ReID on Hugging Face](https://huggingface.co/datasets/TwT-6/MLLM4Text-ReID). Load the pretrained weights before training.

## Training

Replace `xxx/CUHK-PEDES` or `xxx/ICFG-PEDES` in the launch script with your dataset directory, or pass `--root_dir` on the command line. The scripts also detect datasets next to the project directory.

Run one of the following commands from the repository root.

```bash
bash run_cuhk.sh
bash run_icfg.sh
bash run_rstp.sh

exec python train.py \
    --name "TAN-dyn" \
    --dyn_filter "$dyn_filter" \
    --img_aug \
    --MLM \
    --dyn_objective fusion \
    --dyn_mode legacy \
    --dyn_vocab_size 49408 \
    --dyn_weight 0.333333 \
    --batch_size 64 \
    --dataset_name ICFG-PEDES \
    --root_dir "$data_root" \
    --val_dataset test \
    --eval_period 1 \
    --loss_names 'itc+cdm+chm+dyn' \
    --num_epoch 60 \
    "$@"

```

Both scripts train for 60 epochs with a batch size of 64. They enable image augmentation and masked language modeling and use `itc+cdm+chm+dyn` as the training objective. The default DYN candidate filter is `stop_words`.

Each run writes its configuration, source snapshot, TensorBoard events, training log, and checkpoints to `logs/<dataset>/<timestamp>_<experiment_name>/`.

## Evaluation

The training loop evaluates text-to-image retrieval after each epoch. It uses the CUHK-PEDES validation split and the ICFG-PEDES test split. ICFG-PEDES has no separate validation split, so its test scores also guide checkpoint selection.

The trainer saves `last.pth` after every epoch and updates `best.pth` when Rank-1 improves. To reproduce the results table, find the highest Rank-1 score across all epochs in `train_log.txt` and read the other metrics from the same `t2i` row.

## Text-to-Image Retrieval Results

MLLM4Text-ReID scores use the IRRA fine-tuning setting (1.0M images) from [Table 5 of the CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Tan_Harnessing_the_Power_of_MLLMs_for_Transferable_Text-to-Image_Person_ReID_CVPR_2024_paper.pdf#page=8). Other baseline scores come from the [IRRA results tables](https://github.com/anosorae/IRRA#irra-on-text-to-image-person-retrieval-results). All metrics are percentages. TAN uses the CUHK-PEDES validation split and the ICFG-PEDES test split. Scores from different splits or supervision settings may not be directly comparable.

### CUHK-PEDES

<table>
  <thead>
    <tr><th align="left">Method</th><th align="center">Rank-1</th><th align="center">Rank-5</th><th align="center">Rank-10</th><th align="center">mAP</th><th align="center">mINP</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="6" align="center">Fully Supervised</th></tr>
    <tr><td align="left">CMPM/C</td><td align="center">49.37</td><td align="center">—</td><td align="center">79.27</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">DSSL</td><td align="center">59.98</td><td align="center">80.41</td><td align="center">87.56</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">SSAN</td><td align="center">61.37</td><td align="center">80.15</td><td align="center">86.73</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">LGUR</td><td align="center">65.25</td><td align="center">83.12</td><td align="center">89.00</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">IVT</td><td align="center">65.59</td><td align="center">83.11</td><td align="center">89.21</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">CFine</td><td align="center">69.57</td><td align="center">85.93</td><td align="center">91.15</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">CLIP</td><td align="center">68.19</td><td align="center">86.47</td><td align="center">91.47</td><td align="center">61.12</td><td align="center">44.86</td></tr>
    <tr><td align="left">IRRA</td><td align="center">73.38</td><td align="center">89.93</td><td align="center">93.71</td><td align="center">66.13</td><td align="center">50.24</td></tr>
    <tr><td align="left">MLLM4Text</td><td align="center">76.82</td><td align="center">91.16</td><td align="center">94.46</td><td align="center">69.55</td><td align="center">—</td></tr>
    <tr><th colspan="6" align="center">Weakly Supervised</th></tr>
    <tr><td align="left"><strong>TAN</strong></td><td align="center">76.55</td><td align="center">89.51</td><td align="center">93.47</td><td align="center">68.43</td><td align="center"><strong>52.92</strong></td></tr>
  </tbody>
</table>

[Model & log for CUHK-PEDES](./logs/CUHK-PEDES/20261222_165005_TAN-legacy-stop_words-MLM/)

### ICFG-PEDES

<table>
  <thead>
    <tr><th align="left">Method</th><th align="center">Rank-1</th><th align="center">Rank-5</th><th align="center">Rank-10</th><th align="center">mAP</th><th align="center">mINP</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="6" align="center">Fully Supervised</th></tr>
    <tr><td align="left">CMPM/C</td><td align="center">43.51</td><td align="center">65.44</td><td align="center">74.26</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">SSAN</td><td align="center">54.23</td><td align="center">72.63</td><td align="center">79.53</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">IVT</td><td align="center">56.04</td><td align="center">73.60</td><td align="center">80.22</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">CFine</td><td align="center">60.83</td><td align="center">76.55</td><td align="center">82.42</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left">CLIP</td><td align="center">56.74</td><td align="center">75.72</td><td align="center">82.26</td><td align="center">31.84</td><td align="center">5.03</td></tr>
    <tr><td align="left">IRRA</td><td align="center">63.46</td><td align="center">80.24</td><td align="center">85.82</td><td align="center">38.05</td><td align="center">7.92</td></tr>
    <tr><td align="left">MLLM4Text</td><td align="center">67.05</td><td align="center">82.16</td><td align="center">87.33</td><td align="center">41.51</td><td align="center">—</td></tr>
    <tr><th colspan="6" align="center">Weakly Supervised</th></tr>
    <tr><td align="left"><strong>TAN</strong></td><td align="center"><strong>68.06</strong></td><td align="center">82.12</td><td align="center">87.09</td><td align="center">40.96</td><td align="center"><strong>8.35</strong></td></tr>
  </tbody>
</table>

[Model & log for ICFG-PEDES](./logs/ICFG-PEDES/20261223_100713_TAN-legacy-stop_words-MLM/)

## Acknowledgments

We thank the authors of [IRRA](https://github.com/anosorae/IRRA) and [MLLM4Text-ReID](https://github.com/MPI-Lab/MLLM4Text-ReID) for making their code publicly available.

## Citation

If you use TAN in your research, please cite the following paper.

