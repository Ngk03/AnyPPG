<h2 align="center">
  AnyPPG: An ECG-Guided PPG Foundation Model Trained on<br>
  Over 100,000 Hours of Recordings for Holistic Health Profiling
</h2>

<p align="center">
  Guangkun Nie · Xiaocheng Fang · Gongzheng Tang · Yujie Xiao · Jun Li · Bo Liu · Hongyan Li · Shenda Hong
  <br>
  <strong>KDD 2026</strong> · AI4Science Track ·
  <img src="docs/assets/icons/microphone.svg" width="14" height="14" alt=""> <strong>Oral Presentation</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3770855.3818911"><img src="docs/assets/links/paper.svg" height="30" alt="Paper"></a>
  <a href="supplementary_material.pdf"><img src="docs/assets/links/supplement.svg" height="30" alt="Supplementary materials"></a>
  <a href="load_anyppg/anyppg_ckpt.pth"><img src="docs/assets/links/weights.svg" height="30" alt="Pretrained encoder weights"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#workflow-guides">Workflow guides</a> · <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/assets/anyppg-overview.png" width="800" alt="Study overview showing the research question, paired PPG and ECG data sources, ECG-guided pretraining, and downstream evaluation">
</p>

## Overview

**AnyPPG** is a **photoplethysmography (PPG) foundation model** pretrained on **over 100,000 hours** of synchronized **PPG and electrocardiography (ECG) recordings** from **58,796 subjects**, using a CLIP-style contrastive alignment framework to learn physiologically meaningful representations.

The KDD 2026 paper reports the following results.

- **Conventional physiological analyses** across eight clinical and wearable datasets, with the best performance on 13 of 15 tasks.
- **Large-scale phenome-wide disease detection** on the [MC-MED](https://doi.org/10.1038/s41597-025-05419-5) dataset, achieving meaningful discriminative capability (AUC ≥ 0.70) for 307 phenotypes across 16 distinct phecode chapters, including 230 non-circulatory conditions such as dementia, chronic kidney disease, hyperkalemia, and glaucoma.

## Quickstart

Run the demo from the repository root with Python 3.10 or later on a CUDA GPU.

```bash
python -m pip install -r requirements.txt
python load_anyppg/demo_load_anyppg.py
```

The demo loads the [pretrained PPG encoder weights](load_anyppg/anyppg_ckpt.pth) and prints `Output shape: (1, 512)` for a synthetic 10-second PPG segment.

## Workflow guides

| Guide | What it covers |
| --- | --- |
| [Encoder and weights](load_anyppg/README.md) | Load the pretrained PPG encoder in Python and extract embeddings. |
| [Downstream evaluation](downstream_evaluation/README.md) | Evaluate the encoder on prepared NPZ data or run the synthetic example. |
| [Data preparation](preprocessing/README.md) | Preprocessing scripts for CFS, HSP, MC-MED, MESA, and PulseDB. |
| [Pretraining](pretraining/README.md) | Training scripts for AnyPPG, SimCLR, and BYOL. |

## Citation

If you find AnyPPG useful in your research, please consider citing:

```bibtex
@inproceedings{nie2026anyppg,
  title     = {{AnyPPG}: An {ECG}-Guided {PPG} Foundation Model Trained on Over 100,000 Hours of Recordings for Holistic Health Profiling},
  author    = {Nie, Guangkun and Fang, Xiaocheng and Tang, Gongzheng and Xiao, Yujie and Li, Jun and Liu, Bo and Li, Hongyan and Hong, Shenda},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  pages     = {11717--11727},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3770855.3818911}
}
```

## Acknowledgement

This work builds upon [ResNet1D](https://github.com/hsd1503/resnet1d) and [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder).

## License

AnyPPG code and the [pretrained PPG encoder weights](load_anyppg/anyppg_ckpt.pth) are released under the [MIT License](LICENSE).
