# MGIR-Net

**MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation**

Yiming Han and Anna Zhu · ACM Multimedia 2026

[Conference programme](https://2026.acmmm.org/site/ACMMM2026_Full_Programme.pdf) · Poster Fa-H16

MGIR-Net uses RGB images, depth maps, and ingredient text to estimate calories, mass, fat, carbohydrates, and protein.

The code implements geometry-aware visual fusion, progressive text–image cross-attention, and visible/hidden ingredient reasoning.

## Results reported in the paper

PMAE (%) on Nutrition5k. Lower is better.

| Method | Calories | Mass | Fat | Carbs | Protein | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ingredients-Guided + Nutrients-Prompted | 12.9 | 9.5 | 18.5 | 19.1 | 16.0 | 15.2 |
| IGSMNet | 12.2 | 9.4 | 19.1 | 18.3 | 16.0 | 15.0 |
| **MGIR-Net** | **11.9** | **8.4** | **16.7** | **15.7** | **13.3** | **13.2** |

The progressive text update in this implementation pools the updated visual feature map. Equation (11) in the paper uses the projected cross-attention increment.

## Installation

Use Python 3.10 or later with a CUDA-enabled PyTorch environment for training. Install the dependencies in that environment.

```bash
python -m pip install -r requirements.txt
python train.py --help
```

## Data and pretrained weights

Download the images, raw depth maps, dish metadata, and train/test dish IDs from [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k).

The loader expects these preprocessed manifests under `<data_root>/imagery/`:

| Split | RGB manifest | Second-view manifest |
| --- | --- | --- |
| Train | `rgb_in_overhead_train_processed.txt` | `rgbd_train_processed.txt` |
| Test | `rgb_in_overhead_test_processed1.txt` | `rgbd_test_processed1.txt` |

The upstream Nutrition project provides examples of all four manifests in [`txt-file/`](https://github.com/yudongjian/Nutrition/tree/c56f7423c32b6f2bf13e0cf625c65bc1f8b8ad44/txt-file). They pair overhead RGB images with colorized depth images.

The linked examples share three dish IDs across train and test. For benchmark evaluation, prepare manifests from the [official Nutrition5k dish splits](https://github.com/google-research-datasets/Nutrition5k#traintest-splits), check that the dish IDs are disjoint, and place the four files under `<data_root>/imagery/`.

Each RGB row contains a path relative to `imagery/`, a dish ID, calories, mass, fat, carbohydrates, and protein, separated by whitespace. The path must contain a `dish_…` directory. The second-view path goes in the first field of the matching row. Keep paired rows in the same order.

Raw depth maps are read from `imagery/realsense_overhead/<dish_id>/depth_raw.png` by default. Pass an ingredient CSV with `dish_id` and `ingr_name` columns, using one row per dish–ingredient pair. These fields can be exported from the Nutrition5k dish metadata.

Place the following files under `--pretrained_root`:

- `swin_base_patch4_window12_384_22k.pth`
- `convnext_small_22k_1k_384.pth`
- `clip_resnet101.pth` containing the CLIP RN101 visual encoder state dict
- `DINOv2-base/` containing the Transformers model and image processor files

The [upstream prerequisites](https://github.com/yudongjian/Nutrition#prerequisite-step-1) link to the visual backbone weights. Get the DINOv2 files from [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base).

The ingredient encoder also loads OpenCLIP RN101 weights using the `openai` preset. The first run may download those weights.

## Training

```bash
python train.py \
  --data_root /path/to/nutrition5k_dataset \
  --pretrained_root /path/to/pretrained_weights \
  --dish_ingredients_csv /path/to/dish_ingredients.csv
```

The default epoch summary reports training PMAE, test PMAE, best test PMAE, and test PMAE for each target. The aggregate PMAE is the **sum** of the five target PMAEs. The experiment directory contains `config.json`, `train_log.txt`, and `ckpt_best.pth` when a best checkpoint is saved.

Enable `--show_progress` for per-batch progress or `--verbose_metrics` for additional metrics. CA visualizations, gradient statistics, and worst-sample reports are opt-in via `--save_ca_vis_every`, `--log_grads_every`, and `--topk_test_every`.

Run the CLI and logging tests with `python -B -m unittest discover -s tests -v`.

## Acknowledgments

MGIR-Net builds on the [Nutrition codebase](https://github.com/yudongjian/Nutrition) by Dongjian Yu and colleagues. We thank Dongjian Yu and his co-authors for making their implementation and data manifests available. Their paper, [*Spatial-Aware Multi-Modal Information Fusion for Food Nutrition Estimation*](https://doi.org/10.1145/3746027.3755750), appeared at ACM Multimedia 2025.

We also thank the [Nutrition5k authors](https://github.com/google-research-datasets/Nutrition5k) for providing the dataset and benchmark splits.

## Licensing

The upstream training script includes a copyright notice that refers to Clear BSD. The upstream repository at the revision linked above has no accompanying license file. The original notices are retained in the source, and a repository-wide license has yet to be confirmed.

## Citation

```bibtex
@inproceedings{han2026mgirnet,
  title     = {MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation},
  author    = {Han, Yiming and Zhu, Anna},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026}
}
```
