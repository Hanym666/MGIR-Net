# MGIR-Net

Official repository for **MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation**.

**Yiming Han, Anna Zhu** · Accepted by **ACM Multimedia 2026 (ACM MM 2026)**.

> Paper and code will be released soon.

## Method

MGIR-Net jointly uses RGB images, depth maps, and ingredient text for food nutrition estimation. It includes:

- geometry-aware RGB-D interaction;
- coarse- and fine-grained ingredient reasoning;
- instance- and task-level uncertainty modeling.

## Results on Nutrition5K

PMAE (%) &darr; — lower is better.

| Method | Calories | Mass | Fat | Carbs | Protein | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Ingredients-Guided + Nutrients-Prompted | 12.9 | 9.5 | 18.5 | 19.1 | 16.0 | 15.2 |
| IGSMNet | 12.2 | 9.4 | 19.1 | 18.3 | 16.0 | 15.0 |
| **MGIR-Net (Ours)** | **11.9** | **8.4** | **16.7** | **15.7** | **13.3** | **13.2** |

## Citation

The official BibTeX will be updated after publication.

```bibtex
@inproceedings{han2026mgirnet,
  title     = {MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation},
  author    = {Han, Yiming and Zhu, Anna},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026}
}
```
