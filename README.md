# MGIR-Net

Official repository for **MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation**, accepted by the **34th ACM International Conference on Multimedia (ACM MM 2026)**.

> The code and model weights are being prepared and are not publicly available yet.

## Overview

Accurate food nutrition estimation is important for dietary assessment and intelligent health management, but visual evidence alone is often insufficient: ingredients may be hidden, mixed, occluded, or ambiguously described. MGIR-Net is a multimodal framework that jointly reasons over RGB images, depth maps, and textual ingredient information.

The framework contains three main ideas:

- **Geometry-aware visual interaction:** depth-derived geometric priors guide robust RGB-D feature extraction.
- **Multi-granularity ingredient reasoning:** coarse-grained reasoning estimates ingredient reliability and injects global semantics, while fine-grained reasoning models ingredient-specific visual and contextual evidence.
- **Uncertainty-aware nutrition prediction:** hierarchical uncertainty modeling captures both instance-level ambiguity and task-level optimization imbalance.

## Highlights

- Reliability-aware ingredient aggregation suppresses noisy ingredient candidates using textual coherence and visual grounding.
- Fine-grained reasoning distinguishes visually grounded ingredients from contextually inferred ingredients.
- A probabilistic multi-task objective improves robust prediction across calories, mass, fat, carbohydrates, and protein.
- MGIR-Net achieves the best reported PMAE on all five Nutrition5K targets in the paper's evaluation.

## Results on Nutrition5K

PMAE (%) &darr; — lower is better.

| Method | Calories | Mass | Fat | Carbs | Protein | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Ingredients-Guided + Nutrients-Prompted | 12.9 | 9.5 | 18.5 | 19.1 | 16.0 | 15.2 |
| IGSMNet | 12.2 | 9.4 | 19.1 | 18.3 | 16.0 | 15.0 |
| **MGIR-Net (Ours)** | **11.9** | **8.4** | **16.7** | **15.7** | **13.3** | **13.2** |

Please refer to the paper for the complete comparison, experimental settings, and ablation studies.

## Paper

- **Authors:** Yiming Han, Anna Zhu
- **Venue:** ACM MM 2026
- **Paper:** Coming soon
- **Project page:** Coming soon

## Citation

The official BibTeX entry will be added after the proceedings metadata becomes available.

```bibtex
@inproceedings{han2026mgirnet,
  title     = {MGIR-Net: Multi-Granularity Ingredient Reasoning with Uncertainty Modeling for Food Nutrition Estimation},
  author    = {Han, Yiming and Zhu, Anna},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026}
}
```

## Release Status

- [x] Paper accepted
- [ ] Paper/preprint link
- [ ] Project overview figure
- [ ] Inference code
- [ ] Training code
- [ ] Model weights

## Contact

For questions about this work, please contact the authors. Contact details will be added soon.

## License

No source-code license is granted at this stage. All rights are reserved. A license will be added when the code is released.
