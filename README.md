
## [ACCV 2026] RTAformer: Relation-Transition-Aware Transformer for Video Scene Graph Generation

Official repository for RTAformer, a relation-transition-aware framework for Video Scene Graph Generation (VidSGG).

📄 **Paper:** [CVF Open Access](https://openaccess.thecvf.com/content/ACCV2026/html/Heo_Relation-Transition-Aware_Transformer_for_Video_Scene_Graph_Generation_ACCV_2026_paper.html) | [arXiv](https://arxiv.org/abs/2610.20091)

### Overview

**TL;DR:** RTAformer addresses relational semantic inertia in video scene graph generation, where models retain outdated predicate predictions despite relation changes between persistent entities. It disentangles temporal modeling of entity persistence and relation dynamics, injects calibrated differences between adjacent-frame relation queries to guide predicate updates, and employs cross-frame instance-pair alignment to stabilize transition cues.


Code and pretrained models are currently being organized and will be released in this repository.

### News

- 📄 **Dec. 7, 2026:** Our paper is now available on [CVF Open Access](https://openaccess.thecvf.com/content/ACCV2026/html/Heo_Relation-Transition-Aware_Transformer_for_Video_Scene_Graph_Generation_ACCV_2026_paper.html).
- 📄 **Oct. 14, 2026:** Our paper is now available on [arXiv](https://arxiv.org/abs/2610.20091).
- 🎉 **Sep. 20, 2026:** Our paper was accepted to ACCV 2026.

### TODO

- [x] 📄 Paper Release
- [ ] 💻 Code Release
- [ ] 📦 Pretrained Model Release


### Citation

If you find RTAformer useful in your research, please consider citing our paper:

```bibtex
@InProceedings{Heo_2026_ACCV,
    author    = {Heo, Jaeyeon and Lim, Geuntaek and Choi, Yukyung},
    title     = {Relation-Transition-Aware Transformer for Video Scene Graph Generation},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {5904-5920}
}
```
