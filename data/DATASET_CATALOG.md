# Public biological datasets / benchmark registry

| Dataset | Status | Expected task | Use |
|---|---|---|---|
| `leannmlindsey/GUE` → `GUE/prom_core_all` | **Implemented in Colab** | DNA core-promoter binary classification (`sequence,label`) | Primary hackathon train/dev/test |
| `leannmlindsey/GUE` → `GUE/prom_core_tata` | Download option; **not implemented in Colab eval** | TATA-associated promoter classification | Follow-up ablation with separate benchmark |
| `leannmlindsey/GUE` → `GUE/prom_core_notata` | Download option; **not implemented** | Non-TATA-associated promoter classification | Follow-up ablation |
| `leannmlindsey/GUE` → `GUE/prom_300_all` | Download option; **not implemented** | Longer-window promoter classification | Context/window robustness research |
| `leannmlindsey/GUE` → `GUE/splice_reconstructed` | Download option; **not implemented** | Splice-site task; schema/label count must be inspected | Separate task and metrics |

These publicly listed subsets belong to a community mirror of Genome Understanding Evaluation from DNABERT-2. The underlying CSVs are **not redistributed inside this bundle**. Run `python scripts/download_dataset.py --subset prom_core_all` or follow the notebook to fetch them to Colab. Only the primary subset is wired into the benchmark, so do not report scores on the other datasets.

**Primary sources**
- GUE original code and paper: https://github.com/MAGICS-LAB/DNABERT_2
- Mirror directory: https://huggingface.co/datasets/leannmlindsey/GUE/tree/main/GUE
- Dataset card: https://huggingface.co/datasets/leannmlindsey/GUE

Inspect each dataset's license and source before redistribution. The `synthetic_smoke_only.csv` is labeled synthetic and never used for scientific claims.
