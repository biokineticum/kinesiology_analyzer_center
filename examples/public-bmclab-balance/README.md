# Public CSV Dataset Example — BMClab Balance Data Set (CC-BY-4.0)

> **Exploratory and educational use only.** These outputs illustrate measurement extraction and descriptive summaries on publicly available datasets. They are not clinical validations, medical assessments, or diagnostic tools.

## Dataset Source & License

- **Dataset:** Balance Data Set (BDS) — [`BMClab/datasets/BDS/BDSinfoCOP.txt`](https://github.com/BMClab/datasets/blob/master/BDS/BDSinfoCOP.txt) (Biomechanics and Motor Control Lab, UFABC, Brazil)
- **Citation:** Santos DA, Duarte M. (2016) *A public data set of human balance evaluations.* PeerJ 4:e2648. https://doi.org/10.7717/peerj.2648
- **License:** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Scope:** 1,930 posturography trials across 163 subjects (ages 18.3–85.8 years), 4 standing conditions (`Firm`/`Foam` × `Open`/`Closed` eyes).

## How to Use in Kinesiology Analyzer Center

`inbox/` is intentionally gitignored so private lab/patient files are never committed. To explore this public dataset in the app:

```bash
cp examples/public-bmclab-balance/bmclab_bds_balance.csv inbox/
streamlit run pdf_parser_trainer.py
```

## Computed Summary (`n = 1,930` trials, `163` subjects)

- **Age range:** 18.3–85.8 years (mean 47.84, median 41.42)
- **Median `COPvelo`:** **0.795 cm/s** (Young, Firm / Open) → **4.151 cm/s** (Old, Foam / Closed)
- **Median `COParea`:** **2.023 cm²** (Young, Firm / Open) → **23.274 cm²** (Old, Foam / Closed)
- Full descriptive statistics (`bmclab_bds_descriptive_summary.csv`) and condition-level tables (`bmclab_bds_group_summary.csv`) are included.

![BMClab COP Metrics by Condition](bmclab_bds_cop_by_condition.png)
