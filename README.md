# Compositional spatio-temporal monitoring of Pied Flycatcher arrival phenology

Code to reproduce the results of the paper

> A Compositional Spatio-Temporal Framework for Monitoring Avian Phenology in the Pied Flycatcher (*Ficedula hypoleuca*): Trend Detection, Anomaly Flags and Design Limits

The analysis encodes spring arrival timing of the Pied Flycatcher in Finland (1990 to 2022) as three-part compositions, maps them to isometric log-ratio coordinates, and applies Phase I and Phase II Hotelling T² monitoring, median and first-arrival trend analyses, and sampling-effort, power and design analyses.

## Folder layout

    src/main_analysis.py      main analyses, tables and Figures 1 to 6
    src/design_analyses.py    sampling-effort, power and design analyses, Figures 3 and 7
    data/raw/                 place the raw GBIF export here (not distributed)
    requirements.txt          Python dependencies
    outputs/                  created on running; all results are written here

## Installation

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Data

The raw records come from the Finnish Museum of Natural History (Luomus) Bird Ringing and Recovery Database (TIPU), published through FinBIF on GBIF.org under CC BY 4.0 (dataset DOI 10.15468/kht1r3). The exact query used in the paper is archived as GBIF Occurrence Download https://doi.org/10.15468/dl.znjjzb (*Ficedula hypoleuca*, Finland, 16 September 2026).

Download the Darwin Core archive from that DOI (about 450 MB), extract the occurrence table, and save it as `data/raw/flycatcher_finland.txt`. A different location can be given with the environment variable `FLYCATCHER_RAW`. The raw data are not part of this repository.

## Running

    python src/main_analysis.py
    python src/design_analyses.py

Run them in this order; the second reads the ILR coordinates written by the first. Results are written to `outputs/` (override with `OUTPUT_DIR`). Random seeds are fixed in the scripts, so results are reproducible with the pinned package versions. The first script includes a 4000-replicate simulation and a bootstrap and takes several minutes.

## Which script produces which result

| Script | Output | Paper content |
|---|---|---|
| `main_analysis.py` | `flycatcher_national_1990_2022.csv`, `regional_trends.csv`, Figures 1 and 2 | National and regional median arrival trends |
| `main_analysis.py` | `first_arrival_gev.csv`, `quantile_regression.csv`, Figure 6 | First arrival: extreme-value and quantile regression |
| `main_analysis.py` | `flycatcher_regional_composition_1990_2022.csv`, `flycatcher_ilr_coordinates_1990_2022.csv`, Figure 3 | Compositional encoding and structure |
| `main_analysis.py` | `dummy_model_coefficients.csv`, `model_comparison.csv` | Regional lag model and model comparison |
| `main_analysis.py` | `flycatcher_t2_results_1990_2022.csv`, `phase1_t2_ranked.csv`, Figure 4 | Phase I retrospective monitoring |
| `main_analysis.py` | `phase2_monitoring_results.csv`, `phase2_reference_sensitivity.csv`, Figure 5 | Phase II reference-period monitoring |
| `main_analysis.py` | `sensitivity_all_variants.csv`, `zero_replacement_sensitivity.csv` | Sensitivity analyses |
| `main_analysis.py` | `null_simulation_summary.csv` | Simulated null for flag counts |
| `main_analysis.py` | `summary_numbers.json` | Numbers quoted from the main analyses |
| `design_analyses.py` | `effort_thinning.csv`, `effort_expected_min_curve.csv` | Sampling effort and the expected first arrival |
| `design_analyses.py` | `power_median_trend.csv`, `power_t2_chart.csv` | Variance decomposition, power and required years |
| `design_analyses.py` | `finer_regions.csv` | Finer latitude bands |
| `design_analyses.py` | `ilr_examples.csv`, Figure 7, Figure 3 | ILR geometry; composition figure |
| `design_analyses.py` | `design_numbers.json` | Numbers quoted from the design analyses |

## Licence

The code is released under the MIT licence (see `LICENSE`). The raw data are distributed by GBIF under CC BY 4.0 and are not part of this repository.

## Citation

Please cite the paper and the data sources above. Citation metadata for this software is in `CITATION.cff`.
