# Application-Driven Geographical Detector (AGD)

Experiment code for *A Universal Framework for Constructing Application-Tailored Stratified Heterogeneity Indices in Geographical Detectors* by Chenjie Wang, Minhu Yang, Hexiang Bai, and Deyu Li.

This repository reproduces the numerical experiments in Tables III–X. All data required for the standard runs are included. Once the Python dependencies are installed, use the run commands in each section. Follow the raw-data steps only to rebuild an analysis input.

## Included data

| Experiment | Bundled analysis input |
| --- | --- |
| Illustrative | Continuous and nominal CSV files for all eight examples in `illustrative/data/` |
| EPA NRSA | The 1,915-site table with all analysis strata in `nrsa/data/processed/extended_sites.parquet` |
| Natural Earth | The joined 7,270-city table in `natural_earth/data/processed/analysis_data.parquet` |
| Chicago | Assigned census-block counts, area crosswalks, alternate boundary assignments, and block adjacency in `chicago/data/processed/`, plus `chicago/data/sides_mapping.csv` |
| USDA FIA | The frozen 86,983-plot table in `fia/data/frozen/plots.parquet` |

## Environment

Use Python 3.11. Run the commands from the repository root in a Bash-compatible shell. The spatial baselines and bootstrap comparisons can take several minutes and write intermediate arrays to disk.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduction settings

- The factor detector (FD) uses 1,000 upper-tail permutations, the add-one correction, and a significance threshold of 0.05. Use the explicit permutation counts in the commands below.
- The ecological detector (ED) and interaction detector (ID) use 10,000 paired bootstrap replicates. The 5th and 95th percentiles form the central 90% interval used in the paper.
- ED compares signed differences on the final index scale. ID compares the joint partition's index with the minimum, maximum, and sum of the two single-partition indices. A joint partition with identical membership to a single partition is classified as single-factor equivalence (SFE) by construction.
- Use the full-precision outputs to determine significance and interaction types. Round point estimates to four decimal places for Table III and six for Tables V and VI.

## Illustrative experiments

The bundled files `illustrative_continuous_final.csv` and `illustrative_nominal_final.csv` contain the five continuous examples (a–e) and the three nominal examples (f–h), respectively. Each example contains all 64 observations on its 8 × 8 grid, including the grid position, stratum label, and target value. These synthetic CSV files are the direct inputs to the table and Figure 2 scripts.

```bash
mkdir -p illustrative/results
python illustrative/code/run_illustrative.py \
  --data-dir illustrative/data \
  --out illustrative/results/illustrative_results.csv \
  --J 1000 --seed 20260903
```

Read `illustrative/results/illustrative_results.csv` for Table III. The Shannon index and `R_N` represent the same column in the table.

To render Figure 2, install Times New Roman so Matplotlib can find it, then run the following command. The combined PDF appears at `illustrative/figures_logic_style_v5/illustrative_examples_8panel.pdf`.

```bash
MPLBACKEND=Agg python illustrative/plot_illustrative_logic_style_v5_final.py
```

## EPA NRSA

The 2023–2024 National Rivers and Streams Assessment analysis uses `PCT_SAFN`, the percentage of streambed covered by sand and finer sediment. After filtering and deduplicating sites, the analysis has 1,915 sites with 3 ECO3, 9 ECO9, and 16 major-basin strata.

### Run with the bundled input

```bash
python nrsa/run_processed.py --jobs 4
```

### Rebuild from raw data

Download the physical habitat, site information, and metadata CSV files into `nrsa/data/raw/` with the downloader below, or save the linked files there using their original filenames. [EPA data catalog](https://www.epa.gov/national-aquatic-resource-surveys/data-national-aquatic-resource-surveys) · [Physical habitat metrics](https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_physicalhabitat_metrics.csv) · [Site information](https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_siteinfo.csv) · [Physical habitat metadata](https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_physicalhabitat_metrics_metadata.csv)

```bash
python nrsa/reproduce.py --stage download
python nrsa/run_processed.py --stage prepare
```

The prepare stage calls `nrsa/code/prepare_nrsa2324.py` to join habitat and site records, select sampled sites, and deduplicate sites. It then calls the existing loader in `nrsa/code/alternative_stratification_analysis.py` to attach the basin and other stratification labels. The final input is written to `nrsa/data/processed/extended_sites.parquet`.

### Outputs

Use the following files under `nrsa/results/tables/`.

| Paper table | Output | Rows to use |
| --- | --- | --- |
| V | `fd.csv` and `baseline_fd.csv` | `AG_ECO3`, `AG_ECO9`, and `MAJ_BASIN` |
| VII | `ecology_detector_results.csv` | Pairwise comparisons among the same three factors |
| IX | `interaction_detector_results.csv` | Pairwise interactions among the same three factors |

The $q_s$ permutation holds the target and coordinates fixed and shuffles the stratum labels. The continuous $R_C$ implementation uses natural-log KL divergence and pooled Freedman–Diaconis bins. $B_C$ uses six pooled equal-width bins and base-2 logarithms for KL divergence and stratification entropy. Histograms use fixed edges across strata and permutations. For ECO3 × ECO9, read `support_basis` for the structural SFE decision. For other pairs, compare `point_interaction_type` with `bootstrap_supported_type`.

## Natural Earth

The analysis joins city and country attributes on `ADM0_A3` and retains 7,270 cities with positive `POP_MAX` in 217 countries or territories. The four partitions are continent (CONT, 6), World Bank region (WB, 7), income group (IGRP, 5), and economy type (ECON, 7).

### Run with the bundled input

```bash
python natural_earth/run_processed.py --jobs 4
```

### Rebuild from raw data

Save the full 1:10m Populated Places v5.1.2 and Admin 0 Countries v5.1.1 ZIP archives in `natural_earth/data/raw/`. The prepare stage uses `natural_earth/ssh_suite/data.py` to read the DBF attributes, join the countries, apply the population and continent filters, and write `natural_earth/data/processed/analysis_data.parquet`. [Populated Places download](https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_populated_places.zip) · [Admin 0 Countries download](https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip)

| Archive | SHA-256 |
| --- | --- |
| `ne_10m_populated_places.zip` | `cd149186f03d2603e0410da399b980a4357d0ac32d3a2305a49ed3dffcc41d7b` |
| `ne_10m_admin_0_countries.zip` | `ce1ac7036499a0edd641fbc093cd209a98f96a49d2eca8480aaacad35138a7f6` |

```bash
python natural_earth/run_processed.py --stage prepare --data-dir natural_earth/data/raw
```

### Outputs

The original spatial baseline keeps coordinates fixed and independently permutes the target and stratum labels (`--qs-permutation both`). To apply the label-only FD protocol of Section III-D to $q_s$, repeat with `--qs-permutation labels` and a different `--results-dir`. Both settings reproduce the $q_s$ point estimates and significance flags in Table V. The continuous information baselines use six pooled equal-width bins, with natural logs for $R_C$ and base-2 logs for $B_C$. The other FD tests hold the target fixed.

Use the following files under `natural_earth/results/`.

| Paper table | Output |
| --- | --- |
| V | `main/fd_final_significance.csv` and `baselines/fd_significance.csv` |
| VII | `main/ed_significance_paper_literal.csv` |
| IX | `main/id_significance_paper_literal.csv` |

Use an empty results directory for each run. To keep a previous run, provide a new path with `--results-dir`. An existing result directory can be passed to `python natural_earth/make_suite_figures.py --results-dir natural_earth/results` for diagnostic plots.

## Chicago 2020 Census

The target is the five-category race and ethnicity classification for 2,746,388 residents. The four partitions contain 77 community areas (CA), 9 city regions (CR), 50 wards (Ward), and 22 police districts (PD). The workflow assigns community areas and the 2015–2023 wards by census block internal points. It assigns police districts by maximum overlap and derives the city regions from `chicago/data/sides_mapping.csv`.

### Run with the bundled input

```bash
python chicago/reproduce.py --stage main --permutations 1000
python chicago/reproduce.py --stage baselines --permutations 1000
```

The main stage uses the assigned census-block counts and the boundary sensitivity tables. The spatial baselines use the bundled adjacency matrix and block order.

### Rebuild from raw data

Use a separate copy of the repository for raw preprocessing. Place the original sources under `chicago/data/raw/`, using the destination names in [the Chicago configuration](chicago/config/default.yaml). The `--stage download` command fetches those sources. For manual preparation, the required files are the Illinois PL 94-171 archive, the census field-name workbook, the Cook County TIGER block archive, the community and historical ward GeoJSON files, the ward and police district metadata JSON files, and the Zenodo record, crosswalks, and police district shapefile with its sidecar files. [Illinois 2020 PL 94-171 data](https://www2.census.gov/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171/Illinois/) · [Cook County 2020 TIGER block files](https://www2.census.gov/geo/tiger/TIGER2020PL/STATE/17_ILLINOIS/17031/) · [Community area boundaries](https://data.cityofchicago.org/Facilities-Geographic-Boundaries/Boundaries-Community-Areas/igwz-8jzy) · [2015–2023 ward boundaries](https://data.cityofchicago.org/Facilities-Geographic-Boundaries/Boundaries-Wards-2015-/sp34-6z76) · [Police district metadata](https://data.cityofchicago.org/api/views/fthy-xz3r) · [City-region mapping source](https://consortium.uchicago.edu/sites/default/files/2020-07/Trends%20in%20Computer%20Science%20Education-Jun2020-Consortium.pdf)

The processed geographic inputs use the police district files and census-block crosswalks from *CPD Beat to Census Block Crosswalk*, version 1, by Christopher Graziul, Andrew Keller, and Margaret Beale Spencer (2025). [Zenodo dataset](https://doi.org/10.5281/zenodo.18111458) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

```bash
python chicago/reproduce.py --stage download
python chicago/reproduce.py --stage prepare
```

The prepare stage runs `chicago/src/chicago_adgd/census.py` to construct the census-block population table and `chicago/src/chicago_adgd/geography.py` to assign strata and build the area crosswalks. Both write to `chicago/data/processed/`. To regenerate adjacency from the raw TIGER file, move `block_adjacency_order1.npz` and `block_adjacency_order.csv` out of that directory before running the baselines command. It rebuilds those files through `chicago/src/chicago_adgd/spatial_neighbors.py`. The bundled files preserve the original geographic assignments. Rebuilding polygon overlaps can change some alternate ward assignments used in the boundary sensitivity analysis. The reported ward results use the census-block internal-point assignment.

### Outputs

Use these files under `chicago/results/`. The resident-level FD randomization uses fixed-margin count tables. The ED and ID bootstrap resamples residents using aggregate counts. The spatial baselines use first-order block adjacency with fixed block populations and random category assignments.

| Paper table | Output |
| --- | --- |
| VI | `fd_results.csv` and `baseline_fd_results.csv` |
| VIII | `ed_results.csv` |
| X | `id_results.csv` |

## USDA Forest Service FIA

The target is the forest type group of the dominant forest condition. The analysis uses 86,983 plots surveyed in 2020–2024 in the 48 contiguous states, with 31 target categories. The four partitions are state (ST, 48), inventory unit within state (IU, 194), ecological division (EDIV, 19), and ecological province (EPROV, 36).

### Run with the bundled input

The standard run uses `fia/data/frozen/plots.parquet`, the fixed analysis input derived from the public FIADB. The entry point checks its SHA-256, builds the spatial graph, and runs FD, ED, ID, and spatially weighted mutual information (SWMI).

```bash
python fia/reproduce.py --permutations 1000 --workers 4
```

### Rebuild from raw data

To rebuild the analysis table from the upstream source files, first install the Poppler `pdftotext` utility. Download the per-state `PLOT`, `PLOTGEOM`, and `COND` archives and the reference files with the supplied downloader. Supply a local copy of the AGD manuscript with `--raw-manuscript`. The prepare stage calls `fia/code/preprocess.py`, checks `fia/data/processed/plots.parquet` against the included snapshot, and builds the spatial graphs with `fia/code/graph.py`. [FIA DataMart](https://research.fs.usda.gov/products/dataandtools/fia-datamart) · [FIADB CSV downloads](https://apps.fs.usda.gov/fia/datamart/CSV/) · [USFS ecological subregions](https://www.fs.usda.gov/research/publications/misc/73327-wo-gtr-76b-mcnab2007.pdf)

```bash
mkdir -p fia/data/raw fia/metadata
python fia/code/download.py
python fia/reproduce.py --stage prepare --raw-manuscript /path/to/agd-manuscript.pdf
```

### Outputs

Use these files under `fia/results/`. Select `Mode`, `Shannon`, and `Gini` for the paper's nominal AGD indices. The baseline labels `BN`, `SRS_D`, and `SWMI` map to $B_N$, $D_{\mathrm{SRS}}$, and $Q_{\mathrm{SWMI}}$, respectively. For nested pairs in Table X, use the `structural_equality` field for SFE.

| Paper table | Output |
| --- | --- |
| VI | `fd/fd.csv`, `baselines/fd.csv`, and `baselines/swmi_fd.csv` |
| VIII | `ed/ed.csv` |
| X | `id/id.csv` |
