# Economic History Explorer

A Python and JupyterLab project for exploring public finances, growth, and government bond yields in the IMF's *Public Finances in Modern History* database. The explorer helps you compare historical series, find unusual observations, and turn them into questions for historical research.

The project began with a question about comparing French and Greek government bond yields. Which years and definitions make the comparison meaningful? A later search for historical extremes pointed to Sudan, whose central government debt was recorded at **495.20% of GDP in 1992**. That result showed how a ranking could lead to a closer look at the data and the history behind it.

## Explore the data

Open the [Interactive Explorer](notebooks/03_interactive_analysis.ipynb) and run all cells. The notebook has five tabs:

| Tab | What you can do |
|---|---|
| Explore Indicators | Plot one or more indicators across countries and years. Use strict comparison for matching observations or exploratory mode to see each available series. |
| Country Dashboard | View several indicators for one country alongside notes on data gaps and government coverage. |
| Country Rankings | Rank countries for one year or a historical period. Use the coverage controls to see how eligibility affects the results. |
| Descriptive Statistics | Summarise how indicators behaved over a selected period. |
| Historical Extremes | Find the highest or lowest observations and open the corresponding historical series. |

To try the workflow, open **Historical Extremes**, select public debt, keep the full year range and **All Coverage**, and look for the highest observations. Sudan in 1992 and Sudan in 1994 occupy the first two positions in the dataset used here. Open the Sudan series to see the gaps and surrounding years before interpreting the ranking.

## Case studies

| Notebook | What it investigates |
|---|---|
| [France and Greece](notebooks/04_france_greece_case_study.ipynb) | Compares growth, debt, public finances, and real bond yields. The notebook uses data coverage checks to establish which years support direct comparisons and interprets the divergence during the Greek sovereign debt crisis. |
| [Sudan's public debt](notebooks/05_Sudan_Public_Debt_Observation.ipynb) | Starts from the 1992 ranking result and follows the debt series through its 1994 rebound. It checks the fiscal data and looks at earlier IMF borrowing, arrears, and the exchange rate regime for historical context. |

## Setup and reproduction

Use **Python 3.12**. From the repository root, create a virtual environment, install the dependencies, and start JupyterLab. The commands below use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

1. To reproduce the data preparation, place the IMF workbook at `data/raw/IMF_Fiscal_Data.xlsx`. The [data exploration notebook](notebooks/01_data_exploration.ipynb) explains the input and its limitations.
2. In JupyterLab, open the [data cleaning notebook](notebooks/02_data_cleaning.ipynb) from the `notebooks` folder and run all cells. It writes `data/processed/imf_public_finances_clean.parquet`. If that file is already present, you can open the explorer directly.
3. Open the interactive explorer or either case study and run all cells. They use the same processed dataset.

Export figures from the explorer as **HTML, PNG, SVG, or PDF**. HTML preserves Plotly hover and zoom. Static exports use Kaleido and require an installed copy of Chrome. If Chrome is in a custom location, set `ECONOMIC_EXPLORER_CHROME_PATH` to the executable path before starting JupyterLab. Exports are saved in an `exports` folder under the notebook's working directory.

Run the automated tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Data and interpretation

The cleaned dataset used here contains **12,557 country and year rows across 151 countries**, spanning 1800 to 2024 overall. Coverage varies by country, year, and indicator. The cleaning code standardises selected country names and removes leading years with no economic observations. It preserves later gaps.

Strict comparisons use years with recorded values for all selected countries and, for fiscal indicators where applicable, matching central or general government coverage. Historical extrema identify observations worth investigating. Their interpretation depends on the underlying sources, definitions, and historical context. In the France and Greece case study, the gap between the real bond yield and real GDP growth is used as an exploratory indicator. Analysing debt dynamics would require the effective interest rate on outstanding debt alongside the other components.

Reusable data checks, analysis, charting, and table styling live in [`src/`](src/). The [`tests/`](tests/) directory covers these components.

The data come from the IMF’s [Public Finances in Modern History database](https://www.imf.org/external/datamapper/datasets/FPP).

Use and redistribution of the data are subject to the
[IMF's terms for statistical data](https://www.imf.org/en/About/copyright-and-terms).
