# CNN-LSTM Replication and Hyperparameter Optimization with a Genetic Algorithm for Household Electric Power Consumption Prediction at Four Time Resolutions

**Group 5**, Final Project (Tugas Besar, Paper No. 4), *Pembelajaran Mendalam untuk Teknik Elektro* (Deep Learning for Electrical Engineering), Magister Teknik Elektro (Master of Electrical Engineering), Telkom University.

| Name | NIM |
|---|---|
| Dimas Rozi Santoso | 101012300402 |
| Arif Zaki Risquloh | 101012300049 |
| Dzakwan Farrel Kusuma | 101012300347 |

This repository replicates the CNN-LSTM model of Kim & Cho (2019) on the UCI Individual Household Electric Power Consumption dataset, and tests one extension: hyperparameter optimization with a Genetic Algorithm (GA-CNN-LSTM), which the original authors name as future work.

> Kim, T.-Y. and Cho, S.-B., "Predicting residential energy consumption using CNN-LSTM neural networks," *Energy*, vol. 182, pp. 72–81, 2019. DOI: [10.1016/j.energy.2019.05.230](https://doi.org/10.1016/j.energy.2019.05.230)

## Links

| Resource | Link |
|---|---|
| Replication notebook on Kaggle | <https://www.kaggle.com/code/eunolayo/replikasi-paper-power-comsumption> |
| AI chat log 1 (Claude) | <https://claude.ai/share/4dd8f5e7-1f36-4dd1-84a3-04f9474085a3> |
| AI chat log 2 (Gemini) | <https://share.gemini.google/LqnvPB9KjP28> |
| Dataset (UCI) | <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption> |

## Repository contents

| File | Description |
|---|---|
| `replikasi-paper-power-comsumption.ipynb` | Replication of the paper: Figures 1–8 and Tables 2, 4, 5, 6, 7, 8 (14 cells). Same notebook as the Kaggle link above. |
| `usulan-paper-power-comsumption.ipynb` | Proposed extension. Cells 1–13 are **identical** to the replication notebook; cell 14 adds the GA optimization and the comparison with the baseline (Figure 9, Table 9). |
| `Final_Project_Report_Paper4_CNN-LSTM_EN.pdf` / `.docx` | Project report (English, IEEE two-column format, 6 pages). |
| `Laporan_Tugas_Besar_Paper4_CNN-LSTM_Kaggle_Final.pdf` / `.docx` | Project report (Indonesian version of the same report). |
| `Final_Project_Slides_CNN-LSTM_EN.pptx` | Presentation slides (English, 8 slides, with speaker notes). |
| `Tubes_Deep_Learning_CNN-LSTM_Canva_Style.pptx` | Presentation slides (Indonesian version). |
| `README.md` | This file. |

Files produced when a notebook runs (saved automatically):

- `figures/`: `fig1_decomposition.png`, `fig2_var_irf.png`, `fig3_architecture.png`, `fig4_cv_boxplot.png`, `fig5_prediction_comparison.png`, `fig6_multi_resolution.png`, `fig7_kernel_internal.png`, `fig8_cam_features.png`, `fig_training_curve.png`, and (proposal notebook only) `fig9_ga_convergence.png`. Figures are saved at 600 DPI.
- `tables/`: `table2_architecture.csv`, `table4_dataset_stats.csv`, `table_cv_10fold_summary.csv`, `table6_dl_comparison.csv`, `table7_multi_resolution.csv`, `table8_benchmarks.csv`, `fig8_cam_scores.csv`, and (proposal notebook only) `table9_ga_vs_baseline.csv`, `ga_best_hyperparameters.csv`.

On Kaggle both folders are created under `/kaggle/working/`.

## Dataset

**Individual Household Electric Power Consumption**, UCI Machine Learning Repository.

- Dataset page: <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>
- DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54)
- Creators: Georges Hébrail and Alice Bérard
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Direct download: <https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip> (about 19.7 MB zipped; `household_power_consumption.txt` is about 126.8 MB after extraction)

Content: 2,075,259 one-minute measurements from a single household, December 2006 to November 2010, of which 25,979 rows have missing values (marked `?`). The notebooks drop those rows, leaving 2,049,280 rows (2006-12-16 17:24:00 to 2010-11-26 21:02:00).

The dataset is **not included** in this repository. The notebooks read a Kaggle copy named `eunolayo/power-comsumption` (path `/kaggle/input/datasets/eunolayo/power-comsumption/household_power_consumption.txt`). The Kaggle page lists this data source as private, so you may not be able to attach it. In that case download the file from UCI and upload it as your own Kaggle dataset (see below). Cell 2 checks that the row count (2,075,259) and the missing-value count (25,979) match the paper and UCI.

## Environment and library versions

The notebooks were run on **Kaggle Notebooks** with the **GPU T4 x2** accelerator (run date 2026-12-21, from the cell timestamps).

| Component | Version | Source of the information |
|---|---|---|
| TensorFlow / Keras | **2.21.0** | printed in the output of cell 1 |
| Python | 3.10.0 | notebook metadata (confirm with `python --version`; metadata can differ from the real runtime) |
| GPU setup | 2 × NVIDIA T4, `MirroredStrategy` (NCCL), `mixed_float16` precision | output of cell 1 |
| NumPy, pandas, Matplotlib, scikit-learn, statsmodels | **not recorded in the notebooks** | default packages of the Kaggle image at run time |

The notebooks only print the TensorFlow version, and the Kaggle page does not list the others, so the remaining versions cannot be stated exactly. To pin them, run this cell in your environment and keep the output (or save it as `requirements.txt`):

```python
import sys, numpy, pandas, matplotlib, sklearn, statsmodels, tensorflow as tf
for name, mod in [("python", sys), ("numpy", numpy), ("pandas", pandas), ("matplotlib", matplotlib),
                  ("scikit-learn", sklearn), ("statsmodels", statsmodels), ("tensorflow", tf)]:
    print(name, getattr(mod, "__version__", sys.version.split()[0]))
```

Minimal `requirements.txt` (only TensorFlow is pinned because it is the only version recorded):

```text
tensorflow==2.21.0
numpy
pandas
matplotlib
scikit-learn
statsmodels
```

The notebooks contain no `pip install` command; all libraries above are preinstalled on Kaggle.

## How to run

### Option A: Kaggle (the setup we used)

1. Open the notebook: <https://www.kaggle.com/code/eunolayo/replikasi-paper-power-comsumption> and click **Copy & Edit**. Alternatively, create a new notebook and use **File → Import Notebook** with `replikasi-paper-power-comsumption.ipynb`. Repeat with `usulan-paper-power-comsumption.ipynb` for the GA experiment.
2. Add the data with **Add Input**. If the `eunolayo/power-comsumption` dataset is not available to you, download the zip from UCI, extract `household_power_consumption.txt`, upload it as a new Kaggle dataset, and attach that. Cell 2 searches `/kaggle/input` for `*household_power_consumption*.txt` automatically.
3. Set **Settings → Accelerator → GPU T4 x2**. A P100 may also work but we did not test it.
4. Choose **Run All**. Figures and tables appear in `/kaggle/working/figures` and `/kaggle/working/tables`.

For timing: on T4 x2, one epoch of the main minute-resolution model (1,441 steps, batch size 1,024) takes about 133–143 s. We did not record the total runtime of the whole notebook.

### Option B: Google Colab or a local machine (not tested by us)

Change two things:

1. Cell 1, output paths:
   ```python
   FIG_DIR = "./figures"
   TBL_DIR = "./tables"
   ```
2. Cell 2, replace the `glob` search block (from `matches = ...` to `DATA_PATH = matches[0]`) with:
   ```python
   DATA_PATH = "household_power_consumption.txt"  # the file downloaded from UCI, in the same folder
   ```

Install TensorFlow 2.21.0 and use a GPU if possible. Without a GPU, training on 1.47 million windows per epoch will be very slow. With one GPU the batch size automatically becomes 512 (`512 × number of GPUs`).

## Experimental protocol (summary)

**Data and split**

- 10 input features: `Sub_metering_3`, `Sub_metering_2`, `Sub_metering_1`, `Global_intensity`, `Voltage`, `Global_reactive_power`, `Global_active_power`, `Time` (hour), `Date` (day of month), `Month`. Target: `Global_active_power` (kW).
- Input window of 60 steps, output of the next 60 steps, `stride = 1`, for all four resolutions (minute, hour, day, week). Hourly, daily and weekly data are built with `resample().mean()`.
- `MinMaxScaler` fitted on the training data only.
- Minute resolution: **chronological** split of 72% train / 8% validation / 20% test, giving 1,475,362 / 163,824 / 409,737 windows.
- Hour/day/week resolutions: the first 80% of windows for training and the last 20% for testing (hour 27,239 / 6,810; day 1,051 / 263; week 70 / 18). Validation is 10% of the training data (`validation_split=0.1`).
- `tf.data` streaming (`timeseries_dataset_from_array`) cuts windows per batch, so only about 90 MB of RAM is used.

**Replication model (Table 2 of the paper, 192,988 parameters, checked in cell 5)**

`Conv2D(64, (2,1), ReLU)` → `MaxPool(2,1)` → `Conv2D(64, (2,1), ReLU)` → `MaxPool(2,1)` → `TimeDistributed(Flatten)` → `LSTM(64)` → `Dense(32)` → `Dense(60)`.
Adam optimizer (lr 1e-3), MSE loss, at most 20 epochs, `EarlyStopping` (patience 4, best weights restored) and `ReduceLROnPlateau` (factor 0.5, patience 2, minimum lr 1e-5).

**Comparison models in the replication notebook:** Linear Regression, Decision Tree, Random Forest and MLP (10-fold cross-validation on at most 15,000 windows), plus LSTM, GRU, Bi-LSTM and Attention-LSTM (Table 6).

**Proposal: Genetic Algorithm (cell 14 of the proposal notebook)**

- Search space: `conv1_filters` and `conv2_filters` ∈ {32, 64, 96, 128}; `lstm_units` ∈ {32, 64, 96, 128}; `dense_units` ∈ {16, 32, 64}; `dropout` ∈ {0.0, 0.1, 0.2}; `lr` ∈ {5e-4, 1e-3, 2e-3} (1,728 combinations).
- Population 6, 4 generations, elitism (best 2), uniform crossover and mutation (probability 0.25) from the best 3 parents. The first initial individual is the paper configuration (64/64/64/32/0.0/1e-3).
- Fitness: best validation MSE after at most 5 epochs on proxy data with `stride = 15`.
- The best configuration is retrained on the full data (`stride = 1`) with the same training scheme as the replication and compared on the test set.

## Results (single run, from the notebook outputs)

Replication, test set, kW scale (CNN-LSTM, cell 11):

| Resolution | MSE | RMSE | MAE | MAPE (%) | Paper MSE |
|---|---|---|---|---|---|
| Minute | 0.4184 | 0.6469 | 0.4110 | 63.53 | 0.3738 |
| Hour | 0.4001 | 0.6326 | 0.4680 | 65.60 | 0.3549 |
| Day* | 0.0765 | 0.2766 | 0.2161 | 25.21 | 0.1037 |
| Week* | 0.0492 | 0.2218 | 0.1713 | 19.35 | 0.0952 |

\* Day and week results are optimistic: part of the test targets also appear as training targets (18.3% for day, 76.6% for week), so they must not be read as beating the paper. See Section IV-B of the report.

Proposed GA-CNN-LSTM vs. baseline, minute resolution (cell 14):

| Model | Parameters | MSE | RMSE | MAE | MAPE (%) |
|---|---|---|---|---|---|
| CNN-LSTM baseline (Table 2) | 192,988 | 0.4184 | 0.6469 | 0.4110 | 63.53 |
| GA-CNN-LSTM (proposed) | 550,556 | 0.4091 | 0.6396 | 0.4092 | 64.72 |

Best hyperparameters found by the GA: `conv1_filters=64`, `conv2_filters=128`, `lstm_units=96`, `dense_units=32`, `dropout=0.0`, `lr=1e-3`.

**Main takeaways**

- The architecture is reproduced exactly (192,988 parameters), but minute and hour MSE are 11.9% and 12.7% above the paper.
- A plain LSTM (MSE 0.4120 at minute resolution) is not worse than the CNN-LSTM in our runs, so the paper's claim that CNN-LSTM beats LSTM was not confirmed on MSE.
- GA lowers minute MSE by 2.2%, but MAPE rises by 1.9%, the model has 2.85 times more parameters, and the gap to LSTM (0.7%) and Bi-LSTM (0.4%) is small. The improvement is therefore **not proven to be real**.

**Important:** every number above comes from **one training run**. The notebooks do not fix the TensorFlow seed (only `random` and `numpy` are seeded with 42), so your results may differ slightly, and a difference as small as 2% (MSE 0.4184 vs 0.4091) may be within run-to-run variation. See the report for the full analysis and limitations.

## Use of generative AI

We used generative AI assistants during this project: to explain the reference paper and technical terms, to read and review the notebook code, to help interpret results and find their limitations, and to help draft the report. All model training was run by the group on Kaggle, the experimental numbers come from the notebook outputs, and the group members checked the content and are responsible for it. The chat logs are shared here:

- Claude: <https://claude.ai/share/4dd8f5e7-1f36-4dd1-84a3-04f9474085a3>
- Gemini: <https://share.gemini.google/LqnvPB9KjP28>

## References

1. T.-Y. Kim and S.-B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," *Energy*, vol. 182, pp. 72–81, 2019. doi:10.1016/j.energy.2019.05.230
2. G. Hébrail and A. Bérard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2012. doi:10.24432/C58K54

The full reference list is in the report.

## License

The dataset is licensed under CC BY 4.0 (Hébrail & Bérard, UCI); attribution is required. This repository is submitted as coursework.
