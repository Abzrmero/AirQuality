# Air Quality Classification

A machine learning notebook comparing three classification models using nine environmental and demographic features. The goal is to distinguish Good, Moderate, Poor and Hazardous air quality labels and compare how each model handles the less common classes.

## Dataset

- [Air Quality and Pollution Assessment](https://www.kaggle.com/datasets/mujtabamatin/air-quality-and-pollution-assessment), published by Mujtaba Mateen on Kaggle in 2024.
- Version 2 (4 December 2024). The bundled `pollution_dataset.csv` contains 5,000 samples, nine numeric features and four target categories. The CSV has a local filename and different file formatting; the parsed rows and their order match the source download.
- Licensed under Apache 2.0 (see [DATASET-LICENSE](DATASET-LICENSE)). The data itself has not been modified in the repository. The notebook clips negative concentrations during processing.
- Classes: 2,000 Good, 1,500 Moderate, 1,000 Poor and 500 Hazardous samples.

The source describes these as regional environmental and demographic measures, but provides no measurement timestamps, named locations or explicit labelling procedure. Although useful for a classification exercise, the dataset cannot establish performance on new locations or seasons. Labels are not confirmed to follow official AQI thresholds or represent current air quality.

## Running the notebook

Python 3.12 was used for the local check. Open a terminal in the repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook air_quality_classification.ipynb
```

On Windows, use `.venv\Scripts\activate` instead of the source command. Linux users may need the distribution's Python venv package. Select the Python environment above and run all cells from top to bottom. For a reproducible, non-interactive run:

```bash
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output air_quality_classification.executed.ipynb air_quality_classification.ipynb
```

The bundled data is the only input. No API credentials or network access are needed after package installation. The hyperparameter grids can take several minutes on CPU.

## Approach

1. Inspect the columns, missing values, negative measurements and label distribution. Clip negative pollutant concentrations to zero; this is a modelling assumption.
2. Reserve a stratified 20% test set (1,000 rows). Explore only the 4,000 training rows.
3. Compare a majority-class baseline, logistic regression (with scaling inside the pipeline), random forest and XGBoost using five stratified training folds. Tune the two tree models using macro F1.
4. Select a model using only training cross-validation results, then report test accuracy, macro F1 and recall for the Hazardous class. The latter matters because a hazardous reading incorrectly classified as a lower category is not shown clearly by accuracy alone.
5. Inspect the confusion matrix and XGBoost feature importance as a descriptive comparison.

The original notebook and model grids have been retained, with AI-assisted corrections to reproducibility, test-set separation, metric computation and documentation in December 2026. Previous saved results had labelled Hazardous-class F1 as recall; they are superseded by the freshly computed results below. No historical results have been fabricated.

## Results

Fresh notebook execution on 26 December 2026 using Python 3.12.3 and the pinned dependencies. All 16 code cells completed without errors or warnings. The run took approximately 71 seconds on the test laptop.

| Model | CV macro F1 | Test accuracy | Test macro F1 | Hazardous recall |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.1429 | 0.400 | 0.1429 | 0.00 |
| Logistic regression | 0.9164 | 0.930 | 0.9009 | 0.78 |
| Random forest | 0.9360 | 0.948 | 0.9203 | 0.79 |
| XGBoost | 0.9344 | 0.953 | 0.9315 | 0.88 |

Random forest was selected by the highest training CV macro F1, before viewing the test set. XGBoost scored slightly higher on the held-out data, but changing the selection on that evidence would undermine the separation between tuning and final evaluation. The updated notebook contains the actual run outputs, including the classification report, plots and confusion matrix.

## Limitations

The test rows come from the same source as the training rows. There is no external time or geographic validation, no confirmed labelling procedure, and possible dependence between samples cannot be ruled out.

The training data also contains 159 humidity values above 100 (maximum 128.1), all from the Poor or Hazardous classes. If these represent relative-humidity percentages, they are suspicious and may reflect patterns used to construct the labels. They were retained as supplied, rather than assuming a correction. High scores therefore do not establish performance on real measurements.

The notebook is an academic classification exercise and is not suitable for health advice or live air quality alerts.
