# Support Vector Machines on German Wind Turbines (MaStR)

Mini project for **Chapter 5 – Support Vector Machines** of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.), built on a real, current German dataset: all onshore wind turbines in operation registered in the **Marktstammdatenregister (MaStR)** of the Bundesnetzagentur.

Part of my chapter-by-chapter ML journey:
[Ch. 1](https://github.com/AT3060/car-fuel-consumption-prediction---life-satisfaction-prediction) ·
[Ch. 2](https://github.com/AT3060/ml-02-nrw-land-value-prediction) ·
[Ch. 3](https://github.com/AT3060/ml-03-road-accident-severity-classification) ·
[Ch. 4](https://github.com/AT3060/ml-04-german-power-grid-training-models) ·
**Ch. 5**

## Tasks (following the sections of Chapter 5)

| Part | Chapter section | Task |
|---|---|---|
| 1 | Data | Download MaStR wind units with `open-mastr`, keep onshore turbines in operation, clean outliers |
| 2 | Linear SVM classification | Classify *new generation* turbines (commissioned 2017+, the start of onshore auctions) from rotor diameter and hub height; plot decision boundary and margin |
| 3 | Hard & soft margin, scaling | Why a hard margin fails here, effect of `C`, SVM with and without `StandardScaler` |
| 4 | Nonlinear SVM classification | Predict the manufacturer: polynomial features + `LinearSVC`, polynomial kernel, RBF similarity features (landmarks), RBF kernel with `GridSearchCV`, honest evaluation with a location-grouped split |
| 5 | SVM classes & complexity | Training time of `LinearSVC`, `SGDClassifier(loss="hinge")` and kernel `SVC` |
| 6 | SVM regression | Predict rated power (kW) with `LinearSVR` and `SVR`; effect of ε on support vectors |
| 7 | Under the hood | Decision function and hinge loss by hand, linear SVM trained with my own gradient descent, kernel SVM prediction from the dual coefficients |

## Features used

`rotorDiameter`, `hubHeight`, `netCapacity`, `specificPower` (W/m² of swept rotor area), `year` (commissioning), `latitude`, `longitude`.

## Results (MaStR data, December 2026)

28,892 onshore turbines in operation after cleaning (from 44,570 registered wind units).

| Task | Model | Result |
|---|---|---|
| New generation (2017+) | `LinearSVC` (2 features) | accuracy 0.899 |
| Manufacturer (7 classes) | `LinearSVC` | accuracy 0.534 |
| | Polynomial features (3) + `LinearSVC` | accuracy 0.681 |
| | `SVC`, polynomial kernel | accuracy 0.678 |
| | 500 RBF similarity features + `LinearSVC` | accuracy 0.750 |
| | `SVC`, RBF kernel, tuned – random split | **accuracy 0.948**, macro F1 0.924 |
| | `SVC`, RBF kernel – split by 10 km grid cell | 0.802 (with location), **0.892 (without location)** |
| Rated power (kW) | Baseline (mean) | MAE 1,105 kW |
| | `LinearSVR` | MAE 331 kW, R² 0.892 |
| | `SVR`, RBF kernel | **MAE 202 kW, R² 0.951** |

Key observations:

* The linear model relies almost only on **rotor diameter** (weights ≈ [1.01, −0.03] for rotor diameter and hub height).
* Kernel SVMs are essential for the manufacturer task: each brand builds a fixed set of rotor sizes and power ratings.
* **Data leakage check:** a random split lets turbines of the same wind farm appear in train and test. Splitting by 10 km grid cells lowers the accuracy from 0.905 to 0.802; dropping latitude/longitude raises it again to 0.892, because the model then has to learn turbine designs instead of memorising wind-farm locations.
* `SVC` (RBF) training time grew about 3× per doubling of the data; `LinearSVC` and `SGDClassifier` stayed near 0.1 s.
* Increasing ε in `SVR` from 10 to 500 cut the support vectors from 6,864 to 895, while the MAE rose only from 199 to 292 kW.
* My own gradient descent on the hinge loss reproduces `LinearSVC(loss="hinge")`, and the kernel SVM's predictions are reproduced by hand from its support vectors.

![Map and turbine growth](images/01_map_and_growth.png)
![Linear SVM boundary](images/02_linear_boundary.png)
![Confusion matrix – manufacturer](images/04_confusion_matrix_brand.png)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook 05_wind_turbines_svm.ipynb
```

The first run downloads the wind part of the MaStR export (a few minutes) and saves the cleaned table to `data/wind_turbines_onshore.csv`. Later runs read that file directly.

## Data and licence

* Source: Marktstammdatenregister, Bundesnetzagentur – [www.marktstammdatenregister.de](https://www.marktstammdatenregister.de)
* Licence: Datenlizenz Deutschland – Namensnennung – Version 2.0 ([dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0))
* Downloaded with [open-mastr](https://github.com/OpenEnergyPlatform/open-MaStR); the CSV in `data/` is a cleaned extract.

## Tools

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter · open-mastr
