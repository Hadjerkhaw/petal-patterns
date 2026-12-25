<div align="center">

<img src="assets/hero_banner.png" alt="Petal Patterns Banner" width="100%"/>

# Petal Patterns
### *Iris Botanical Classification — Powered by K-Nearest Neighbors*

[![Python](https://img.shields.io/badge/Python-3.10%2B-6D28D9?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-KNN%20Classifier-059669?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Baseline K=5](https://img.shields.io/badge/K%3D5%20Accuracy-93.33%25-A78BFA?style=for-the-badge)](#actual-results-k-sweep--decision-boundaries)
[![Tuned Accuracy](https://img.shields.io/badge/Tuned%20Accuracy-96.67%25-059669?style=for-the-badge)](#actual-results-k-sweep--decision-boundaries)

*Exploring distance-based classification in standardized botanical feature space, tuning neighborhood size $K$, and mapping 2D decision boundaries.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Classification Pipeline](#classification-pipeline)
- [Dataset & Feature Space EDA](#dataset--feature-space-eda)
- [Feature Scaling & Algorithm Mechanics](#feature-scaling--algorithm-mechanics)
- [Actual Results, K-Sweep & Decision Boundaries](#actual-results-k-sweep--decision-boundaries)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

K-Nearest Neighbors (KNN) is a non-parametric, instance-based classifier that labels a flower according to the majority vote of its $K$ nearest neighbors. **Petal Patterns** ([`notebooks/knn_iris_classification.ipynb`](notebooks/knn_iris_classification.ipynb)) covers:

1. Exploratory separation analysis across sepal and petal measurements.
2. Leakage-free **StandardScaler** preprocessing fit exclusively on the training split.
3. Baseline evaluation (`K = 5`) vs. systematic hyperparameter sweep (`K = 1..20`) + 5-fold Stratified CV stability check.
4. Visualizing **2D KNN decision boundaries** as $K$ transitions from high-variance (`K = 1`) to smooth (`K = 15`).

---

## Classification Pipeline

```mermaid
flowchart LR
    A["Iris Dataset<br/>(150 flowers × 4 features)"] --> B["Stratified 80 / 20 Split<br/>Train: 120 | Test: 30"]
    B --> C["StandardScaler<br/>fit_transform(train)<br/>transform(test)"]
    C --> D["Baseline K=5<br/>Acc: 93.33%"]
    C --> E["Sweep K=1..20 +<br/>5-Fold Train CV"]
    E --> F["Tuned KNN (K=1)<br/>Acc: 96.67% | Macro F1: 0.97"]

    style A fill:#5B21B6,color:#fff,stroke:#A78BFA
    style C fill:#059669,color:#fff,stroke:#5B21B6
    style D fill:#A78BFA,color:#111,stroke:#5B21B6
    style F fill:#059669,color:#fff,stroke:#5B21B6
```

---

## Dataset & Feature Space EDA

* **Source:** `sklearn.datasets.load_iris()` (Fisher, 1936).
* **Size:** **150 samples**, **4 continuous features** (`sepal length`, `sepal width`, `petal length`, `petal width`), **0 missing values**.
* **Target:** **3 perfectly balanced species** (50 *Setosa*, 50 *Versicolor*, 50 *Virginica*).

<div align="center">
  <img src="assets/iris_feature_space.png" alt="Iris Sepal and Petal Feature Space" width="94%"/>
  <br/><sub><i>Figure 1: Setosa isolates cleanly across both feature pairs, while Versicolor and Virginica overlap slightly along the petal boundary.</i></sub>
</div>

---

## Feature Scaling & Algorithm Mechanics

Because Euclidean distance $d(x, x') = \sqrt{\sum_j (x_j - x'_j)^2}$ weights larger-magnitude dimensions more heavily, `StandardScaler` centers every feature to mean $0$ and unit variance using **training-set statistics only** (`fit_transform(X_train)` followed by `transform(X_test)`).

---

## Actual Results, K-Sweep & Decision Boundaries

| Model | Test Accuracy | Macro Avg Precision | Macro Avg Recall | Macro Avg F1 | Errors (out of 30) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline KNN (`K = 5`)** | `0.9333` (93.33%) | `0.94` | `0.93` | `0.93` | 2 (*Virginica* → *Versicolor*) |
| **Tuned KNN (`K = 1`)** | **`0.9667`** (96.67%) | **`0.97`** | **`0.97`** | **`0.97`** | 1 (*Virginica* → *Versicolor*) |

>**Honest Validation Note:** On this 30-sample test split, `K = 1` tied for top test accuracy (`0.9667`) alongside `K ∈ {7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}`. Under 5-fold Stratified CV on the 120 training samples, **`K = 3`** achieved `0.9667` mean CV accuracy with lower boundary variance than `K = 1`.

<div align="center">
  <img src="assets/k_hyperparameter_sweep.png" alt="KNN Accuracy Across K=1..20" width="90%"/>
  <br/><sub><i>Figure 2: Test accuracy vs. 5-Fold Train CV accuracy across neighborhood sizes <code>K = 1..20</code>.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/decision_boundaries.png" alt="2D KNN Decision Boundaries" width="96%"/>
  <br/><sub><i>Figure 3: 2D KNN decision regions on standardized Petal Length and Width — showing jagged local pockets at <code>K = 1</code> vs. smooth margins at <code>K = 5</code> and <code>K = 15</code>.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/confusion_matrices.png" alt="Confusion Matrices Comparison" width="88%"/>
  <br/><sub><i>Figure 4: Baseline (<code>K = 5</code>) vs. Tuned (<code>K = 1</code>) test-set confusion matrices.</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/petal-patterns.git
cd petal-patterns
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/knn_iris_classification.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Petal dimensions drive near-perfect separability, lifting KNN performance from `93.33%` (`K = 5`) to `96.67%` after tuning.
* **Limitations:** A 30-sample test split causes coarse accuracy jumps (`1/30 = 3.33%`), creating ties across `K`; additionally, KNN stores all training points at inference time ($O(N)$ prediction cost).
* **Future Improvements:** Compare distance metrics (Manhattan vs. Euclidean vs. distance-weighted voting `weights="distance"`) and evaluate via nested cross-validation.
