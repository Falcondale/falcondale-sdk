# Welcome

Falcondale SDK lowers the barrier for computer scientists and data scientists entering Quantum Machine Learning. Bring a pandas DataFrame and try quantum feature selection, classification and clustering in a few lines of code, with no quantum computing background needed.

Everything runs locally on simulators, so there is no account, token or quantum device to set up. Each technique page links to the references behind the methods, for whoever wants to dig deeper, and fine-grained options (number of shots, ansatz, iterations, optimisation technique) are there when the defaults are not enough.

## What is inside

<div class="grid cards" markdown>

-   :material-database:{ .lg .middle } __Data handling__

    ---

    Categories, free text, dates and missing values are encoded and filled, and raw tables are diagnosed column by column before any model sees them.

    [:octicons-arrow-right-24: Data manipulation](techniques/datamanipulation.md)

-   :material-clipboard-check-outline:{ .lg .middle } __QML assessment__

    ---

    A suitability score with its reasons, built from Fourier spectra, trainability and classical baselines, plus a ranking of the models worth trying first.

    [:octicons-arrow-right-24: QML assessment](techniques/assessment.md)

-   :material-filter-variant:{ .lg .middle } __Feature selection__

    ---

    Keep the most informative and least redundant features by solving a QUBO, with simulated annealing, simulated bifurcation, QAOA or an exact solver.

    [:octicons-arrow-right-24: Feature selection](techniques/featureselection.md)

-   :material-robot-outline:{ .lg .middle } __Classification__

    ---

    Quantum support vector classifiers, a quantum neural network and a spectral model, each trained next to a classical SVC on the same split for an honest comparison.

    [:octicons-arrow-right-24: Classification](techniques/models.md)

-   :material-chart-scatter-plot:{ .lg .middle } __Clustering__

    ---

    Probabilistic quantum clustering, Horn and Gottlieb quantum clustering and interference based k-means, with membership probabilities for unseen samples.

    [:octicons-arrow-right-24: Clustering](techniques/clustering.md)

-   :material-tune-variant:{ .lg .middle } __For researchers__

    ---

    The QUBO and its Ising form are exposed for your own solver or hardware, and shots, ansatz and optimisation options can all be set explicitly.

    [:octicons-arrow-right-24: All the features](gettingstarted/features.md)

</div>

## Quickstart

```python
from sklearn import datasets
from falcondale import Project

X, y = datasets.load_breast_cancer(return_X_y=True, as_frame=True)
data = X.assign(target=y)

project = Project(data, target="target")
project.profile_dataset()  # spot missing values, constant columns...
project.preprocess()  # fill gaps and scale features

# Pick the 3 most informative and least redundant features solving a QUBO
features = project.feature_selection(max_cols=3, method="sa")

# How well suited is the data for QML? Which model should go first?
project.assess().report()

# Train a quantum classifier and compare it with a classical one
model = project.evaluate("qsvc")  # or evaluate("auto")
baseline = project.evaluate("svc")
print(model.metric("auc"), baseline.metric("auc"))
```

The [quickstart notebook](<gettingstarted/Basic usage.ipynb>) walks through the same flow interactively, and the [technique pages](techniques/assessment.md) explain what each step does and where it can mislead.

!!! note "Runs locally"

    Falcondale is not a replacement for your classical toolbox. It sits next to it, so a quantum model always has to earn its place against a baseline trained on the same data.

## Get started

- [Installation](gettingstarted/installation.md): install just the extras you need.
- [Features](gettingstarted/features.md): what each family of techniques offers.
- [Examples](examples/Advanced%20example.ipynb): notebooks for assessment, feature selection, clustering and real world tables.
- [Support and contributing](gettingstarted/support.md): questions, bug reports and contributions are welcome.
