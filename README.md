# DARS-Fusion

### Reliability-Aware Information Fusion Under Distribution Shift

**Mathematical foundations · Heterogeneous recognition · Robust ensemble learning · Reproducible empirical evaluation**

## Overview

DARS-Fusion is a research initiative investigating the mathematical foundations, empirical behaviour, and transferability limitations of reliability-aware information fusion under distributional shift. The project examines whether dependence-sensitive, environment-conditioned, and uncertainty-aware aggregation mechanisms can provide reliable predictive improvements when the statistical relationships governing heterogeneous predictors change across deployment environments.

The research integrates mathematical analysis, controlled simulations, cross-domain natural language processing, and participant-independent pattern recognition. Particular emphasis is placed on target-risk identifiability, dependence transferability, reference-relative optimization, uncertainty quantification, and the relationship between aggregation complexity and out-of-domain predictive reliability.

Rather than presupposing the superiority of adaptive fusion, the experimental framework systematically evaluates the conditions under which sophisticated aggregation mechanisms improve, preserve, or deteriorate predictive performance relative to established alternatives.

---

## Research Objectives

- Characterize the identifiability of label-dependent predictive risk under distributional shift.
- Investigate the consequences of changing inter-predictor error dependencies across source and target environments.
- Examine the mathematical conditions governing reference-relative risk improvement.
- Evaluate uncertainty-aware aggregation under controlled and naturally occurring distribution shifts.
- Compare adaptive fusion mechanisms against individual predictors, uniform aggregation, stacking, and conventional risk-minimizing ensembles.
- Establish a reproducibility-oriented experimental framework that preserves positive findings, negative results, numerical diagnostics, and methodological limitations.

---

## Research Architecture

```text
Heterogeneous Data Sources
           │
           ▼
Data Validation and Preprocessing
           │
           ▼
Heterogeneous Predictor Generation
           │
           ├── Supervised Learning
           ├── Semi-Supervised Learning
           ├── Representation-Based Learning
           └── Unsupervised Learning Diagnostics
           │
           ▼
Predictive Probability Estimation
           │
           ▼
Reliability and Dependence Characterization
           │
           ▼
Target-Risk Identifiability Analysis
           │
           ▼
Reference-Relative Fusion Optimization
           │
           ├── Uniform Aggregation
           ├── Individual Model Selection
           ├── Mean-Risk Optimization
           ├── Worst-Environment Optimization
           ├── Reference-Relative Optimization
           ├── Directional Fusion
           └── Stacking
           │
           ▼
Distribution-Shift Evaluation
           │
           ▼
Statistical Analysis and Numerical Verification
           │
           ▼
Evidence-Qualified Scientific Conclusions
```

---

## Mathematical Foundations

The theoretical investigation considers a collection of probabilistic predictors and their aggregation through constrained ensemble weights.

For an ensemble comprising \(M\) predictors, the aggregated predictive distribution is expressed as

\[
\mathbf{p}_{w}(x)
=
\sum_{j=1}^{M}w_j\mathbf{p}_j(x),
\qquad
\mathbf{w}\in\Delta^{M-1},
\]

where \(\Delta^{M-1}\) denotes the probability simplex.

The corresponding target-domain multiclass Brier risk is defined as

\[
R_T(\mathbf{w})
=
\mathbb{E}_T
\left[
\left\|
\mathbf{p}_{w}(X)-\mathbf{Y}
\right\|_2^2
\right].
\]

The research investigates reference-relative risk differences,

\[
\Delta_T(\mathbf{w},\mathbf{v})
=
R_T(\mathbf{w})-R_T(\mathbf{v}),
\]

where \(\mathbf{v}\) represents a reference aggregation policy.

The mathematical investigations encompass:

- Predictive error-moment decomposition.
- Target-risk identifiability and observational indistinguishability.
- Conditional distribution uncertainty.
- Dependence-sensitive risk characterization.
- Convex and simplex-constrained optimization.
- Reference-relative minimax formulations.
- Partial identification and uncertainty sets.
- Directional risk decomposition.
- Numerical optimality certificates.
- Concentration-based statistical bounds.
- Conditional non-inferiority and adaptation boundaries.

Mathematical guarantees are interpreted within their explicitly stated assumptions and applicability conditions. Conditional risk guarantees are distinguished from unconditional population-level guarantees.

---

## Research Datasets

The research employs heterogeneous benchmark datasets spanning sentiment classification, biomedical pattern recognition, handwritten digit recognition, and human activity recognition.

### Natural Language Processing

| Dataset | Application | Source |
|---|---|---|
| Amazon Polarity | Binary sentiment classification and cross-domain transfer | [Dataset](https://huggingface.co/datasets/fancyzhx/amazon_polarity) |
| Yelp Polarity | Binary sentiment classification and cross-domain transfer | [Dataset](https://huggingface.co/datasets/fancyzhx/yelp_polarity) |

### Classical Pattern Recognition

| Dataset | Application | Source |
|---|---|---|
| Optical Recognition of Handwritten Digits | Multiclass recognition and controlled distribution-shift diagnostics | [UCI Dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| Wisconsin Diagnostic Breast Cancer | Binary biomedical classification and robustness diagnostics | [UCI Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |

### Human Activity Recognition

| Dataset | Application | Source |
|---|---|---|
| UCI Human Activity Recognition Using Smartphones (HAR) | Participant-independent activity recognition | [UCI Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) |
| Smartphone-Based Recognition of Human Activities and Postural Transitions (HAPT) | Activity and postural-transition recognition diagnostics | [UCI Dataset](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) |
| PAMAP2 Physical Activity Monitoring | Natural participant-domain distribution shift | [UCI Dataset](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) |
| Daily and Sports Activities (DSADS) | Multisensor, multiclass participant-independent recognition | [UCI Dataset](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) |

### Controlled Synthetic Environments

Synthetic environments complement the empirical datasets by enabling controlled manipulation of statistical dependence, conditional distribution shift, uncertainty magnitude, predictor complementarity, and source-to-target mechanism compatibility.

These environments support mathematical diagnostics and hypothesis testing under explicitly specified data-generating assumptions.

Dataset acquisition, schema inspection, diagnostic experimentation, and completed empirical evaluation are treated as distinct stages. Not every acquired dataset contributes to the final comparative evaluation.

---

## Learning Paradigms and Predictive Models

The experimental programme incorporates heterogeneous predictive architectures to investigate aggregation behaviour across different inductive biases and learning conditions.

| Learning paradigm | Investigated approaches |
|---|---|
| Supervised learning | Logistic regression, Random Forest, Extra Trees, histogram gradient boosting, Gaussian Naive Bayes |
| Neural learning | Multilayer perceptrons |
| Transformer-based learning | Pretrained transformer sentiment classification |
| Semi-supervised learning | Confidence-based self-training |
| Unsupervised learning | Principal component analysis and K-means clustering diagnostics |
| Representation learning | Dimensionality reduction and denoising representation diagnostics |
| Ensemble learning | Uniform aggregation, optimized probability fusion, adaptive weighting and logistic stacking |
| Robust optimization | Worst-environment and reference-relative risk minimization |

The model configurations vary across experimental stages according to dataset characteristics, scientific objectives, and computational requirements.

---

## Experimental Methodology

The research follows a staged experimental methodology designed to distinguish mathematical validity, numerical correctness, empirical effectiveness, and transferability.

### Controlled Distribution Shifts

Controlled experiments examine predictive behaviour under changes in dependence structure, conditional label mechanisms, observation perturbations, and uncertainty specifications.

### Cross-Domain Recognition

Sentiment classification experiments investigate the transferability of reliability-aware aggregation between heterogeneous textual domains, including bidirectional Amazon–Yelp evaluation.

### Natural Participant-Domain Shifts

Human activity recognition experiments employ participant-separated training, calibration, and evaluation partitions to examine aggregation behaviour under naturally occurring inter-participant variability.

### Reference-Relative Evaluation

Candidate mechanisms are evaluated against established aggregation policies rather than solely against weak individual predictors. This enables a more informative assessment of whether additional optimization complexity produces measurable predictive benefits.

### Numerical and Statistical Verification

Experimental outputs are subjected to prediction-level metric reconstruction, partition-integrity checks, numerical consistency diagnostics, optimization verification, and participant-level statistical comparisons.

---

## Final Consolidated Experimental Campaign

The final experimental campaign evaluates heterogeneous recognition and fusion policies on PAMAP2 and DSADS under participant-separated evaluation.

| Experimental characteristic | PAMAP2 | DSADS |
|---|---:|---:|
| Prepared observations | 3,833 | 9,120 |
| Participant environments | 9 | 8 |
| Recognition classes | 12 | 19 |
| Random seeds | 3 | 3 |
| Predictor configurations | 7 | 7 |
| Evaluation policies | 16 | 16 |
| Evaluation conditions | 432 | 384 |

The consolidated campaign comprises:

| Research artifact | Quantity |
|---|---:|
| Prepared observations | 12,953 |
| Participant environments | 17 |
| Participant-seed evaluation partitions | 51 |
| Evaluation conditions | 816 |
| Recorded metric values | 3,264 |
| Held-out observation events across seeds | 38,859 |
| Method-level prediction events | 621,744 |
| Prediction archives | 51 |
| Serialized refitted model objects | 410 |

The participant-seed evaluations reuse observations across random seeds. Consequently, prediction-event counts should not be interpreted as independent sample sizes.

---

## Representative Empirical Findings

The following table summarizes selected results from the final participant-shift evaluation using mean multiclass Brier risk.

Lower values indicate better probabilistic predictive performance.

| Aggregation policy | PAMAP2 | DSADS |
|---|---:|---:|
| Uniform aggregation | **0.199027** | **0.147905** |
| Mean-risk fusion | 0.219359 | 0.153057 |
| Worst-environment fusion | 0.211468 | 0.155340 |
| Reference-relative fusion | 0.234018 | 0.158745 |
| Directional mean fusion | 0.231792 | 0.159988 |
| Candidate directional fusion | 0.243590 | 0.164610 |
| Logistic stacking | 0.314660 | 0.166519 |
| Best mean-environment individual | 0.293085 | 0.179021 |

The results demonstrate that increased aggregation complexity does not necessarily yield improved predictive transferability. Uniform aggregation achieved the lowest mean Brier risk among the evaluated policies on both final datasets.

These findings motivate an evidence-qualified interpretation of reliability-aware fusion, emphasizing the compatibility of source-derived reliability information with target-domain predictive mechanisms.

The results establish empirical limitations within the investigated protocols rather than universal inferiority of adaptive ensemble learning.

---

## Evaluation Metrics

The experimental framework employs complementary measures of predictive discrimination, classification effectiveness, and probabilistic reliability.

| Metric | Evaluation objective |
|---|---|
| Multiclass Brier risk | Probabilistic predictive accuracy |
| Classification accuracy | Overall recognition performance |
| Macro-averaged F1-score | Class-balanced classification effectiveness |
| Negative log-likelihood | Probabilistic prediction quality |
| Reference-relative risk difference | Comparative aggregation effectiveness |
| Worst-environment risk | Robustness across observed environments |
| Negative transfer frequency | Frequency of performance deterioration |
| Numerical optimality gap | Optimization solution verification |

Metric applicability varies across mathematical, simulation-based, and empirical experiments.

---

## Repository Organization

```text
DARS-Fusion/
│
├── notebooks/
│   └── Research and experimental notebooks
│
├── README.md
├── ORIGINAL_PRESERVATION_README.md
├── RESEARCH_STATUS.json
├── UPSTREAM_DATA_ATTRIBUTION.md
└── .gitignore
```

The notebooks collectively document the methodological development, controlled simulations, mathematical diagnostics, dataset preparation, comparative experiments, statistical evaluation, and reproducibility procedures.

Experimental outputs and larger research artifacts are maintained separately from the source-code repository.

---

## Computational Environment

The research prioritizes computational accessibility and reproducibility through CPU-compatible implementations and resource-conscious experimental configurations.

### Core Technologies

- Python
- NumPy
- pandas
- SciPy
- scikit-learn
- PyTorch
- Transformers
- Joblib
- Jupyter Notebook
- Google Colaboratory

### Execution Environment

| Component | Configuration |
|---|---|
| Primary execution | CPU-compatible environment |
| Optional acceleration | GPU-enabled execution for transformer inference |
| Experimental interface | Jupyter Notebook / Google Colaboratory |
| Final evaluation seeds | 11, 42, 2026 |
| Artifact serialization | Joblib, NumPy, CSV and JSON |
| Integrity verification | SHA-256 |

Exact dependencies, model configurations, and execution requirements are documented within the corresponding experimental notebooks.

---

## Getting Started

### 1. Obtain the repository

Clone or download the repository into a local research workspace.

### 2. Configure the environment

A Python environment with the principal scientific computing dependencies can be initialized using:

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

Install the principal dependencies:

```bash
pip install numpy pandas scipy scikit-learn
pip install torch transformers joblib
pip install jupyter matplotlib requests tqdm
```

Individual notebooks may require additional dependencies or specific package versions. Notebook-level environment specifications take precedence over this general installation guide.

### 3. Execute the experimental notebooks

```bash
jupyter notebook
```

Alternatively, individual notebooks can be executed using Google Colaboratory.

Experiments requiring outputs from preceding stages should be executed in accordance with their documented dependencies and artifact-validation procedures.

### 4. Verify experimental outputs

Generated artifacts should be checked against their corresponding manifests, dataset fingerprints, evaluation protocols, and recorded numerical results.

---

## Reproducibility and Research Integrity

Reproducibility constitutes a central component of the DARS-Fusion research methodology.

The experimental workflow incorporates:

- Explicit random-seed management.
- Dataset provenance and acquisition records.
- SHA-256 artifact fingerprinting.
- Participant-separated evaluation.
- Within-run partition-overlap verification.
- Training-partition preprocessing.
- Prediction-level metric reconstruction.
- Numerical optimization diagnostics.
- Preservation of unsuccessful experimental configurations.
- Model serialization and refit-equivalence assessment.
- Evidence-qualified interpretation of empirical findings.

The final consolidated experiment achieved prediction-level reconstruction of all 3,264 recorded metric values within floating-point numerical tolerance.

Refitted model artifacts demonstrated a reported maximum predictive probability discrepancy of approximately \(2.22\times10^{-16}\) relative to archived predictions. These artifacts are distinguished from the original fitted checkpoints.

Prediction-level reproducibility, model-refit equivalence, and complete raw-data-to-model reproducibility are treated as separate verification levels.

---

## Scientific Scope and Limitations

The research investigates reliability-aware aggregation under specific controlled and naturally occurring distribution-shift conditions.

The applicability of its mathematical results depends on the corresponding assumptions concerning conditional distributions, uncertainty-set coverage, statistical dependence, and target-risk identifiability.

Empirical findings are bounded by the investigated datasets, model families, partitioning protocols, and computational configurations. Participant-level comparisons involve limited numbers of naturally occurring environments, and repeated evaluations across random seeds do not constitute independent external replications.

The investigated candidate directional mechanism did not establish consistent superiority over conventional aggregation alternatives. Accordingly, the research emphasizes methodological characterization, transferability limitations, and evidence-supported aggregation behaviour rather than unsupported claims of state-of-the-art performance.

---

## Data Availability and Attribution

The benchmark datasets employed in this research are maintained by their respective original providers. Dataset access, attribution, licensing, and redistribution remain governed by the corresponding upstream terms.

Original datasets should be acquired directly from their designated sources. Complete third-party publications and original dataset archives are not mirrored within this repository.

The research acknowledges the contributions of the original dataset creators, benchmark maintainers, and open-source scientific computing communities.

---

## Software Licensing

A formal software license has not yet been designated for the original research code.

Third-party software, pretrained models, and datasets remain subject to their respective licenses and usage conditions. Repository accessibility does not independently grant permission to redistribute, sublicense, or commercially exploit materials.

---

**DARS-Fusion**

*Investigating the mathematical boundaries and empirical transferability of reliability-aware information fusion through rigorous, reproducible, and evidence-qualified research.*
