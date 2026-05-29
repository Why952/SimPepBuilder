# SimPepBuilder
![Overview](./simpepbuilder/docs/SimPepBuilder_arch.png)

SimPepBuilder is a Python toolkit for automated peptide dataset construction.

It provides:

- similarity-aware negative sampling
- redundancy-controlled filtering
- leakage-aware train/test splitting
- OOD-aware test set construction

Users only need to provide positive peptide sequences, while SimPepBuilder automatically constructs reproducible train/test datasets using task-specific negative candidate libraries.

Compared with manually curated peptide datasets, SimPepBuilder provides:

- controllable train/test splitting
- explicit redundancy filtering
- similarity-constrained negative construction
- reduced train-test leakage
- reproducible dataset generation
- automated dataset audit reports

---

# Local Environment Setup

First, clone the repository and install the package.

## Installation

```bash
git clone https://github.com/Why952/SimPepBuilder.git
cd ./SimPepBuilder
pip install -e .
```

## Verification

After installation, verify that the toolkit is correctly installed:

```bash
python -m simpepbuilder --help
```


# Data Preparation
## Positive Samples

Users only need to prepare positive peptide sequences.

Supported input formats:

- FASTA
- CSV


### FASTA Format

Each FASTA record is treated as one peptide sequence.

Example:

```fasta
>AMP_1
GLFDIIKKIAESF

>AMP_2
KLFKKILKYL
```


### CSV Format

CSV files should contain:

| Column   | Description      |
| -------- | ---------------- |
| Sequence | peptide sequence |
| Label    | class label      |

Example:

```csv
Sequence,Label
GLFDIIKKIAESF,1
KLFKKILKYL,1
```


# Negative Candidate Libraries

SimPepBuilder already provides negative candidate libraries for 19 peptide prediction tasks.

| Target Task                 | Task ID  |
| -------------------         | -------- |
| Antimicrobial Peptide       | `amp`    |
| Anticancer Peptide          | `acp`    |
| Cell-penetrating Peptide    | `cpp`    |
| Antibiofilm  Peptide        | `abfp`   |
| Antifungal Peptide          | `afp`    |
| Antiviral Peptide           | `avp`    |
| Antiparasitic Peptide       | `app`    |
| Anti-inflammatory Peptide   | `aip`    |
| Antioxidant Peptide         | `aop`    |
| Antihypertensive Peptide    | `ahp`    |
| Antidiabetic Peptide        | `adp`    |
| Toxic Peptide               | `toxin`  |
| Hemolytic Peptide           | `hlp`    |
| Blood-Brain Barrier Peptide | `bbbp`   |
| Cyclic Peptide Peptide      | `cyp`    |
| Quorum Sensing Peptide      | `qsp`    |
| Marine Peptide Peptide      | `mrp`    |
| Bitter Peptide              | `bitter` |
| Umami  Peptide              | `umami`  |

The corresponding negative libraries are managed through:

```text
negative_candidate_libraries.json
```

Users only need to specify the target peptide type during dataset construction.

---

# Dataset Construction

## Basic Usage

### Example 1 — Antimicrobial Peptides

```bash
python -m simpepbuilder build \
  --positive-source raw_data/amp_positive.fasta \
  --peptide-type amp \
  --output-dir outputs/amp_run
```


### Example 2 — Cell-Penetrating Peptides

```bash
python -m simpepbuilder build \
  --positive-source raw_data/cpp_positive.fasta \
  --peptide-type cpp \
  --output-dir outputs/cpp_run
```


# Dataset Construction Controls

SimPepBuilder supports configurable controls for:

* train/test split ratio
* similarity thresholds
* redundancy filtering
* OOD ratio

## Train/Test Split

```bash
--train-ratio 0.8
```

Controls the proportion of positive samples assigned to the training set.



## Similarity Thresholds

```bash
--aa-threshold
--phys-threshold
```

Control amino-acid similarity and physicochemical similarity constraints during dataset construction.



## Redundancy Filtering

```bash
--redundancy-threshold
```

Controls similarity-based redundancy pruning.



## OOD Ratio

```bash
--ood-ratio 0.5
```

Controls the minimum OOD ratio required in the test set.

Larger values generally produce more challenging evaluation datasets.

---

# Advanced Example

```bash
python -m simpepbuilder build \
  --positive-source raw_data/amp_positive.fasta \
  --peptide-type amp \
  --train-ratio 0.75 \
  --ood-ratio 0.5 \
  --aa-threshold 0.5 \
  --phys-threshold 0.5 \
  --redundancy-threshold 0.5 \
  --output-dir outputs/custom_run
```

---

# Dataset Quality Analysis

SimPepBuilder also provides an audit utility for evaluating an existing dataset split.

```bash
python -m simpepbuilder analyze \
  --train-pos outputs/amp_run/train_pos.fasta \
  --train-neg outputs/amp_run/train_neg.fasta \
  --test-pos outputs/amp_run/test_pos.fasta \
  --test-neg outputs/amp_run/test_neg.fasta \
  --output-json outputs/amp_run/audit_report.json
```

The audit report includes:

* similarity statistics
* redundancy statistics
* train-test leakage estimates
* OOD ratio estimates

---

# Output Files

Each build run exports:

```text
outputs/
├── train_pos.fasta
├── train_neg.fasta
├── test_pos.fasta
├── test_neg.fasta
├── build_report.json
└── summary.txt
```

---

# Citation

```bibtex
@software{simpepbuilder2026,
  title={Resolving distributional bias improves generalization in peptide prediction},
  author={Wang, Huiying and Kang, Leyao and Wang, Bo and Zhou, Hang and Yue, Zhenyu},
  year={2026},
  url={https://github.com/Why952/SimPepBuilder.git}
}
```


# Contact <a name="contact"></a>
If you have any questions or suggestions regarding this work, please feel free to contact us:
- Huiying Wang: [wanghuiying@stu.ahau.edu.cn](mailto:wanghuiying@stu.ahau.edu.cn)  
- Zhenyu Yue: [zhenyuyue@ahau.edu.cn](mailto:zhenyuyue@ahau.edu.cn)

