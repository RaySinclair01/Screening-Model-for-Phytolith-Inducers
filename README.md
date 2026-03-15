
# Screening Model for Phytolith Inducers (SMPI)

> **Institutional Affiliation:**
> This project was developed at the:
> * Hunan Provincial University Key Laboratory for Environmental and Ecological Health
> * Hunan Provincial University Key Laboratory for Environmental Behavior and Control Principle of New Pollutants
> * College of Environment and Resources, Xiangtan University, Xiangtan 411105, China

## Overview

The **Screening Model for Phytolith Inducers (SMPI)** is a specialized computational tool designed to identify and rank natural compounds capable of inducing phytolith production in plants (specifically rice). By combining transcriptomic responses with structural chemoinformatics, the model filters massive chemical databases to discover high-potential functional metabolites.

The pipeline consists of two core components:
1. **IPPM Model Construction (`IPPM_Model.py`):** Utilizes Principal Component Analysis (PCA) on key gene expression profiles (e.g., *OsNAC4*, *WRKY62*, *OsCCR13*, *OsCesA1*, *OsLTP1.17*) to generate a Biomineralization Induction Index (BII). Lasso regression is then applied to assign precise weights to key molecular descriptors (LogP, Carboxyl, Hydroxamic acid, Phenolic hydroxyl groups).
2. **Database Screening (`Database_Filter.py`):** Applies the derived IPPM weights to screen large natural product databases (e.g., the COCONUT database). It utilizes RDKit for precise SMARTS pattern matching and filters molecules based on structural rules, functional groups, and biological origin, ultimately outputting the Top 500 candidates for both rice endogenous metabolites and rhizosphere microbial compounds.

## Key Features

* **Data-Driven Weighting:** Links biological activity (gene expression) directly to chemical structural features using PCA and Lasso regression.
* **Chemoinformatics Filtering:** Leverages `rdkit` for precise molecular substructure matching (SMARTS) of critical chelating and inducing groups:
  * Hydroxamic acids (`NH_OH`)
  * Carboxyl groups (`COOH`)
  * Phenolic hydroxyls (`Ph_OH`)
* **Environmental Safety Constraints:** Automatically excludes molecules containing halogens (Cl, Br, I) to avoid potential Persistent Organic Pollutants (POPs).
* **Memory-Efficient Processing:** Utilizes pandas chunking to safely process massive datasets without memory overflow.
* **Publication-Ready Visualization:** Automatically generates ES&T-standard, high-quality figures for descriptor weighting and PCA loadings.

## Repository Contents

* `IPPM_Model.py`: Script for training the model weights from experimental data and generating SCI-quality validation plots.
* `Database_Filter.py`: The core screening script that parses structural databases, applies the IPPM scoring system, and exports the top-ranked candidate molecules.

## Dependencies

To run the scripts, you will need Python 3.x and the following libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn rdkit

```

## Usage

### 1. Model Visualization and Weight Extraction

Run the modeling script to verify the experimental data distribution, calculate descriptor weights, and generate the analytical figures.

```bash
python IPPM_Model.py

```

### 2. Large-Scale Database Screening

Before running the screening script, ensure you have downloaded your target database (e.g., `COCONUT_Natural_Products.csv`) and updated the `input_file`, `out_rice`, and `out_microbe` paths in the script.

```bash
python Database_Filter.py

```

*Note: The script processes data in chunks of 50,000 molecules. Progress will be printed to the console.*

## Output

The screening script will generate two CSV files containing the Top 500 highest-scoring molecules (encoded in UTF-8-SIG for seamless Excel integration):

* `IPPM_Rice_Endogenous_Top500.csv`: Top candidates categorized as rice endogenous molecules.
* `IPPM_Rhizosphere_Microbe_Top500.csv`: Top candidates identified from rhizosphere microorganisms.



