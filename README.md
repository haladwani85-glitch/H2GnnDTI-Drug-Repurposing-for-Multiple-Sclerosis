<div align="center">

# H²GnnDTI: Drug Repurposing for Multiple Sclerosis

**A hierarchical, heterogeneous graph neural network that screens FDA-approved drugs against Multiple Sclerosis targets, then checks the top predictions with docking, molecular dynamics, and curated pharmacology.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-GNN-3C2179)
![RDKit](https://img.shields.io/badge/RDKit-cheminformatics-0B7285)
![GROMACS](https://img.shields.io/badge/GROMACS-MD%20%2B%20MM--PBSA-1F6FEB)
![AutoDock Vina](https://img.shields.io/badge/AutoDock%20Vina-1.2.5-6E40C9)

</div>

---

## Overview

Developing a new drug takes more than a decade. **Drug repurposing** is much faster: it looks for new uses of drugs that are already approved and known to be safe. This project builds a full computational pipeline for repurposing in **Multiple Sclerosis (MS)**:

1. **Predict.** A deep graph model (**H²GnnDTI**) learns drug–target interactions (DTIs) from the chemistry of approved drugs, the 3-D structure of proteins, and the human protein–protein interaction network. It then scores every unseen *approved drug × MS target* pair (**zero-shot**).
2. **Filter.** Predictions go through biological filters: disease association, blood–brain-barrier permeability, route of administration, and mechanism-of-action alignment.
3. **Validate.** The surviving candidates are tested structurally with **molecular docking** and **100 ns molecular dynamics + MM-PBSA**. They are then checked against curated bioactivity evidence in **ChEMBL** and **ADMET** profiles.

## Highlights

- **Two-level graph learning.** Each drug is an *atom–bond* graph and each protein a *residue-contact* graph (AlphaFold structures + PSI-BLAST PSSMs). These molecule embeddings become nodes in one global DTI + PPI network.
- **SAIF fusion module.** Per-node learnable weights mix a feature encoder with a graph encoder. The result then goes through Laplacian smoothing and self-correlated global attention.
- **Disease-weighted loss.** Errors on MS-relevant proteins are penalised up to **6×** (`w = 1 + 5 · association_score`), which steers the model toward MS biology.
- **Leak-free evaluation.** Test edges are kept out of message passing and negative sampling, and the model is selected by **AUPR**.
- **End-to-end validation.** The pipeline goes from GNN probability to Vina affinity to MD stability and MM-PBSA binding free energy.

## Pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data engineering"]
        DB[DrugBank<br/>approved drugs] --> DG[Drug graphs<br/>RDKit]
        OT[Open Targets +<br/>DisGeNET] --> TW[MS target<br/>weights]
        AF[AlphaFold PDBs +<br/>PSI-BLAST PSSMs] --> PG[Protein graphs]
        ST[STRING PPI] --> GG[Global DTI + PPI graph]
        DG --> GG
        PG --> GG
    end
    subgraph MODEL["2 · H²GnnDTI"]
        GG --> L[LGNN<br/>molecule encoders]
        L --> H[HGNN + SAIF<br/>network fusion]
        H --> D[GCN decoder<br/>DTI score]
    end
    subgraph FILTER["3 · Post-processing"]
        D --> F1[Association score > 0.30]
        F1 --> F2[BBB permeant<br/>SwissADME]
        F2 --> F3[Route of administration]
        F3 --> F4[MoA alignment<br/>PubChem / ChEMBL]
    end
    subgraph VALID["4 · Validation"]
        F4 --> V1[Docking<br/>AutoDock Vina]
        V1 --> V2[MD 100 ns +<br/>MM-PBSA · GROMACS]
        F4 --> V3[ChEMBL evidence +<br/>ADMETlab 3.0]
    end
```

## Model architecture

| Stage | Module | What it does |
|---|---|---|
| Micro level | `LGNN_Encoder` ([`src/models/lgnn.py`](src/models/lgnn.py)) | 3-layer GCN + global mean pooling. Turns each drug (25 atom features) or protein (40 residue features: one-hot + PSSM) into an **80-d** embedding. |
| Macro level | `HGNN_SAIF` ([`src/models/hgnn.py`](src/models/hgnn.py)) | Feature-encoder MLP ‖ graph-encoder GCN → per-node fusion → Laplacian smoothing → softmax self-correlation → skip connection. Outputs a **20-d** latent vector per node. |
| Decoder | `H2GnnDTI_Model` ([`src/models/h2gnndti.py`](src/models/h2gnndti.py)) | Symmetric GCN decoder with an inner-product score for each drug–target pair (logits, AMP-safe). |

**Training** ([`src/train.py`](src/train.py)): Adam (lr 1e-4), `ReduceLROnPlateau` on test AUPR, 500 epochs, mixed precision, and 1:1 negative sampling. Drug and fusion layers run on one GPU and the protein encoder on a second (it falls back to one GPU if only one is present).

## Dataset

| Component | Size | Source |
|---|---:|---|
| Approved small-molecule drugs | **2,187** | DrugBank |
| Protein nodes (global target set) | **5,909** | DrugBank targets ∪ MS targets |
| Known drug–target interactions | **9,568** | DrugBank |
| High-confidence PPI edges | **~453k** | STRING v12 (score > 700) |
| MS-associated targets | **4,481** | Open Targets (MONDO_0005301) + DisGeNET (C0026769) |
| Protein structures / sequences | **~5.9k / ~6k** | AlphaFold DB / UniProt |

## Results: validated candidates

After the post-processing and MoA filters, six drug–target pairs went through structural validation. AutoDock Vina binding affinities (more negative means stronger binding; ≤ −7 kcal/mol is usually treated as strong):

| Drug (DrugBank) | Target | Vina affinity (kcal/mol) | MD + MM-PBSA |
|---|---|---:|:---:|
| Voriconazole (DB00582) | VDR | **−8.19** | ✅ |
| Artenimol (DB11638) | TNF | **−8.02** | ✅ |
| Safinamide (DB06654) | HRH1 | **−7.62** | – |
| Thiabendazole (DB00730) | VDR | **−7.60** | – |
| Artenimol (DB11638) | MAPK3 | **−7.25** | ✅ |
| Thiabendazole (DB00730) | HRH1 | −6.72 | – |

The full docking campaign (52 pairs), pose files, and complex assembly are in [`notebooks/molecular-docking.ipynb`](notebooks/molecular-docking.ipynb). The MD protocol and MM-PBSA analysis are in [`notebooks/MD_pipeline_hydrophilic.ipynb`](notebooks/MD_pipeline_hydrophilic.ipynb).

> These are computational hypotheses for further study, not clinical recommendations.

## Repository structure

```
.
├── src/
│   ├── models/           # lgnn.py · hgnn.py · h2gnndti.py
│   ├── utils/            # Data-engineering scripts (parsing, downloads, graph builders)
│   ├── train.py          # Disease-weighted training loop
│   └── inference.py      # Zero-shot ranking of approved drugs vs. MS targets
├── notebooks/            # Annotated, end-to-end notebooks (see below)
└── results/              # Zero-shot ranked repurposing candidates
```

The scripts also expect a `data/` folder here, holding `raw/`, `processed/`, `splits/` and `models_saved/`. It is not distributed with this repository — see [Data availability](#data-availability).

## Notebooks

| # | Notebook | Purpose |
|---|---|---|
| 1 | [`Data_Engineering_Pipeline`](notebooks/Data_Engineering_Pipeline.ipynb) | Every data script in order, from raw databases to PyG tensors, with explanations |
| 2 | [`H2GnnDTI_Model_Training_Inference`](notebooks/H2GnnDTI_Model_Training_Inference.ipynb) | Model architecture, training, and zero-shot inference, explained step by step |
| 3 | [`H2GnnDTI_postprocessing_pipeline`](notebooks/H2GnnDTI_postprocessing_pipeline.ipynb) | Association, BBB, and route filters with an auditable funnel |
| 4 | [`MoA_Alignment_notebook`](notebooks/MoA_Alignment_notebook.ipynb) | Mechanism-of-action coherence filter (agonist vs. antagonist) |
| 5 | [`molecular-docking`](notebooks/molecular-docking.ipynb) | Receptor/ligand preparation, Vina docking campaign, complex assembly |
| 6 | [`MD_pipeline_hydrophilic`](notebooks/MD_pipeline_hydrophilic.ipynb) | GROMACS MD (AMBER99SB-ILDN / TIP3P) + gmx_MMPBSA binding free energy |
| 7 | [`dti_chembl_verification`](notebooks/dti_chembl_verification.ipynb) | Curated ChEMBL mechanisms and bioactivity evidence for each predicted pair |
| 8 | [`DTI_validation_notebook`](notebooks/DTI_validation_notebook.ipynb) | ChEMBL mechanisms + ADMETlab 3.0 profiling (CYP450, toxicity) |

## Getting started

```bash
git clone <this-repo-url>
cd <repo>

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torch_geometric rdkit biopython pandas numpy scipy scikit-learn tqdm requests
```

No datasets are included — see [Data availability](#data-availability). The scripts in `src/utils/` rebuild everything from the original sources, in this order (each path is relative to `src/utils/`):

| # | Script | Reads | Writes |
|---|---|---|---|
| 1 | `parse_drugbank.py` | your own DrugBank `full_database.xml` | `raw/drugbank_parsed.csv` |
| 2 | `merge_ms_targets.py` | Open Targets `.tsv` + DisGeNET `.tsv` exports | `raw/ms_targets_weighted.csv`, `raw/ms_targets_unmapped.csv` |
| 3 | `build_global_targets.py` | `ms_targets_weighted.csv` + `drugbank_parsed.csv` | `raw/global_targets_weighted.csv` |
| 4 | `build_drug_graphs.py` | `drugbank_parsed.csv` | `processed/drug_graphs.pt`, `processed/drug_mapping.csv` |
| 5 | `fetch_fastas.py` | `global_targets_weighted.csv` | `raw/fastas/` |
| 6 | Stage 3 of [`Data_Engineering_Pipeline`](notebooks/Data_Engineering_Pipeline.ipynb) | `global_targets_weighted.csv` | `raw/alphafold_pdbs/` (~2.1 GB) |
| 7 | `run_psiblast_parallel_swiss.py` | `raw/fastas/` + a local Swiss-Prot BLAST DB | `raw/pssms/` |
| 8 | `build_protein_graphs_pssm.py` | `global_targets_weighted.csv` + `alphafold_pdbs/` + `pssms/` | `processed/protein_graphs.pt` (~1 GB), `processed/protein_mapping.csv` |
| 9 | `clean_string_ppi.py` → `map_string_to_uniprot.py` | STRING `9606.protein.links.v12.0.txt` | `raw/string_ppi_high_conf.csv` → `raw/string_ppi_uniprot.csv` |
| 10 | `build_global_graph.py` | the two mapping files + `drugbank_parsed.csv` + `string_ppi_uniprot.csv` | `splits/*.pt` |

[`Data_Engineering_Pipeline`](notebooks/Data_Engineering_Pipeline.ipynb) walks through every stage with the expected inputs and outputs.

**Train and run inference** (from `src/`, CUDA GPU required):

```bash
cd src
python train.py       # saves models_saved/h2gnndti_best_AUPR_<score>.pth
python inference.py   # loads models_saved/h2gnndti_best_model.pth -> results/top_ms_repurposing_candidates.csv
```

To use a newly trained checkpoint, rename it to `h2gnndti_best_model.pth` before you run inference. All paths are relative: the scripts in `src/utils/` expect to run from that folder, and `train.py` / `inference.py` from `src/`.

The docking and MD notebooks were written for **Kaggle** (GPU, Linux). Attach the input datasets so they appear under `../input/` relative to the working directory, or edit the path constants at the top of each notebook.

## Contributors

- **Amr H. Yassin** ([@amr2o12](https://github.com/amr2o12))
- **Sohayla W. Elbadry** ([@sw3112002](https://github.com/sw3112002))

## Data availability

The data for this project — the parsed DrugBank tables, target weight tables, FASTAs, AlphaFold structures, PSSMs, the drug and protein graphs, and the train/test splits — is **available upon request**. 

## Data sources & licensing

| Resource | Use |
|---|---|
| [DrugBank](https://go.drugbank.com) | Approved drugs, SMILES, known targets, routes, dosage forms |
| [Open Targets](https://platform.opentargets.org) · [DisGeNET](https://www.disgenet.org) | MS target–disease association scores |
| [AlphaFold DB](https://alphafold.ebi.ac.uk) · [UniProt](https://www.uniprot.org) | Predicted protein structures and sequences / Swiss-Prot BLAST DB |
| [STRING](https://string-db.org) | Human protein–protein interactions |
| [SwissADME](http://www.swissadme.ch) · [ADMETlab 3.0](https://admetlab3.scbdd.com) | BBB permeability and ADMET profiles |
| [ChEMBL](https://www.ebi.ac.uk/chembl) · [PubChem](https://pubchem.ncbi.nlm.nih.gov) | Mechanism of action and bioactivity evidence |

Each third-party dataset is subject to its own terms of use. DrugBank data in particular requires an appropriate license for use or redistribution.
