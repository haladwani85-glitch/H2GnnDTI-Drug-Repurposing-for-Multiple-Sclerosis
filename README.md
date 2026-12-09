<div align="center">

# Multi-Modal Graph Neural Networks for Drug Repurposing in Multiple Sclerosis

**An end-to-end computational pipeline that screens approved medicines against multiple sclerosis targets with a hierarchical heterogeneous graph neural network, then tests the surviving predictions along two independent axes — physics and published pharmacology — and reports where they disagree.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-GNN-3C2179)
![RDKit](https://img.shields.io/badge/RDKit-cheminformatics-0B7285)
![AutoDock Vina](https://img.shields.io/badge/AutoDock%20Vina-1.2.5-6E40C9)
![GROMACS](https://img.shields.io/badge/GROMACS-2023.3-1F6FEB)
![gmx_MMPBSA](https://img.shields.io/badge/gmx__MMPBSA-MM%2FGBSA-0B7285)

</div>

---

## Why this project exists

Multiple sclerosis is well served in its inflammatory phase and poorly served in its progressive one. No licensed agent restores lost myelin, and the processes that drive disability accrual — chronic active lesions, meningeal inflammation, mitochondrial failure in demyelinated axons, arrested oligodendrocyte precursors — happen behind a largely intact blood–brain barrier, where drugs acting on circulating lymphocytes do not reach.

Developing a new medicine takes over a decade. **Drug repurposing** is faster, because the safety profile already exists. This repository contains a complete, auditable repurposing pipeline for MS: it predicts drug–target interactions, filters them pharmacologically, and then tries hard to falsify what survives.

## Headline findings

- The model reaches **AUPR 0.89** and **MCC 0.74** on held-out interactions, with an error profile well suited to screening: specificity 0.96 against recall 0.76, so it rejects non-interactions reliably and misses some true ones.
- **Pharmacological filtering removed 94.2 %** of the model's top-ranked predictions. The blood–brain-barrier criterion alone removed three quarters of the disease-relevant candidates. Filtering is a scientific stage, not an administrative one.
- **Structural validation and biological evidence do not identify the same candidates.** Five of six docked poses survived 100 ns of unrestrained dynamics, so simulation separated the candidates far less sharply than the literature did. The two complexes with the best energetics turned out to be a pharmacokinetic coupling and a candidate with no target-specific evidence.
- **Artenimol is the leading hypothesis**, supported by pathway-level suppression of TNF-α via NF-κB inhibition and by reduced ERK1/2 phosphorylation — with the qualification that neither effect is direct binding.
- The architecture is **disease-agnostic**: the pipeline can be redirected to any condition with gene–disease association scores.

## Pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data engineering"]
        DB[DrugBank<br/>approved drugs] --> DG[Drug graphs<br/>atom–bond, RDKit]
        OT[Open Targets +<br/>DisGeNET] --> TW[MS association<br/>weights]
        AF[AlphaFold structures +<br/>PSI-BLAST PSSMs] --> PG[Protein graphs<br/>residue contact, 8 Å Cα]
        ST[STRING v12.0<br/>score ≥ 700] --> GG[Global heterogeneous graph<br/>8,096 nodes]
        DG --> GG
        PG --> GG
    end
    subgraph MODEL["2 · H²GnnDTI"]
        GG --> L[LGNN<br/>molecule encoders]
        L --> H[HGNN + SAIF<br/>attribute–topology fusion]
        H --> D[GCN decoder<br/>interaction probability]
    end
    subgraph FILTER["3 · Pharmacological cascade"]
        D --> R[Top 1,000 of ~9.7M pairs]
        R --> F1[Disease relevance ≥ 0.30<br/>−742]
        F1 --> F2[BBB permeant · SwissADME<br/>−192]
        F2 --> F3[Route of administration<br/>−8 → 58 candidates]
    end
    subgraph VALID["4 · Two-axis validation"]
        F3 --> S1[Docking · 52 pairs, 9 receptors<br/>AutoDock Vina]
        S1 --> S2[MD 100 ns + MM/GBSA<br/>6 complexes]
        F3 --> B1[MoA coherence · ChEMBL<br/>ADMETlab 3.0<br/>graded literature review]
        S2 --> X{{Axes compared,<br/>not merged}}
        B1 --> X
    end
```

## The data resource

Six resources were harmonised to a common UniProt identifier space. Coverage gaps are documented rather than imputed.

| Component | Curated | Entering the graph | Source |
|---|---:|---:|---|
| Approved small-molecule drugs | **2,188** | **2,187** (one unparseable structure) | DrugBank |
| Protein set → protein nodes | **6,025** | **5,909** (116 lacking structure, profile, or ≥ 10 residues) | DrugBank targets ∪ MS targets |
| Drug–target interactions | **9,568** | **9,364** edges | DrugBank |
| Protein–protein interactions | **453,564** | **121,388** edges | STRING v12.0, combined score ≥ 700 |
| MS-associated proteins | **4,481** | — | Open Targets (MONDO_0005301) + DisGeNET (C0026769) |
| Structures / sequences / PSSMs | **5,931 / 6,025 / 6,017** | — | AlphaFold DB / UniProt / PSI-BLAST vs Swiss-Prot |

The DrugBank funnel runs 22,790 records → 15,480 small molecules → 3,018 FDA-approved → 2,849 with a valid canonical SMILES → 2,188 with at least one eligible target. The global graph holds **8,096 nodes**: drugs at indices 0–2,186 and proteins at 2,187–8,095.

## Model

Adopted from **H²GnnDTI** (Jing et al., 2025) rather than devised here. Four departures from the published model:

1. Residue graphs built from **AlphaFold predicted structures** at an 8 Å Cα threshold, not from predicted contact maps.
2. The high-level graph carries **high-confidence STRING PPI edges** in place of the optional drug- and protein-similarity edges.
3. The training objective is **weighted by disease relevance** rather than unweighted.
4. Training runs for **300 epochs** rather than 200, with model selection on held-out AUPR.

| Stage | What it does |
|---|---|
| **LGNN** (low-level) | Three graph-convolutional layers, 64 → 64 → 80, with activation after the first two, then global mean pooling. Each drug (25 atom features) and each protein (40 residue features: 20 one-hot identity + 20 sigmoid-normalised PSSM) becomes a single **80-value profile**, so a 20-atom molecule and a 600-residue protein are directly comparable. Drugs and proteins use the same architecture trained independently. |
| **HGNN + SAIF** (high-level) | Profiles are stacked onto the heterogeneous graph and read two ways: a feature encoder judges each node on its own attributes, a graph encoder on its network position. Per-node learnable weights fuse the two, followed by Laplacian smoothing, softmax self-correlation across all nodes, and a skip connection. Three high-level layers reduce 80 values to a **20-value latent vector** per node. |
| **Decoder** | Symmetric GCN decoder with an inner-product score per drug–target pair (logits, AMP-safe). |

**Disease-weighted loss.** Each target's contribution is scaled by `w = 1 + γ · association_score` with **γ = 5.0**, giving a maximum weight ratio of **6:1**. Errors on MS-relevant proteins therefore cost more, so the optimiser allocates capacity to the biology that matters. This embeds the repurposing objective into training rather than applying it afterwards.

**Training.** Adam at 1 × 10⁻⁴; learning rate halved whenever held-out AUPR stops improving (patience 10); **300 epochs**; mixed precision; negatives **resampled every epoch at ≈ 1:4.35** with class weights compensating the imbalance. No dropout and no weight decay — regularisation comes from the resampled negatives and the schedule. The drug encoder and high-level network sit on one GPU and the protein encoder on a second, with proteins encoded in chunks of 500 graphs. The retained checkpoint is **epoch 270**.

## Results

### Predictive performance

Validation (used for model selection, at five-epoch intervals): **AUPR 0.89**, **AUROC 0.87**.

Test, at a 0.50 threshold on 299 held-out interactions scored with 1,300 sampled negatives:

| Accuracy | Precision | Recall | Specificity | F₁ | MCC | Balanced accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 0.92 | 0.81 | 0.76 | 0.96 | 0.79 | 0.74 | 0.86 |

Of 299 true interactions, 71 were missed; of 1,300 true non-interactions, only 53 were wrongly flagged. Threshold-free and threshold-dependent measures are reported separately so that a selection criterion is not presented as an independent performance estimate.

### Inference and the filtering cascade

The checkpoint scored the 2,187 drugs against the 4,438 proteins with a non-zero MS association score — about **9.7 million pairs** — excluding known interactions, and the top **1,000** were exported. Those scores are narrow and concentrated: all lie between 0.9945 and 0.9994, they take five distinct values at three decimal places, and five targets account for 912 of the 1,000 entries, HRH1 alone for 218. That concentration is itself a finding, and is discussed in the thesis.

| Stage | Removed | Remaining |
|---|---:|---:|
| Top-ranked predictions | — | 1,000 |
| Disease relevance (association ≥ 0.30) | 742 | 258 |
| Blood–brain-barrier permeability (SwissADME) | 192 | 66 |
| Route of administration | 8 | **58** |

**94.2 % removed**, converging on **13 distinct target proteins**. Six interactions lacked a ligand-defined pocket, leaving **52 docking-ready pairs across 9 receptors**.

### Docking and molecular dynamics

AutoDock Vina returned favourable affinities for **45 of 52** pairs. The strongest, voxelotor–VDR at −8.88 kcal/mol, was excluded on translational grounds — the drug has been withdrawn, so no computational effort was spent on it. **Six complexes** went into 100 ns all-atom molecular dynamics, two of them embedded in a lipid bilayer.

| Complex | Vina (kcal/mol) | MD outcome | MM/GBSA (kcal/mol) | Independent biological evidence |
|---|---:|:---|---:|:---|
| Voriconazole–VDR | −8.22 | Retained; best converged of class | −33.52 ± 2.78 | Weak, pharmacokinetic — reinterpreted, not a receptor ligand |
| Safinamide–HRH1 | −7.77 | Retained; best converged of set | −25.20 ± 3.97 ᵐ | None — false positive, pose retained |
| Artenimol–TNF | −7.94 | Retained throughout; dispersive | −21.09 ± 5.49 | **Strong (pathway-level)** — priority hypothesis, mechanism indirect |
| Thiabendazole–VDR | −7.60 | Retained; receptor unconverged | −23.13 ± 2.38 | None — false positive, pose retained |
| Artenimol–MAPK3 | −7.24 | **Dissociated** — off-contact for 26.4 ns | −13.55 ± 6.59 † | Strong (pathway-level), but the docked pose is refuted |
| Thiabendazole–HRH1 | −6.74 | Retained; Asp107 not engaged | −11.49 ± 3.25 ᵐ | None (scaffold only) — testable, needs a binding assay |

ᵐ Membrane system. The four non-membrane complexes use Amber99SB-ILDN with GAFF ligand parameters in TIP3P water; the two HRH1 complexes were built with CHARMM-GUI Membrane Builder under CHARMM36 with CGenFF ligands in a 202-lipid POPC bilayer. **MM/GBSA values are not comparable between the two classes**, and are not combined into a single ranking.
† Contact frames only.

Two results carry the interpretation. **Neither HRH1 ligand engages Asp107**, the third-transmembrane-helix aspartate on which classical antihistamine affinity depends — both predictions read as scaffold-and-hub artefacts rather than receptor pharmacology. And artenimol appears twice under one protocol, retained on TNF and lost from MAPK3, which shows the failure is a property of the pose rather than of the ligand or the force field.


## Recommended next experiments

In the order the thesis argues for them:

1. A **radioligand displacement assay for thiabendazole at the recombinant human histamine H1 receptor** — inexpensive, definitive, and it converts the study's only partially convergent hypothesis into either a quantified affinity or a clean negative.
2. An **NF-κB reporter assay with secreted TNF-α measurement** in stimulated primary human microglia or monocyte-derived macrophages treated with artenimol, testing the mechanism the literature actually supports rather than the direct binding that was predicted.
3. A **cell-type-resolved assessment of ERK1/2 phosphorylation** under artenimol, comparing stimulated immune cells with oligodendrocyte precursors, so any anti-inflammatory benefit can be weighed against possible impairment of remyelination.

## Reproducing the pipeline

The data-engineering stages run in the order below. Each writes an artefact consumed by the next.

| # | Stage | Produces |
|---|---|---|
| 1 | Parse DrugBank; keep approved small molecules with a valid SMILES and ≥ 1 validated target; drop duplicates | `drugbank_parsed.csv` — 2,188 drugs, 9,568 interactions |
| 2 | Outer-join Open Targets and DisGeNET; keep the maximum association score per gene; map to reviewed UniProt via MyGene.info | 4,481 mapped MS proteins |
| 3 | Merge MS proteins with DrugBank targets; non-MS proteins retained at score 0 | `global_targets_weighted.csv` — 6,025 proteins |
| 4 | Build atom–bond graphs with RDKit; bonds stored bidirectionally; self-loop for single-atom molecules | `drug_graphs.pt`, `drug_mapping.csv` — 2,187 graphs |
| 5 | Retrieve UniProt FASTAs and AlphaFold structures | 6,025 sequences, 5,931 structures |
| 6 | Generate PSSMs with PSI-BLAST against Swiss-Prot (three iterations, E ≤ 0.001, ≤ 500 targets per query) | 6,017 profiles |
| 7 | Build residue-contact graphs at an 8 Å Cα threshold, combining identity, conservation and structure | `protein_graphs.pt`, `protein_mapping.csv` — 5,909 graphs |
| 8 | Filter STRING human network at combined score ≥ 700; map Ensembl → UniProt; drop unmapped and duplicate records | `string_ppi_uniprot.csv` — 453,564 interactions |
| 9 | Assemble the global heterogeneous graph and the train/test split | `train_pos_edges.pt`, `test_pos_edges.pt`, `ppi_edges.pt`, `ppi_weights.pt` |
| 10 | Train, then score all unknown drug × MS-target pairs | `top_ms_repurposing_candidates.csv` — top 1,000 |

Training and inference need a CUDA GPU; two are used if available. Docking and molecular dynamics were run on Linux with GPU acceleration.

**External tools:** RDKit · PSI-BLAST (BLAST+) · AutoDock Vina 1.2.5 · GROMACS 2023.3 · ACPYPE · CHARMM-GUI Membrane Builder · gmx_MMPBSA · SwissADME · ADMETlab 3.0.

## Data availability

The data for this project — the parsed DrugBank tables, target weight tables, FASTAs, AlphaFold structures, PSSMs, the drug and protein graphs, and the train/test splits — is **available upon request**.

DrugBank in particular requires an appropriate licence for use or redistribution, so the parsed tables cannot be redistributed openly.

## Contributors

- **Amr H. Yassin** ([@amr2o12](https://github.com/amr2o12))
- **Sohayla W. Elbadry** ([@sw3112002](https://github.com/sw3112002))

## Data sources

| Resource | Use |
|---|---|
| [DrugBank](https://go.drugbank.com) | Approved drugs, SMILES, validated targets, routes, dosage forms |
| [Open Targets](https://platform.opentargets.org) · [DisGeNET](https://www.disgenet.org) | MS target–disease association scores |
| [UniProt](https://www.uniprot.org) · [AlphaFold DB](https://alphafold.ebi.ac.uk) | Reviewed sequences, Swiss-Prot BLAST database, predicted structures |
| [STRING](https://string-db.org) | Human protein–protein interactions |
| [RCSB PDB](https://www.rcsb.org) | Experimental receptor structures for docking |
| [SwissADME](http://www.swissadme.ch) · [ADMETlab 3.0](https://admetlab3.scbdd.com) | Blood–brain-barrier prediction and ADMET profiling |
| [ChEMBL](https://www.ebi.ac.uk/chembl) · [PubChem](https://pubchem.ncbi.nlm.nih.gov) | Curated mechanism of action and bioactivity evidence |

Each third-party resource is subject to its own terms of use.

## Acknowledgement of prior work

The H²GnnDTI architecture is the work of Jing et al. (2025); this project adapts it rather than introducing it. The contribution here is the adaptation to multiple sclerosis, the disease-weighted objective, the integrated data resource, and the two-axis validation.

---

> **Disclaimer.** This repository contains computational predictions only. Nothing in it is medical advice, and none of the candidates described has been tested experimentally.
