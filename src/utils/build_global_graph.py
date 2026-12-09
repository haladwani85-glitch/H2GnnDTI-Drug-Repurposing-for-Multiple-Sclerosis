import os
import pandas as pd
import numpy as np
import torch
import random

# 1. Define Paths
data_dir = '../../data' # Adjust if running on a different path
processed_dir = os.path.join(data_dir, 'processed')
splits_dir = os.path.join(data_dir, 'splits')

os.makedirs(splits_dir, exist_ok=True)

# File paths
drug_map_file = os.path.join(processed_dir, 'drug_mapping.csv')
prot_map_file = os.path.join(processed_dir, 'protein_mapping.csv')
dti_file = os.path.join(data_dir, 'raw', 'drugbank_parsed.csv')
ppi_file = os.path.join(data_dir, 'raw', 'string_ppi_uniprot.csv')

print("Loading mappings and raw interaction data...")

# 2. Load Mappings
drug_map = pd.read_csv(drug_map_file)
prot_map = pd.read_csv(prot_map_file)

M_drugs = len(drug_map)
N_proteins = len(prot_map)
print(f"Total Nodes: {M_drugs} Drugs + {N_proteins} Proteins = {M_drugs + N_proteins} Nodes")

# Create fast lookup dictionaries mapping Biological IDs to Integer Indices
# CRITICAL: We shift protein indices by M_drugs so they don't overlap with drug indices!
dict_drug = dict(zip(drug_map['drugbank_id'], drug_map['graph_index']))
dict_prot = dict(zip(prot_map['UniProt ID'], prot_map['graph_index'] + M_drugs))

# 3. Process DTI (Drug-Target Interactions)
dti_df = pd.read_csv(dti_file)
dti_edges = []

for _, row in dti_df.iterrows():
    d_id = row['drugbank_id']
    p_id = row['uniprot_id']
    
    # Only keep edges where BOTH the drug and protein successfully converted to graphs
    if d_id in dict_drug and p_id in dict_prot:
        u = dict_drug[d_id]
        v = dict_prot[p_id]
        dti_edges.append([u, v])
        dti_edges.append([v, u]) # Undirected graph (bidirectional)

dti_edges = np.array(dti_edges).T # Shape [2, num_edges]
print(f"Constructed DTI Matrix: {dti_edges.shape[1] // 2} valid bidirectional drug-target interactions.")

# 4. Process PPI (Protein-Protein Interactions)
ppi_df = pd.read_csv(ppi_file)
ppi_edges = []
ppi_weights =[]

for _, row in ppi_df.iterrows():
    p1 = row['uniprot1']
    p2 = row['uniprot2']
    score = row['normalized_score']
    
    # Only keep edges where BOTH proteins are in our AlphaFold/PSSM graph list
    if p1 in dict_prot and p2 in dict_prot:
        u = dict_prot[p1]
        v = dict_prot[p2]
        ppi_edges.append([u, v])
        ppi_edges.append([v, u])
        ppi_weights.extend([score, score])

if len(ppi_edges) > 0:
    ppi_edges = np.array(ppi_edges).T
    ppi_weights = torch.tensor(ppi_weights, dtype=torch.float)
    print(f"Constructed PPI Matrix: {ppi_edges.shape[1] // 2} valid bidirectional protein-protein interactions.")
else:
    ppi_edges = np.empty((2, 0))
    ppi_weights = torch.empty(0)
    print("Warning: No PPI intersections found. Ensure STRING IDs match UniProt IDs.")

# 5. Build Train/Test Split (80/20) for standard validation
# We only split the DTI edges. PPI edges are always fully visible to provide structural context.
dti_edges_directed = dti_edges[:, ::2] # Take only one direction for splitting
num_dti = dti_edges_directed.shape[1]

indices = np.random.permutation(num_dti)
train_size = int(0.8 * num_dti)

train_idx = indices[:train_size]
test_idx = indices[train_size:]

train_pos_edges = dti_edges_directed[:, train_idx]
test_pos_edges = dti_edges_directed[:, test_idx]

# Add reverse edges back for PyTorch Message Passing
train_pos_edges = np.concatenate([train_pos_edges, train_pos_edges[::-1, :]], axis=1)
test_pos_edges = np.concatenate([test_pos_edges, test_pos_edges[::-1, :]], axis=1)

# 6. Save all tensors
torch.save(torch.tensor(train_pos_edges, dtype=torch.long), os.path.join(splits_dir, 'train_pos_edges.pt'))
torch.save(torch.tensor(test_pos_edges, dtype=torch.long), os.path.join(splits_dir, 'test_pos_edges.pt'))
torch.save(torch.tensor(ppi_edges, dtype=torch.long), os.path.join(splits_dir, 'ppi_edges.pt'))
torch.save(ppi_weights, os.path.join(splits_dir, 'ppi_weights.pt'))

print("\n--- GLOBAL GRAPH ASSEMBLY COMPLETE ---")
print(f"Train Edges (Pos): {train_pos_edges.shape[1] // 2}")
print(f"Test Edges (Pos): {test_pos_edges.shape[1] // 2}")
print(f"Saved to: {splits_dir}")
