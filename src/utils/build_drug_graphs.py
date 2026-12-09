import os
import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
import numpy as np
from tqdm import tqdm

# 1. Define Paths
input_csv = '../../data/raw/drugbank_parsed.csv'
output_dir = '../../data/processed'
output_tensors = os.path.join(output_dir, 'drug_graphs.pt')
output_mapping = os.path.join(output_dir, 'drug_mapping.csv')

os.makedirs(output_dir, exist_ok=True)

# 2. Load Drug Data
print("Loading DrugBank data...")
df = pd.read_csv(input_csv)
# Drop missing SMILES just in case
df = df.dropna(subset=['smiles']).copy()
unique_drugs = df.drop_duplicates(subset=['drugbank_id']).reset_index(drop=True)
print(f"Processing {len(unique_drugs)} unique drugs...")

# 3. Define Atomic Feature Extractor (Matches H²GnnDTI methodology)
def get_atom_features(atom):
    """
    Extracts numerical features for a single RDKit atom.
    Total feature dimension = 28
    """
    # 1. Atomic number (One-hot encoded for common biological elements)
    # C, N, O, S, F, P, Cl, Br, I, Other
    permitted_elements =['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I']
    symbol = atom.GetSymbol()
    symbol_onehot = [int(symbol == elem) for elem in permitted_elements]
    symbol_onehot.append(int(symbol not in permitted_elements)) # "Other"
    
    # 2. Degree (Number of covalent bonds) [0, 1, 2, 3, 4, 5+]
    degree = atom.GetDegree()
    degree_onehot = [int(degree == i) for i in range(5)]
    degree_onehot.append(int(degree >= 5))
    
    # 3. Implicit Valence[0, 1, 2, 3, 4, 5+]
    valence = atom.GetImplicitValence()
    valence_onehot = [int(valence == i) for i in range(5)]
    valence_onehot.append(int(valence >= 5))
    
    # 4. Formal Charge
    charge = [atom.GetFormalCharge()]
    
    # 5. Is Aromatic (Boolean 0 or 1)
    aromatic = [int(atom.GetIsAromatic())]
    
    # 6. Radical Electrons
    radical = [atom.GetNumRadicalElectrons()]
    
    # Concatenate all features into a single vector (10 + 6 + 6 + 1 + 1 + 1 = 25 features)
    features = symbol_onehot + degree_onehot + valence_onehot + charge + aromatic + radical
    return features

# 4. Convert SMILES to PyG Data Objects
graph_list = []
valid_drug_ids =[]

for idx, row in tqdm(unique_drugs.iterrows(), total=len(unique_drugs), desc="Building Graphs"):
    drug_id = row['drugbank_id']
    smiles = row['smiles']
    
    # Parse SMILES via RDKit
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        continue # Skip invalid chemical strings
        
    # Get Atom Features (Nodes)
    x =[]
    for atom in mol.GetAtoms():
        x.append(get_atom_features(atom))
    x_tensor = torch.tensor(x, dtype=torch.float)
    
    # Get Bonds (Edges)
    edge_indices =[]
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        # Undirected graph: add edges in both directions
        edge_indices.append((i, j))
        edge_indices.append((j, i))
        
    # If the molecule has no bonds (e.g., single ion), add a self-loop
    if len(edge_indices) == 0:
        edge_indices = [[0], [0]]
        edge_index_tensor = torch.tensor(edge_indices, dtype=torch.long)
    else:
        # Transpose to match PyG format: [2, num_edges]
        edge_index_tensor = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    
    # Create PyTorch Geometric Data object
    data = Data(x=x_tensor, edge_index=edge_index_tensor, drug_id=drug_id)
    
    graph_list.append(data)
    valid_drug_ids.append(drug_id)

# 5. Save Tensors and Mapping
print(f"\nSuccessfully built {len(graph_list)} drug graphs out of {len(unique_drugs)}.")

# Save the PyG Dataset
torch.save(graph_list, output_tensors)

# Save the mapping (Crucial for connecting graphs back to their biological names later)
mapping_df = unique_drugs[unique_drugs['drugbank_id'].isin(valid_drug_ids)][['drugbank_id', 'drug_name', 'smiles', 'groups']]
# Add an internal integer index for PyTorch
mapping_df['graph_index'] = range(len(mapping_df))
mapping_df.to_csv(output_mapping, index=False)

print(f"Saved PyG Tensors to: {output_tensors}")
print(f"Saved Mapping File to: {output_mapping}")
print(f"Shape of first graph node matrix (Nodes x Features): {graph_list[0].x.shape}")