import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
from tqdm import tqdm
import warnings
from Bio.PDB.PDBExceptions import PDBConstructionWarning

# Suppress Biopython warnings for slightly malformed PDB headers
warnings.simplefilter('ignore', PDBConstructionWarning)

# 1. Define Paths
input_csv = '../../data/raw/ms_targets_weighted.csv'
pdb_dir = '../../data/raw/alphafold_pdbs'
output_dir = '../../data/processed'

output_tensors = os.path.join(output_dir, 'protein_graphs.pt')
output_mapping = os.path.join(output_dir, 'protein_mapping.csv')

# 2. Load Target Data
print("Loading MS Targets...")
df = pd.read_csv(input_csv)
unique_targets = df.drop_duplicates(subset=['UniProt ID']).reset_index(drop=True)
print(f"Total targets to process: {len(unique_targets)}")

# 3. Define Amino Acid Physicochemical Features (Thesis-grade encoding)
# Properties:[Hydropathy (Kyte-Doolittle), Volume, Polarity (0/1), Charge (-1/0/1)]
aa_properties = {
    'ALA':[ 1.8,  88.6, 0,  0], 'ARG': [-4.5, 173.4, 1,  1],
    'ASN': [-3.5, 114.1, 1,  0], 'ASP':[-3.5, 111.1, 1, -1],
    'CYS':[ 2.5, 108.5, 0,  0], 'GLN':[-3.5, 143.8, 1,  0],
    'GLU':[-3.5, 138.4, 1, -1], 'GLY':[-0.4,  60.1, 0,  0],
    'HIS':[-3.2, 153.2, 1,  0], 'ILE': [ 4.5, 166.7, 0,  0],
    'LEU': [ 3.8, 166.7, 0,  0], 'LYS': [-3.9, 168.6, 1,  1],
    'MET':[ 1.9, 162.9, 0,  0], 'PHE':[ 2.8, 189.9, 0,  0],
    'PRO':[-1.6, 112.7, 0,  0], 'SER':[-0.8,  89.0, 1,  0],
    'THR':[-0.7, 116.1, 1,  0], 'TRP': [-0.9, 227.8, 0,  0],
    'TYR': [-1.3, 193.6, 1,  0], 'VAL':[ 4.2, 140.0, 0,  0]
}

# Create a deterministic list of amino acids for one-hot encoding
aa_list = sorted(list(aa_properties.keys()))

def get_residue_features(res_name):
    """Returns a 24-dimensional feature vector (20 one-hot + 4 physicochemical)."""
    # Standardize unknown/modified residues to Glycine (neutral)
    if res_name not in aa_properties:
        res_name = 'GLY'
        
    # 1. One-hot encoding (20 dims)
    one_hot =[1.0 if res_name == aa else 0.0 for aa in aa_list]
    
    # 2. Physicochemical (4 dims)
    phys_chem = aa_properties[res_name]
    
    return one_hot + phys_chem

# 4. Build Graphs
graph_list = []
valid_uniprot_ids =[]
parser = PDBParser(QUIET=True)
contact_threshold = 8.0  # Ångströms

for idx, row in tqdm(unique_targets.iterrows(), total=len(unique_targets), desc="Building Contact Maps"):
    uniprot_id = row['UniProt ID']
    pdb_path = os.path.join(pdb_dir, f"AF-{uniprot_id}-F1-model_v6.pdb")
    
    # Skip if PDB wasn't found in Phase 2
    if not os.path.exists(pdb_path):
        continue
        
    try:
        # Parse 3D coordinates
        structure = parser.get_structure(uniprot_id, pdb_path)
        model = structure[0]
        chain = list(model.get_chains())[0] # AlphaFold usually has 1 chain (A)
        
        # Extract Alpha-Carbon (CA) coordinates and Residue names
        coords = []
        features =[]
        
        for residue in chain:
            # Skip heteroatoms (water, ligands)
            if residue.id[0] != ' ':
                continue
            # Ensure the residue has an Alpha-Carbon
            if 'CA' in residue:
                coords.append(residue['CA'].get_coord())
                features.append(get_residue_features(residue.get_resname()))
                
        if len(coords) < 10:
            continue # Skip extremely short fragments
            
        # Convert to numpy arrays
        coords = np.array(coords)
        x_tensor = torch.tensor(features, dtype=torch.float)
        
        # Calculate 3D Contact Map (Distance Matrix)
        dist_matrix = cdist(coords, coords, metric='euclidean')
        
        # Find pairs within 8.0 Ångströms
        row_indices, col_indices = np.where(dist_matrix <= contact_threshold)
        
        # Build Edge Index tensor
        edge_index = np.vstack((row_indices, col_indices))
        edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
        
        # Create PyG Data object
        data = Data(x=x_tensor, edge_index=edge_index_tensor, uniprot_id=uniprot_id)
        
        graph_list.append(data)
        valid_uniprot_ids.append(uniprot_id)
        
    except Exception as e:
        # Catch unexpected PDB parsing errors
        continue

# 5. Save Outputs
print(f"\nSuccessfully built {len(graph_list)} protein graphs.")

# Save Tensors
torch.save(graph_list, output_tensors)

# Save Mapping
mapping_df = unique_targets[unique_targets['UniProt ID'].isin(valid_uniprot_ids)].copy()
mapping_df['graph_index'] = range(len(mapping_df))
mapping_df.to_csv(output_mapping, index=False)

print(f"Saved PyG Tensors to: {output_tensors}")
print(f"Saved Mapping File to: {output_mapping}")
if len(graph_list) > 0:
    print(f"Shape of first graph node matrix (Nodes x Features): {graph_list[0].x.shape}")