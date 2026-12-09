import os
import pandas as pd
import requests
from tqdm import tqdm
import numpy as np

# 1. Define Paths based on your terminal output
data_dir = '../../data'
input_ppi = os.path.join(data_dir, 'raw', 'string_ppi_high_conf.csv')
output_ppi = os.path.join(data_dir, 'raw', 'string_ppi_uniprot.csv')

print("Loading high-confidence STRING network...")
df = pd.read_csv(input_ppi)

# Extract all unique ENSP IDs from both columns
unique_ensp = list(set(df['protein1'].unique()).union(set(df['protein2'].unique())))
print(f"Found {len(unique_ensp)} unique Ensembl Protein (ENSP) IDs to translate.")

# 2. Bulk Translate via MyGene API
mapping_dict = {}
api_url = "https://mygene.info/v3/query"

# We use batch_size 1000 to respect the API limits
batch_size = 1000
for i in tqdm(range(0, len(unique_ensp), batch_size), desc="Querying MyGene API"):
    batch = unique_ensp[i:i+batch_size]
    
    data = {
        'q': ','.join(batch),
        'scopes': 'ensembl.protein', # Tell API we are querying ENSP IDs
        'fields': 'uniprot',         # We want UniProt IDs back
        'species': 'human'
    }
    
    try:
        response = requests.post(api_url, data=data).json()
        
        for item in response:
            if 'notfound' in item:
                continue
                
            query = item.get('query') # The ENSP ID
            
            # Extract Swiss-Prot (Gold Standard) UniProt ID
            if 'uniprot' in item and 'Swiss-Prot' in item['uniprot']:
                up = item['uniprot']['Swiss-Prot']
                uniprot_id = up[0] if isinstance(up, list) else up
                mapping_dict[query] = uniprot_id
                
    except Exception as e:
        print(f"Warning: Failed batch {i}. Error: {e}")

# 3. Apply the mapping to the dataframe
print("Applying translation to the network...")
df['uniprot1'] = df['protein1'].map(mapping_dict)
df['uniprot2'] = df['protein2'].map(mapping_dict)

# 4. Clean and Save
initial_edges = len(df)
# Drop edges where either protein failed to map to a Swiss-Prot UniProt ID
df_clean = df.dropna(subset=['uniprot1', 'uniprot2']).copy()

# Keep only the columns we need for the neural network
df_final = df_clean[['uniprot1', 'uniprot2', 'normalized_score']]

print(f"\n--- TRANSLATION COMPLETE ---")
print(f"Successfully mapped {len(df_final)} out of {initial_edges} PPI edges to Swiss-Prot UniProt.")
df_final.to_csv(output_ppi, index=False)
print(f"Saved translated network to: {output_ppi}")
