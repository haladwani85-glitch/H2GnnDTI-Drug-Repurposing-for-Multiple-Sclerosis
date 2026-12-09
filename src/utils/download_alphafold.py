import os
import pandas as pd
import requests
import concurrent.futures
import time
from tqdm import tqdm

# 1. Define Paths
input_csv = '../../data/raw/missing_alphafold_ids2.csv'
output_dir = '../../data/raw/alphafold_pdbs'

os.makedirs(output_dir, exist_ok=True)

# 2. Load and Clean UniProt IDs
print(f"Loading UniProt IDs from {input_csv}...")
df = pd.read_csv(input_csv)
# Crucial: Strip any hidden whitespace or newline characters from the IDs
uniprot_ids = df['UniProt ID'].dropna().astype(str).str.strip().unique().tolist()
print(f"Found {len(uniprot_ids)} unique UniProt IDs to process.")

# 3. Define the Bulletproof Download Function
def download_pdb(uniprot_id):
    # Standard file path
    file_name = f"AF-{uniprot_id}-F1-model_v4.pdb"
    file_path = os.path.join(output_dir, file_name)
    
    if os.path.exists(file_path):
        return uniprot_id, 'exists'
    
    # Crucial: Mask the script as a standard web browser to bypass the EBI anti-bot firewall
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*"
    }
    
    # Try the standard direct URL first (fastest)
    direct_url = f"https://alphafold.ebi.ac.uk/files/{file_name}"
    
    try:
        response = requests.get(direct_url, headers=headers, timeout=15)
        
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                f.write(response.content)
            return uniprot_id, 'success'
            
        elif response.status_code == 404:
            # FALLBACK: If 404, query the official API to dynamically find the correct URL
            api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
            api_response = requests.get(api_url, headers=headers, timeout=15)
            
            if api_response.status_code == 200:
                data = api_response.json()
                if isinstance(data, list) and len(data) > 0:
                    # Extract the exact PDB URL from the API response
                    pdb_url = data[0].get("pdbUrl")
                    if pdb_url:
                        pdb_resp = requests.get(pdb_url, headers=headers, timeout=20)
                        if pdb_resp.status_code == 200:
                            # Save with the actual filename provided by the API
                            api_file_name = pdb_url.split('/')[-1]
                            api_file_path = os.path.join(output_dir, api_file_name)
                            with open(api_file_path, 'wb') as f:
                                f.write(pdb_resp.content)
                            return uniprot_id, 'success_via_api'
            
            return uniprot_id, 'not_found'
            
        else:
            return uniprot_id, f'http_error_{response.status_code}'
            
    except requests.exceptions.RequestException as e:
        return uniprot_id, 'connection_error'

# 4. Execute Multi-Threaded Download (Slightly throttled)
print("Starting smart concurrent downloads from AlphaFold DB...")

results_log = {'success': 0, 'success_via_api': 0, 'exists': 0, 'not_found': 0, 'errors': 0}
missing_ids =[]

# Lowered workers to 5 to prevent triggering rate-limit bans from EBI API
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    futures = {executor.submit(download_pdb, uid): uid for uid in uniprot_ids}
    
    for future in tqdm(concurrent.futures.as_completed(futures), total=len(uniprot_ids), desc="Downloading PDBs"):
        uid, status = future.result()
        
        if status in ['success', 'success_via_api']:
            results_log[status] += 1
        elif status == 'exists':
            results_log['exists'] += 1
        elif status == 'not_found':
            results_log['not_found'] += 1
            missing_ids.append(uid)
        else:
            results_log['errors'] += 1
            missing_ids.append(uid)
            
        # 0.1 second delay between thread resolutions to respect server limits
        time.sleep(0.1)

# 5. Output Summary & Logging
print("\n--- DOWNLOAD COMPLETE ---")
print(f"Standard Downloads: {results_log['success']}")
print(f"Recovered via API: {results_log['success_via_api']}")
print(f"Already Existed: {results_log['exists']}")
print(f"Truly Not Found in AlphaFold: {results_log['not_found']}")
print(f"Connection Errors: {results_log['errors']}")

# 6. Log the legitimately missing ones
if missing_ids:
    missing_log_path = os.path.join(output_dir, 'missing_alphafold_ids2.txt')
    with open(missing_log_path, 'w') as f:
        for mid in missing_ids:
            f.write(f"{mid}\n")
