import os
import pandas as pd
import requests
from tqdm import tqdm
import concurrent.futures

input_csv = os.path.expanduser('../../data/raw/global_targets_weighted.csv')
fasta_dir = os.path.expanduser('../../data/raw/fastas')
os.makedirs(fasta_dir, exist_ok=True)

df = pd.read_csv(input_csv)
uniprot_ids = df['UniProt ID'].dropna().unique().tolist()

def download_fasta(uid):
    out_path = os.path.join(fasta_dir, f"{uid}.fasta")
    
    # Check if file exists AND is not empty
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return uid, 'exists'
        
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
    try:
        # Increased timeout to 20s to handle server lag
        resp = requests.get(url, timeout=20)
        
        if resp.status_code == 200:
            with open(out_path, 'w') as f:
                f.write(resp.text)
            return uid, 'success'
        elif resp.status_code == 404:
            return uid, 'not_found'
        else:
            return uid, f'http_error_{resp.status_code}'
            
    except requests.exceptions.RequestException:
        return uid, 'connection_timeout'

print(f"Downloading FASTA files for {len(uniprot_ids)} targets...")

results_log = {'success': 0, 'exists': 0, 'not_found': 0, 'connection_timeout': 0, 'http_error': 0}
missing_ids =[]

# Lowered workers to 10 to prevent rate-limiting by UniProt
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    futures = {executor.submit(download_fasta, uid): uid for uid in uniprot_ids}
    
    for future in tqdm(concurrent.futures.as_completed(futures), total=len(uniprot_ids)):
        uid, status = future.result()
        
        if status == 'success':
            results_log['success'] += 1
        elif status == 'exists':
            results_log['exists'] += 1
        elif status == 'not_found':
            results_log['not_found'] += 1
            missing_ids.append({'UniProt ID': uid, 'Error': 'Not Found (404)'})
        elif status == 'connection_timeout':
            results_log['connection_timeout'] += 1
            missing_ids.append({'UniProt ID': uid, 'Error': 'Connection Timeout'})
        else:
            results_log['http_error'] += 1
            missing_ids.append({'UniProt ID': uid, 'Error': status})

print("\n--- FASTA DOWNLOAD COMPLETE ---")
print(f"Successfully Downloaded: {results_log['success']}")
print(f"Already Existed (Skipped): {results_log['exists']}")
print(f"Not Found on UniProt: {results_log['not_found']}")
print(f"Connection Timeouts: {results_log['connection_timeout']}")
print(f"HTTP Errors: {results_log['http_error']}")

# Log missing IDs to CSV
if missing_ids:
    missing_df = pd.DataFrame(missing_ids)
    missing_log_path = os.path.join(fasta_dir, 'missing_fastas_log.csv')
    missing_df.to_csv(missing_log_path, index=False)
    print(f"\nSaved {len(missing_ids)} missing UniProt IDs to {missing_log_path}")
    
    # If the issue was mostly timeouts, advise the user
    if results_log['connection_timeout'] > 0:
        print("\nNote: You had connection timeouts. Simply run this script again and it will resume downloading the missing ones!")
