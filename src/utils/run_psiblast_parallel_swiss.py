import os
import subprocess
import glob
from tqdm import tqdm
import concurrent.futures

# 1. Use absolute paths to avoid confusion
BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), "../../data/raw"))
fasta_dir = os.path.join(BASE_DIR, 'fastas')
pssm_dir = os.path.join(BASE_DIR, 'pssms')
db_path = os.path.join(BASE_DIR, 'swissprot_db/swissprot_db')

def run_single_psiblast(fasta_file):
    uid = os.path.basename(fasta_file).replace('.fasta', '')
    pssm_out = os.path.join(pssm_dir, f"{uid}.pssm")
    
    if os.path.exists(pssm_out):
        return True
        
    cmd = [
        "psiblast",
        "-query", fasta_file,
        "-db", db_path,
        "-num_iterations", "2",          # Reduced from 3 to 2
        "-evalue", "0.001",              # Ignore weak garbage matches
        "-max_target_seqs", "500",       # Stop searching after 500 good hits
        "-num_threads", "4",
        "-out_ascii_pssm", pssm_out,
        "-out", os.devnull  # Portable way to say /dev/null
    ]
    
    try:
        # 2. Capture stderr to see what's actually happening
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        # 3. This will now print the actual error if one fails
        # print(f"Error for {uid}: {e.stderr}") 
        return False
    except FileNotFoundError:
        print("Error: 'psiblast' executable not found in PATH.")
        return False

# 4. CRITICAL: Wrap in main guard
if __name__ == '__main__':
    os.makedirs(pssm_dir, exist_ok=True)
    fasta_files = glob.glob(os.path.join(fasta_dir, "*.fasta"))

    print(f"Found {len(fasta_files)} FASTA files. Initiating Parallel PSI-BLAST...")

    results =[]
    # Launch 4 parallel PSI-BLAST processes
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        # Submit all tasks independently
        futures =[executor.submit(run_single_psiblast, f) for f in fasta_files]
        
        # Update progress bar instantly as each one finishes (in any order)
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(fasta_files), desc="Generating PSSMs"):
            results.append(future.result())

    success_count = sum(results)
    print(f"\n--- PSI-BLAST COMPLETE ---")
    print(f"Successfully generated {success_count} / {len(fasta_files)} PSSMs.")
