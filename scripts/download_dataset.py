"""Download the actual GUE promoter benchmark splits from a public Hugging Face mirror.
Run in an internet-enabled environment (e.g. Colab). Not synthetic data.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import pandas as pd
from huggingface_hub import hf_hub_download, HfApi

REPO = 'leannmlindsey/GUE'
parser=argparse.ArgumentParser()
parser.add_argument('--subset', default='prom_core_all', choices=['prom_core_all','prom_core_tata','prom_core_notata','prom_300_all','splice_reconstructed'])
args=parser.parse_args()
PREFIX = 'GUE/'+args.subset
OUT = Path(__file__).resolve().parents[1] / 'data' / ('gue_'+args.subset)
OUT.mkdir(parents=True,exist_ok=True)
try:
    REVISION = HfApi().dataset_info(REPO).sha
except Exception:
    REVISION = 'main'
manifest = {'repo':REPO,'revision':REVISION,'task':args.subset + ' (check labels/schema; only prom_core_all is wired to the Colab notebook)','splits':{}}
for split in ('train','dev','test'):
    remote = f'{PREFIX}/{split}.csv'
    path = hf_hub_download(repo_id=REPO, repo_type='dataset', filename=remote, revision=REVISION)
    dst = OUT/f'{split}.csv'
    shutil.copyfile(path,dst)
    df = pd.read_csv(dst)
    assert {'sequence','label'}.issubset(df.columns), f'Unexpected columns in {split}: {df.columns.tolist()}'
    manifest['splits'][split] = {'rows':int(len(df)), 'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(), 'path':str(dst)}
with (OUT/'source_manifest.json').open('w') as f: json.dump(manifest,f,indent=2)
print(json.dumps(manifest,indent=2))
print('DATA RIGHTS: review the GUE paper, original benchmark and mirror license before publication/redistribution.')
