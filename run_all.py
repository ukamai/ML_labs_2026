from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
os.chdir(root)
for path in sorted(root.glob('lab_*.ipynb'))+[root/'summary.ipynb']:
    print('Executing',path.name,flush=True)
    notebook=nbformat.read(path,as_version=4)
    NotebookClient(notebook,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
    nbformat.write(notebook,path)
    print('Completed',path.name,flush=True)
