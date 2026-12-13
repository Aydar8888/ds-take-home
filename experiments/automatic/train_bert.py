from pathlib import Path
import os, sys
os.environ.setdefault("USE_TF","0")
import numpy as np
import solution
from neural import fit_neural
train,val,test=solution.load_datasets(Path("data/raw"))
v,t=fit_neural(train,[val,test],sys.argv[1])
with open("artifacts/rubert.npz","xb") as f:
    np.savez(f,val=v,test=t)
