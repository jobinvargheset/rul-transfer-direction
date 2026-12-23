"""Build rtd_e1.ipynb from ../code/rtd.py and ../code/rtd_e1.py. Run: python make_notebook.py"""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
src = lambda f: open(os.path.join(HERE, "..", "code", f), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# RUL transfer direction: E1 cross-dataset arm (exploratory; DEVIATIONS.md CLAR-3)
8 common sensors + 3 settings, condition baseline + N1, life-fraction labels, M1/M2, 5 seeds, 13 domains (260 jobs)."""))
C.append(nbf.v4.new_code_cell("""import os, sys, time, json, subprocess, shutil
os.environ["RTD_T0"] = str(time.time()); os.environ["RTD_HOURS"] = "10.5"; os.environ["RTD_OUT"] = "/kaggle/working"
import numpy, pandas, sklearn, lightgbm, torch, h5py
print("numpy", numpy.__version__, "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__, "| torch", torch.__version__, "| CPUs", os.cpu_count())"""))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/rtd.py\n" + src("rtd.py")))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/rtd_e1.py\n" + src("rtd_e1.py")))
C.append(nbf.v4.new_code_cell("""os.chdir("/kaggle/working"); env = dict(os.environ)
subprocess.run([sys.executable, "rtd_e1.py", "--resume_from", "/kaggle/input", "--prepare", "--plan"], check=True, env=env)
print(open("results/e1_manifest.json").read())"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, "rtd_e1.py", "--work", str(os.cpu_count() or 4), "--collect"], check=True, env=env)
import pandas as pd; ps = pd.read_csv("results/e1_pair_summary.csv")
print(ps.groupby(["cross", "model"]).R.describe().round(2).to_string())
shutil.make_archive("/kaggle/working/results_rtd_e1", "zip", "/kaggle/working/results")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "rtd_e1.ipynb")); print("wrote rtd_e1.ipynb,", len(C), "cells")
