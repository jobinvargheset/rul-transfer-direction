"""Build rtd_cap130.ipynb from ../code/rtd.py and ../code/rtd_main.py. Run: python make_notebook.py"""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
src = lambda f: open(os.path.join(HERE, "..", "code", f), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# RUL transfer direction: cap-130 sensitivity (C-MAPSS, M1+M2, N1, 5 seeds; approved 23 Dec 2026)
CPU only. Inputs: `bishals098/nasa-cmapss-2-engine-degradation`, `jobinvarghese1/cmapss-fd001-fd004-transfer`; optionally this kernel's own earlier output (resume).
Jobs: 13 domains x 4 models (M0-M3) x 2 norms (N1, N2) x 5 seeds, each as a transfer job (tr) and an in-domain 5-fold CV job (cv) = 1,040 jobs.
Workers stop taking new jobs after 10.5 h; re-run with this kernel's output attached to continue."""))
C.append(nbf.v4.new_code_cell("""import os, sys, time, json, subprocess, shutil, glob
os.environ["RTD_T0"] = str(time.time()); os.environ["RTD_HOURS"] = "10.5"; os.environ["RTD_OUT"] = "/kaggle/working"; os.environ["RTD_CAP_CMAPSS"] = "130"; os.environ["RTD_SUBSET"] = "FD001,FD002,FD003,FD004;M1,M2;N1;0,1,2,3,4"
import numpy, pandas, sklearn, lightgbm, torch, h5py
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__,
      "| torch", torch.__version__, "| h5py", h5py.__version__, "| CPUs", os.cpu_count())"""))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/rtd.py\n" + src("rtd.py")))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/rtd_main.py\n" + src("rtd_main.py")))
C.append(nbf.v4.new_code_cell("""os.chdir("/kaggle/working"); env = dict(os.environ)
subprocess.run([sys.executable, "rtd.py", "--prepare"], check=True, env=env)
man = json.load(open("results/data_manifest.json"))
print({k: (v.get("n_units") or (v.get("n_dev"), v.get("n_test")) or v.get("opens")) for k, v in man.items()})
subprocess.run([sys.executable, "rtd_main.py", "--resume_from", "/kaggle/input", "--plan"], check=True, env=env)"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, "rtd_main.py", "--work", str(os.cpu_count() or 4)], check=True, env=env)
subprocess.run([sys.executable, "rtd_main.py", "--collect"], check=True, env=env)
print("".join(open("results/run_log.txt", encoding="utf-8").readlines()[-8:]))"""))
C.append(nbf.v4.new_code_cell("""import pandas as pd
ps = pd.read_csv("results/pair_summary.csv")
print(ps[ps.norm == "N1"].pivot_table(index=["src"], columns=["tgt"], values="R", aggfunc="mean").round(2).to_string())
shutil.make_archive("/kaggle/working/results_rtd_cap130", "zip", "/kaggle/working/results")
print("results_rtd_cap130.zip ready")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "rtd_cap130.ipynb")); print("wrote rtd_cap130.ipynb,", len(C), "cells")
