"""Build rtd_pilot.ipynb from ../code/rtd.py. Run: python make_notebook.py"""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "..", "code", "rtd.py"), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# RUL transfer direction: pilot (DESIGN_v1, stop rule S1)
CPU only. Inputs: `bishals098/nasa-cmapss-2-engine-degradation` (N-CMAPSS), `jobinvarghese1/cmapss-fd001-fd004-transfer` (C-MAPSS).
1. Prepare: per-flight arrays of 9 N-CMAPSS subsets plus a metadata scan; C-MAPSS train files.
2. Pilot: in-domain unit-grouped 5-fold CV on FD001 and DS01; M0/M1/M2 x N1/N2; 2 seeds; timing per fit."""))
C.append(nbf.v4.new_code_cell("""import os, sys, time, json, subprocess, shutil
import numpy, pandas, sklearn, lightgbm, torch, h5py
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__,
      "| torch", torch.__version__, "| h5py", h5py.__version__, "| CPUs", os.cpu_count())
for r, d, f in os.walk("/kaggle/input"):
    for x in f: print(os.path.join(r, x))"""))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/rtd.py\n" + script))
C.append(nbf.v4.new_code_cell("""os.chdir("/kaggle/working")
env = dict(os.environ, RTD_OUT="/kaggle/working", RTD_THREADS=str(os.cpu_count() or 4))
subprocess.run([sys.executable, "rtd.py", "--prepare"], check=True, env=env)
print(json.dumps(json.load(open("results/data_manifest.json")), indent=1)[:20000])"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, "rtd.py", "--pilot"], check=True, env=env)
print(open("results/pilot_summary.md").read())"""))
C.append(nbf.v4.new_code_cell("""shutil.make_archive("/kaggle/working/results_rtd_pilot", "zip", "/kaggle/working/results")
print("prep/ (per-flight arrays) and results_rtd_pilot.zip are in the Output tab.")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "rtd_pilot.ipynb"))
print("wrote rtd_pilot.ipynb,", len(C), "cells")
