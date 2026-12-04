"""Regenerate every table and figure in the paper. Usage: python run_all.py   (from the repo root)"""
import runpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
for s in ["01_verification", "02_convergence", "03_sensitivity", "04_extended_sensitivity", "05_runtime", "06_fan_chart"]:
    print(f"\n########## {s} ##########")
    runpy.run_path(f"experiments/{s}.py", run_name="__main__")
print("\nAll experiments finished. See results/ and figures/.")
