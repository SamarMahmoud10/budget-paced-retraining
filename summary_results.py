"""Final results as charts (no terminal table by default).
   python summary_results.py            # saves figures/main_results.png and figures/paced_vs_unpaced.png and opens them
   python summary_results.py --no-show  # save only (e.g. on a server)
   python summary_results.py --table    # also print the text table"""
import sys
import pandas as pd
import plotting

runs = pd.read_csv("results/runs.csv")
if "--table" in sys.argv:
    for name, g in (("REAL (15 segments)", runs[runs.dataset != "synthetic"]),
                    ("SYNTHETIC (30 streams)", runs[runs.dataset == "synthetic"])):
        print(f"\n=== {name}: mean regret in pp (lower is better) ===")
        print(g.groupby("policy").regret.mean().sort_values().round(2).to_string())
show = "--no-show" not in sys.argv
plotting.main_results(runs, show=show)
plotting.difference(show=show)