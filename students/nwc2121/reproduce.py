# Reproduce every result in the README and the paper with one command.
#
#   python reproduce.py          # full run: ~22 h of CPU for step 1 (about 2.5-3 h on 8 cores)
#                                #           + ~16 h of compute for step 4 (a few hours on a GPU)
#   python reproduce.py --quick  # short version of every experiment, ~5-10 min, to check that it all runs
#
# Results go to 01_reproduce/results*/ and 04_eval/results*/, figures to images/.
# Runs that already exist are skipped, so the script can be stopped and restarted.
# The step 4 runs are included in the repository: delete 04_eval/results/stationary and
# 04_eval/results/drift first if you want to train them again from scratch.

import os
import subprocess
import sys

QUICK = [
    ["-m", "pytest", "-q", "01_reproduce", "03_nb_cnn_extension"],
    ["01_reproduce/run.py", "--quick"],
    ["01_reproduce/plots.py", "--quick"],
    ["04_eval/run.py", "--quick"],
    ["04_eval/plots.py", "--quick"],
]

FULL = [
    ["-m", "pytest", "-q", "01_reproduce", "03_nb_cnn_extension"],  # sanity checks, ~1 min
    # step 1: reproduce NeuralBandit on Forest Cover (CPU)
    ["01_reproduce/tune_baselines.py"],  # ~5 min: settings for Banditron / LinUCB / CTS
    ["01_reproduce/run.py"],             # 10 methods x 2 settings x 10 seeds, 2.5M rounds each
    ["01_reproduce/plots.py"],           # results/summary.md + figures
    ["01_reproduce/nb1_collapse.py"],    # ~30 s: NB1 collapse analysis + figure
    # steps 3-4: NB CNN on Fashion-MNIST (uses CUDA or Apple MPS if available)
    ["04_eval/tune.py"],             # ~5 min, output saved to 04_eval/tune_output.txt
    ["04_eval/run.py"],              # 55 runs of 50k rounds
    ["04_eval/plots.py"],            # results/summary.md + figures + the paper's tables 2-5
]

if __name__ == "__main__":
    quick = "--quick" in sys.argv[1:]
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # every script expects to be run from this folder
    for args in QUICK if quick else FULL:
        cmd = [sys.executable] + args  # same Python (and environment) that runs this script
        print("\n>>> python " + " ".join(args), flush=True)
        if args == ["04_eval/tune.py"]:
            # tune.py prints its table only at the end: show it and also save it
            print("(takes ~5 min, output also saved to 04_eval/tune_output.txt)", flush=True)
            out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True).stdout
            print(out, end="")
            with open("04_eval/tune_output.txt", "w") as f:
                f.write(out)
        else:
            subprocess.run(cmd, check=True)
    results = "results_quick" if quick else "results"
    print(f"\ndone: see 01_reproduce/{results}/summary.md and 04_eval/{results}/summary.md")
