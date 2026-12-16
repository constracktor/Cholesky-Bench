# Size sweep (fixed tile count): runtime over the problem size.
import argparse
import os

from plot_general import REPO_ROOT
from plot_sweep import plot_sweep

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", nargs="*", default=[REPO_ROOT, os.path.join(os.path.dirname(__file__), "data")])
parser.add_argument("--mode", choices=["median", "mean"], default="median")
parser.add_argument("--metric", choices=["flops", "runtime"], default="flops")
parser.add_argument("--ymax", type=float, default=None, help="unused: the size plots have a log axis (accepted so that run.sh can pass the same options to both scripts)")
args = parser.parse_args()
plot_sweep("size", "size", args.data, args.mode, args.metric, args.ymax)
