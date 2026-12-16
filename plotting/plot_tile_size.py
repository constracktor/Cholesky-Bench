# Tile sweep (fixed problem size): runtime over the number of tiles per dimension.
import argparse
import os

from plot_general import REPO_ROOT
from plot_sweep import plot_sweep

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", nargs="*", default=[REPO_ROOT, os.path.join(os.path.dirname(__file__), "data")])
parser.add_argument("--mode", choices=["median", "mean"], default="median")
parser.add_argument("--metric", choices=["flops", "runtime"], default="flops")
parser.add_argument("--ymax", type=float, default=None, help="upper limit of the GFLOP/s axis (default: next multiple of 500 above the highest value of all runtimes)")
args = parser.parse_args()
plot_sweep("tile", "tiles", args.data, args.mode, args.metric, args.ymax)
