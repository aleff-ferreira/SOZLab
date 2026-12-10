"""Prepare the seeded example once. Optionally render its molecular plate from the saved trajectory."""
import argparse
from pathlib import Path

from engine.synthetic import make_demo_system


def render_plate(gro, xtc, destination):
    import MDAnalysis as mda
    import matplotlib
    import numpy as np
    from MDAnalysis.lib.distances import distance_array, minimize_vectors
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    matplotlib.use("Agg")
    u = mda.Universe(gro, xtc)
    u.trajectory[120]
    solute = u.select_atoms("resname LIG").positions
    center = solute.mean(axis=0)
    waters = u.select_atoms("name OW").positions
    nearest = distance_array(waters, solute, box=u.dimensions).min(axis=1)
    local = nearest <= 7
    positions = np.vstack([solute - center, minimize_vectors(waters[local] - center, u.dimensions)])
    classes = np.r_[np.full(len(solute), 2), (nearest[local] <= 3.5).astype(int)]
    fig, ax = plt.subplots(figsize=(7.5, 4.7), dpi=140)
    fig.patch.set_facecolor("#0b1724")
    ax.set_facecolor("#0b1724")
    ax.set_aspect("equal")
    ax.set(xlim=(-12.5, 12.5), ylim=(-8.5, 8.5))
    ax.axis("off")
    colors = ["#3f566b", "#38cdbb", "#dfab77"]
    for i in positions[:, 2].argsort():
        x, y, z = positions[i]
        kind = classes[i]
        radius = [0.14, 0.32, 0.54][kind]
        ax.add_patch(Circle((x, y), radius, color=colors[kind], lw=0))
        if kind:
            ax.add_patch(Circle((x - radius * .24, y + radius * .28), radius * .27,
                                color="#fff", alpha=.38, lw=0))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(destination, facecolor=fig.get_facecolor())
    plt.close(fig)
    u.trajectory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plate", type=Path)
    args = parser.parse_args()
    paths = make_demo_system().write(str(args.directory), "demo", "xtc")
    if args.plate:
        render_plate(*paths, args.plate)
