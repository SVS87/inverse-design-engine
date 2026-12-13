"""Render the realized masks and nominal faces in physical coordinates."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .pilot import HERE, SPLITTERS, geometry


def main():
    fig, axes = plt.subplots(2, 2, figsize=(8,5), sharex=True, sharey=True)
    for row, n in enumerate((16,32)):
        for col, design in enumerate(("split29","split30")):
            ax = axes[row,col]
            case, _, _, k = geometry(design,n)
            mask = case.solid[3*n:, :3*n][:, ::-1]
            ax.imshow(mask, origin="lower", extent=(0,3,0,1), interpolation="nearest",
                      cmap=ListedColormap(["#edf6fa","#34566a"]), vmin=0,vmax=1)
            for edge in np.arange(.75,1.126,1/n):
                ax.axvline(edge,color="gray",linewidth=.4)
            for edge in np.arange(0,.376,1/n):
                ax.axhline(edge,color="gray",linewidth=.4)
            h, length = SPLITTERS[design]
            ax.plot([0,length,length],[h,h,0],color="#cc4e11",ls="--",lw=2.2)
            ax.set(xlim=(.75,1.0625), ylim=(0,.375), xticks=[.75,.875,1.],
                   yticks=[0,.125,.25,.375], aspect="equal")
            ax.set_title(f"N = {n}   |   realized length {k}/{n} W",fontsize=10)
            if row == 0:
                ax.text(.5,1.25,f"Intended length: {design[-2:]}/32 W",
                        transform=ax.transAxes, ha="center", weight="bold")
    fig.supylabel("Height above branch floor / W",x=.08,fontsize=10)
    fig.supxlabel("Distance into left arm from junction / W",y=.10,fontsize=10)
    fig.legend(handles=[Patch(color="#34566a",label="Solid cells"),
                        Line2D([],[],color="#cc4e11",ls="--",label="Intended ledge face")],
               loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.17,right=.92,top=.85,bottom=.21,hspace=.45,wspace=.30)
    fig.savefig(HERE/"ledge_alias.png",dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
