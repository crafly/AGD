from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "figures_logic_style_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Times New Roman"
available = {f.name for f in font_manager.fontManager.ttflist}
if FONT not in available:
    raise RuntimeError(
        "Times New Roman was not found by Matplotlib. "
        "On Windows, confirm the font is installed, then restart Python/VS Code."
    )

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 11,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.fallback": None,
})

TITLE_SIZE = 22
STRATA_SIZE = 21
COLORBAR_SIZE = 13
SINGLE_COLUMN_WIDTH = 252.0
SINGLE_COLUMN_HEIGHT = 246.0
PANEL_SIZE = 64.0
PANEL_PITCH = 84.0
COLUMN_STRATA_SIZE = 10.0
COLUMN_CAPTION_SIZE = 7.5
COLUMN_COLORBAR_SIZE = 6.2
COLUMN_LINE_SCALE = .48

GRID_COLOR = "#D8D8D8"
BOUNDARY_COLOR = "#FF4D4F"
FRAME_COLOR = "#7B6698"
LABEL_COLOR = "#FF0000"

def load_grouped(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["dataset_id"], {"rows": []})["rows"].append(r)
    return out

continuous = load_grouped(DATA_DIR / "illustrative_continuous_final.csv")
nominal = load_grouped(DATA_DIR / "illustrative_nominal_final.csv")

def align_ab_for_visualization(continuous_data):
    """
    Adjust only the spatial arrangement used in the figure.

    Dataset (a):
        S1 and S2 have the same cell-by-cell pattern.

    Dataset (b):
        S2 keeps the same cell-by-cell pattern as S1,
        with a constant +5 location shift.

    The set of y values within each stratum is unchanged, so the
    SSH values and permutation-test conclusions are unchanged.
    """
    for did in ("a", "b"):
        rows = continuous_data[did]["rows"]
        lookup = {
            (int(r["row"]), int(r["col"])): r
            for r in rows
        }

        for rr in range(1, 9):
            for cc in range(1, 5):
                left = lookup[(rr, cc)]
                right = lookup[(rr, cc + 4)]

                if did == "a":
                    right["y"] = left["y"]
                else:
                    right["y"] = str(float(left["y"]) + 5.0)

align_ab_for_visualization(continuous)

def matrices(records, nominal=False):
    y = np.empty((8,8), dtype=object if nominal else float)
    s = np.empty((8,8), dtype=object)
    for r in records:
        rr, cc = int(r["row"])-1, int(r["col"])-1
        y[rr,cc] = r["y"] if nominal else float(r["y"])
        s[rr,cc] = r["stratum"]
    return y, s

def setup(ax):
    ax.set_xlim(0,8); ax.set_ylim(0,8); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def grid(ax,line_scale):
    for k in range(9):
        ax.plot([0,8],[k,k],color=GRID_COLOR,linewidth=.65*line_scale,zorder=3)
        ax.plot([k,k],[0,8],color=GRID_COLOR,linewidth=.65*line_scale,zorder=3)

def boundaries(ax,s,line_scale):
    for r in range(8):
        for c in range(8):
            x,y=c,7-r
            if c<7 and s[r,c]!=s[r,c+1]:
                ax.plot([x+1,x+1],[y,y+1],color=BOUNDARY_COLOR,linewidth=2.5*line_scale,zorder=7)
            if r<7 and s[r,c]!=s[r+1,c]:
                ax.plot([x,x+1],[y,y],color=BOUNDARY_COLOR,linewidth=2.5*line_scale,zorder=7)

def frame(ax,line_scale):
    ax.add_patch(Rectangle((0,0),8,8,fill=False,edgecolor=FRAME_COLOR,linewidth=2.0*line_scale,zorder=8))

def labels(ax,s,fontsize=STRATA_SIZE,stratum_styles=None):
    stratum_styles=stratum_styles or {}
    for st in sorted(set(s.flatten())):
        cells=np.argwhere(s==st)
        ctr=cells.mean(axis=0)
        idx=st[1:] if st.startswith("S") else st
        size,y_offset=stratum_styles.get(st,(fontsize,0.0))
        ax.text(
            ctr[1]+.5, 7.5-ctr[0]+y_offset, rf"$\mathbf{{S}}_{{\mathbf{{{idx}}}}}$",
            ha="center", va="center",
            fontsize=size,
            fontfamily=FONT,
            fontweight="bold",
            color=LABEL_COLOR,
            zorder=9
        )

def cbar(ax,im,fontsize=COLORBAR_SIZE):
    box=ax.get_position()
    cax=ax.figure.add_axes([
        box.x1 + .04*box.width, box.y0 + .08*box.height,
        .047*box.width, .84*box.height,
    ])
    cb=plt.colorbar(im,cax=cax)
    cb.set_ticks(np.linspace(0,1,6))
    cb.ax.tick_params(labelsize=fontsize,width=.5,length=2.0,pad=1.4)
    cb.outline.set_linewidth(.5)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(.2)

def draw_cont(ax,item,strata_size=STRATA_SIZE,colorbar_size=COLORBAR_SIZE,line_scale=1):
    y,s=matrices(item["rows"],False)
    lo,hi=float(y.min()),float(y.max())
    arr=np.full_like(y,.5,dtype=float) if abs(hi-lo)<1e-12 else (y-lo)/(hi-lo)
    im=ax.pcolormesh(arr[::-1],cmap="gray",vmin=0,vmax=1,zorder=1)
    grid(ax,line_scale); boundaries(ax,s,line_scale); frame(ax,line_scale); labels(ax,s,strata_size); setup(ax)
    cbar(ax,im,colorbar_size)

def draw_nom(ax,item,strata_size=STRATA_SIZE,line_scale=1,stratum_styles=None):
    y,s=matrices(item["rows"],True)
    levels={"A":.92,"B":.52,"C":.12}
    arr=np.vectorize(lambda z:levels[str(z)])(y).astype(float)
    ax.pcolormesh(arr[::-1],cmap="gray",vmin=0,vmax=1,zorder=1)
    grid(ax,line_scale); boundaries(ax,s,line_scale); frame(ax,line_scale)
    labels(ax,s,strata_size,stratum_styles); setup(ax)

for did in "abcde":
    fig=plt.figure(figsize=(3.6,3.82))
    ax=fig.add_axes([.07,.20,.80,.75])
    draw_cont(ax,continuous[did])
    fig.text(.5,.13,f"({did}) Dataset ({did})",ha="center",va="center",
             fontsize=TITLE_SIZE,fontfamily=FONT)
    for ext in ("eps","pdf","png"):
        kw={"format":ext,"bbox_inches":"tight","pad_inches":.035}
        if ext=="png": kw["dpi"]=300
        fig.savefig(OUT_DIR/f"fig_{did}.{ext}",**kw)
    plt.close(fig)

for did in "fgh":
    fig=plt.figure(figsize=(3.45,3.75))
    ax=fig.add_axes([.08,.20,.84,.75])
    draw_nom(ax,nominal[did])
    fig.text(.5,.13,f"({did}) Dataset ({did})",ha="center",va="center",
             fontsize=TITLE_SIZE,fontfamily=FONT)
    for ext in ("eps","pdf","png"):
        kw={"format":ext,"bbox_inches":"tight","pad_inches":.035}
        if ext=="png": kw["dpi"]=300
        fig.savefig(OUT_DIR/f"fig_{did}.{ext}",**kw)
    plt.close(fig)

fig=plt.figure(figsize=(SINGLE_COLUMN_WIDTH/72,SINGLE_COLUMN_HEIGHT/72))
for datasets,y,has_colorbar in (("abc",177,True),("de",95,True),("fgh",13,False)):
    tile_width=PANEL_SIZE+(16.0 if has_colorbar else 0.0)
    row_width=(len(datasets)-1)*PANEL_PITCH+tile_width
    left=(SINGLE_COLUMN_WIDTH-row_width)/2
    for i,did in enumerate(datasets):
        x=left+i*PANEL_PITCH
        ax=fig.add_axes([
            x/SINGLE_COLUMN_WIDTH, y/SINGLE_COLUMN_HEIGHT,
            PANEL_SIZE/SINGLE_COLUMN_WIDTH, PANEL_SIZE/SINGLE_COLUMN_HEIGHT,
        ])
        if has_colorbar:
            draw_cont(ax,continuous[did],COLUMN_STRATA_SIZE,COLUMN_COLORBAR_SIZE,COLUMN_LINE_SCALE)
        else:
            stratum_styles={"S1":(9.5,-.045)} if did=="g" else None
            draw_nom(ax,nominal[did],COLUMN_STRATA_SIZE,COLUMN_LINE_SCALE,stratum_styles)
        fig.text(
            (x+PANEL_SIZE/2)/SINGLE_COLUMN_WIDTH,(y-8.0)/SINGLE_COLUMN_HEIGHT,
            f"({did}) Dataset ({did})",ha="center",va="center",
            fontsize=COLUMN_CAPTION_SIZE,fontfamily=FONT,
        )

for ext in ("eps","pdf","png"):
    kw={"format":ext}
    if ext=="png": kw["dpi"]=600
    fig.savefig(OUT_DIR/f"illustrative_examples_8panel.{ext}",**kw)
plt.close(fig)

print("All text uses:", FONT)
print("Saved to:", OUT_DIR)
