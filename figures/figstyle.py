"""One look for every figure: Inter, classical ink colours, light surfaces. Sizes are for a 7.16 in wide IEEE page figure with 10 pt body text."""
import os, sys, matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
W = 7.16
NAVY, BRICK, OCHRE, TEAL, PLUM, SLATE, INK = '#1F3B63', '#B23A2E', '#CC9226', '#2E7D78', '#6E4A7E', '#7C8896', '#22262B'
GREY, DTEAL, DOCHRE = '#4F5A66', '#1F625E', '#7A560E'                       # darker inks for text
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, os.pardir, 'twinkle'))
from paths import FIGDATA as DATA, FIGURES as OUT, SCORES, RESULTS
# one colour, dash pattern and marker per receiver
RC = dict(wall='#1F3B63', do3='#4F7CB0', rip='#2E7D78', bed='#5E9C8C', rpi='#C08A1E', intel='#94602F', i5300='#B23A2E', asus='#6E4A7E')
RL = dict(wall='-', do3=(0, (4.5, 1.3)), rip=(0, (1.1, .9)), bed=(0, (5, 1.2, 1.1, 1.2)), rpi='-', intel=(0, (4.5, 1.3)), i5300='-', asus=(0, (1.1, .9)))
RM = dict(wall='', do3='', rip='', bed='', rpi='o', intel='s', i5300='^', asus='D')
SAND, SKY, ROSE, MINT, LILAC, MIST = '#FBF3E1', '#E9F0F8', '#FAE9E6', '#E6F2F0', '#F1EAF4', '#F3F5F7'
PAPER = LinearSegmentedColormap.from_list('paper', ['#FFFFFF', '#FBF1DC', '#F3D49A', '#E3A24A', '#C9632F', '#A02C2B', '#5E1A33'])       # light = noise floor
INKWASH = LinearSegmentedColormap.from_list('inkwash', ['#1F3B63', '#5C83B4', '#BFD3E8', '#FAFAF7', '#F2C9AE', '#CF7350', '#9C2B26'])    # signed
COOL = LinearSegmentedColormap.from_list('cool', ['#FFFFFF', '#E3ECF5', '#AFC7E0', '#6F97C2', '#3B659A', '#1F3B63'])


def setup():
    import glob, matplotlib.font_manager as fm
    for p in glob.glob(os.path.join(HERE, 'fonts', '*.ttf')): fm.fontManager.addfont(p)
    mpl.rcParams.update({'font.family': 'InterTT', 'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .7, 'axes.edgecolor': '#3A424C',
        'xtick.major.width': .7, 'ytick.major.width': .7, 'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': '#3A424C', 'ytick.color': '#3A424C',
        'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'InterTT', 'mathtext.it': 'InterTT:italic', 'mathtext.bf': 'InterTT:bold', 'mathtext.cal': 'InterTT:italic', 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 450, 'figure.dpi': 150, 'axes.unicode_minus': True, 'hatch.linewidth': .5})


def tint(c, a): r = np.array(to_rgb(c)); return tuple(1 - a * (1 - r))


def letter(fig, x, y, s, t=None, size=10):
    fig.text(x, y, s, fontsize=size, fontweight='bold', ha='left', va='baseline', color=INK)
    if t: fig.text(x + .017, y, t, fontsize=9, ha='left', va='baseline', color=INK, fontweight='medium')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), metadata={'CreationDate': None})
    w, h = fig.get_size_inches(); print(name, '%.2f x %.2f in, ratio %.2f' % (w, h, w / h))
