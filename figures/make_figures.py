"""Draws the seven figures of the paper at a width of 7.16 in as PDF in results/figures/. usage: python make_figures.py
Needs figdata_spectra.py and figdata_timeline.py of this folder and main_tables.py, limits.py and heldout_table.py of analysis/."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
for f in ('fig_method', 'fig_null', 'fig_gallery', 'fig_main', 'fig_timeline', 'fig_parts', 'fig_limits'): runpy.run_path(os.path.join(HERE, f + '.py'))
