"""Folders of the project. All of them lie below the repository unless TWINKLE_DATA or TWINKLE_RESULTS names another place.
data/raw      downloaded archives                         data/common   one .npz per recording, all receivers in one format
data/feat     windows: spectra, amplitudes, statistics    data/sim      synthetic windows for training
data/models   trained detectors                           data/scores   scores of every method, weights of the compared networks
results       numbers (.json), tables/ (LaTeX rows), figdata/ (values behind the figures), figures/ (PDF)"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.abspath(os.environ.get('TWINKLE_DATA') or os.path.join(ROOT, 'data')), '')
RESULTS = os.path.join(os.path.abspath(os.environ.get('TWINKLE_RESULTS') or os.path.join(ROOT, 'results')), '')
RAW, COMMON, FEAT, SIM, MODELS, SCORES = [os.path.join(DATA, d, '') for d in ('raw', 'common', 'feat', 'sim', 'models', 'scores')]
TABLES, FIGDATA, FIGURES = [os.path.join(RESULTS, d, '') for d in ('tables', 'figdata', 'figures')]
for d in (COMMON, FEAT, SIM, MODELS, SCORES, TABLES, FIGDATA, FIGURES): os.makedirs(d, exist_ok=True)
