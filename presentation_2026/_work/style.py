import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
BG, PANEL, LINE, INK, INK2, INK3 = '#0a0d12', '#0f131a', '#232a35', '#f1f4f8', '#a3adba', '#6d7785'
BLUE, ORANGE, AQUA = '#338ced', '#e76624', '#00a888'
plt.rcParams.update({'font.family': 'Apple SD Gothic Neo', 'axes.unicode_minus': False, 'figure.facecolor': BG, 'savefig.facecolor': BG,
    'axes.facecolor': PANEL, 'axes.edgecolor': LINE, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
from matplotlib.colors import LinearSegmentedColormap
SEQ = LinearSegmentedColormap.from_list('seq', ['#1b64be', '#338ced', '#84b9f3', '#e4f0fe'])
