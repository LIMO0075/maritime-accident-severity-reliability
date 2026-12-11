import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B,O,A='#2a78d6','#eb6834','#1baf7a';INK='#0b0b0b';MUT='#52514e'
plt.rcParams['font.family']='DejaVu Sans'
# Drawn at double-column width (190 mm = 7.48 in); all text is 7.5 pt at final size.
fig,ax=plt.subplots(figsize=(7.48,3.3));fig.subplots_adjust(0,0,1,1);ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,4.2)
def box(x,y,w,h,t,c,fs=7.5,ha='center'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',fc='white',ec=c,lw=1.2));ax.text(x+w/2 if ha=='center' else x+.22,y+h/2,t,ha=ha,va='center',fontsize=fs,color=INK,linespacing=1.25)
def arr(x1,y1,x2,y2):ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',color=MUT,lw=1.1))
for i,(t,c) in enumerate([('Canada TSB\n13,829 occurrences\n2014–2026',B),('UK MAIB\n7,638 commercial\n2020–2026',A),('Published-study\ndataset (223 cases)\n2015–2020',O)]):box(.05,2.95-i*1.3,2.15,1.0,t,c)
box(2.6,1.0,2.85,2.2,'Information ladder\n\n1  Facts at initial report\n2  + Accident type\n3  + Damage and\n     investigation findings\n4  + Deaths, injuries\n     and pollution',INK,ha='left')
box(5.85,2.3,2.3,1.25,'Models\nlogistic regression,\ngradient boosting;\ntime-based test',INK)
box(5.85,.65,2.3,1.25,'Oversampling order:\nleaky vs inside folds;\nsmall-test-set spread',INK)
box(8.6,2.95,2.35,1.0,'Ranking and precision\nAUROC, AUPRC,\ntop-10% capture',B)
box(8.6,1.6,2.35,1.05,'Calibration,\nconformal sets,\ndecision curves',A)
box(8.6,.2,2.35,1.1,'Transfer and sensitivity:\nCanada↔UK,\nlonger window',O)
for y in (3.45,2.15,.85):arr(2.2,y,2.6,2.1)
arr(5.45,2.1,5.85,2.9);arr(5.45,2.1,5.85,1.3)
ax.annotate('',(8.55,2.1),(8.2,2.1),arrowprops=dict(arrowstyle='->',color=MUT,lw=1.3))
import os;fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),'figures','fig1_design.png'),dpi=300)
