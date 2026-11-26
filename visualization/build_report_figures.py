from pathlib import Path
import copy, re, json, zipfile, textwrap, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated'
FIG=OUT/'report_figures'
FIG.mkdir(parents=True,exist_ok=True)
S=ROOT/'visualization/inputs'
R=ROOT/'model/experiments/round3/runs/main/handoff'
P=['pre1900','1900s','1910s','1920_1939','1940_1959','1960plus']
L=['Before 1900','1900–1909','1910–1919','1920–1939','1940–1959','1960 and After']
SHORT=['Before\n1900','1900–\n1909','1910–\n1919','1920–\n1939','1940–\n1959','1960\nand After']
C=['#79619B','#3477A5','#289D97','#BD9139','#C36A52','#975A7F']
MC={'B0':'#9DA8B2','M1':'#245C7C','M2':'#188A87','M3':'#DA8540'}
INK='#213A4D'; GRID='#E0E6EB'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':GRID,'axes.labelcolor':INK,
 'text.color':INK,'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'none','savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.10)
 fig.savefig(FIG/(name+'.svg'),bbox_inches='tight',pad_inches=.10)
 plt.close(fig)
def grid(ax,axis='y'):
 ax.set_axisbelow(True);ax.grid(axis=axis,color=GRID,lw=.6)
def read(path):return pd.read_csv(path,encoding='utf-8-sig')
cl=read(S/'eda/provisional_period_counts.csv').set_index('provisional_period').loc[P]
dec=read(S/'eda/decade_counts.csv')
met=read(R/'model_comparison_test.csv').set_index('model_id').loc[list(MC)]
pc=read(R/'per_class_metrics.csv')
cm=read(R/'confusion_matrices_long.csv')
loc=read(R/'location_proxy_comparison.csv')
feat=read(R/'top_features.csv')
cases=read(S/'round3/cases/selected_cases.csv').set_index('case_id')
length=read(OUT/'visualization/Derived_Data/menu_length_plot_statistics.csv').set_index('period').loc[P]

# 1. Coverage panels use the same historical-period colors.
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.3,3.6),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
def period_for_year(y):return 0 if y<1900 else 1 if y<1910 else 2 if y<1920 else 3 if y<1940 else 4 if y<1960 else 5
ax.bar(range(len(dec)),dec.eligible_menus,color=[C[period_for_year(y)] for y in dec.decade])
ax.set_xticks(range(len(dec)),[f'{y}s' for y in dec.decade],rotation=65,ha='right',fontsize=8)
ax.set_ylabel('Eligible menus');ax.set_title('(a) Coverage by decade',loc='left',weight='bold');grid(ax)
for i in [5,6]:ax.text(i,dec.iloc[i].eligible_menus+180,f'{dec.iloc[i].eligible_menus:,}',ha='center',fontsize=9)
ax.set_ylim(0,8300)
bars=bx.barh(range(6),cl.menus,color=C,height=.65)
bx.set_yticks(range(6),L,fontsize=9);bx.invert_yaxis();bx.set_xlim(0,9300)
bx.bar_label(bars,labels=[f'{n:,} ({n/16940:.1%})' for n in cl.menus],padding=4,fontsize=8)
bx.set_xlabel('Eligible menus');bx.set_title('(b) Six-period class balance',loc='left',weight='bold');grid(bx,'x')
save(fig,'Figure_01_Coverage')

# 2. Explicit min/max whiskers, preserving the source report's definition.
fig,ax=plt.subplots(figsize=(8.8,3.5),layout='constrained')
stats=[{'label':L[i],'med':v['median'],'q1':v['q1'],'q3':v['q3'],'whislo':v['minimum'],'whishi':v['maximum'],'fliers':[]} for i,(_,v) in enumerate(length.iterrows())]
b= ax.bxp(stats,orientation='horizontal',patch_artist=True,showfliers=False,widths=.55,
          medianprops={'color':INK,'linewidth':1.7})
for box,col in zip(b['boxes'],C):box.set(facecolor=col,alpha=.4)
ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(.8,1900)
ax.set_xticks([1,3,10,30,100,300,1000],[1,3,10,30,100,300,1000]);ax.set_xlabel('Distinct normalized dish names per menu (log scale)');grid(ax,'x')
for i,(_,r) in enumerate(length.iterrows(),1):ax.text(1250,i,f'{r["median"]:g}',ha='center',va='center',weight='bold',color=C[i-1])
ax.text(1250,.35,'Median',ha='center',fontsize=9)
save(fig,'Figure_02_Length')

# 3. Separate data construction, model selection and the held-out test path.
fig,ax=plt.subplots(figsize=(9.3,5.3));fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.02)
ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
def box(x,y,w,h,title,body,color=INK):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.05',facecolor='white',edgecolor=color,lw=1.2))
 ax.text(x+w/2,y+h-.18,title,ha='center',va='top',fontsize=11,weight='bold',color=color)
 ax.text(x+w/2,y+h-.46,body,ha='center',va='top',fontsize=9.5,linespacing=1.4)
def arrow(a,b,label=None):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,color='#687C8B',lw=1.2))
 if label: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.08,label,ha='center',fontsize=8)
box(.15,4.78,9.7,.98,'(a) Build one sample per menu','Join Menu + MenuPage + MenuItem + Dish → normalize dish names → aggregate by menu_id\n16,940 eligible menus · 15,836 identified duplicate groups')
box(.15,3.45,9.7,.88,'(b) Fixed group-aware partition','Train: 10,162     |     Validation: 3,389     |     Legacy test: 3,389')
arrow((5,4.72),(5,4.39))
box(.15,1.83,3.05,1.13,'(c) Training CV','Train only: 10,162 menus\n3 grouped folds; C ∈ {0.3, 1, 3}\nVocabulary + IDF fitted per fold')
box(3.63,1.83,3.05,1.13,'(d) Validation selection','Evaluate selected configurations\non 3,389 validation menus\nMacro-F1 preselects M2',MC['M2'])
box(7.10,1.83,2.75,1.13,'Legacy test set','3,389 menus\nNot used by the stated\nRound 3 selection rule','#8B6740')
arrow((1.65,3.39),(1.65,3.02));arrow((5.15,3.39),(5.15,3.02));arrow((8.5,3.39),(8.5,3.02));arrow((3.26,2.4),(3.57,2.4))
box(.15,.25,6.53,1.05,'(e) Final refit','Refit B0 / M1 / M2 / M3 on train + validation (13,551 menus)\nM2 remains the validation-preselected system',MC['M2'])
box(7.10,.25,2.75,1.05,'(f) Saved evaluation','Same 3,389 legacy-test menus\nExploratory comparison','#8B6740')
arrow((5.15,1.77),(5.15,1.36));arrow((8.5,1.77),(8.5,1.36));arrow((6.74,.77),(7.04,.77))
ax.text(5,-.01,'The legacy test had already been inspected in Round 1; it is not a fresh confirmatory test.',ha='center',fontsize=9,color='#805A36')
save(fig,'Figure_03_Protocol')

# 4. Full metric range and shared scales; no invented uncertainty intervals.
fig,axs=plt.subplots(1,3,figsize=(9.3,3.3),sharey=True,layout='constrained')
for ax,metric,title in zip(axs,['accuracy','macro_f1','balanced_accuracy'],['Accuracy','Macro-F1','Balanced accuracy']):
 bars=ax.bar(range(4),met[metric],color=list(MC.values()),width=.64)
 ax.bar_label(bars,labels=[f'{v*100:.2f}' for v in met[metric]],fontsize=9,padding=5)
 ax.set_xticks(range(4),list(MC));ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_title(title,weight='bold');grid(ax)
 ax.get_xticklabels()[2].set_weight('bold');ax.get_xticklabels()[2].set_color(MC['M2'])
axs[0].set_ylabel('Score (%)')
save(fig,'Figure_04_Results')

# 5. Readable per-class matrix instead of nearly overlapping lines.
mat=pc[pc.model_id.isin(['M1','M2','M3'])].pivot(index='model_id',columns='period',values='f1').loc[['M1','M2','M3'],P]
support=pc[pc.model_id.eq('M1')].set_index('period').loc[P,'support']
fig,ax=plt.subplots(figsize=(9.3,2.8),layout='constrained')
im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
ax.set_xticks(range(6),[f'{L[i]}\nn={support.iloc[i]:,}' for i in range(6)],fontsize=8.5)
ax.set_yticks(range(3),['M1','M2 (preselected)','M3'])
for i in range(3):
 for j in range(6):ax.text(j,i,f'{mat.iloc[i,j]*100:.2f}%',ha='center',va='center',fontsize=11,color='white' if mat.iloc[i,j]>.6 else INK,weight='bold')
cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.025);cb.ax.yaxis.set_major_formatter(PercentFormatter(1));cb.set_label('F1')
save(fig,'Figure_05_Class_F1')

# 6. Two comparable matrices with one color scale and highlighted boundary cells.
fig,axs=plt.subplots(1,2,figsize=(9.3,4.3));fig.subplots_adjust(left=.10,right=.91,top=.89,bottom=.22,wspace=.37)
for ax,m in zip(axs,['M1','M2']):
 d=cm[cm.model_id.eq(m)].pivot(index='true_period',columns='predicted_period',values='count').loc[P,P]
 rates=d.div(d.sum(axis=1),axis=0)
 im=ax.imshow(rates,vmin=0,vmax=1,cmap='Blues',aspect='equal')
 ax.set_title(m+' · '+('word SVM' if m=='M1' else 'validation choice'),color=MC[m],weight='bold')
 ax.set_xticks(range(6),SHORT,fontsize=8.4);ax.set_yticks(range(6),L,fontsize=8.4)
 ax.set_xlabel('Predicted period');ax.set_ylabel('Actual period')
 for i in range(6):
  for j in range(6):ax.text(j,i,str(d.iloc[i,j]),ha='center',va='center',fontsize=10,color='white' if rates.iloc[i,j]>.5 else INK)
 for i,j in [(0,1),(1,0)]:ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='#DB8B31',lw=2))
cb=fig.colorbar(im,cax=fig.add_axes([.94,.28,.015,.54]));cb.ax.yaxis.set_major_formatter(PercentFormatter(1));cb.set_label('Share within actual class',fontsize=9)
fig.text(.50,.045,'Highlighted cells: Before 1900 ↔ 1900–1909. Numbers are saved counts; color is row-normalized.',ha='center',fontsize=9)
save(fig,'Figure_06_Confusions')

# 7. Fixed coefficient scale in all panels.
f=feat[feat.model_id.eq('M1') & feat['rank'].le(5)]
fig,axs=plt.subplots(2,3,figsize=(9.3,4.6),layout='constrained')
for i,(ax,p) in enumerate(zip(axs.flat,P)):
 sub=f[f.period.eq(p)].sort_values('rank');b=ax.barh(range(5),sub.coefficient,color=C[i],height=.64)
 ax.set_yticks(range(5),sub.feature,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,2.65);ax.set_xticks([0,1,2]);grid(ax,'x')
 ax.bar_label(b,labels=[f'{v:.2f}' for v in sub.coefficient],fontsize=8,padding=3)
 ax.set_title(L[i],color=C[i],weight='bold',loc='left');ax.set_xlabel('Positive coefficient',fontsize=9)
save(fig,'Figure_07_Words')

# 8. Unknown names separated from the six-class comparison.
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.3,3.8),gridspec_kw={'width_ratios':[3.4,1]},layout='constrained')
for i,m in enumerate(['M1','M2','M3']):
 sub=loc[loc.model_id.eq(m)].set_index('subset')
 vals=sub.loc[['seen_normalized_location','unseen_normalized_location'],'accuracy']
 b=ax.bar(np.arange(2)+(i-1)*.23,vals,.21,color=MC[m],label=m)
 ax.bar_label(b,labels=[f'{v*100:.2f}' for v in vals],fontsize=9,padding=4)
ax.set_ylim(0,1.12);ax.set_yticks([0,.2,.4,.6,.8,1]);ax.yaxis.set_major_formatter(PercentFormatter(1));grid(ax)
ax.set_xticks(range(2),['Seen names\nn = 2,324','Unseen names\nn = 1,023'])
ax.set_ylabel('Accuracy');ax.set_title('(a) Known names · six true classes',loc='left',weight='bold')
ax.legend(ncols=3,frameon=False,loc='upper center');ax.text(.5,-.24,'M1 gap: 19.24 percentage points',transform=ax.transAxes,ha='center',fontsize=10,weight='bold')
bx.axis('off');bx.text(.0,.98,'(b) Unknown names',weight='bold',fontsize=11,va='top')
bx.text(.0,.83,'n = 42\nFour true classes',fontsize=11,linespacing=1.6,va='top')
bx.text(.0,.55,'Saved accuracy\nM1  76.19%\nM2  76.19%\nM3  76.19%',fontsize=11,linespacing=1.6,va='top')
bx.text(.0,.17,'Six-class Macro-F1\nand balanced accuracy\nare not supplied.',fontsize=9,va='top',color='#596A78')
save(fig,'Figure_08_Locations')

# 9. Four analytical case panels, with both directions of disagreement.
fig,axs=plt.subplots(2,2,figsize=(9.3,6.0));fig.subplots_adjust(left=.025,right=.985,top=.99,bottom=.025,hspace=.17,wspace=.13)
panels=[
 ('(a) Shared correct prediction', 'C01 · Menu 21039 · 1898', 'Actual: Before 1900',
  ['M1 / M2 / M3 → Before 1900 (correct)'],['bisque de crevettes','filet de boeuf sauce madere','sorbet au kirsch'],
  'A correctly classified early menu with French-language text.',0),
 ('(b) Adjacent-period error','C03 · Menu 12492 · 1900','Actual: 1900–1909',
  ['M1 / M2 / M3 → Before 1900 (incorrect)','B0 → 1900–1909 (correct)'],['blue point oysters','roast quail','salad flanders'],
  'The calendar boundary changes the label; the text is assigned to the neighboring period.',1),
 ('(c) Opposite representation effects','C04 · Menu 12555 · 1900','Actual: 1900–1909',
  ['M1 / M2 → Before 1900; M3 → 1900–1909'],['bouchees a la cardinal','sapho punch'],
  'C05 · Menu 14343 · 1901 (actual: 1900–1909)\nM1 / M2 correct; M3 → Before 1900.\nInput excerpt: consomme printaniere',1),
 ('(d) Feature-coverage failure','C06 · Menu 30750 · 1935','Actual: 1920–1939',
  ['M1 / M2 / M3 → 1960 and After (incorrect)'],['μαγειριτσα κονιτσησ','σαλατα δρυινουποεεωσ','τυροσ δωδωνησ'],
  'The saved case audit reports all-zero TF-IDF vectors for M1, M2 and M3.',3)]
for ax,(title,ident,actual,pred,examples,note,color_i) in zip(axs.flat,panels):
 ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
 ax.axhline(.99,color=C[color_i],lw=2)
 ax.text(0,.94,title,weight='bold',fontsize=11,va='top')
 ax.text(0,.82,ident,weight='bold',fontsize=10,va='top')
 ax.text(0,.73,actual,fontsize=10,color=C[color_i],va='top')
 ax.text(0,.62,'\n'.join(pred),fontsize=10,va='top',linespacing=1.5)
 ax.text(0,.43,'MODEL-INPUT EXCERPTS',fontsize=9,color='#617583',va='top')
 ax.text(0,.35,'\n'.join(examples),fontsize=10,va='top',linespacing=1.35)
 if title.startswith('(c)'):
  ax.text(0,.15,note,fontsize=9.5,va='top',linespacing=1.35)
 else:ax.text(0,.105,textwrap.fill(note,55),fontsize=9.5,va='top')
save(fig,'Figure_09_Cases')

# Appendix figures are redrawn from numbers; the original Word file is not an input.
derived = OUT / 'visualization/Derived_Data'
trends = read(derived/'vocabulary_prevalence.csv')
words = trends.keyword.drop_duplicates().tolist()
rates = trends.pivot(index='keyword', columns='period', values='prevalence').loc[words, P]
freq = read(derived/'top20_dishes.csv').head(10)
fig,(ax,bx) = plt.subplots(2,1,figsize=(8.5,7.6),layout='constrained')
ax.imshow(rates, cmap='BuGn', vmin=0, vmax=1, aspect='auto')
ax.set_xticks(range(6),L,fontsize=8); ax.set_yticks(range(len(words)), words)
for i in range(len(words)):
 for j in range(6):
  v=rates.iloc[i,j];ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.57 else INK)
ax.set_title('Share of menus containing each keyword')
b=bx.barh(freq.normalized_dish_name,freq.menu_count,color=MC['M2']);bx.invert_yaxis()
bx.bar_label(b,padding=3);bx.set_xlim(0,9000);bx.set_xlabel('Menus containing the exact dish name')
save(fig,'Figure_A1_Vocabulary')
cv=read(R/'cv_summary.csv')
fig,ax=plt.subplots(figsize=(7.5,3.5),layout='constrained')
choices=json.loads((R.parent/'selection/selected_configurations.json').read_text())['chosen_C']
for mid,group in cv.groupby('model_id'):
 if mid not in choices:continue
 group=group.sort_values('C')
 ax.errorbar(group.C,group.mean_macro_f1,yerr=group.sd_macro_f1,marker='o',label=mid,color=MC[mid],capsize=3)
 pt=group[group.C.eq(choices[mid])].iloc[0]
 ax.scatter([pt.C],[pt.mean_macro_f1],s=110,facecolors='none',edgecolors=MC[mid])
ax.set_xscale('log');ax.set_xticks([.3,1,3],['0.3','1','3']);ax.set_xlabel('Regularization C')
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Training CV Macro-F1')
ax.legend();grid(ax);save(fig,'Figure_A2_CV')
p=read(R/'paired_error_counts.csv').query("model_a=='M1' and model_b=='M3'").iloc[0]
fig,ax=plt.subplots(figsize=(7.5,3.3),layout='constrained')
b=ax.barh(['Both correct','Only M1 correct','Only M3 correct','Both wrong'],
          [p.both_correct,p.only_a_correct,p.only_b_correct,p.both_wrong],color=['#218883',MC['M1'],MC['M3'],'#8899A6'])
ax.invert_yaxis();ax.bar_label(b,padding=4);ax.set_xlim(0,3000);ax.set_xlabel('Legacy-test menus')
save(fig,'Figure_A3_Paired_Errors')

