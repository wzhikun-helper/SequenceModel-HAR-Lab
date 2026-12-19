"""Generate fifth-study figures from verified results and actual paired v1 data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'outputs/fifth_v1/analysis'
DEST=ROOT/'reports/fifth_v1/figures'
LABELS=['R','I','C','D','Gpost','Gpre','X']
FONT=Path('C:/Windows/Fonts/msyh.ttc')
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','font.size':10})


def save(fig,name):
    for suffix in ['pdf','svg','png']:
        f=DEST/(name+'.'+suffix)
        if f.exists():raise FileExistsError(f)
        fig.savefig(f,dpi=200,bbox_inches='tight')
    plt.close(fig)


def bars(summary,field,title,name,unit):
    z=summary.set_index('model').loc[LABELS];fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(LABELS,z[field],yerr=z[field+'_sd'],capsize=3,color='#257d8b');ax.set_ylabel(unit);ax.set_title(title+'（均值 ± 样本标准差，n=3）');ax.grid(axis='y',alpha=.25)
    save(fig,name)


def diagram(name,title,boxes,arrows):
    fig,ax=plt.subplots(figsize=(12,3.8));ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off');ax.set_title(title+'（教学示意）')
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor='#e6f3f3',edgecolor='#1e7180'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    for x,y,xx,yy in arrows:ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#314e60'))
    save(fig,name)


def main():
    checks=json.loads((A/'tables/checks.json').read_text(encoding='utf8'))
    if checks['status']!='ANALYSIS_PASS':raise ValueError('analysis gate')
    DEST.mkdir(parents=True,exist_ok=False)
    tab=A/'tables';summary=pd.read_csv(tab/'summary.csv');runs=pd.read_csv(tab/'runs.csv');history=pd.read_csv(tab/'history.csv');classes=pd.read_csv(tab/'classes.csv');conf=pd.read_csv(tab/'confusions.csv');events=pd.read_csv(tab/'events.csv');subjects=pd.read_csv(A/'subjects.csv')
    for field,name,title,unit in [('val_f1','val_f1','验证 Macro-F1','Macro-F1 (%)'),('test_f1','test_f1','测试 Macro-F1','Macro-F1 (%)'),('infer_ms','inference','测试前向总耗时','毫秒 / 2947 窗口')]:bars(summary,field,title,name,unit)
    fig,ax=plt.subplots(figsize=(8,4))
    for seed in [42,43,44]:
        z=runs[runs.seed==seed].set_index('model').loc[LABELS];ax.plot(LABELS,z.test_f1,marker='o',label='seed '+str(seed))
    ax.set(ylabel='测试 Macro-F1 (%)',title='各种子结果');ax.legend();ax.grid(alpha=.25);save(fig,'seeds')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for _,r in summary.iterrows():
        for ax,x in zip(axes,[r.params/1000,r.train_s]):ax.scatter(x,r.test_f1);ax.annotate(r.model,(x,r.test_f1),xytext=(3,3),textcoords='offset points')
    axes[0].set(xlabel='部署参数量（千）',ylabel='测试 Macro-F1 (%)');axes[1].set(xlabel='增量训练时间（秒）',ylabel='测试 Macro-F1 (%)');fig.suptitle('性能与成本（3 种子均值；D 训练成本不含两路原训练）');save(fig,'cost')
    fig,ax=plt.subplots(figsize=(8,4));g=runs[runs.model.isin(['Gpost','Gpre'])]
    for s in [42,43,44]:
        z=g[g.seed==s].set_index('model').loc[['Gpost','Gpre']];ax.plot(['Gpost','Gpre'],z.test_f1,marker='o',label='seed '+str(s))
    ax.set(ylabel='测试 Macro-F1 (%)',title='门控位置配对比较');ax.legend();save(fig,'gating')
    fig,ax=plt.subplots(figsize=(9,4))
    for k in ['R','I','C','Gpost','Gpre','X']:
        z=history[(history.model==k)&(history.seed==42)];ax.plot(z.epoch,z.train_loss,label=k)
    ax.set(xlabel='epoch',ylabel='训练交叉熵',title='Seed 42 训练损失');ax.legend(ncol=3);save(fig,'loss')
    fig,ax=plt.subplots(figsize=(10,4));c=classes.groupby(['model','label']).f1.mean().unstack();labels=['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING']
    for k in LABELS:ax.plot(range(6),c.loc[k,labels],marker='o',label=k)
    ax.set_xticks(range(6),labels,rotation=25,ha='right');ax.set(ylabel='测试类别 F1 (%)',title='六类活动 F1，三种子均值');ax.legend(ncol=4);save(fig,'class_f1')
    fig,axs=plt.subplots(2,4,figsize=(12,6));
    for ax,k in zip(axs.flat,LABELS):
        z=conf[(conf.model==k)&(conf.seed==42)].sort_values('true');a=z[['pred%d'%i for i in range(6)]].to_numpy();im=ax.imshow(a,cmap='Blues');ax.set_title(k+' seed42');ax.set_xlabel('预测类别');ax.set_ylabel('真实类别');ax.set_xticks(range(6));ax.set_yticks(range(6))
        for i in range(6):
            for j in range(6):ax.text(j,i,str(a[i,j]),ha='center',va='center',fontsize=6,color='white' if a[i,j]>a.max()/2 else 'black')
    axs.flat[-1].axis('off');fig.colorbar(im,ax=list(axs.flat),shrink=.7,label='窗口数');save(fig,'confusion')
    fig,ax=plt.subplots(figsize=(10,4));z=subjects.groupby(['model','subject']).accuracy.mean().unstack()
    for k in LABELS:ax.plot(z.columns,z.loc[k],marker='o',label=k)
    ax.set(xlabel='受试者 ID',ylabel='测试准确率 (%)',title='逐受试者准确率（三种子均值）');ax.legend(ncol=4);save(fig,'subjects')
    fig,ax=plt.subplots(figsize=(10,4));z=events[(events.seed==42)&events.event.isin(['R+F-','I+F-','R-I-F+'])];
    for k in ['C','D','Gpost','Gpre','X']:
        v=z[z.model==k].set_index('event');ax.plot(['R+F-','I+F-','R-I-F+'],v.loc[['R+F-','I+F-','R-I-F+'],'count'],marker='o',label=k)
    ax.set(ylabel='窗口数',title='融合纠错与引入错误，seed 42');ax.legend(ncol=5);save(fig,'cases_count')
    examples=json.loads((A/'examples.json').read_text(encoding='utf8'));trace=json.loads((A/'trace.json').read_text(encoding='utf8'))
    indices=[('固定样本',trace['index'],trace['seed'])]+[(key,v['index'],v['seed']) for key,v in list(examples.items())[:3]]
    with np.load(ROOT/'data/processed/day01_data_20261026_run02_stft_v1/test_raw_stft.npz',allow_pickle=False) as z:
        fig,axs=plt.subplots(len(indices),2,figsize=(10,2.6*len(indices)),squeeze=False)
        for row,(name,i,s) in enumerate(indices):
            axs[row,0].plot(np.arange(128)/50,z['raw'][i,:,2]);axs[row,0].set(xlabel='时间 (s)',ylabel='标准化幅值',title=f'{name} {z["sample_id"][i]} · body_acc_z')
            im=axs[row,1].imshow(z['stft'][i,2],origin='lower',aspect='auto',extent=[0,2.56,0,25],cmap='magma');axs[row,1].set(xlabel='时间 (s)',ylabel='频率 (Hz)',title=f'Log Magnitude · seed {s}');fig.colorbar(im,ax=axs[row,1],label='ln 幅值')
        fig.tight_layout();save(fig,'real_examples')
    diagram('encoders','公共编码器',[(.2,2.4,2,0.7,'Raw [B,128,9]'),(3,2.4,2,0.7,'Conv1d ×3\n池化 ×2'),(6,2.4,2,0.7,'[B,128,32]'),(9,2.4,2,0.7,'GAP [B,128]'),(.2,.5,2,.7,'STFT [B,9,17,17]'),(3,.5,2,.7,'Conv2d ×3\n池化 ×2'),(6,.5,2,.7,'[B,128,4,4]'),(9,.5,2,.7,'GAP [B,128]')],[(2.3,2.75,2.9,2.75),(5.1,2.75,5.9,2.75),(8.1,2.75,8.9,2.75),(2.3,.85,2.9,.85),(5.1,.85,5.9,.85),(8.1,.85,8.9,.85)])
    diagram('fusion','融合位置',[(.2,2.4,2,.7,'Raw 特征 128'),(.2,.5,2,.7,'STFT 特征 128'),(3.2,1.5,2.3,.7,'C 拼接 256'),(6.5,1.5,2,.7,'线性头 → 6'),(9.4,1.5,2,.7,'Logits'),(3.2,3.2,2.3,.5,'D：两路独立头'),(6.5,3.2,2,.5,'Softmax 平均')],[(2.3,2.75,3.1,2),(2.3,.85,3.1,1.8),(5.6,1.85,6.4,1.85),(8.6,1.85,9.3,1.85),(5.6,3.45,6.4,3.45)])
    diagram('attention','单向 Cross-Attention',[(.2,2.2,2,.7,'Raw Q\n[B,32,128]'),(.2,.7,2,.7,'STFT K/V\n[B,16,128]'),(3.5,1.5,3,.8,'四头注意力\n[B,4,32,16]'),(7.4,1.5,2,.8,'残差 + LayerNorm\n[B,32,128]'),(10,1.5,1.6,.8,'池化 + 拼接\n→ 6')],[(2.3,2.55,3.4,2),(2.3,1.05,3.4,1.8),(6.6,1.9,7.3,1.9),(9.5,1.9,9.9,1.9)])
    print('FIGURES_PASS',len(list(DEST.glob('*.pdf'))),'triplets')

if __name__=='__main__':main()
