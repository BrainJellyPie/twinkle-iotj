"""Alarms per hour in empty rooms, detected walks and delay when an alarm requires several consecutive windows above the threshold.
Writes results/alarm_rules.json and the tables alarms (Table IV) and sup_alarms (Table S15). usage: python alarm_rules.py"""
from common import *
Fz={d:np.load(FE+d+'.npz') for d in DS}; REC={d:(Fz[d]['rec'],Fz[d]['t0']) for d in DS}; M6=['wall','do3','rip','bed','i5300','asus']
def alarms(k,t,s=0):
    A={}; U_={}
    for d in M6:
        y,l=O[d]['y'],O[d]['link']; U=np.unique(l); use=np.ones(len(y),bool)
        if k=='ours': q=rule(O[d]['shuffled'],l); x=O[d]['score']
        else:
            z=np.load(files(d,k)[s]); x=z['score']
            if t=='theory': x=x-np.load(f'{RS}{d}__theory.npz')['threshold']; q={b:0. for b in U}
            elif t=='otsu': q={b:otsu(x[l==b].astype(float)) for b in U}
            elif t=='follow':
                E=unlabeled(k,'follow') if not CACHE else None; dl=BESTD[d]; x=CACHE[k,dl][d][0]; q={b:dl for b in U}
            elif t=='own':
                use,cal=second_half(y,l)
                if k=='ocsvm_cal': x=np.where(np.isfinite(x),x-z['threshold'],-1e9); q={b:0. for b in U}
                else: q={b:float(np.quantile(x[cal&(l==b)],.99)) if (cal&(l==b)).sum()>=8 else 1e9 for b in U}
            else: q={b:float(np.quantile(z['source_empty'],.99)) for b in U}
        A[d]=x>np.array([q[b] for b in l]); U_[d]=use
    return A,U_
def stretches(d,cls,use):
    y=O[d]['y']; rec,t0=REC[d]; l=O[d]['link']; out=[]; cur=[]
    for i in range(len(y)):
        g=y[i]==cls and use[i]
        if g and cur and rec[i]==rec[cur[-1]] and l[i]==l[cur[-1]] and abs(t0[i]-t0[cur[-1]]-4)<.1: cur.append(i)
        else:
            if cur: out.append(cur)
            cur=[i] if g else []
    if cur: out.append(cur)
    return out
def rules(A,U_,ns=(1,2,3,5)):
    r={}
    for n in ns:
        F,P,DL=[],[],[]
        for d in M6:
            fl,pl,dl={},{},[]
            for S in stretches(d,0,U_[d]):
                a=A[d][S]; c=np.array([i>=n-1 and a[i-n+1:i+1].all() for i in range(len(a))]); f=fl.setdefault(O[d]['link'][S[0]],[0,0]); f[0]+=np.sum(c&~np.r_[False,c[:-1]]); f[1]+=len(S)*4/3600
            for S in stretches(d,2,np.ones(len(A[d]),bool)):
                if len(S)<6: continue
                a=A[d][S]; c=np.flatnonzero([i>=n-1 and a[i-n+1:i+1].all() for i in range(len(a))]); pl.setdefault(O[d]['link'][S[0]],[]).append(len(c)>0); dl+=[(c[0]+1)*4] if len(c) else []
            F.append(np.mean([x[0]/x[1] for x in fl.values()])); P.append(np.mean([np.mean(x) for x in pl.values()])); DL.append(np.median(dl) if dl else np.nan)
        r[n]=(float(np.mean(F)),100*float(np.mean(P)),float(np.nanmean(DL)),np.round(F,1).tolist())
    return r


if __name__=='__main__':
    ho=sum(len(S) for d in M6 for S in stretches(d,0,np.ones(len(O[d]['y']),bool)))*4/3600; nw=sum(len(S)>=6 for d in M6 for S in stretches(d,2,np.ones(len(O[d]['y']),bool))); print('hours of empty rooms %.2f, walks of at least 24 s %d'%(ho,nw))
    AL={}
    LISTA=[('TWINKLE','ours',''),('WiDetect','acf_gain','source'),('WiDetect, theory','acf_gain','theory'),('WiDetect, Otsu','acf_gain','otsu'),('AR-Alarm','var_gain','follow')]+[(n,k,'source') for n,k in (('MLP','MLP'),('LeNet','LeNet'),('ResNet','ResNet'),('ResNet, raw amplitude','raw_ResNet'),('GRU','GRU'),('BiLSTM','BiLSTM'),('CNN+GRU','CNN+GRU'),('TCN','TCN'),('ViT','ViT'),('DANN','dg_DANN'),('CORAL','dg_CORAL'),('MixStyle','dg_MixStyle'),('AdaBN','tta_AdaBN'),('TENT','tta_TENT'),('T3A','tta_T3A'))]+[('SVM, empty room','ocsvm_cal','own'),('WiDetect, empty room','acf_gain','own')]
    for nm,k,t in LISTA:
        ns=1 if k=='ours' else min(len(files(d,k)) for d in M6); rr=[rules(*alarms(k,t,s)) for s in range(ns)]; AL[nm]={n:tuple(float(np.nanmean([x[n][i] for x in rr])) for i in range(3)) for n in (1,2,3,5)}
        print('%-22s'%nm,ns,' | '.join('n=%d %5.1f/h %5.1f%% %4.0fs'%(n,*v) for n,v in AL[nm].items()))
    PQ={d:O[d]['score']>past(O[d]['shuffled'],O[d]['link']) for d in M6}
    AL['TWINKLE, past windows']={n:v[:3] for n,v in rules(PQ,{d:np.ones(len(O[d]['y']),bool) for d in M6}).items()}
    json.dump(AL,open(B+'alarm_rules.json','w')); print(rules(*alarms('ours','')))

    L=lambda k,ns=(1,2,3,5): ' & '.join('%.1f / %.1f'%(AL[k][n][0],AL[k][n][1]) for n in ns).replace(' / ','\\,/\\,')
    open(TB+'sup_alarms.tex','w').write('\n'.join('%s & %s \\\\'%(k,L(k)) for k in AL if 'TWINKLE' not in k)+'\n\\midrule\nTWINKLE & '+L('TWINKLE')+' \\\\\nTWINKLE, past windows & '+L('TWINKLE, past windows')+' \\\\')

    SEL=[('Threshold from the other receivers',['WiDetect']),('Threshold from the unlabeled test windows',['WiDetect, Otsu']),('Networks trained on the other receivers',['LeNet','BiLSTM','ViT','AdaBN']),('Calibrated in the empty test room',['SVM, empty room','WiDetect, empty room'])]
    open(TB+'alarms.tex','w').write('\n'.join('\\multicolumn{4}{@{}l}{\\textit{%s}} \\\\\n'%t+'\n'.join('\\quad %s & %s \\\\'%(k,L(k,(1,3,5))) for k in v) for t,v in SEL)+'\n\\midrule\nTWINKLE & '+L('TWINKLE',(1,3,5))+' \\\\\nTWINKLE, past windows & '+L('TWINKLE, past windows',(1,3,5))+' \\\\')
