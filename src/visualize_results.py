from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/figures'
BLUE, ORANGE = '#315b85', '#c47732'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42})

def read_json(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8-sig'))

def read_csv(path):
    return pd.read_csv(ROOT/path)

def number(x, digits=2):
    return f'{x:,.{digits}f}'.replace(',', ' ').replace('.', ',')

def figure(title, ylabel='', xlabel=''):
    fig, ax = plt.subplots(figsize=(8.5,4.8))
    ax.set(title=title,ylabel=ylabel,xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.2)
    return fig,ax

def save(fig,name):
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(name)

def bars(ax, labels, values, digits=2, suffix='', color=BLUE):
    b=ax.bar(labels,values,color=color,width=.62)
    ax.bar_label(b,labels=[number(v,digits)+suffix for v in values],padding=4,fontsize=10)
    ax.set_ylim(0,max(values)*1.22 if max(values)>0 else 1)

def paired(ax, labels, a,b, digits=2, suffix=''):
    x=np.arange(len(labels))
    for offset,values,label,color in [(-.19,a,'ALS',BLUE),(.19,b,'ALS + LLM',ORANGE)]:
        rect=ax.bar(x+offset,values,.36,label=label,color=color)
        ax.bar_label(rect,labels=[number(v,digits)+suffix for v in values],padding=4,fontsize=10)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,max(max(a),max(b))*1.32)
    ax.legend(loc='upper right',frameon=False)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s=read_json('data/processed/preprocessing_statistics.json')
    tuning=read_csv('results/tuning/als_tuning_results.csv')
    best=read_json('results/tuning/best_als_config.json')
    initial=read_json('results/validation/baseline_summary.json')
    tuned=read_json('results/validation_tuned/baseline_summary.json')
    w=read_csv('results/llm_tuning/weight_summary.csv').sort_values('llm_weight')
    bw=read_json('results/llm_tuning/best_llm_weight.json')['best_llm_weight']
    r=read_csv('results/test/full/ranking_summary.csv').query("subset == 'all_users'").set_index('metric')
    p=read_json('results/test/full/pipeline_summary.json')
    l=read_csv('results/test/full/latency_summary.csv').set_index('system')
    e=read_json('results/explanation_evaluation/explanation_summary.json')
    u=read_csv('results/test/full/user_metrics.csv')
    if len(u)!=p['evaluated_users'] or u.user_id.nunique()!=len(u):
        raise ValueError('user_metrics.csv must contain all evaluated users exactly once')
    # Read original ratings in chunks, not from hard-coded statistics.
    raw=ROOT/'data/raw/Musical_Instruments.jsonl'
    if raw.exists():
        import duckdb
        with duckdb.connect() as con:
            counts=con.execute('SELECT rating, count(*) AS n FROM read_json_auto(?, columns={rating: \'DOUBLE\'}, format=\'newline_delimited\') GROUP BY rating ORDER BY rating',[str(raw)]).df()
        fig,ax=figure('Distribuția ratingurilor — dataset original','Pondere (%)','Rating')
        bars(ax,[str(int(x)) for x in counts.rating],counts.n/counts.n.sum()*100,2,'%')
        save(fig,'01_distributie_ratinguri')
    else:
        print('SKIP 01: datasetul original nu este disponibil')
    stages=['Date curate','Train deduplicat','Filtrare 5-core','ALS pozitiv']
    keys=['clean_reviews','train_before_filtering','k_core','als_training']
    fig,ax=figure('Reducerea numărului de interacțiuni','Interacțiuni')
    bars(ax,stages,[s[k]['interactions'] for k in keys],0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:number(x,0)))
    save(fig,'02_preprocesare_interactiuni')
    fig,ax=figure('Utilizatori și produse după preprocesare','Număr (scară logaritmică)')
    x=np.arange(len(keys))
    for off,key,label,c in [(-.19,'users','Utilizatori',BLUE),(.19,'products','Produse',ORANGE)]:
        vals=[s[k][key] for k in keys]
        b=ax.bar(x+off,vals,.36,label=label,color=c)
        ax.bar_label(b,labels=[number(v,0) for v in vals],padding=3,fontsize=9)
    ax.set_yscale('log'); ax.set_ylim(1000,5e6); ax.set_xticks(x,stages); ax.legend(frameon=False)
    save(fig,'03_preprocesare_utilizatori_produse')
    fig,ax=figure('Optimizarea ALS — 36 configurații, validare','Candidate Recall@20 (%)','Configurații ordonate după performanță')
    t=tuning.sort_values('candidate_recall@20',ascending=False).reset_index(drop=True)
    mask=(t.factors==best['factors'])&(t.regularization==best['regularization'])&(t.alpha==best['alpha'])
    ax.bar(np.arange(1,len(t)+1),100*t['candidate_recall@20'],color=[ORANGE if m else BLUE for m in mask])
    ax.set_ylim(0,100*t['candidate_recall@20'].max()*1.25)
    ax.text(.98,.96,f"Selectat: factori={best['factors']}, reg={best['regularization']}, α={best['alpha']}",transform=ax.transAxes,ha='right',va='top')
    save(fig,'04_optimizare_als')
    fig,ax=figure('ALS inițial vs. ALS optimizat — validare','Scor (%)')
    metrics=['candidate_recall@20','ndcg@10','recall@10']
    paired(ax,['Candidate Recall@20','NDCG@10','Recall@10'],[100*initial[m] for m in metrics],[100*tuned[m] for m in metrics],3,'%')
    ax.legend(handles=ax.containers[:2],labels=['ALS inițial','ALS optimizat'],frameon=False)
    save(fig,'05_als_initial_vs_optimizat')
    fig,ax=figure('Influența ponderii LLM — validare','NDCG (%)','Pondere LLM (λ)')
    for m,c in [('ndcg@5',BLUE),('ndcg@10',ORANGE)]:
        ax.plot(w.llm_weight,100*w[m],marker='o',label=m.upper(),color=c)
    ax.axvline(bw,ls='--',color='gray',label=f'λ selectat = {bw:g}')
    ax.set_xticks(w.llm_weight); ax.set_ylim(0,100*w['ndcg@10'].max()*1.25); ax.legend(frameon=False)
    save(fig,'06_pondere_llm')
    for i,m,label in [(7,'precision','Precision'),(8,'recall','Recall'),(9,'ndcg','NDCG'),(10,'hit_rate','Hit Rate')]:
        rows=r.loc[[f'{m}@5',f'{m}@10']]
        fig,ax=figure(f'{label}@K — test, {len(u)} utilizatori','Scor (%)')
        paired(ax,[f'{label}@5',f'{label}@10'],100*rows.baseline.to_numpy(),100*rows.hybrid.to_numpy(),3,'%')
        save(fig,f'{i:02d}_{m}')
    fig,ax=figure('Disponibilitatea candidaților relevanți — test','Utilizatori')
    hits=p['users_with_relevant_candidates']; n=p['evaluated_users']
    bars(ax,['Cel puțin un candidat relevant','Niciun candidat relevant'],[hits,n-hits],0,color=[BLUE,'#a5a9ae'])
    ax.text(.02,.96,f"Candidate Recall@20 mediu: {number(100*p['mean_candidate_recall@20'])}%",transform=ax.transAxes,va='top')
    save(fig,'11_candidati_relevanti')
    fig,ax=figure('Latența totală — test','Secunde (scară logaritmică)')
    x=np.arange(3)
    for off,system,c in [(-.19,'ALS',BLUE),(.19,'ALS + LLM',ORANGE)]:
        vals=l.loc[system,['mean_ms','median_ms','p95_ms']].to_numpy(dtype=float)/1000
        b=ax.bar(x+off,vals,.36,color=c,label=system)
        ax.bar_label(b,labels=[number(v,4 if v<1 else 2) for v in vals],padding=4)
    ax.set_yscale('log'); ax.set_ylim(.001,200); ax.set_xticks(x,['Medie','Mediană','P95']); ax.legend(frameon=False)
    save(fig,'12_latenta_comparativa')
    fig,ax=figure('Latența medie pe componente — sistem hibrid','Secunde (scară logaritmică)')
    labels=['ALS','Profil','Catalog','Scor LLM','Reranking','Explicații']
    vals=[l.loc['ALS','mean_ms']/1000]+[p[f'mean_{k}_latency_ms']/1000 for k in ['profile','catalog','scoring','ranking','explanation']]
    b=ax.bar(labels,vals,color=[BLUE,BLUE,BLUE,ORANGE,BLUE,ORANGE]); ax.set_yscale('log'); ax.set_ylim(1e-5,100)
    ax.bar_label(b,labels=[number(v,5 if v<.01 else 2) for v in vals],padding=4,fontsize=9)
    save(fig,'13_latenta_componente')
    fig,ax=figure('Relevanța explicațiilor — evaluare automată','Număr de explicații','Scor de relevanță (1–5)')
    bars(ax,list('12345'),[e['relevance_distribution'][str(i)] for i in range(1,6)],0)
    ax.text(.98,.95,f"Medie: {number(e['mean_relevance_score'])}/5",transform=ax.transAxes,ha='right',va='top')
    save(fig,'14_relevanta_explicatiilor')
    fig,ax=figure('Fidelitatea afirmațiilor — evaluare automată','Pondere (%)')
    bars(ax,['Afirmații susținute','Afirmații nesusținute'],[100*e['faithfulness_micro'],100*e['hallucination_rate_micro']],2,'%',color=[BLUE,ORANGE])
    ax.set_ylim(0,100)
    ax.text(.98,.96,f"{e['total_claims']} afirmații / {e['evaluated_explanations']} explicații",transform=ax.transAxes,ha='right',va='top')
    save(fig,'15_fidelitate_explicatii')
    fig,ax=figure('Distribuția latenței hibride — test','Secunde (scară logaritmică)','Utilizatori ordonați după latență')
    vals=np.sort(u.hybrid_latency_ms.to_numpy()/1000)
    ax.scatter(np.arange(1,len(vals)+1),vals,s=20,color=ORANGE)
    ax.set_yscale('log'); ax.axhline(np.median(vals),ls='--',color=BLUE,label='Mediană'); ax.legend(frameon=False)
    save(fig,'16_distributie_latenta')

if __name__=='__main__':
    main()
