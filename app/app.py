import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
with (ROOT / 'config.yaml').open(encoding='utf-8') as f:
    CONFIG = yaml.safe_load(f)
K = CONFIG['recommendation']['final_count']
N = CONFIG['recommendation']['candidate_count']
WEIGHT = CONFIG['recommendation']['llm_weight']
st.set_page_config(page_title='Musical Instruments | Recommendations', layout='wide')
css = Path(__file__).with_name('styles.css')
if css.exists():
    st.markdown('<style>' + css.read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)

@st.cache_data
def saved_results():
    with (ROOT / 'results/test/test_recommendations.jsonl').open(encoding='utf-8') as f:
        return {r['user_id']: r for r in map(json.loads, (line for line in f if line.strip()))}

@st.cache_data
def users():
    with (ROOT / 'models/mappings.json').open(encoding='utf-8') as f:
        return sorted(json.load(f)['user_to_idx'])

@st.cache_data
def catalog():
    return pd.read_parquet(ROOT / 'data/processed/catalog.parquet', columns=['parent_asin','image_url','price','categories']).set_index('parent_asin')

@st.cache_resource
def recommender():
    # Use training history for a genuine recommendation demo.
    from hybrid_recommender import HybridRecommender
    return HybridRecommender(stage='validation')

def metadata(item):
    data = catalog()
    return data.loc[item['parent_asin']] if item['parent_asin'] in data.index else {}

def category(item):
    cats = metadata(item).get('categories')
    if cats is not None and not isinstance(cats, str) and len(cats):
        return str(cats[-1])
    return cats if isinstance(cats, str) else 'Musical Instruments'

def profile_view(profile):
    stats = profile['statistics']
    cols = st.columns(4)
    for col, label, value in zip(cols, ['Historical reviews','Average rating','Positive products','Negative products'], [stats['total_reviews'], f"{stats['average_rating']:.2f}/5",stats['positive_products'],stats['negative_products']]):
        col.metric(label,value)
    rows = [{'Product': h['product_title'], 'Rating': h['rating'], 'Date': h.get('review_date',''), 'Feedback': h['sentiment'].capitalize()} for h in profile['history']]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption('Selected interactions from training history.')
    prefs = {}
    for sentiment in ['positive','neutral','negative']:
        for entry in profile.get('category_statistics',{}).get(f'{sentiment}ly_reviewed_categories' if sentiment != 'neutral' else 'neutrally_reviewed_categories',[]):
            prefs.setdefault(entry['category'], {'Positive':0,'Neutral':0,'Negative':0})[sentiment.capitalize()] = entry['review_count']
    if prefs:
        st.markdown('**Category feedback**')
        st.dataframe(pd.DataFrame.from_dict(prefs,orient='index').rename_axis('Category').reset_index(),hide_index=True,use_container_width=True)
        st.caption('Reported top categories per feedback type; zero may mean the category was not included in that summary.')

def product_card(item, rank, hybrid=False):
    with st.container(border=True):
        left,right = st.columns([1,3])
        meta = metadata(item)
        with left:
            url = meta.get('image_url')
            if isinstance(url,str) and url.startswith(('https://','http://')):
                st.image(url,use_container_width=True)
            else:
                st.caption('Image unavailable')
        with right:
            st.caption(f'#{rank} · {category(item)}')
            st.markdown('**' + str(item['title']) + '**')
            if hybrid:
                old = item['als_rank']
                change = old-rank
                st.caption(f'ALS rank {old} → Hybrid rank {rank}' + (f' · Up {change}' if change>0 else f' · Down {-change}' if change<0 else ' · Unchanged'))
                st.markdown('**Why recommended?**')
                st.write(item.get('explanation') or 'Explanation unavailable.')
                if item.get('explanation_fallback_used'):
                    st.caption('Fallback explanation.')

def comparison(result):
    ranking = result['hybrid_ranking']
    rows=[]
    for p in ranking:
        a,h=p['als_rank'],p['hybrid_rank']
        rows.append({'Product':p['title'],'ALS rank':a,'Hybrid rank':h,'Movement':f'Up {a-h}' if a>h else f'Down {h-a}' if a<h else 'Unchanged','Top 10': 'New entry' if a>K>=h else 'Dropped' if h>K>=a else 'Retained' if a<=K and h<=K else 'Outside top 10','ALS /100':100*p['als_normalized'],'LLM /100':10*p['llm_score'] if p.get('llm_score') is not None else None,'Hybrid /100':100*p['hybrid_score']})
    df=pd.DataFrame(rows)
    st.caption(f'The same {len(rows)} candidates are compared by product, not by row position.')
    st.dataframe(df.iloc[:,:5],hide_index=True,use_container_width=True,height= min(750, 38+35*len(df)))
    with st.expander('Recommendation scores'):
        st.caption('All scores use a 0–100 display scale. ALS is normalized within the candidate list; scores are not purchase probabilities.')
        st.dataframe(df[['Product','ALS /100','LLM /100','Hybrid /100']].style.format({c:'{:.2f}' for c in ['ALS /100','LLM /100','Hybrid /100']},na_rep='Unavailable'),hide_index=True,use_container_width=True)

st.title('Musical Instruments')
st.caption('Personalized recommendations · Collaborative filtering + local AI')
try:
    saved=saved_results()
    mode=st.sidebar.radio('Recommendation mode',['Saved recommendations','Generate live'])
    ids=sorted(saved) if mode=='Saved recommendations' else users()
    st.sidebar.caption(f'{len(ids):,} available users')
    labels={u:f'User {i+1:05d} · {u}' for i,u in enumerate(ids)}
    user=st.sidebar.selectbox('Select user',ids,format_func=labels.get,key='user_'+mode)
    if mode=='Saved recommendations':
        result=saved[user]
        st.caption('Saved test recommendations · No new model execution')
    else:
        st.caption('Live recommendations · Training history only')
        if st.button('Generate recommendations',type='primary'):
            st.session_state.pop('live_result',None)
            try:
                with st.spinner('Generating personalized recommendations with local models…'):
                    r=recommender().recommend(user_id=user,llm_weight=WEIGHT,generate_explanations=True)
                    st.session_state['live_result']=(user,r)
            except Exception as exc:
                st.error(f'Could not generate recommendations: {exc}')
        current=st.session_state.get('live_result')
        if not current or current[0]!=user:
            st.info('Choose a user and generate recommendations. Ollama must be running.')
            st.stop()
        result=current[1]
    with st.expander('Your profile and rating history'):
        profile_view(result['user_profile'])
    if result['statistics'].get('scoring_fallback_used'):
        st.warning('Semantic scoring unavailable. The original ALS order was retained.')
    baseline,hybrid,compare=st.tabs(['ALS · Before','ALS + LLM · After','Compare rankings'])
    with baseline:
        st.subheader('Classic recommendations')
        st.caption('Based on collaborative filtering.')
        for i,p in enumerate(result['baseline_recommendations'],1):
            product_card(p,i)
    with hybrid:
        st.subheader('Personalized recommendations')
        st.caption('Reordered using local AI. Generated explanations may contain unsupported assumptions.')
        for i,p in enumerate(result['hybrid_recommendations'],1):
            product_card(p,i,True)
    with compare:
        st.subheader('Before and after reranking')
        comparison(result)
except FileNotFoundError as exc:
    st.error(f'Required project file missing: {exc.filename}')
