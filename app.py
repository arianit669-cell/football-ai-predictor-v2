import streamlit as st
import pandas as pd
import numpy as np
import requests, io, math
from datetime import date
st.set_page_config(page_title='Football AI Predictor',page_icon='⚽')
L={'Premier League':'E0','Championship':'E1','Bundesliga':'D1','2. Bundesliga':'D2','Ligue 1':'F1','Ligue 2':'F2','Serie A':'I1','Serie B':'I2','La Liga':'SP1','Champions League':'CL','Europa League':'EL','Conference League':'ECL'}
@st.cache_data(ttl=3600)
def load(code):
    frames=[]
    y=date.today().year-(date.today().month<7)
    for s in range(y-2,y+1):
        season=f'{s%100:02d}{(s+1)%100:02d}'
        try:
            r=requests.get(f'https://www.football-data.co.uk/mmz4281/{season}/{code}.csv',timeout=15);r.raise_for_status()
            d=pd.read_csv(io.BytesIO(r.content));d=d[['Date','HomeTeam','AwayTeam','FTHG','FTAG']].dropna();d['Date']=pd.to_datetime(d.Date,dayfirst=True,errors='coerce');frames.append(d.dropna())
        except Exception: pass
    return pd.concat(frames).sort_values('Date').drop_duplicates() if frames else pd.DataFrame()
def predict(d,h,a):
    mh=max(d.FTHG.mean(),.1);ma=max(d.FTAG.mean(),.1)
    def avg(team,col,goals,prior):
        x=d[d[col]==team][goals].tail(15).to_numpy();w=np.exp(np.arange(len(x))*.10);return (np.dot(x,w)+5*prior)/(w.sum()+5)
    x=avg(h,'HomeTeam','FTHG',mh)*avg(a,'AwayTeam','FTHG',mh)/mh
    y=avg(a,'AwayTeam','FTAG',ma)*avg(h,'HomeTeam','FTAG',ma)/ma
    def p(v):return np.array([math.exp(-v)*v**i/math.factorial(i) for i in range(16)])
    m=np.outer(p(x),p(y));return m/m.sum()
st.title('⚽ Football AI Predictor 2.0')
st.caption('Statistische Prognosen · keine garantierten Ergebnisse')
league=st.selectbox('Wettbewerb',list(L));code=L[league]
if code in ('CL','EL','ECL'):
    st.info('Für diesen Wettbewerb bitte historische Ergebnisse als CSV hochladen. Eine kostenlose automatische Quelle ist noch nicht integriert.')
    f=st.file_uploader('CSV mit Date, HomeTeam, AwayTeam, FTHG, FTAG',type='csv')
    if not f:st.stop()
    try:
        d=pd.read_csv(f)[['Date','HomeTeam','AwayTeam','FTHG','FTAG']];d['Date']=pd.to_datetime(d.Date,dayfirst=True,errors='coerce');d[['FTHG','FTAG']]=d[['FTHG','FTAG']].apply(pd.to_numeric,errors='coerce');d=d.dropna().sort_values('Date')
    except Exception:st.error('CSV-Format ungültig.');st.stop()
else:d=load(code)
if d.empty:st.error('Keine historischen Daten verfügbar.');st.stop()
d=d[(d.Date.dt.date<date.today()) & (d.FTHG>=0) & (d.FTAG>=0)]
if len(d)<20:st.warning('Zu wenige historische Spiele.');st.stop()
st.caption(f'{len(d)} historische Spiele · letzter Datenstand: {d.Date.max():%d.%m.%Y}')
teams=sorted(set(d.HomeTeam)|set(d.AwayTeam));h=st.selectbox('Heimteam',teams);a=st.selectbox('Auswärtsteam',[t for t in teams if t!=h]);m=predict(d,h,a)
i,j=np.indices(m.shape);home=m[i>j].sum();draw=m[i==j].sum();away=m[i<j].sum()
for col,label,v in zip(st.columns(3),['Heimsieg','Remis','Auswärtssieg'],[home,draw,away]):col.metric(label,f'{v:.1%}')
rows=[]
for n in [1.5,2.5,3.5]:
    v=m[i+j>n].sum();rows.append((f'Über {n}',f'{v:.1%}'));rows.append((f'Unter {n}',f'{1-v:.1%}'))
rows += [('Beide treffen',f'{m[(i>0)&(j>0)].sum():.1%}'),('1X',f'{home+draw:.1%}'),('X2',f'{draw+away:.1%}'),('12',f'{home+away:.1%}')]
st.table(pd.DataFrame(rows,columns=['Prognose','Wahrscheinlichkeit']))
st.subheader('Wahrscheinlichste Resultate')
for k in np.argsort(m.ravel())[-3:][::-1]:
    u,v=np.unravel_index(k,m.shape);st.write(f'{u}:{v} — {m[u,v]:.1%}')
if st.button('Historischen Test starten'):
    hits=[];loss=[]
    for _,r in d.tail(100).iterrows():
        past=d[d.Date<r.Date]
        if len(past)<50:continue
        q=predict(past,r.HomeTeam,r.AwayTeam);p=np.array([q[i>j].sum(),q[i==j].sum(),q[i<j].sum()]);actual=0 if r.FTHG>r.FTAG else 1 if r.FTHG==r.FTAG else 2;hits.append(p.argmax()==actual);loss.append(-np.log(max(p[actual],1e-12)))
    if hits:st.write(f'Trefferquote: {np.mean(hits):.1%} bei {len(hits)} Spielen. Log-Loss: {np.mean(loss):.3f}')
st.caption('Daten: football-data.co.uk bzw. eigene CSV. Abrufcache: 1 Stunde; Aktualisierung beim nächsten Aufruf. Keine Live-Aufstellungen oder Verletzungsdaten.')
