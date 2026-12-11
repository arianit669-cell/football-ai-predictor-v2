import streamlit as st
import pandas as pd
import numpy as np
import requests, io, math
from datetime import date, timedelta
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
def predict(d,h,a, factors=(1.,1.,1.,1.), matchday=None):
    mh=max(d.FTHG.mean(),.1);ma=max(d.FTAG.mean(),.1)
    def avg(team,col,goals,prior):
        x=d[d[col]==team][goals].tail(15).to_numpy();w=np.exp(np.arange(len(x))*.10);return (np.dot(x,w)+5*prior)/(w.sum()+5)
    x=avg(h,'HomeTeam','FTHG',mh)*avg(a,'AwayTeam','FTHG',mh)/mh
    y=avg(a,'AwayTeam','FTAG',ma)*avg(h,'HomeTeam','FTAG',ma)/ma
    def rest(team):
        games=d[(d.HomeTeam==team)|(d.AwayTeam==team)]
        if games.empty: return None
        return ((matchday or date.today())-games.Date.max().date()).days
    rh,ra=rest(h),rest(a)
    # Experimental scenario assumptions, not fitted coefficients.
    if rh is not None and ra is not None:
        if 0<=rh<=3 and ra>=5: x*=.95; y*=1.05
        if 0<=ra<=3 and rh>=5: y*=.95; x*=1.05
    x*=factors[0]*factors[3]; y*=factors[1]*factors[2]
    def p(v):return np.array([math.exp(-v)*v**i/math.factorial(i) for i in range(16)])
    m=np.outer(p(x),p(y));return m/m.sum()

@st.cache_data(ttl=3600)
def fixtures():
    r=requests.get('https://www.football-data.co.uk/fixtures.csv',timeout=20);r.raise_for_status()
    f=pd.read_csv(io.BytesIO(r.content));f['Date']=pd.to_datetime(f.Date,dayfirst=True,errors='coerce');return f

def show(m):
    i,j=np.indices(m.shape);h=m[i>j].sum();d=m[i==j].sum();a=m[i<j].sum()
    st.write(f'Heimsieg **{h:.1%}** · Remis **{d:.1%}** · Auswärtssieg **{a:.1%}**')
    rows=[]
    for n in [1.5,2.5,3.5]:
        v=m[i+j>n].sum();rows.append((f'Über / Unter {n}',f'{v:.1%} / {1-v:.1%}'))
    rows.extend([('Beide treffen',f'{m[(i>0)&(j>0)].sum():.1%}'),('Doppelte Chance 1X / X2 / 12',f'{h+d:.1%} / {d+a:.1%} / {h+a:.1%}')]);st.table(pd.DataFrame(rows,columns=['Prognose','Wahrscheinlichkeit']))
    st.write('Häufigste Resultate: '+ ' · '.join(f'{u}:{v} ({m[u,v]:.1%})' for u,v in [np.unravel_index(k,m.shape) for k in np.argsort(m.ravel())[-3:][::-1]]))

st.title('⚽ Football AI Predictor 4.0 PRO')
st.caption('Statistische Schätzungen, keine garantierten Ergebnisse. Datenabruf beim Öffnen, Cache 1 Stunde.')
if st.button('Daten jetzt aktualisieren'):
    st.cache_data.clear();st.rerun()
mode=st.radio('Ansicht',['Kommende Spiele','Einzelanalyse'],horizontal=True)
league=st.selectbox('Wettbewerb',(['Alle nationalen Ligen'] if mode=='Kommende Spiele' else [])+list(L))
if mode=='Kommende Spiele':
    period=st.selectbox('Zeitraum',['Heute','Nächste 7 Tage','Wochenende']);today=date.today();start=today;end=today
    if period=='Nächste 7 Tage':end=today+timedelta(days=6)
    if period=='Wochenende':start=today-timedelta(days=1) if today.weekday()==6 else today+timedelta(days=(5-today.weekday())%7);end=start+timedelta(days=1)
    if league in ['Champions League','Europa League','Conference League']:
        st.info('Automatische Spielpläne für diesen Wettbewerb noch nicht verfügbar. Bitte Einzelanalyse mit eigener CSV nutzen.');st.stop()
    try:f=fixtures()
    except Exception as e:st.error('Spielplan konnte nicht geladen werden. Bitte später erneut versuchen.');st.stop()
    codes={v:k for k,v in L.items() if v not in ['CL','EL','ECL'] and (league=='Alle nationalen Ligen' or k==league)}
    f=f[f.Div.isin(codes)&(f.Date.dt.date>=start)&(f.Date.dt.date<=end)]
    results=[]
    for code in f.Div.unique():
        d=load(code)
        if d.empty:st.warning(f'{codes[code]}: keine historischen Daten');continue
        d=d[d.Date.dt.date<today]
        for _,r in f[f.Div==code].iterrows():
            if len(d)<20 or r.HomeTeam not in set(d.HomeTeam) or r.AwayTeam not in set(d.AwayTeam):continue
            m=predict(d,r.HomeTeam,r.AwayTeam,matchday=r.Date.date());i,j=np.indices(m.shape);score=max(m[i>j].sum(),m[i==j].sum(),m[i<j].sum());results.append((r,code,m,score))
    order=st.selectbox('Sortierung',['Datum','Höchste 1X2-Wahrscheinlichkeit']);results.sort(key=lambda x: -x[3] if order.startswith('Höchste') else x[0].Date)
    st.caption(f'{len(results)} analysierbare Spiele · Quelle: football-data.co.uk (Spielplan kann unvollständig sein)')
    if not results:st.info('Keine analysierbaren Spiele im verfügbaren Spielplan für diesen Zeitraum.')
    for r,code,m,score in results:
        with st.expander(f'{r.Date:%d.%m.} · {r.HomeTeam} – {r.AwayTeam} · {score:.0%}'):
            st.caption(codes[code]);show(m)
    st.stop()

code=L[league]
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
with st.expander('Spielerausfälle und Aufstellung – Szenario', expanded=True):
    st.info('Keine automatische Verletzungsdatenquelle. Eingaben sind freiwillige Annahmen, keine bestätigten Meldungen. Faktoren sind nicht empirisch kalibriert.')
    factors=[]
    for team in [h,a]:
        st.markdown(f'**{team}**')
        striker=st.checkbox('Wichtiger Stürmer fehlt',key=team+'s')
        keeper=st.checkbox('Stammtorwart fehlt',key=team+'k')
        attack=st.number_input('Weitere fehlende offensive Stammspieler',0,5,0,key=team+'o')
        defense=st.number_input('Weitere fehlende defensive Stammspieler',0,5,0,key=team+'d')
        factors.append(((.90 if striker else 1)*.96**attack,(1.10 if keeper else 1)*1.04**defense))
        games=d[(d.HomeTeam==team)|(d.AwayTeam==team)]
        if not games.empty: st.caption(f'Tage seit letztem erfassten Spiel: {(date.today()-games.Date.max().date()).days} (nur dieser Wettbewerb)')
    baseline=m.copy()
    m=predict(d,h,a,(factors[0][0],factors[1][0],factors[0][1],factors[1][1]))
    ii,jj=np.indices(m.shape)
    st.table(pd.DataFrame({'Ausgang':['Heimsieg','Remis','Auswärtssieg'],'Ohne manuelle Ausfälle':[f'{baseline[z].sum():.1%}' for z in [ii>jj,ii==jj,ii<jj]],'Mit Eingaben':[f'{m[z].sum():.1%}' for z in [ii>jj,ii==jj,ii<jj]]}))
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
        q=predict(past,r.HomeTeam,r.AwayTeam,matchday=r.Date.date());p=np.array([q[i>j].sum(),q[i==j].sum(),q[i<j].sum()]);actual=0 if r.FTHG>r.FTAG else 1 if r.FTHG==r.FTAG else 2;hits.append(p.argmax()==actual);loss.append(-np.log(max(p[actual],1e-12)))
    if hits:st.write(f'Trefferquote: {np.mean(hits):.1%} bei {len(hits)} Spielen. Log-Loss: {np.mean(loss):.3f}')
st.caption('Daten: football-data.co.uk bzw. eigene CSV. Abrufcache: 1 Stunde; Aktualisierung beim nächsten Aufruf. Keine Live-Aufstellungen oder Verletzungsdaten.')
