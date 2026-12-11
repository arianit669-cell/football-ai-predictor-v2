import streamlit as st
import pandas as pd
import numpy as np
import requests, io, math
from datetime import date
from collections import defaultdict

L={'Premier League':'E0','Championship':'E1','Bundesliga':'D1','2. Bundesliga':'D2','Ligue 1':'F1','Ligue 2':'F2','Serie A':'I1','Serie B':'I2','La Liga':'SP1','Champions League':None,'Europa League':None,'Conference League':None}
COL=['Date','HomeTeam','AwayTeam','FTHG','FTAG']
def clean(d):
    d=d[COL].copy(); d.Date=pd.to_datetime(d.Date,dayfirst=True,errors='coerce')
    for c in COL[-2:]: d[c]=pd.to_numeric(d[c],errors='coerce')
    return d.dropna().query('FTHG >= 0 and FTAG >= 0').drop_duplicates().sort_values('Date')

def poisson(x,y):
    def p(v): return np.array([math.exp(-v)*v**k/math.factorial(k) for k in range(18)])
    m=np.outer(p(x),p(y));m/=m.sum();i,j=np.indices(m.shape)
    return np.array([m[i>j].sum(),m[i==j].sum(),m[i<j].sum()])

def backtest(d):
    ratings=defaultdict(lambda:1500.); counts=np.ones(3); history=defaultdict(list); rows=[]; n=0; gh=ga=0.
    for day,games in d.groupby('Date',sort=True):
        updates=[]
        for r in games.itertuples(index=False):
            h,a=r.HomeTeam,r.AwayTeam; x,y=r.FTHG,r.FTAG; outcome=0 if x>y else 1 if x==y else 2
            base=counts/counts.sum(); e=1/(1+10**((ratings[a]-ratings[h]-65)/400)); draw=base[1]*4*e*(1-e); elo=np.array([e-draw/2,draw,1-e-draw/2]); elo=np.maximum(elo,1e-6);elo/=elo.sum()
            mh=(gh+15)/(n+10);ma=(ga+12)/(n+10)
            def avg(t,idx,prior):
                v=history[t][-20:];return (sum(z[idx] for z in v)+8*prior)/(len(v)+8)
            mean=(mh+ma)/2
            px=np.clip(mh*avg(h,0,mean)*avg(a,1,mean)/mean**2,.1,6);py=np.clip(ma*avg(a,0,mean)*avg(h,1,mean)/mean**2,.1,6)
            pois=poisson(px,py)
            if n>=300:
                for name,p in [('Liga-Basis',base),('Elo',elo),('Poisson',pois),('Mittelwert',(elo+pois)/2)]:
                    target=np.eye(3)[outcome];rows.append((day,h,a,name,int(np.argmax(p)==outcome),-np.log(max(p[outcome],1e-12)),np.sum((p-target)**2)))
            updates.append((h,a,x,y,outcome,e))
        for h,a,x,y,o,e in updates:
            delta=20*([1,.5,0][o]-e);ratings[h]+=delta;ratings[a]-=delta;counts[o]+=1;n+=1;gh+=x;ga+=y;history[h].append((x,y));history[a].append((y,x))
    return pd.DataFrame(rows,columns=['Datum','Heim','Auswärts','Modell','Treffer','LogLoss','Brier'])

@st.cache_data(ttl=3600)
def load(code):
    frames=[]; errors=[]; y=date.today().year-int(date.today().month<7)
    for s in range(y-4,y+1):
        season=f'{s%100:02d}{(s+1)%100:02d}'
        try:
            r=requests.get(f'https://www.football-data.co.uk/mmz4281/{season}/{code}.csv',timeout=15);r.raise_for_status();frames.append(clean(pd.read_csv(io.BytesIO(r.content))))
        except Exception as e: errors.append(f'{season}: {e}')
    return (pd.concat(frames).drop_duplicates() if frames else pd.DataFrame(columns=COL)),errors

def main():
    st.set_page_config(page_title='Football AI 5.0 Testlabor',page_icon='⚽');st.title('⚽ Football AI 5.0 – Testlabor');st.info('Nur historische Auswertung, keine Wettempfehlungen. Modelle und Parameter sind experimentell.')
    league=st.selectbox('Wettbewerb',list(L));upload=st.file_uploader('Eigene historische CSV (optional)',type='csv');
    if not st.button('Historischen Test starten'):return
    try:
        if upload is not None:d=clean(pd.read_csv(upload));errors=[]
        elif L[league]:d,errors=load(L[league])
        else:st.warning('Für diesen Wettbewerb ist eine CSV mit Date, HomeTeam, AwayTeam, FTHG, FTAG erforderlich.');return
        for err in errors:st.warning(err)
        d=d[d.Date.dt.date<date.today()]
        if len(d)<=300:st.warning('Zu wenige historische Spiele.');return
        result=backtest(d);n=len(result)//4;st.write(f'{n} getestete Spiele nach mindestens 300 Trainingsspielen.');
        if n<1000:st.warning('Weniger als 1’000 Testspiele: Aussagekraft begrenzt.')
        summary=result.groupby('Modell')[['Treffer','LogLoss','Brier']].mean();summary.Treffer*=100;st.dataframe(summary.rename(columns={'Treffer':'Trefferquote (%)'}).round(3));st.caption('LogLoss und Brier: kleiner ist besser. Trefferquote allein bewertet keine Wahrscheinlichkeitsqualität. Kein Modell wird automatisch zum Sieger erklärt.');st.download_button('Historische Testergebnisse CSV',result.to_csv(index=False),'testresultate.csv','text/csv')
    except Exception as e:st.error(f'Test nicht möglich: {e}')
if __name__=='__main__':main()
