import io
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import streamlit as st
import app5

st.set_page_config(page_title='Football 6.0', page_icon='⚽')
st.title('⚽ Football 6.0')
view=st.radio('Ansicht',['Kommende Spiele','Historisches Testlabor'],horizontal=True)
league=st.selectbox('Wettbewerb',['Alle Wettbewerbe']+list(app5.L))
if view=='Kommende Spiele':
    today=datetime.now(ZoneInfo('Europe/Zurich')).date()
    days=st.selectbox('Zeitraum',[7,1,14],format_func=lambda n:'Heute' if n==1 else f'Nächste {n} Tage')
    if st.button('Spielplan aktualisieren'): st.cache_data.clear()
    @st.cache_data(ttl=900)
    def fetch():
        r=requests.get('https://www.football-data.co.uk/fixtures.csv',timeout=20);r.raise_for_status()
        return pd.read_csv(io.BytesIO(r.content))
    codes={v:k for k,v in app5.L.items() if v and (league=='Alle Wettbewerbe' or k==league)}
    if not codes: st.info('Für diesen europäischen Wettbewerb ist noch keine automatische Spielplanquelle integriert.');st.stop()
    try:
        f=fetch(); f['Datum']=pd.to_datetime(f['Date'],dayfirst=True,errors='coerce').dt.date
        f=f[f.Div.isin(codes)&(f.Datum>=today)&(f.Datum<today+timedelta(days=days))].copy()
        f['Liga']=f.Div.map(codes)
        if 'Time' not in f: f['Time']=''
        f=f.sort_values(['Datum','Time','Liga'])
        st.caption(f'{len(f)} Begegnungen im verfügbaren Spielplan · Quelle: football-data.co.uk')
        if f.empty: st.info('Keine Begegnungen im verfügbaren Feed für diese Auswahl. Versuche einen anderen Zeitraum oder aktualisiere später.')
        for day,g in f.groupby('Datum'):
            st.subheader(day.strftime('%d.%m.%Y'))
            for r in g.itertuples():
                st.markdown(f'**{r.HomeTeam} – {r.AwayTeam}**')
                st.caption(f'{r.Liga} · {r.Time if pd.notna(r.Time) and r.Time else "Anstosszeit unbekannt"}')
        st.caption('Anstosszeiten wie von der Quelle geliefert; Zeitzone nicht verifiziert. Der Feed kann unvollständig sein. Europäische Wettbewerbe fehlen.')
    except Exception as e: st.error(f'Spielplan konnte nicht geladen werden: {e}')
else:
    if league=='Alle Wettbewerbe': st.info('Bitte eine Liga auswählen.');st.stop()
    upload=st.file_uploader('Historische CSV (optional)',type='csv')
    if st.button('Historischen Test starten'):
        try:
            if upload is not None: d=app5.clean(pd.read_csv(upload));errors=[]
            elif app5.L[league]: d,errors=app5.load(app5.L[league])
            else: st.info('Für diesen Wettbewerb wird eine CSV benötigt.');st.stop()
            for err in errors: st.warning(err)
            d=d[d.Date.dt.date<datetime.now(ZoneInfo('Europe/Zurich')).date()]
            if len(d)<=300: st.warning('Zu wenige historische Spiele.');st.stop()
            result=app5.backtest(d)
            st.write(f'{len(result)//4} getestete Spiele')
            summary=result.groupby('Modell')[['Treffer','LogLoss','Brier']].mean();summary.Treffer*=100
            st.dataframe(summary.rename(columns={'Treffer':'Trefferquote (%)'}).round(3))
            st.caption('Historische Auswertung, keine garantierte zukünftige Genauigkeit.')
        except Exception as e: st.error(f'Test nicht möglich: {e}')
