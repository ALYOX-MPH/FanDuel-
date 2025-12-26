import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import requests
import datetime
from nba_api.stats.static import teams
from nba_api.stats.endpoints import scoreboardv2
from sklearn.metrics import mean_absolute_error

# --- 1. CONFIGURACIÓN VISUAL ---
st.set_page_config(page_title="FanDuel Pro Live", layout="wide", page_icon="🏀")

st.markdown("""
    <style>
    .main { background-color: #0e0e0e; color: white; }
    .game-card-list {
        background-color: #1e1e1e; padding: 12px; margin-bottom: 8px;
        border-radius: 8px; border-left: 4px solid #444; cursor: pointer;
    }
    .game-card-list:hover { background-color: #2c2c2c; border-left-color: #00A6EA; }
    .team-name-list { font-size: 14px; font-weight: 600; color: #eee; }
    .status-final { color: #FF5252; font-weight: 900; font-size: 11px; }
    .status-live { color: #4CAF50; font-weight: bold; font-size: 11px; }
    .stButton>button { width: 100%; border-radius: 6px; }
    .metric-box {
        background-color: #1a1a1a; padding: 15px; border-radius: 10px;
        text-align: center; border: 1px solid #333; margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. GESTIÓN DE ESTADO ---
if 'selected_game' not in st.session_state: st.session_state.selected_game = None
if 'selected_player' not in st.session_state: st.session_state.selected_player = None

# --- 3. CARGA DE DATOS ---
@st.cache_data
def get_nba_teams_info():
    nba_teams = teams.get_teams()
    team_map = {}
    for t in nba_teams:
        logo_url = f"https://cdn.nba.com/logos/nba/{t['id']}/global/L/logo.svg"
        team_map[t['abbreviation']] = {'full_name': t['full_name'], 'logo': logo_url}
    return team_map

@st.cache_data
def load_data():
    try:
        df_p = pd.read_csv('nba_data_full.csv')
        df_t = pd.read_csv('nba_teams_2025.csv')
        df_p['GAME_DATE'] = pd.to_datetime(df_p['GAME_DATE'])
        df_t['GAME_DATE'] = pd.to_datetime(df_t['GAME_DATE'])
        if 'TEAM_ABBREVIATION' not in df_p.columns:
            df_p['TEAM_ABBREVIATION'] = df_p['MATCHUP'].astype(str).str[:3]
        return df_p, df_t
    except: return None, None

# --- 4. FUNCIÓN "A PRUEBA DE BLOQUEOS" ---
@st.cache_data(ttl=60)
def get_games_hybrid(fecha_obj):
    """
    Estrategia Híbrida:
    1. Si es HOY -> Usa CDN (No bloqueable, muy rápido).
    2. Si es OTRA FECHA -> Usa API con headers rotativos.
    """
    games_list = []
    fecha_str = fecha_obj.strftime('%Y-%m-%d')
    hoy_str = datetime.date.today().strftime('%Y-%m-%d')
    
    # === ESTRATEGIA 1: CDN (Solo funciona para el día actual) ===
    if fecha_str == hoy_str:
        try:
            url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
            data = requests.get(url, timeout=5).json()
            for g in data['scoreboard']['games']:
                games_list.append({
                    'home': g['homeTeam']['teamTricode'],
                    'away': g['awayTeam']['teamTricode'],
                    'time': g['gameStatusText'],
                    'id': g['gameId'],
                    'source': 'CDN (Vivo)'
                })
            return games_list
        except:
            pass # Si falla, pasamos a la estrategia 2

    # === ESTRATEGIA 2: API OFICIAL (Para historial o futuro) ===
    try:
        # Headers mínimos a veces funcionan mejor que los complejos cuando hay bloqueo
        headers = {
            'User-Agent': 'Mozilla/5.0',
            'Referer': 'https://www.nba.com/'
        }
        board = scoreboardv2.ScoreboardV2(game_date=fecha_str, headers=headers, timeout=10)
        games_df = board.game_header.get_data_frames()[0]
        line_score = board.line_score.get_data_frames()[0]
        
        if games_df.empty: return []

        for _, game in games_df.iterrows():
            try:
                h_id, v_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
                h_abbr = line_score[line_score['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].values[0]
                v_abbr = line_score[line_score['TEAM_ID'] == v_id]['TEAM_ABBREVIATION'].values[0]
                games_list.append({
                    'home': h_abbr, 'away': v_abbr, 
                    'time': game['GAME_STATUS_TEXT'], 
                    'id': game['GAME_ID'],
                    'source': 'API (Hist)'
                })
            except: continue
    except Exception:
        return [] # Retorna vacío si falla la conexión
        
    return games_list

# --- 5. MOTORES DE IA ---
def predecir_victoria_equipo(df_teams, home, away):
    if df_teams is None: return 50.0
    stats_h = df_teams[df_teams['TEAM_ABBREVIATION'] == home].sort_values('GAME_DATE').tail(5)
    stats_a = df_teams[df_teams['TEAM_ABBREVIATION'] == away].sort_values('GAME_DATE').tail(5)
    if stats_h.empty or stats_a.empty: return 50.0
    
    momento_h = stats_h['PLUS_MINUS'].mean() + 3.5
    momento_a = stats_a['PLUS_MINUS'].mean()
    diff = momento_h - momento_a
    return 1 / (1 + np.exp(-0.15 * diff)) * 100

def predict_player_performance(df, player_name, line, is_home):
    p_df = df[df['PLAYER_NAME'] == player_name].sort_values('GAME_DATE')
    if len(p_df) < 5: return None, 0, None
    p_df['L5_PTS'] = p_df['PTS'].rolling(5).mean().shift(1)
    p_df['L5_MIN'] = p_df['MIN'].rolling(5).mean().shift(1)
    p_df = p_df.dropna()
    
    X = p_df[['L5_PTS', 'L5_MIN']]
    y = p_df['PTS']
    model = xgb.XGBRegressor(objective='reg:absoluteerror', n_estimators=150)
    model.fit(X, y)
    
    last = p_df.iloc[-1]
    input_df = pd.DataFrame({'L5_PTS': [last['L5_PTS']], 'L5_MIN': [last['L5_MIN']]})
    pred = model.predict(input_df)[0]
    mae = mean_absolute_error(y, model.predict(X))
    return pred, mae, p_df.tail(10)

# --- 6. INTERFAZ PRINCIPAL ---
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/1/1e/FanDuel_Logo.png", width=180)
st.sidebar.markdown("### ⚙️ Configuración")

# CALENDARIO
fecha_sel = st.sidebar.date_input("📅 Fecha", datetime.date.today())

df_players, df_teams = load_data()
team_info = get_nba_teams_info()

if df_players is None:
    st.error("⚠️ Faltan datos. Ejecuta data_loader.py")
else:
    col_izq, col_der = st.columns([1.2, 3])
    
    # --- LISTA DE JUEGOS ---
    with col_izq:
        st.markdown(f"**Juegos: {fecha_sel.strftime('%d-%m-%Y')}**")
        
        # Llamada a la función híbrida
        games = get_games_hybrid(fecha_sel)
        
        if not games:
            st.warning(f"No se encontraron datos para {fecha_sel}.")
            st.caption("Nota: Si estás bloqueado por la NBA, prueba seleccionando la fecha de HOY (usa servidor CDN alternativo).")
        else:
            for g in games:
                h_meta = team_info.get(g['home'], {'full_name': g['home']})
                a_meta = team_info.get(g['away'], {'full_name': g['away']})
                prob_h = predecir_victoria_equipo(df_teams, g['home'], g['away'])
                prob_a = 100 - prob_h
                
                color_h = "#4CAF50" if prob_h > 50 else "#888"
                color_a = "#4CAF50" if prob_a > 50 else "#888"
                
                status = g['time']
                if "Final" in status: status_html = f"<span class='status-final'>🔴 FINAL</span>"
                elif "pm" in status or "am" in status or "ET" in status: status_html = f"<span class='status-sched'>🕒 {status}</span>"
                else: status_html = f"<span class='status-live'>🟢 VIVO: {status}</span>"

                with st.container():
                    st.markdown(f"""
                    <div class="game-card-list">
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                            <span class="team-name-list">{a_meta['full_name']}</span>
                            <span class="win-prob" style="color:{color_a}">{prob_a:.0f}%</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                            <span class="team-name-list">{h_meta['full_name']}</span>
                            <span class="win-prob" style="color:{color_h}">{prob_h:.0f}%</span>
                        </div>
                        <div style="border-top:1px solid #333; paddingTop:5px; font-size:11px;">
                            {status_html}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    if st.button("Analizar ➡️", key=g['id']):
                        st.session_state.selected_game = g
                        st.session_state.selected_player = None
                        st.rerun()

    # --- DASHBOARD DERECHO ---
    with col_der:
        game = st.session_state.selected_game
        if not game:
            st.info("Selecciona un partido.")
        else:
            h_meta = team_info.get(game['home'], {'full_name': game['home'], 'logo': ''})
            a_meta = team_info.get(game['away'], {'full_name': game['away'], 'logo': ''})
            
            c1, c2, c3 = st.columns([1, 0.5, 1])
            with c1:
                if a_meta['logo']: st.image(a_meta['logo'], width=80)
                st.markdown(f"### {a_meta['full_name']}")
            with c2: st.markdown("<h2 style='text-align:center; color:#555;'>VS</h2>", unsafe_allow_html=True)
            with c3:
                if h_meta['logo']: st.image(h_meta['logo'], width=80)
                st.markdown(f"### {h_meta['full_name']}")
            
            st.markdown("---")
            st.subheader("⭐ Plantillas")
            
            roster_a = df_players[df_players['TEAM_ABBREVIATION'] == game['away']].sort_values('MIN', ascending=False)['PLAYER_NAME'].unique()[:8]
            roster_h = df_players[df_players['TEAM_ABBREVIATION'] == game['home']].sort_values('MIN', ascending=False)['PLAYER_NAME'].unique()[:8]
            
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                for p in roster_a:
                    if st.button(f"{p}", key=f"btn_{p}"): st.session_state.selected_player = {"name": p, "team": game['away'], "is_home": False}
            with c_r2:
                for p in roster_h:
                    if st.button(f"{p}", key=f"btn_{p}"): st.session_state.selected_player = {"name": p, "team": game['home'], "is_home": True}
            
            if st.session_state.selected_player:
                p = st.session_state.selected_player
                st.markdown("---")
                st.markdown(f"### 🤖 Predicción: {p['name']}")
                
                c_in, c_out = st.columns([1, 2])
                with c_in:
                    linea = st.number_input("Línea", value=20.5)
                    pred, err, hist = predict_player_performance(df_players, p['name'], linea, p['is_home'])
                with c_out:
                    if pred:
                        diff = pred - linea
                        if diff > 1.5: txt, col = "OVER", "#4CAF50"
                        elif diff < -1.5: txt, col = "UNDER", "#FF5252"
                        else: txt, col = "RIESGO", "#FFC107"
                        st.markdown(f"""
                        <div class="metric-box" style="border-left: 5px solid {col};">
                            <h2 style="margin:0; color:white;">{pred:.1f} Pts</h2>
                            <h3 style="color:{col}; margin:0;">{txt}</h3>
                            <small>Diff: {abs(diff):.1f}</small>
                        </div>""", unsafe_allow_html=True)
                
                if hist is not None:
                    st.caption("Tendencia")
                    chart = hist[['GAME_DATE', 'PTS']].set_index('GAME_DATE')
                    chart['Línea'] = linea
                    st.line_chart(chart, color=["#00A6EA", "#FF5252"])