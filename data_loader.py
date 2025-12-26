import pandas as pd
import time
from nba_api.stats.endpoints import leaguedashplayerstats, playergamelog, leaguegamelog

print("🚀 INICIANDO BETMASTER DATA ENGINE V2...")

def descargar_equipos():
    print("🏢 Descargando historial de EQUIPOS (Win/Loss)...")
    try:
        # Descargamos todos los juegos de la temporada para todos los equipos
        game_log = leaguegamelog.LeagueGameLog(season='2025-26', player_or_team_abbreviation='T')
        df_teams = game_log.get_data_frames()[0]
        
        # Guardamos
        df_teams.to_csv('nba_teams_2025.csv', index=False)
        print(f"✅ Datos de equipos guardados ({len(df_teams)} registros).")
    except Exception as e:
        print(f"❌ Error descargando equipos: {e}")

def descargar_jugadores():
    print("🏃 Descargando historial de JUGADORES...")
    stats = leaguedashplayerstats.LeagueDashPlayerStats(season='2025-26')
    df_general = stats.get_data_frames()[0]
    
    # Filtro: Jugadores con más de 15 min promedio (Para ir más rápido y filtrar banca profunda)
    df_top = df_general[df_general['MIN'] > 15].copy()
    print(f"📋 Procesando {len(df_top)} jugadores relevantes...")
    
    base_de_datos = pd.DataFrame()
    contador = 0
    
    for _, player in df_top.iterrows():
        contador += 1
        print(f"   [{contador}/{len(df_top)}] {player['PLAYER_NAME']}...")
        try:
            time.sleep(0.5) # Pausa anti-ban
            gamelog = playergamelog.PlayerGameLog(player_id=player['PLAYER_ID'], season='2025-26')
            df_log = gamelog.get_data_frames()[0]
            df_log['PLAYER_NAME'] = player['PLAYER_NAME']
            base_de_datos = pd.concat([base_de_datos, df_log])
        except:
            pass

    base_de_datos.to_csv('nba_data_full.csv', index=False)
    print("✅ Datos de jugadores guardados.")

if __name__ == "__main__":
    descargar_equipos()   # <--- NUEVO
    descargar_jugadores() # <--- YA LO TENÍAS
    print("\n🏁 ACTUALIZACIÓN DE BASE DE DATOS COMPLETADA.")