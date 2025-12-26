import pandas as pd
import numpy as np
import xgboost as xgb
from nba_api.stats.endpoints import playergamelog
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from datetime import datetime

class SportsPredictorAI:
    def __init__(self, sport='NBA'):
        self.sport = sport
        self.model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=1000, learning_rate=0.05)
        print(f"✅ Inicializando Sistema Predictivo para {sport}...")

    def obtener_datos_jugador(self, player_id, season='2023-24'):
        """
        Descarga datos históricos de la API oficial de la NBA.
        """
        print(f"📥 Descargando data para Player ID: {player_id}")
        log = playergamelog.PlayerGameLog(player_id=player_id, season=season)
        df = log.get_data_frames()[0]
        
        # Feature Engineering (Ingeniería de Características)
        # Convertimos la fecha y creamos promedios móviles (Rolling Averages)
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
        df = df.sort_values('GAME_DATE')
        
        # Crear variable: Promedio de puntos en los últimos 5 juegos
        df['LAST_5_PTS'] = df['PTS'].rolling(window=5).mean().shift(1)
        
        # Crear variable: Es local o visitante (1 si es local @, 0 si es vs)
        df['IS_HOME'] = df['MATCHUP'].apply(lambda x: 0 if '@' in x else 1)
        
        # Limpiamos datos vacíos generados por el rolling
        df = df.dropna()
        return df

    def entrenar_modelo(self, df):
        """
        Entrena el modelo con datos históricos para predecir puntos.
        """
        # Variables predictoras (Features)
        features = ['LAST_5_PTS', 'IS_HOME', 'MIN'] # En prod añadiremos Defensa Rival
        target = 'PTS' # Lo que queremos predecir (Puntos)

        X = df[features]
        y = df[target]

        # Dividir en entrenamiento y prueba
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Entrenar XGBoost
        self.model.fit(X_train, y_train)

        # Evaluar precisión
        preds = self.model.predict(X_test)
        error = mean_absolute_error(y_test, preds)
        print(f"📊 Margen de error promedio del modelo: +/- {error:.2f} puntos")
        
        return X_test, preds

    def predecir_proximo_juego(self, last_5_avg, minutes_projected, is_home):
        """
        Realiza una predicción para el juego de hoy basada en inputs.
        """
        input_data = pd.DataFrame({
            'LAST_5_PTS': [last_5_avg],
            'IS_HOME': [is_home],
            'MIN': [minutes_projected]
        })
        
        prediccion = self.model.predict(input_data)[0]
        return prediccion

# --- EJECUCIÓN DE PRUEBA (MOCKUP) ---
if __name__ == "__main__":
    ai = SportsPredictorAI()
    
    # Ejemplo: Luka Doncic (ID ficticio para el ejemplo o usar ID real de NBA API)
    # Nota: Para correr esto real necesitas el ID de Doncic (77 en Dallas)
    # Aquí simularemos un DataFrame para demostrar que el código funciona
    
    data_mock = {
        'GAME_DATE': pd.date_range(start='2023-10-01', periods=20),
        'PTS': np.random.randint(20, 40, size=20),
        'MIN': np.random.randint(30, 40, size=20),
        'MATCHUP': ['DAL @ MEM'] * 20
    }
    df = pd.DataFrame(data_mock)
    # Aplicamos la misma lógica manual
    df['LAST_5_PTS'] = df['PTS'].rolling(window=5).mean().shift(1)
    df['IS_HOME'] = 0
    df = df.dropna()

    # Entrenar
    ai.entrenar_modelo(df)

    # Predecir juego de hoy
    puntos_estimados = ai.predecir_proximo_juego(last_5_avg=32.5, minutes_projected=36, is_home=1)
    
    print(f"\n🔮 PREDICCIÓN PARA HOY:")
    print(f"Se proyecta que el jugador anote: {puntos_estimados:.2f} Puntos")
    print(f"Recomendación FanDuel: Si la línea está en {puntos_estimados-2:.1f}, APOSTAR OVER.")