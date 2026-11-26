import streamlit as st
import pandas as pd
import joblib
import numpy as np
import inspect

st.set_page_config(
    page_title="Symulator What-If | Inżynieria Ruchu",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS: Rozciągnięcie paska pogody na 100% szerokości panelu
#i powiększenie ikon dla idealnego wyrównania z suwakami powyżej
st.markdown(
    """
    <style>
    div.stElementContainer:has(div[data-testid="stButtonGroup"]),
    div[data-testid="stButtonGroup"] {
        width: 100% !important;
    }
    /* Podniesienie całej sekcji "Warunki pogodowe" bliżej suwaków i przełączników powyżej */
    div.stElementContainer:has(div[data-testid="stButtonGroup"]) {
        margin-top: -20px !important;
    }
    div[data-baseweb="button-group"] {
        width: 100% !important;
        height: auto !important;
        max-height: none !important;
        display: flex !important;
    }
    div[data-baseweb="button-group"] > * {
        flex: 1 1 0% !important;
        height: auto !important;
        max-height: none !important;
    }
    div[data-testid="stButtonGroup"] button,
    div[data-baseweb="button-group"] button,
    button[data-testid^="stBaseButton-segmented_control"] {
        width: 100% !important;
        flex: 1 1 0% !important;
        height: 68px !important;
        min-height: 68px !important;
        max-height: none !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: visible !important;
        line-height: 1.25 !important;
    }
    /* Zdjęcie ograniczeń wysokości (max-height) i przycinania (overflow: hidden)
       ze WSZYSTKICH zagnieżdżonych kontenerów wewnątrz przycisków */
    div[data-testid="stButtonGroup"] button *,
    div[data-baseweb="button-group"] button *,
    button[data-testid^="stBaseButton-segmented_control"] * {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: auto !important;
        height: auto !important;
        min-height: 0 !important;
        max-height: none !important;
        max-width: none !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: nowrap !important;
        -webkit-line-clamp: unset !important;
        -webkit-box-orient: initial !important;
        font-size: 2rem !important;
        line-height: 1.25 !important;
    }
    /* Wyrównanie rozmiaru etykiety "Warunki pogodowe" do nagłówków kolumn (1rem) */
    div.stElementContainer:has(div[data-testid="stButtonGroup"]) label[data-testid="stWidgetLabel"],
    div.stElementContainer:has(div[data-testid="stButtonGroup"]) label[data-testid="stWidgetLabel"] p,
    div[data-testid="stButtonGroup"] label[data-testid="stWidgetLabel"],
    div[data-testid="stButtonGroup"] label[data-testid="stWidgetLabel"] p {
        font-size: 1rem !important;
        margin-bottom: 4px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Słownik ikon pogodowych
WEATHER_OPTIONS = {
    5:  {"icon": "☁️",  "label": "Pochmurno (Cloudy)"},
    6:  {"icon": "💨", "label": "Pochmurno i wietrznie (Cloudy / Windy)"},
    14: {"icon": "🌫️", "label": "Mgła i wietrznie (Fog / Windy)"},
    78: {"icon": "🌁",  "label": "Płytka mgła i wiatr (Shallow Fog / Windy)"},
    83: {"icon": "🏭",  "label": "Ograniczona widoczność / Dym (Smoke)"},
    89: {"icon": "🌨️", "label": "Śnieg z deszczem i wiatr (Snow and Sleet / Windy)"},
    96: {"icon": "⛈️", "label": "Burza z wiatrem (Thunder / Windy)"},
}

# Tekst podpowiedzi wyświetlany po najechaniu na ikonę zapytania obok paska pogody
WEATHER_HELP_TEXT = "\n".join(
    [f"{info['icon']} — {info['label']} (kod {code})" for code, info in WEATHER_OPTIONS.items()]
)

# Wymagana definicja klasy dla autorskiego modelu,
# aby Python mógł go odpakować z pliku .joblib
class CustomNewtonGBM:
    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3, n_classes=4, class_weight='balanced'):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_classes = n_classes
        self.class_weight = class_weight
        self.trees = [[] for _ in range(self.n_classes)]
        self.init_logits = None

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def predict_proba(self, X):
        X_arr = np.array(X)
        N = len(X_arr)
        current_logits = np.tile(self.init_logits, (N, 1))

        for k in range(self.n_classes):
            for tree in self.trees[k]:
                current_logits[:, k] += self.learning_rate * tree.predict(X_arr)

        return self._softmax(current_logits)

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

# Ładowanie modeli i danych
@st.cache_resource
def load_xgboost():
    try:
        return joblib.load('xgboost_model.joblib')
    except Exception:
        return None

@st.cache_resource
def load_lightgbm():
    try:
        return joblib.load('lightgbm_model.joblib')
    except Exception:
        return None

@st.cache_resource
def load_random_forest():
    try:
        return joblib.load('random_forest_model.joblib')
    except Exception:
        return None

@st.cache_resource
def load_custom_gbm():
    try:
        return joblib.load('custom_gbm_model.joblib')
    except Exception:
        return None

@st.cache_data
def load_presets():
    try:
        return pd.read_csv('map_presets.csv')
    except Exception:
        return pd.DataFrame()

xgb_model = load_xgboost()
lgb_model = load_lightgbm()
rf_model = load_random_forest()
custom_model = load_custom_gbm()
presets_df = load_presets()

# Ukrywamy prawdziwy target, bo aplikacja policzy go sobie sama na żywo
if not presets_df.empty and 'Target_Severity' in presets_df.columns:
    display_df = presets_df.drop(columns=['Target_Severity'])
else:
    display_df = presets_df.copy()

# Panel Boczny
with st.sidebar:
    st.title("Panel Sterowania", anchor=False)

    st.header("1. Wybór Silnika AI", anchor=False)
    model_choice = st.selectbox(
        "Wybierz architekturę:",
        [
            "XGBoost (Level-wise)",
            "LightGBM (Leaf-wise)",
            "Random Forest (Baseline)",
            "Autorski Newton GBM"
        ],
        label_visibility="collapsed"
    )

    # Przełączanie wskaźnika w pamięci na wybrany model
    if model_choice == "XGBoost (Level-wise)":
        active_model = xgb_model
    elif model_choice == "LightGBM (Leaf-wise)":
        active_model = lgb_model
    elif model_choice == "Random Forest (Baseline)":
        active_model = rf_model
    else:
        active_model = custom_model

    st.header("2. Wybór Przypadku Zdarzenia", anchor=False)
    if not display_df.empty:
        preset_options = [f"Zdarzenie {i}" for i in range(len(display_df))]
        selected_preset_name = st.selectbox("Wybierz punkt z mapy:", preset_options, label_visibility="collapsed")

        selected_idx = int(selected_preset_name.split(" ")[1])
        current_data = display_df.iloc[selected_idx].to_dict()
    else:
        st.error("Brak pliku map_presets.csv. Uruchom skrypt eksportujący w Jupyter Notebook!")
        selected_idx = 0
        current_data = {}

    st.markdown("---")

    with st.expander("O Symulatorze", expanded=False):
        st.markdown("""
        **Cel Narzędzia:**  
        Aplikacja służy jako analityczny system wspomagania decyzji dla inżynierów ruchu i zarządców infrastruktury, pozwalając na optymalizację inwestycji w bezpieczeństwo drogowe.
        
        **Zasada Działania:**  
        System integruje dane przestrzenne z wyuczonymi modelami uczenia maszynowego. Po wybraniu przez użytkownika zidentyfikowanego zdażenia z mapy, silnik AI ewaluuje bazowe prawdopodobieństwo do jakiego typu wypadku doszło za pomocą danych warunków historycznych.
        
        **Symulacja "What-If":**  
        Rdzeniem aplikacji jest interaktywny panel testowania scenariuszy. Poprzez wirtualną modyfikację parametrów infrastruktury (np. instalacja sygnalizacji świetlnej, wytyczenie przejścia dla pieszych), użytkownik wymusza na modelu ponowną, natychmiastową predykcję. Pozwala to empirycznie oszacować stopień mitygacji ryzyka.
        
        **Wartość:**  
        Narzędzie demonstruje przejście od klasycznej analityki predykcyjnej do analityki preskryptywnej. Algorytmy ML nie pełnią tu jedynie roli biernych klasyfikatorów zagadnień, lecz aktywnie wspierają projektowanie bezpieczniejszej przestrzeni urbanistycznej.
        """)
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray; font-size: 14px;'>Zaprojektowane i wdrożone przez:<br><b>Mikołaj Góralczyk</b></div>",
        unsafe_allow_html=True
    )

# Główny ekran aplikacji
st.title("Interaktywny Symulator Zdarzeń Drogowych", anchor=False)

st.markdown(f"### Lokalizacja: {selected_preset_name if not display_df.empty else 'Brak'}")

# Rysowanie mapy na 100% szerokości
if current_data:
    map_data = pd.DataFrame({
        'lat': [current_data.get('Start_Lat', 0)],
        'lon': [current_data.get('Start_Lng', 0)]
    })
    st.map(map_data, zoom=12)

st.markdown("---")

# Horyzontalny podział na Panel i Wykres
col_panel, col_wykres = st.columns([1.2, 1])

# Kontrolki do konfiguracji
with col_panel:
    st.subheader("Panel Inżyniera", anchor=False)
    st.write("Modyfikuj parametry, by obserwować reakcję modelu na wykresie słupkowym.")

    if current_data:
        p_col1, p_col2 = st.columns(2)

        with p_col1:
            st.markdown("**Infrastruktura drogowa**")
            val_signal = int(current_data.get('Traffic_Signal', 0))
            val_stop = int(current_data.get('Stop', 0))
            val_crossing = int(current_data.get('Crossing', 0))
            val_weekend = int(current_data.get('Is_Weekend', 0))

            new_signal = st.toggle("Sygnalizacja Świetlna", value=bool(val_signal))
            new_stop = st.toggle("Znak Stop", value=bool(val_stop))
            new_crossing = st.toggle("Przejście dla Pieszych", value=bool(val_crossing))
            new_weekend = st.toggle("Weekend", value=bool(val_weekend))

        with p_col2:
            st.markdown("**Środowisko i Czas**")
            val_temp = float(current_data.get('Temperature_F', 50.0))
            val_weather = int(current_data.get('Weather_Condition', 5))
            val_hour = int(current_data.get('Hour', 12))

            new_temp = st.slider("Temperatura (F)", min_value=-30.0, max_value=120.0, value=val_temp, step=1.0)
            new_hour = st.slider("Godzina", min_value=0, max_value=23, value=val_hour, step=1)

        weather_codes = list(WEATHER_OPTIONS.keys())
        default_weather = val_weather if val_weather in WEATHER_OPTIONS else None

        # Nowoczesny poziomy pasek st.segmented_control (Streamlit >= 1.40)
        if hasattr(st, "segmented_control"):
            segmented_kwargs = {
                "options": weather_codes,
                "default": default_weather,
                "format_func": lambda code: WEATHER_OPTIONS[code]["icon"],
                "selection_mode": "single",
                "key": f"weather_bar_{selected_idx}",
                "help": WEATHER_HELP_TEXT,
            }
            if "width" in inspect.signature(st.segmented_control).parameters:
                segmented_kwargs["width"] = "stretch"

            selected_weather = st.segmented_control(
                "**Warunki pogodowe**",
                **segmented_kwargs
            )
            # Jeśli zdarzenie ma inny kod historyczny lub użytkownik odkliknął ikonę,
            # zachowujemy jego oryginalną wartość historyczną
            new_weather = selected_weather if selected_weather is not None else val_weather
        else:
            default_idx = weather_codes.index(val_weather) if val_weather in weather_codes else 0
            new_weather = st.radio(
                "**Warunki pogodowe**",
                options=weather_codes,
                index=default_idx,
                format_func=lambda code: WEATHER_OPTIONS[code]["icon"],
                horizontal=True,
                key=f"weather_bar_{selected_idx}",
                help=WEATHER_HELP_TEXT
            )

        # Czytelny podpis pod paskiem pokazujący aktualnie wybraną pogodę
        if new_weather in WEATHER_OPTIONS:
            active_info = WEATHER_OPTIONS[new_weather]
            st.caption(f"Wybrana pogoda: {active_info['icon']} **{active_info['label']}** (kod ML: {new_weather})")
        else:
            st.caption(
                f"Aktywna pogoda historyczna z presetu (kod ML: **{new_weather}**) — kliknij ikonę powyżej, aby zasymulować zmianę."
            )

        # Aktualizacja DataFrame'u pod spodem
        simulated_data = current_data.copy()
        simulated_data['Traffic_Signal'] = 1 if new_signal else 0
        simulated_data['Stop'] = 1 if new_stop else 0
        simulated_data['Crossing'] = 1 if new_crossing else 0
        simulated_data['Temperature_F'] = new_temp
        simulated_data['Weather_Condition'] = new_weather
        simulated_data['Hour'] = new_hour
        simulated_data['Is_Weekend'] = 1 if new_weekend else 0

        # Wymuszamy tę samą kolejność kolumn co w zbiorze treningowym
        input_df = pd.DataFrame([simulated_data])
        input_df = input_df[display_df.columns]
    else:
        st.warning("Brak danych do panelu.")
        input_df = None

# Wykres
with col_wykres:
    st.subheader("Wynik Symulacji", anchor=False)

    if active_model is None:
        st.error(f"Nie znaleziono pliku dla modelu: {model_choice}. Upewnij się, że wyeksportowałeś go z notatnika Jupyter!")
    elif input_df is not None:
        try:
            probabilities = active_model.predict_proba(input_df)[0]

            chart_data = pd.DataFrame({
                "Prawdopodobieństwo (%)": [p * 100 for p in probabilities],
                "Klasa": ["Severity 1", "Severity 2", "Severity 3", "Severity 4"]
            }).set_index("Klasa")

            predicted_class_idx = np.argmax(probabilities)
            predicted_class_name = f"Severity {predicted_class_idx + 1}"

            # Dynamiczny kolor tekstu (Czerwony dla Sev4, Zielony dla Sev1)
            if predicted_class_idx == 3:
                color = "#ff4b4b"
            elif predicted_class_idx == 2:
                color = "#ffa500"
            else:
                color = "#00cc66"

            st.markdown(
                f"### Najbardziej prawdopodobny scenariusz:<br>**<span style='color:{color}'>{predicted_class_name}</span>**",
                unsafe_allow_html=True
            )

            st.bar_chart(chart_data, height=250)

        except Exception as e:
            st.error(f"Wystąpił błąd podczas predykcji. Szczegóły: {e}")

# Dane historyczne zdarzenia
st.markdown("---")
st.subheader(
    f"Oryginalne Statystyki Wybranego Zdarzenia ({selected_preset_name if not display_df.empty else 'Brak'})",
    anchor=False
)
st.caption(
    "Historyczny punkt odniesienia z danych testowych (przed modyfikacjami w Panelu Inżyniera). "
    "Pozwala ocenić trafność bazowej estymacji wybranego modelu oraz zmierzyć efekt symulacji What-If."
)

if current_data:
    # Funkcja pomocnicza do kolorowania klas Severity spójnie z wykresem powyżej
    def get_severity_color(sev_num):
        if sev_num == 4:
            return "#ff4b4b"
        elif sev_num == 3:
            return "#ffa500"
        return "#00cc66"

    # Odczyt prawdziwej klasy Severity z oryginalnego pliku presets_df
    has_true_target = (
        not presets_df.empty
        and 'Target_Severity' in presets_df.columns
        and pd.notna(presets_df.iloc[selected_idx]['Target_Severity'])
    )

    if has_true_target:
        # Obsługa kodowania 0-3 (XGBoost) oraz ewentualnego 1-4
        sev_offset = 1 if int(presets_df['Target_Severity'].min()) == 0 else 0
        orig_sev_num = int(presets_df.iloc[selected_idx]['Target_Severity']) + sev_offset
        orig_sev_label = f"Severity {orig_sev_num}"
        orig_sev_color = get_severity_color(orig_sev_num)
    else:
        orig_sev_num = None
        orig_sev_label = "Brak danych w CSV"
        orig_sev_color = "#888888"

    # Obliczenie bazowej predykcji modelu na NIEMODYFIKOWANYCH danych historycznych
    base_pred_num = None
    base_pred_prob = None
    base_sev4_prob = None
    sim_sev4_prob = None

    if active_model is not None:
        try:
            base_input_df = display_df.iloc[[selected_idx]]
            base_probs = active_model.predict_proba(base_input_df)[0]
            base_pred_idx = int(np.argmax(base_probs))
            base_pred_num = base_pred_idx + 1
            base_pred_prob = float(base_probs[base_pred_idx]) * 100.0
            base_sev4_prob = float(base_probs[3]) * 100.0

            if input_df is not None:
                sim_probs = active_model.predict_proba(input_df)[0]
                sim_sev4_prob = float(sim_probs[3]) * 100.0
        except Exception:
            pass

    # Funkcja pomocnicza do czytelnego wyświetlania flag oraz wykrywania zmian
    def fmt_bool_status(orig_val, sim_val):
        base_str = "✅ Tak" if orig_val else "❌ Nie"
        if bool(orig_val) != bool(sim_val):
            return f"{base_str} *(zmieniono)*"
        return base_str

    with st.container(border=True):
        h_col1, h_col2, h_col3 = st.columns([1.1, 1, 1.2])

        # Kolumna 1: Prawdziwy wynik vs Bazowa estymacja modelu
        with h_col1:
            st.markdown("**Wynik Rzeczywisty vs Estymacja**")
            st.markdown(
                f"Historyczne Severity: **<span style='color:{orig_sev_color}; font-size: 1.15rem;'>{orig_sev_label}</span>**",
                unsafe_allow_html=True
            )

            if base_pred_num is not None:
                base_color = get_severity_color(base_pred_num)
                st.markdown(
                    f"Bazowa predykcja modelu: **<span style='color:{base_color};'>Severity {base_pred_num}</span>** ({base_pred_prob:.1f}%)",
                    unsafe_allow_html=True
                )
                if orig_sev_num is not None:
                    if base_pred_num == orig_sev_num:
                        st.markdown("Trafność bazowa: :green[**Zgodna z rzeczywistością**]")
                    else:
                        st.markdown("Trafność bazowa: :orange[**Rozbieżna z rzeczywistością**]")

                # Pokazanie zmiany ryzyka najcięższej klasy (Severity 4) po edycji suwaków
                if base_sev4_prob is not None and sim_sev4_prob is not None:
                    base_sev4_r = round(base_sev4_prob, 1)
                    sim_sev4_r = round(sim_sev4_prob, 1)
                    delta_sev4 = round(sim_sev4_r - base_sev4_r, 1)
                    if abs(delta_sev4) >= 0.1:
                        sign = "+" if delta_sev4 > 0 else ""
                        delta_color = "red" if delta_sev4 > 0 else "green"
                        st.markdown(
                            f"Zmiana ryzyka Sev. 4 (What-If): :{delta_color}[**{sign}{delta_sev4:.1f} p.p.**] "
                            f"*(baza: {base_sev4_r:.1f}% → teraz: {sim_sev4_r:.1f}%)*"
                        )
                    else:
                        st.markdown(f"Bazowe ryzyko Severity 4: **{base_sev4_r:.1f}%**")
            else:
                st.caption("Brak załadowanego modelu do porównania estymacji bazowej.")

        # Kolumna 2: Oryginalna infrastruktura
        with h_col2:
            st.markdown("**Oryginalna Infrastruktura**")
            st.markdown(f"- Sygnalizacja świetlna: {fmt_bool_status(val_signal, new_signal)}")
            st.markdown(f"- Znak Stop: {fmt_bool_status(val_stop, new_stop)}")
            st.markdown(f"- Przejście dla pieszych: {fmt_bool_status(val_crossing, new_crossing)}")
            st.markdown(f"- Weekend: {fmt_bool_status(val_weekend, new_weekend)}")

        # Kolumna 3: Oryginalne środowisko i czas
        with h_col3:
            st.markdown("**Oryginalne Środowisko i Kontekst**")
            temp_c = (val_temp - 32.0) * 5.0 / 9.0
            temp_changed = " *(zmieniono)*" if abs(new_temp - val_temp) >= 0.5 else ""
            hour_changed = " *(zmieniono)*" if int(new_hour) != int(val_hour) else ""
            weather_changed = " *(zmieniono)*" if int(new_weather) != int(val_weather) else ""

            if val_weather in WEATHER_OPTIONS:
                orig_w_info = WEATHER_OPTIONS[val_weather]
                orig_weather_str = f"{orig_w_info['icon']} {orig_w_info['label']} (kod {val_weather})"
            else:
                orig_weather_str = f"Kod ML: {val_weather}"

            st.markdown(f"- Temperatura: **{val_temp:.1f} °F** ({temp_c:.1f} °C){temp_changed}")
            st.markdown(f"- Godzina zdarzenia: **{val_hour:02d}:00**{hour_changed}")
            st.markdown(f"- Pogoda: **{orig_weather_str}**{weather_changed}")

    # Dodatkowy rozwijany podgląd wszystkich surowych cech historycznych
    with st.expander("Podgląd pełnego wektora cech historycznych zdarzenia", expanded=False):
        st.dataframe(display_df.iloc[[selected_idx]], hide_index=True, use_container_width=True)
else:
    st.info("Brak wczytanych danych historycznych do wyświetlenia.")