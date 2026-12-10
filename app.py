import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Energy Home Analytics", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.block-container {padding-top: 1.5rem;}
h1, h2, h3 {color: #16324f;}
[data-testid="stMetric"] {background: white; padding: 14px; border-radius: 12px; border: 1px solid #e7edf4;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def cargar_datos(archivo):
    return pd.read_csv(archivo)

@st.cache_data
def preparar_datos(df_original):
    df = df_original.copy()
    numericas = ["superficie_m2", "horas_aire_acondicionado_dia",
                 "consumo_mensual_kwh", "costo_estimado_mxn"]
    for col in numericas:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        limite_inf = max(0, q1 - 1.5 * iqr)
        limite_sup = q3 + 1.5 * iqr
        df[col] = df[col].clip(limite_inf, limite_sup)
    return df

st.title("⚡ ENERGY HOME ANALYTICS")
st.subheader("Consumo y eficiencia energética en hogares")
st.write("Explora qué características del hogar se relacionan con el consumo eléctrico y descubre perfiles de consumo para orientar recomendaciones de eficiencia.")

with st.sidebar:
    st.header("Panel de control")
    archivo = st.file_uploader("Carga el dataset CSV", type=["csv"])
    st.caption("Usa dataset_consumo_energetico_hogares.csv")
    st.divider()
    st.markdown("**Filtros de análisis**")

if archivo is not None:
    df_raw = cargar_datos(archivo)
else:
    try:
        df_raw = pd.read_csv("dataset_consumo_energetico_hogares.csv")
        st.sidebar.success("Dataset local cargado.")
    except FileNotFoundError:
        st.info("Carga el archivo CSV desde el panel lateral para comenzar.")
        st.stop()

df = preparar_datos(df_raw)

# Segmentación equivalente al análisis U5: variables estandarizadas y K-means k=3.
variables_cluster = [
    "habitantes", "superficie_m2", "electrodomesticos",
    "tiene_aire_acondicionado", "temperatura_promedio_c",
    "paneles_solares", "horas_aire_acondicionado_dia",
    "consumo_mensual_kwh"
]
scaler = StandardScaler()
X = scaler.fit_transform(df[variables_cluster])
modelo = KMeans(n_clusters=3, random_state=42, n_init=20)
df["segmento"] = modelo.fit_predict(X)

with st.sidebar:
    opciones_ac = st.multiselect("Aire acondicionado", [0, 1], default=[0, 1],
                                 format_func=lambda x: "Con aire" if x == 1 else "Sin aire")
    opciones_solar = st.multiselect("Paneles solares", [0, 1], default=[0, 1],
                                    format_func=lambda x: "Con paneles" if x == 1 else "Sin paneles")
    segmentos = sorted(df["segmento"].unique().tolist())
    opciones_segmento = st.multiselect("Segmentos K-means", segmentos, default=segmentos)
    consumo_max = int(np.ceil(df["consumo_mensual_kwh"].max() / 50) * 50)
    rango_consumo = st.slider("Consumo mensual (kWh)", 0, max(consumo_max, 500),
                              (0, max(consumo_max, 500)), step=25)

filtrado = df[
    df["tiene_aire_acondicionado"].isin(opciones_ac)
    & df["paneles_solares"].isin(opciones_solar)
    & df["segmento"].isin(opciones_segmento)
    & df["consumo_mensual_kwh"].between(rango_consumo[0], rango_consumo[1])
].copy()

if filtrado.empty:
    st.warning("No hay hogares que coincidan con los filtros. Amplía los criterios.")
    st.stop()

total = len(filtrado)
media = filtrado["consumo_mensual_kwh"].mean()
mediana = filtrado["consumo_mensual_kwh"].median()
costo = filtrado["costo_estimado_mxn"].mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Hogares analizados", f"{total:,}")
m2.metric("Consumo promedio", f"{media:,.1f} kWh")
m3.metric("Consumo mediano", f"{mediana:,.1f} kWh")
m4.metric("Costo estimado promedio", f"${costo:,.2f} MXN")

st.divider()
st.header("1. ¿Cómo se distribuye el consumo?")
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(filtrado, x="consumo_mensual_kwh", nbins=25,
                       title="Distribución del consumo mensual",
                       labels={"consumo_mensual_kwh":"Consumo mensual (kWh)"})
    st.plotly_chart(fig, use_container_width=True)
with c2:
    resumen_ac = filtrado.groupby("tiene_aire_acondicionado", as_index=False)["consumo_mensual_kwh"].mean()
    resumen_ac["tipo"] = resumen_ac["tiene_aire_acondicionado"].map({0:"Sin aire acondicionado",1:"Con aire acondicionado"})
    fig = px.bar(resumen_ac, x="tipo", y="consumo_mensual_kwh", color="tipo",
                 title="Consumo promedio según aire acondicionado",
                 labels={"tipo":"Tipo de hogar","consumo_mensual_kwh":"Consumo promedio (kWh)"})
    st.plotly_chart(fig, use_container_width=True)

st.header("2. Uso del aire acondicionado y consumo")
fig = px.scatter(filtrado, x="horas_aire_acondicionado_dia", y="consumo_mensual_kwh",
                 color="segmento", trendline="ols",
                 labels={"horas_aire_acondicionado_dia":"Horas de aire acondicionado al día",
                         "consumo_mensual_kwh":"Consumo mensual (kWh)", "segmento":"Segmento"},
                 title="Relación entre horas de uso y consumo")
st.plotly_chart(fig, use_container_width=True)
st.caption("En el análisis U4 se obtuvo r = 0.579 y R² = 0.335: relación positiva moderada; asociación no significa causalidad.")

st.header("3. Perfiles de hogares: segmentación K-means")
perfil = df.groupby("segmento").agg(
    hogares=("id_hogar","count"),
    habitantes=("habitantes","mean"),
    superficie_m2=("superficie_m2","mean"),
    horas_aire=("horas_aire_acondicionado_dia","mean"),
    consumo_kwh=("consumo_mensual_kwh","mean"),
    paneles_solares=("paneles_solares","mean"),
    aire_acondicionado=("tiene_aire_acondicionado","mean")
).reset_index()
st.dataframe(perfil.round(2), use_container_width=True, hide_index=True)

fig = px.scatter(filtrado, x="horas_aire_acondicionado_dia", y="consumo_mensual_kwh",
                 color=filtrado["segmento"].astype(str), hover_data=["habitantes","superficie_m2","paneles_solares"],
                 labels={"x":"Horas de aire acondicionado","y":"Consumo mensual (kWh)","color":"Segmento"},
                 title="Mapa de perfiles de consumo")
st.plotly_chart(fig, use_container_width=True)

st.header("4. Hallazgos y recomendaciones")
st.markdown("""
- **Aire acondicionado:** en los datos analizados, los hogares con aire acondicionado presentan un consumo promedio mayor. Se recomienda ajustar la temperatura, usar temporizadores y mejorar el aislamiento térmico.
- **Horas de uso:** la correlación de Pearson observada (r = 0.579) muestra una asociación positiva moderada entre las horas diarias de uso y el consumo mensual.
- **Paneles solares:** conviene comparar el consumo y el costo estimado de hogares con y sin paneles, considerando que estos datos son simulados.
- **Segmentación:** los tres grupos permiten adaptar recomendaciones: reducir consumos innecesarios en hogares sin aire; optimizar horarios y revisar hábitos en hogares con paneles; y priorizar medidas de climatización eficiente en hogares con mayor uso de aire acondicionado.
""")

st.info("Este proyecto utiliza un conjunto de datos sintético con fines académicos. Los costos son estimaciones simuladas y no representan una tarifa oficial de CFE.")
with st.expander("Ver datos filtrados"):
    st.dataframe(filtrado, use_container_width=True)
st.download_button("Descargar datos filtrados", filtrado.to_csv(index=False).encode("utf-8"),
                   file_name="energy_home_datos_filtrados.csv", mime="text/csv")
st.caption("ENERGY HOME ANALYTICS | Proyecto académico INC-2505")
