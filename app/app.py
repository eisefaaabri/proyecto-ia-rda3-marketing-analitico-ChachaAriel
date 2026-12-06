"""Interfaz Streamlit: un formulario, la predicción de los dos modelos lado a lado y sus métricas de prueba."""
from __future__ import annotations

import html
import logging

import altair as alt
import pandas as pd
import streamlit as st

import servicio

log = logging.getLogger(__name__)

# Etiqueta visible de cada variable (el nombre original aparece en la ayuda)
CAMPOS = {
    "age": "Edad",
    "gender": "Género",
    "region": "Región",
    "follows_rockstar_socials": "¿Sigue las redes de Rockstar?",
    "willingness_to_pay_usd": "Cuánto pagaría por el juego (USD)",
    "primary_platform": "Plataforma principal",
    "favorite_previous_gta": "GTA anterior favorito",
    "years_following_gta6": "Años siguiendo GTA VI",
    "primary_info_source": "Dónde sigue las noticias",
    "trailer1_times_watched": "Veces que vio el primer tráiler",
    "most_anticipated_feature": "Lo que más espera",
    "hype_score_1to10": "Hype (1 a 10)",
    "confidence_rockstar_delivers_1to5": "Confianza en Rockstar (1 a 5)",
    "expected_firstweek_hours": "Horas de juego en la primera semana",
    "expects_release_delay": "¿Cree que se retrasará?",
    "worried_about_price": "¿Le preocupa el precio?",
    "hype_change_vs_6mo_ago": "Su hype frente a hace 6 meses",
    "overall_sentiment": "Opinión general",
}
GRUPOS = {
    "Perfil del fan": ["age", "gender", "region", "follows_rockstar_socials", "willingness_to_pay_usd"],
    "Plataforma e historial": ["primary_platform", "favorite_previous_gta", "years_following_gta6",
                               "primary_info_source", "trailer1_times_watched"],
    "Expectativas y opinión": ["most_anticipated_feature", "hype_score_1to10", "confidence_rockstar_delivers_1to5",
                               "expected_firstweek_hours", "expects_release_delay", "worried_about_price",
                               "hype_change_vs_6mo_ago", "overall_sentiment"],
}
DESLIZADORES = {"hype_score_1to10", "confidence_rockstar_delivers_1to5"}
# Traducción solo para mostrar; el modelo recibe siempre el valor original del dataset
TRADUCCION = {
    "Yes": "Sí", "No": "No",
    "Female": "Mujer", "Male": "Hombre", "Non-binary": "No binario", "Prefer not to say": "Prefiere no decirlo",
    "Africa": "África", "Asia-Pacific": "Asia-Pacífico", "Europe": "Europa", "Latin America": "Latinoamérica",
    "Middle East": "Medio Oriente", "North America": "Norteamérica",
    "Undecided": "Aún no lo decide", "Never played GTA": "Nunca ha jugado GTA",
    "Friends": "Amigos", "Gaming news sites": "Sitios de noticias de videojuegos",
    "Official Rockstar trailer": "Tráiler oficial de Rockstar",
    "Better driving physics": "Mejor física de conducción",
    "Deeper character customization": "Más personalización de personajes",
    "Dual protagonists (Jason & Lucia)": "Dos protagonistas (Jason y Lucia)",
    "Graphics & ray tracing": "Gráficos y ray tracing",
    "Improved police/AI systems": "Mejor policía e IA",
    "Map size & exploration": "Tamaño del mapa y exploración",
    "Online/multiplayer mode": "Modo online",
    "Open-world Vice City map": "Mapa abierto de Vice City",
    "Realistic economy & businesses": "Economía y negocios realistas",
    "Story & narrative depth": "Historia y narrativa",
    "Decreased": "Bajó", "Increased": "Subió", "Same": "Igual",
    "Neutral/Cautious": "Neutral o cauteloso", "Positive": "Positiva", "Very Positive": "Muy positiva",
}
CLASES = {  # nombre para mostrar y color de cada clase
    "Yes": ("Reservaría", "#3DDC97"),
    "Maybe": ("Indeciso", "#FFB547"),
    "No": ("No reservaría", "#FF6B81"),
}
SIN_EJEMPLO = "Valores típicos de la encuesta"

ESTILOS = """
<style>
.stMarkdown h1.titulo-app {
    font-size: clamp(1.9rem, 1.3rem + 2vw, 2.7rem); font-weight: 800; line-height: 1.1; padding: 0; margin: 0 0 .3rem;
    background: linear-gradient(90deg, #ff2e88, #a855f7 55%, #22d3ee);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent;
}
.stMarkdown div.clase-predicha { font-size: 1.9rem; font-weight: 800; line-height: 1.15; margin-top: .1rem; }
.stMarkdown div.clase-original { font-size: .9rem; opacity: .7; margin-bottom: .6rem; }
div[data-testid="stFormSubmitButton"] button {
    min-height: 2.9rem; font-weight: 700;
    transition: transform 140ms cubic-bezier(0.23, 1, 0.32, 1), box-shadow 140ms cubic-bezier(0.23, 1, 0.32, 1);
}
div[data-testid="stFormSubmitButton"] button:hover { box-shadow: 0 0 18px rgba(255, 46, 136, .35); }
div[data-testid="stFormSubmitButton"] button:active { transform: scale(0.97); }
@media (prefers-reduced-motion: reduce) {
    div[data-testid="stFormSubmitButton"] button { transition: none; }
}
</style>
"""


@st.cache_resource(show_spinner="Cargando los modelos; la primera vez tarda unos segundos…")
def obtener_artefactos() -> servicio.Artefactos:
    return servicio.cargar_artefactos()


def clave(variable: str) -> str:
    return f"campo_{variable}"


def traducir(valor: str) -> str:
    return TRADUCCION.get(valor, valor)


def nombre_clase(clase: str) -> str:
    return CLASES.get(clase, (clase, ""))[0]


def color_clase(clase: str) -> str:
    return CLASES.get(clase, ("", "#9AA0A6"))[1]


def color_texto() -> str:
    """Color de los textos de los gráficos según el tema activo (claro u oscuro)."""
    tema = getattr(getattr(st.context, "theme", None), "type", "dark")
    return "#1F2328" if tema == "light" else "#ECE8F4"


def poner_valores(valores: dict) -> None:
    for variable, valor in valores.items():
        st.session_state[clave(variable)] = valor


def cargar_ejemplo() -> None:
    art = obtener_artefactos()
    elegido = st.session_state["ejemplo"]
    poner_valores(art.metricas["perfiles_ejemplo"].get(elegido, art.esquema["valores_por_defecto"]))
    st.session_state.pop("registro", None)        # el resultado anterior ya no corresponde al formulario


def campo(variable: str, art: servicio.Artefactos) -> None:
    esquema = art.esquema
    etiqueta = CAMPOS.get(variable, variable)
    if variable in esquema["rangos_numericos"]:
        rango = esquema["rangos_numericos"][variable]
        tipo = int if rango["entero"] else float
        ayuda = (f"Variable `{variable}`. Admite de {rango['min']:g} a {rango['max']:g}, "
                 "el rango de las respuestas con que se entrenaron los modelos.")
        argumentos = dict(min_value=tipo(rango["min"]), max_value=tipo(rango["max"]), step=tipo(1),
                          key=clave(variable), help=ayuda)
        if variable in DESLIZADORES:
            st.slider(etiqueta, **argumentos)
        else:
            st.number_input(etiqueta, **argumentos)
    else:
        st.selectbox(etiqueta, esquema["categorias"][variable], format_func=traducir, key=clave(variable),
                     help=f"Variable `{variable}`.")


def formulario(art: servicio.Artefactos) -> None:
    for variable, valor in art.esquema["valores_por_defecto"].items():
        st.session_state.setdefault(clave(variable), valor)

    st.selectbox("Cargar un perfil de ejemplo", [SIN_EJEMPLO, *art.metricas["perfiles_ejemplo"]],
                 key="ejemplo", on_change=cargar_ejemplo,
                 help="Rellena el formulario con un perfil sintético. Luego pulsa «Predecir con ambos modelos».")

    with st.form("formulario_fan"):
        columnas = st.columns(len(GRUPOS), gap="large")
        for columna, (grupo, variables) in zip(columnas, GRUPOS.items()):
            with columna:
                st.markdown(f"**{grupo}**")
                for variable in variables:
                    campo(variable, art)
        enviado = st.form_submit_button("Predecir con ambos modelos", type="primary", width="stretch")

    if enviado:
        st.session_state["registro"] = {v: st.session_state[clave(v)] for v in art.esquema["features"]}


def encabezado_clase(clase: str) -> None:
    st.markdown(
        f"<div class='clase-predicha' style='color:{color_clase(clase)}'>{html.escape(nombre_clase(clase))}</div>"
        f"<div class='clase-original'>Clase «{html.escape(clase)}»</div>",
        unsafe_allow_html=True)


def grafico_probabilidades(probs: dict[str, float]) -> alt.LayerChart:
    datos = pd.DataFrame({"clase": list(probs), "probabilidad": list(probs.values())})
    datos["etiqueta"] = datos["clase"].map(nombre_clase)
    base = alt.Chart(datos).encode(
        y=alt.Y("etiqueta:N", sort=[nombre_clase(c) for c in probs], title=None),
        x=alt.X("probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)))
    barras = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("clase:N", scale=alt.Scale(domain=list(probs), range=[color_clase(c) for c in probs]),
                        legend=None),
        tooltip=[alt.Tooltip("etiqueta:N", title="Clase"), alt.Tooltip("probabilidad:Q", title="Probabilidad", format=".1%")])
    textos = base.mark_text(align="left", dx=6, color=color_texto()).encode(
        text=alt.Text("probabilidad:Q", format=".1%"))
    return alt.layer(barras, textos).properties(height=150)


def banner_coincidencia(pred: servicio.Prediccion) -> None:
    if pred.coinciden:
        st.success(f"**Los dos modelos coinciden:** {nombre_clase(pred.clase_red)} (clase «{pred.clase_red}»).",
                   icon=":material/check_circle:")
        return
    texto = (f"**Los modelos no coinciden.** La Regresión Logística predice {nombre_clase(pred.clase_tradicional)} "
             f"y la red neuronal, {nombre_clase(pred.clase_red)}.")
    if {pred.clase_tradicional, pred.clase_red} == {"Maybe", "No"}:
        texto += " Es la confusión más frecuente: en la encuesta, los indecisos y los que no reservarían responden casi igual."
    st.warning(texto, icon=":material/compare_arrows:")


def mostrar_resultado(art: servicio.Artefactos, registro: dict) -> None:
    try:
        pred = servicio.predecir(registro, art)
    except servicio.EntradaInvalida as error:
        st.error(str(error))
        return
    except Exception:
        log.exception("Fallo al predecir")
        st.error("No se pudo calcular la predicción. Vuelve a generar los modelos ejecutando el notebook.")
        return

    modelos = art.metricas["modelos"]
    st.subheader("Resultado")
    banner_coincidencia(pred)

    izquierda, derecha = st.columns(2, gap="large")
    with izquierda, st.container(border=True):
        st.caption(f"MODELO TRADICIONAL · {modelos['tradicional']['nombre']}")
        encabezado_clase(pred.clase_tradicional)
        st.write(f"Modelo lineal: suma ponderada de las {art.metricas['meta']['n_features_codificadas']} entradas "
                 "codificadas y Softmax. Su pipeline aplica el mismo preprocesamiento con que se entrenó.")
        st.caption(f"F1 macro en prueba: {modelos['tradicional']['f1_macro']:.4f} · "
                   f"{modelos['tradicional']['parametros']} parámetros")
    with derecha, st.container(border=True):
        st.caption(f"RED NEURONAL · {modelos['red_neuronal']['nombre']}")
        encabezado_clase(pred.clase_red)
        st.metric("Probabilidad de esa clase", f"{pred.prob_red:.1%}")
        st.altair_chart(grafico_probabilidades(pred.probs_red), width="stretch")
        if pred.prob_red < 0.5:
            st.caption("Ninguna clase llega al 50 %: la red no tiene una respuesta clara para este perfil.")
        st.caption(f"F1 macro en prueba: {modelos['red_neuronal']['f1_macro']:.4f} · "
                   f"{modelos['red_neuronal']['parametros']} parámetros")


def mapa_calor(datos: pd.DataFrame, clases: list[str], titulo: str) -> alt.LayerChart:
    tope = datos["casos"].max()
    base = alt.Chart(datos).encode(
        x=alt.X("predicha:N", sort=clases, title="Predicción", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("real:N", sort=clases, title="Clase real"))
    celdas = base.mark_rect().encode(
        color=alt.Color("casos:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=[alt.Tooltip("real:N", title="Real"), alt.Tooltip("predicha:N", title="Predicha"),
                 alt.Tooltip("casos:Q", title="Casos")])
    textos = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="casos:Q",
        color=alt.condition(alt.datum.casos > tope / 2, alt.value("white"), alt.value("#152F75")))
    return alt.layer(celdas, textos).properties(title=titulo, height=260)


def miles(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def porcentaje(n: int, meta: dict) -> str:
    return f"{n / meta['n_limpios']:.0%}".replace("%", " %")


def frase_semillas(art: servicio.Artefactos) -> str | None:
    semillas = art.metricas.get("sensibilidad_semillas")
    if not semillas:
        return None
    modelos = art.metricas["modelos"]
    diferencia = modelos["red_neuronal"]["f1_macro"] - modelos["tradicional"]["f1_macro"]
    comparacion = "supera a" if diferencia > 0 else "queda por debajo de"
    tamano = "menor" if abs(diferencia) < semillas["f1_macro_desv"] else "mayor"
    return (f"La red {comparacion} la Regresión Logística por {abs(diferencia):.4f} de F1 macro. Esa diferencia es "
            f"{tamano} que la variación al cambiar la semilla de entrenamiento: con {semillas['n_semillas']} semillas, "
            f"la red obtiene un F1 macro medio de {semillas['f1_macro_media']:.4f} ± {semillas['f1_macro_desv']:.4f} "
            f"y supera a la logística en {semillas['veces_red_supera_f1_tradicional']} de {semillas['n_semillas']}.")


def mostrar_metricas(art: servicio.Artefactos) -> None:
    meta = art.metricas["meta"]
    st.subheader("Cómo rinden con respuestas que no vieron al entrenar")
    st.caption(f"Métricas sobre {miles(meta['n_test'])} respuestas de prueba ({porcentaje(meta['n_test'], meta)} "
               f"estratificado, la misma división del Proyecto 1), promediadas con average='{meta['average_metricas']}'. "
               "Se leen de models/metricas.json.")
    tabla = servicio.tabla_metricas(art)
    st.dataframe(tabla, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in tabla.columns if c != "Modelo"})
    frase = frase_semillas(art)
    if frase:
        st.caption(frase)

    with st.expander("Matrices de confusión en prueba"):
        izquierda, derecha = st.columns(2, gap="large")
        for columna, modelo in zip((izquierda, derecha), ("tradicional", "red_neuronal")):
            with columna:
                st.altair_chart(mapa_calor(servicio.matriz_confusion(art, modelo), art.clases,
                                           art.metricas["modelos"][modelo]["nombre"]), width="stretch")
        st.caption("Las filas son la respuesta real del fan y las columnas lo que predijo el modelo. "
                   "La diagonal son los aciertos.")

    with st.expander("Cómo se obtiene la predicción"):
        red = art.metricas["modelos"]["red_neuronal"]
        versiones = meta["versiones"]
        st.markdown(
            f"1. El formulario se valida contra los rangos y categorías reales de las {miles(meta['n_limpios'])} respuestas.\n"
            f"2. **Regresión Logística:** su pipeline escala las {len(art.esquema['rangos_numericos'])} numéricas, "
            f"codifica las {len(art.esquema['categorias'])} categóricas en one-hot y predice entre "
            f"{', '.join(meta['clases'])}.\n"
            f"3. **Red neuronal:** el mismo preprocesador convierte el registro en {meta['n_features_codificadas']} "
            f"entradas; la red ({red['arquitectura']}, {red['epochs_elegidas']} épocas) devuelve tres probabilidades. "
            "La clase es la de mayor probabilidad (`np.argmax`) y su valor es la probabilidad mostrada (`np.max`).\n"
            f"4. Los dos modelos de la aplicación se reentrenaron con las {miles(meta['n_limpios'])} respuestas; las métricas "
            f"de arriba son las de los modelos entrenados con el {porcentaje(meta['n_train'], meta)} y evaluados en el "
            f"{porcentaje(meta['n_test'], meta)} de prueba.")
        st.caption(f"Modelos exportados el {meta['fecha_exportacion']} · scikit-learn {versiones['scikit_learn']} · "
                   f"TensorFlow {versiones['tensorflow']} · Keras {versiones['keras']}")


def main() -> None:
    st.set_page_config(page_title="GTA VI · ¿Reservará o no?", page_icon=":material/sports_esports:", layout="wide")
    st.markdown(ESTILOS, unsafe_allow_html=True)

    try:
        art = obtener_artefactos()
    except servicio.ErrorModelo as error:
        st.error(str(error))
        st.stop()

    aviso = servicio.aviso_version(art)
    if aviso:
        st.warning(aviso)

    st.markdown("<h1 class='titulo-app'>¿Reservará GTA VI antes del lanzamiento?</h1>", unsafe_allow_html=True)
    st.caption(f"Compara la Regresión Logística del Proyecto 1 con una red neuronal en Keras, entrenadas con "
               f"{miles(art.metricas['meta']['n_limpios'])} respuestas de fans.")

    formulario(art)

    registro = st.session_state.get("registro")
    if registro is None:
        st.info("Completa el formulario o carga un perfil de ejemplo y pulsa **Predecir con ambos modelos**.",
                icon=":material/arrow_upward:")
    else:
        mostrar_resultado(art, registro)

    st.divider()
    mostrar_metricas(art)


main()
