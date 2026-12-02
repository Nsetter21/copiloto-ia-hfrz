import json
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# Configuración general
st.set_page_config(
    page_title="Copiloto IA - Recursos Físicos HFRZ",
    page_icon="🏥",
    layout="wide",
)

# --- DATOS SINTÉTICOS DEL HOSPITAL (HFRZ) ---
TECNICOS = [
    {"nombre": "Carlos Muñoz", "especialidad": "Climatización", "carga_actual": 3},
    {"nombre": "Luis Paredes", "especialidad": "Climatización", "carga_actual": 1},
    {"nombre": "Jorge Rojas", "especialidad": "Electricidad", "carga_actual": 2},
    {"nombre": "Matías Silva", "especialidad": "Electricidad", "carga_actual": 4},
    {"nombre": "Pedro Castro", "especialidad": "Control Centralizado y Redes de Gases Clínicos", "carga_actual": 1},
    {"nombre": "Rodrigo Díaz", "especialidad": "Obras Civiles", "carga_actual": 2},
    {"nombre": "Andrés Soto", "especialidad": "Mantenimiento Industrial", "carga_actual": 1},
]

ESPECIALIDADES = [
    "Climatización",
    "Electricidad",
    "Control Centralizado y Redes de Gases Clínicos",
    "Obras Civiles",
    "Mantenimiento Industrial",
]

@st.cache_data
def cargar_datos_bodega():
    meses = np.arange(1, 13)
    datos = {
        "Mes": meses,
        "Filtros Climatización": [18, 20, 22, 25, 30, 38, 42, 40, 32, 26, 22, 24],
        "Enchufes Industriales": [14, 15, 16, 15, 18, 19, 20, 21, 22, 24, 25, 27],
        "Tubos PVC 40mm": [10, 12, 11, 14, 15, 16, 18, 17, 15, 14, 13, 15],
        "Válvulas Gases Clínicos": [6, 7, 6, 8, 9, 10, 11, 10, 9, 8, 9, 10],
        "Luminarias LED Panel": [20, 22, 21, 25, 28, 30, 32, 31, 29, 27, 26, 28],
    }
    stock_actual = {
        "Filtros Climatización": 14,
        "Enchufes Industriales": 12,
        "Tubos PVC 40mm": 22,
        "Válvulas Gases Clínicos": 11,
        "Luminarias LED Panel": 18,
    }
    return pd.DataFrame(datos), stock_actual

@st.cache_data
def cargar_historial_fallas():
    registros = [
        {"Equipo": "Chiller Climatización #2", "Ubicación": "UCI - Piso 3", "Especialidad": "Climatización", "Fallas_90d": 5, "Promedio_Dias_Entre_Fallas": 18},
        {"Equipo": "Tablero Eléctrico Auxiliar B", "Ubicación": "Pabellones Centrales - Piso 2", "Especialidad": "Electricidad", "Fallas_90d": 4, "Promedio_Dias_Entre_Fallas": 21},
        {"Equipo": "Red Oxígeno Box 4", "Ubicación": "Urgencias - Piso 1", "Especialidad": "Control Centralizado y Redes de Gases Clínicos", "Fallas_90d": 3, "Promedio_Dias_Entre_Fallas": 28},
        {"Equipo": "Bomba Presión Agua Caliente", "Ubicación": "Hospitalización - Piso 4", "Especialidad": "Mantenimiento Industrial", "Fallas_90d": 2, "Promedio_Dias_Entre_Fallas": 42},
        {"Equipo": "Puerta Automática Acceso", "Ubicación": "Urgencias - Piso 1", "Especialidad": "Obras Civiles", "Fallas_90d": 4, "Promedio_Dias_Entre_Fallas": 22},
        {"Equipo": "Unidad Manejadora Aire #5", "Ubicación": "Imagenología - Piso 1", "Especialidad": "Climatización", "Fallas_90d": 1, "Promedio_Dias_Entre_Fallas": 85},
    ]
    return pd.DataFrame(registros)

def analizar_ticket_ia(descripcion, unidad, api_key):
    """Usa Gemini API (NLP). Si falla o hay alta demanda, usa el motor NLP local."""
    if api_key:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"""
        Eres un asistente de triaje del Servicio de Recursos Físicos del Hospital Dr. Franco Ravera Zunino (HFRZ).
        Analiza este reporte clínico y responde SOLO un JSON válido con estas claves exactas:
        "prioridad" ("Alta", "Media" o "Baja"),
        "especialidad" (elige una de: {ESPECIALIDADES}),
        "justificacion" (máximo 2 líneas explicando el riesgo clínico y la clasificación).

        Unidad solicitante: {unidad}
        Descripción del problema: {descripcion}
        """
        modelos = ["gemini-3.8-flash", "gemini-2.0-flash"]
        for modelo in modelos:
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                )
                texto = response.text.strip().replace("```json", "").replace("```", "")
                resultado = json.loads(texto)
                return resultado, f"Gemini API ({modelo})"
            except Exception:
                continue

        st.info("ℹ️ API de Gemini con alta demanda temporal. Operando con motor NLP local de respaldo.")

    # Respaldo local por reglas semánticas
    texto_lower = f"{descripcion} {unidad}".lower()
    if any(k in texto_lower for k in ["luz", "eléctric", "enchufe", "corte", "voltaje", "tablero"]):
        esp = "Electricidad"
    elif any(k in texto_lower for k in ["oxígeno", "gas", "vacío", "aire medicinal"]):
        esp = "Control Centralizado y Redes de Gases Clínicos"
    elif any(k in texto_lower for k in ["aire", "clima", "calefacción", "frío", "calor", "chiller"]):
        esp = "Climatización"
    elif any(k in texto_lower for k in ["agua", "filtración", "puerta", "muro", "techo", "baño"]):
        esp = "Obras Civiles"
    else:
        esp = "Mantenimiento Industrial"

    if any(k in texto_lower for k in ["uci", "pabellón", "urgencia", "corte", "fuga", "filtración", "oxígeno"]):
        prio = "Alta"
        just = "Afecta infraestructura crítica o áreas de atención vital con riesgo de interrupción clínica."
    elif any(k in texto_lower for k in ["ruido", "lento", "intermitente", "box"]):
        prio = "Media"
        just = "Impacta la operación normal de la unidad pero permite continuidad temporal."
    else:
        prio = "Baja"
        just = "Desperfecto menor sin impacto inmediato en la atención de pacientes."

    return {"prioridad": prio, "especialidad": esp, "justificacion": just}, "Motor NLP Local (Respaldo)"

def sugerir_tecnico(especialidad):
    candidatos = [t for t in TECNICOS if t["especialidad"] == especialidad]
    if not candidatos:
        return TECNICOS[0]
    return min(candidatos, key=lambda x: x["carga_actual"])

# --- BARRA LATERAL ---
st.sidebar.title("🏥 Copiloto IA - HFRZ")
st.sidebar.caption("Servicio de Recursos Físicos | Prototipo EVA 4")
api_key = st.sidebar.text_input(
    "API Key de Gemini (Opcional)",
    type="password",
    help="Obtén una gratis en aistudio.google.com. Si queda vacío, usa el motor local.",
)
st.sidebar.markdown("---")
st.sidebar.markdown("**KPIs Institucionales Objetivo:**")
st.sidebar.metric("Tiempo promedio resolución", "≤ 4 hrs")
st.sidebar.metric("Detenciones por falta stock", "< 2%")
st.sidebar.metric("Ahorro proyectado año 1", "$8.700.000 CLP")

# --- ENCABEZADO ---
st.title("Copiloto de Gestión Hospitalaria con IA")
st.markdown("Sistema de apoyo inteligente para el **Servicio de Recursos Físicos del Hospital Dr. Franco Ravera Zunino (HFRZ)**.")

tab1, tab2, tab3 = st.tabs([
    "1. Mesa de Ayuda (NLP)",
    "2. Bodega Inteligente (Predictivo / Prescriptivo)",
    "3. Mantenimiento Preventivo (Patrones)",
])

# ================= TAB 1: MESA DE AYUDA =================
with tab1:
    st.subheader("Triaje Automático de Tickets con Supervisión Humana")
    col1, col2 = st.columns([1.2, 1])

    with col1:
        unidad = st.selectbox(
            "Unidad Clínica Solicitante",
            ["UCI - Piso 3", "Pabellones Centrales - Piso 2", "Urgencias - Piso 1", "Hospitalización - Piso 4", "Box Consultas"],
        )
        ejemplos = {
            "Escribir manualmente...": "",
            "Ejemplo 1 (Crítico - Electricidad)": "Corte eléctrico intermitente en tomas de fuerza de UCI cama 4, monitores operando con batería.",
            "Ejemplo 2 (Crítico - Obras Civiles)": "Filtración de agua en techo de Pabellón Central 2 justo sobre zona estéril.",
            "Ejemplo 3 (Medio - Climatización)": "Equipo de climatización en Box 12 emite ruido fuerte y no regula temperatura.",
        }
        sel_ejemplo = st.selectbox("Cargar ejemplo rápido", list(ejemplos.keys()))
        descripcion = st.text_area(
            "Descripción del desperfecto reportado por personal clínico",
            value=ejemplos[sel_ejemplo],
            height=120,
            placeholder="Ej: Fuga en red de oxígeno en box de reanimación...",
        )
        analizar = st.button("Analizar solicitud con IA", type="primary", use_container_width=True)

    with col2:
        st.markdown("#### Recomendación del Copiloto IA")
        if analizar and descripcion.strip():
            res, motor = analizar_ticket_ia(descripcion, unidad, api_key)
            tecnico = sugerir_tecnico(res["especialidad"])
            st.session_state["ultimo_resultado"] = (res, tecnico, motor)

        if "ultimo_resultado" in st.session_state:
            res, tecnico, motor = st.session_state["ultimo_resultado"]
            color_prio = {"Alta": "🔴", "Media": "🟡", "Baja": "🟢"}.get(res["prioridad"], "⚪")
            st.info(f"**Motor utilizado:** {motor}")
            st.markdown(f"**Prioridad sugerida:** {color_prio} **{res['prioridad']}**")
            st.markdown(f"**Especialidad detectada:** {res['especialidad']}")
            st.markdown(f"**Técnico sugerido (menor carga):** {tecnico['nombre']} ({tecnico['carga_actual']} tickets activos)")
            st.markdown(f"**Justificación IA:** {res['justificacion']}")

            st.markdown("---")
            st.caption("Validación obligatoria del Operador (Supervisión Humana):")
            c_btn1, c_btn2 = st.columns(2)
            if c_btn1.button("✅ Aprobar y Asignar", use_container_width=True):
                st.success(f"Ticket asignado a {tecnico['nombre']} con prioridad {res['prioridad']}.")
            if c_btn2.button("✏️ Modificar Manualmente", use_container_width=True):
                st.warning("Modo edición activado: el operador mantiene el control final de la prioridad.")
        else:
            st.caption("Ingresa una descripción y presiona 'Analizar solicitud con IA' para ver el triaje.")

# ================= TAB 2: BODEGA INTELIGENTE =================
with tab2:
    st.subheader("Predicción de Demanda y Sugerencia de Compra (Machine Learning)")
    df_bodega, stock_actual = cargar_datos_bodega()

    precios_clp = {
        "Filtros Climatización": 18500,
        "Enchufes Industriales": 12900,
        "Tubos PVC 40mm": 6500,
        "Válvulas Gases Clínicos": 45000,
        "Luminarias LED Panel": 15900,
    }

    insumo = st.selectbox("Seleccionar insumo de bodega", list(stock_actual.keys()))
    X = df_bodega[["Mes"]]
    y = df_bodega[insumo]

    modelo_ml = LinearRegression()
    modelo_ml.fit(X, y)
    demanda_prox_mes = int(np.ceil(modelo_ml.predict([[13]])[0]))
    stock_disp = stock_actual[insumo]
    margen_seguridad = int(np.ceil(demanda_prox_mes * 0.2))
    compra_sugerida = max(0, (demanda_prox_mes + margen_seguridad) - stock_disp)
    costo_estimado = compra_sugerida * precios_clp[insumo]
    costo_fmt = f"${costo_estimado:,.0f} CLP".replace(",", ".")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Stock actual", f"{stock_disp} unid.")
    m2.metric("Demanda predicha (Mes 13)", f"{demanda_prox_mes} unid.")
    m3.metric("Regla fija (≤ 10 unid.)", "Sin alerta" if stock_disp > 10 else "Alerta activa")
    m4.metric("Compra sugerida", f"{compra_sugerida} unid.")
    m5.metric("Costo estimado compra", costo_fmt)

    if stock_disp < demanda_prox_mes:
        st.error(
            f"⚠️ **Riesgo de quiebre de stock detectado por IA:** Aunque el stock actual ({stock_disp} unidades) "
            f"supera el umbral fijo de 10 unidades, la demanda proyectada es de {demanda_prox_mes} unidades. "
            f"Se recomienda gestionar orden de compra por **{compra_sugerida} unidades** (presupuesto estimado: **{costo_fmt}**)."
        )
    else:
        st.success("✅ Stock suficiente para cubrir la demanda proyectada del próximo mes.")

    df_graf = df_bodega[["Mes", insumo]].copy()
    df_graf = pd.concat([df_graf, pd.DataFrame({"Mes": [13], insumo: [demanda_prox_mes]})], ignore_index=True)
    st.line_chart(df_graf.set_index("Mes"), height=300)

# ================= TAB 3: MANTENIMIENTO PREVENTIVO =================
with tab3:
    st.subheader("Detección de Patrones de Fallas Recurrentes")
    df_fallas = cargar_historial_fallas()
    umbral_fallas = st.slider("Umbral de alerta preventiva (mínimo de fallas en 90 días)", 2, 5, 3)

    df_fallas["Estado IA"] = df_fallas["Fallas_90d"].apply(
        lambda x: "🔴 Alerta Preventiva" if x >= umbral_fallas else "🟢 Operación Normal"
    )
    df_fallas["Acción Sugerida"] = df_fallas["Fallas_90d"].apply(
        lambda x: "Programar mantención definitiva" if x >= umbral_fallas else "Mantener monitoreo estándar"
    )

    alertas = df_fallas[df_fallas["Fallas_90d"] >= umbral_fallas]
    st.warning(f"Se detectaron **{len(alertas)} equipos críticos** con patrones de falla repetitiva en los últimos 90 días.")
    st.dataframe(df_fallas, use_container_width=True, hide_index=True)