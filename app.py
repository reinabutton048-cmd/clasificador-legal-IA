import streamlit as st
import joblib
import pickle
import re
import numpy as np
import requests
from io import BytesIO

# URLs de tus modelos en Google Drive (¡REEMPLAZA CON TUS IDs!)
URL_MODELO = "https://drive.google.com/uc?export=download&id=TU_ID_MODELO"
URL_VECTORIZADOR = "https://drive.google.com/uc?export=download&id=TU_ID_VECTORIZADOR"

@st.cache_resource
def cargar_modelo():
    """Carga el modelo y vectorizador desde Google Drive"""
    try:
        # Descargar modelo
        response = requests.get(URL_MODELO)
        response.raise_for_status()
        modelo = joblib.load(BytesIO(response.content))
        
        # Descargar vectorizador
        response = requests.get(URL_VECTORIZADOR)
        response.raise_for_status()
        vectorizador = pickle.loads(response.content)
        
        return modelo, vectorizador
    except Exception as e:
        st.error(f"❌ Error al cargar modelos: {str(e)}")
        st.stop()

# ======================
# FUNCIÓN DE LIMPIEZA
# ======================
def limpiar_texto_avanzado(texto):
    texto = texto.lower()
    texto = re.sub(r'[^a-z0-9\sáéíóúñ]', ' ', texto)
    texto = re.sub(r'\b\d{1,2}\b', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    stopwords_legales = {
        'artículo', 'ley', 'decreto', 'número', 'inciso', 'literal',
        'apartado', 'párrafo', 'capítulo', 'título', 'de', 'la', 'el',
        'en', 'y', 'a', 'que', 'por', 'con', 'para', 'del', 'los'
    }
    
    palabras = texto.split()
    palabras_filtradas = [
        p for p in palabras 
        if p not in stopwords_legales and len(p) > 2
    ]
    
    return ' '.join(palabras_filtradas).strip()

# ======================
# FUNCIÓN DE RESUMEN SIMPLE
# ======================
def resumir_texto_simple(texto, max_palabras=30):
    palabras = texto.split()
    if len(palabras) <= max_palabras:
        return texto
    return ' '.join(palabras[:max_palabras]) + "..."

# ======================
# APP PRINCIPAL
# ======================
st.title("⚖️ Clasificador Legal AI")
st.write("Clasifica documentos legales en 4 categorías.")

texto = st.text_area("Pega aquí tu documento legal:")

if st.button("🔍 Clasificar"):
    if not texto.strip():
        st.warning("⚠️ Por favor, ingresa un texto.")
    else:
        try:
            modelo, vectorizador = cargar_modelo()
            texto_limpio = limpiar_texto_avanzado(texto)
            
            if len(texto_limpio.split()) < 3:
                st.error("❌ El texto es demasiado corto para clasificar.")
            else:
                X = vectorizador.transform([texto_limpio])
                pred = modelo.predict(X)[0]
                
                clases = {
                    0: "Caso Legal",
                    1: "Estatuto Legal",
                    2: "Documento Laboral",
                    3: "Documento Mercantil"
                }
                
                resultado = clases.get(pred, "Desconocido")
                st.success(f"✅ **Resultado:** {resultado}")
                
                # Mostrar resumen simple
                if len(texto.split()) > 20:
                    resumen = resumir_texto_simple(texto, 25)
                    st.write("📝 **Resumen del documento:**")
                    st.write(resumen)
                
        except Exception as e:
            st.error(f"⚠️ Error durante la clasificación: {str(e)}")