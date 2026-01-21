import streamlit as st
import joblib
import pickle
import re
import numpy as np
import os
import PyPDF2

# Descargar datos de NLTK para resumen (solo la primera vez)
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
except LookupError:
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

# ======================
# FUNCIÓN DE LIMPIEZA (igual que en el notebook de entrenamiento)
# ======================
def limpiar_texto_avanzado(texto):
    """
    Limpieza avanzada de texto legal
    """
    texto = texto.lower()
    texto = re.sub(r'[^a-z0-9\sáéíóúñ]', ' ', texto)
    texto = re.sub(r'\b\d{1,2}\b', ' ', texto)  # Eliminar números sueltos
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
# FUNCION PARA LEER PDF
# ======================
def leer_pdf(uploaded_file):
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        texto = ""
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                texto += extracted + "\n"
        return texto
    except Exception as e:
        st.error(f"❌ Error al leer PDF: {str(e)}")
        return ""

# ======================
# FUNCION PARA RESUMIR TEXTO
# ======================
def resumir_texto(texto, oraciones=2):
    try:
        parser = PlaintextParser.from_string(texto, Tokenizer("spanish"))
        resumen = LsaSummarizer()(parser.document, oraciones)
        return " ".join([str(oracion) for oracion in resumen])
    except Exception as e:
        # Si falla el resumen, devuelve un extracto simple
        palabras = texto.split()
        if len(palabras) > 30:
            return ' '.join(palabras[:30]) + "..."
        return texto

# ======================
# APP PRINCIPAL
# ======================
st.title("⚖️ Clasificador Legal AI")
st.write("Clasifica documentos legales en 4 categorías y obtén un resumen automático.")

# Verificar archivos del modelo
if not os.path.exists('modelo_legal.pkl') or not os.path.exists('vectorizador.pkl'):
    st.error("❌ Archivos del modelo no encontrados. Asegúrate de tenerlos en la misma carpeta.")
    st.stop()

# Opción 1: Pegar texto
st.subheader("Opción 1: Pegar texto")
texto_manual = st.text_area("Pega aquí tu documento legal:")

# Opción 2: Subir archivo TXT
st.subheader("Opción 2: Subir archivo .txt")
uploaded_txt = st.file_uploader("Sube un archivo .txt", type=["txt"])

# Opción 3: Subir archivo PDF
st.subheader("Opción 3: Subir archivo .pdf")
uploaded_pdf = st.file_uploader("Sube un archivo .pdf", type=["pdf"])

# Determinar el texto a clasificar
texto_a_clasificar = ""

if uploaded_pdf is not None:
    texto_a_clasificar = leer_pdf(uploaded_pdf)
    if texto_a_clasificar.strip():
        st.text_area("Contenido del PDF:", texto_a_clasificar[:500] + "...", height=150)
elif uploaded_txt is not None:
    try:
        texto_a_clasificar = uploaded_txt.read().decode("utf-8")
        st.text_area("Contenido del TXT:", texto_a_clasificar[:500] + "...", height=150)
    except Exception as e:
        st.error(f"❌ Error al leer TXT: {str(e)}")
elif texto_manual.strip():
    texto_a_clasificar = texto_manual

# Botón de clasificación
if st.button("🔍 Clasificar"):
    if not texto_a_clasificar.strip():
        st.warning("⚠️ Por favor, ingresa un texto, sube un TXT o un PDF.")
    else:
        try:
            # Cargar modelo y vectorizador
            modelo = joblib.load('modelo_legal.pkl')
            with open('vectorizador.pkl', 'rb') as f:
                vectorizador = pickle.load(f)
            
            # Preprocesar igual que en el entrenamiento
            texto_limpio = limpiar_texto_avanzado(texto_a_clasificar)
            
            if len(texto_limpio.split()) < 3:
                st.error("❌ El texto es demasiado corto para clasificar.")
            else:
                # Vectorizar y predecir
                X = vectorizador.transform([texto_limpio])
                pred = modelo.predict(X)[0]
                
                # Mapeo de clases
                clases = {
                    0: "Caso Legal",
                    1: "Estatuto Legal",
                    2: "Documento Laboral",
                    3: "Documento Mercantil"
                }
                
                resultado = clases.get(pred, "Desconocido")
                st.success(f"✅ **Resultado:** {resultado}")
                
                # Generar y mostrar resumen
                if len(texto_a_clasificar.split()) > 20:
                    resumen = resumir_texto(texto_a_clasificar, 2)
                    st.write("📝 **Resumen del documento:**")
                    st.write(resumen)
                
        except Exception as e:
            st.error(f"⚠️ Error durante la clasificación: {str(e)}")
