#########################ESTADISTICA DESCRIPTIVA#########################
import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# ETAPA 2: CARGA Y LIMPIEZA — ENEMDU 2025 (anual)
# Diccionario: INEC_DIES_ENEMDU_2025
# ============================================================

# --- 1. Carga del archivo ---
df_raw = pd.read_csv("BDDenemdu_personas_2025_anual.csv",
                     encoding="utf-8-sig",
                     sep=";",
                     decimal=",",
                     low_memory=False)

print(f"Archivo cargado: {len(df_raw):,} filas × {df_raw.shape[1]} columnas")

# --- 2. Filtrar población joven (15-29 años) ---
# p03 = Edad
df = df_raw[pd.to_numeric(df_raw["p03"], errors="coerce").between(15, 29)].copy()
print(f"Jóvenes 15-29 años: {len(df):,} personas")

# --- 3. Seleccionar y renombrar variables según diccionario oficial ---
columnas = {
    "p03":      "edad",              # Edad
    "p02":      "sexo",              # Sexo (1=Hombre, 2=Mujer)
    "p15":      "etnia",             # Cómo se considera (autoidentificación)
    "p10a":     "nivel_educativo",   # Nivel de instrucción
    "nnivins":  "nivel_instruccion", # Nivel de instrucción normalizado (INEC)
    "area":     "area",              # Área (1=Urbano, 2=Rural)
    "prov":     "provincia",         # Provincia
    "dominio":  "dominio",           # Dominio muestral
    "condact":  "condicion_actividad", # Condición de actividad
    "empleo":   "tiene_empleo",      # Población con empleo (variable INEC)
    "desempleo":"esta_desempleado",  # Población con desempleo (variable INEC)
    "ingrl":    "ingreso_laboral",   # Ingreso laboral
    "ingpc":    "ingreso_percapita", # Ingreso per cápita
    "pobreza":  "es_pobre",          # Pobreza
    "epobreza": "es_pobre_extremo",  # Pobreza extrema
    "rama1":    "rama_actividad",    # Rama de actividad CIIU 4.1
    "grupo1":   "grupo_ocupacion",   # Grupo de ocupación CIUO8
    "secemp":   "sector_empleo",     # Sector de empleo
    "fexp":     "factor_expansion",  # Factor de expansión muestral
    "p44f":     "tiene_seguro_social", # Recibe seguro social
    "p06":      "estado_civil",      # Estado civil
    "p07":      "asiste_clases",     # Asiste a clases
}

df = df.rename(columns=columnas)[list(columnas.values())]

# --- 4. Filtrar solo PEA (ocupados=1 y desocupados=2 en condact) ---
# condact: 1=Ocupado completo, 2=Ocupado no pleno, 3=Subempleado,
#          4=Otro empleo no pleno, 5=No remunerado, 7=Desocupado,
#          8=Inactivo, 9=Menor de 15 años
# Para desempleo juvenil: empleados (1-5) vs desocupados (7)
df_pea = df[df["condicion_actividad"].isin([1, 2, 3, 4, 5, 7])].copy()

# Usar la variable oficial del INEC directamente
# desempleo=1 → está desempleado, 0 o NaN → no aplica
df_pea["desempleado"] = (df_pea["condicion_actividad"] == 7).astype(int)

print(f"\nPEA joven (15-29 años): {len(df_pea):,} personas")
print(f"Tasa desempleo juvenil (condact=7): {df_pea['desempleado'].mean():.1%}")

# Verificar contra variable oficial INEC
print(f"Verificación con variable 'esta_desempleado' del INEC:")
df_pea["esta_desempleado_num"] = pd.to_numeric(
    df_pea["esta_desempleado"], errors="coerce").fillna(0)
print(f"  Desempleados según INEC: {df_pea['esta_desempleado_num'].sum():,.0f}")

# --- 5. Limpieza de valores faltantes ---
df_pea = df_pea.replace(r'^\s*$', np.nan, regex=True)

# Variables numéricas
for col in ["nivel_educativo", "nivel_instruccion", "ingreso_laboral", "ingreso_percapita"]:
    df_pea[col] = pd.to_numeric(df_pea[col], errors="coerce")

df_pea["nivel_educativo"] = df_pea["nivel_educativo"].fillna(
    df_pea["nivel_educativo"].median())

print(f"\nValores nulos en variables clave:")
vars_clave = ["edad","sexo","etnia","nivel_educativo","area","condicion_actividad"]
print(df_pea[vars_clave].isnull().sum())

df_pea.dropna(subset=["sexo", "etnia", "area"], inplace=True)

# --- 6. Codificación de variables categóricas ---
# Sexo (p02): 1=Hombre, 2=Mujer
df_pea["sexo_cod"] = pd.to_numeric(df_pea["sexo"], errors="coerce")
df_pea["sexo"] = df_pea["sexo_cod"].map({1: "Hombre", 2: "Mujer"})

# Área: 1=Urbano, 2=Rural
df_pea["area_cod"] = pd.to_numeric(df_pea["area"], errors="coerce")
df_pea["area"] = df_pea["area_cod"].map({1: "Urbano", 2: "Rural"})

# Etnia (p15 - Cómo se considera):
# 1=Indígena, 2=Afroecuatoriano, 3=Negro, 4=Mulato,
# 5=Montubio, 6=Mestizo, 7=Blanco, 8=Otro
etnia_map = {
    1: "Indígena",
    2: "Afroecuatoriano",
    3: "Afroecuatoriano",   # Negro → Afroecuatoriano
    4: "Afroecuatoriano",   # Mulato → Afroecuatoriano
    5: "Montubio",
    6: "Mestizo",
    7: "Blanco",
    8: "Otro"
}
df_pea["etnia_cod"] = pd.to_numeric(df_pea["etnia"], errors="coerce")
df_pea["etnia"] = df_pea["etnia_cod"].map(etnia_map).fillna("Otro")

# Nivel de instrucción (p10a):
# 1=Ninguno, 2=Centro alfabetización, 3=Primaria, 4=Secundaria,
# 5=Educación Básica, 6=Bachillerato, 7=Superior no universitario,
# 8=Superior universitario, 9=Post-grado, 10=Se ignora
nivel_educ_map = {
    1: "Ninguno", 2: "Alfabetización", 3: "Primaria",
    4: "Secundaria", 5: "Ed. Básica", 6: "Bachillerato",
    7: "Superior técnico", 8: "Superior universitario",
    9: "Posgrado", 10: "Se ignora"
}
df_pea["nivel_educativo_label"] = df_pea["nivel_educativo"].map(nivel_educ_map)

# Pobreza
df_pea["es_pobre"] = pd.to_numeric(df_pea["es_pobre"], errors="coerce")
df_pea["es_pobre_extremo"] = pd.to_numeric(df_pea["es_pobre_extremo"], errors="coerce")

# --- 7. Resumen estadístico completo ---
print("\n" + "="*55)
print("ESTADÍSTICAS DESCRIPTIVAS — DESEMPLEO JUVENIL ECUADOR 2025")
print("="*55)

print(f"\nMuestra total PEA joven: {len(df_pea):,} personas")
print(f"Tasa de desempleo juvenil: {df_pea['desempleado'].mean():.1%}")

print("\n--- Por sexo ---")
res_sexo = df_pea.groupby("sexo")["desempleado"].agg(["mean","count"])
res_sexo.columns = ["Tasa desempleo", "N"]
res_sexo["Tasa desempleo"] = res_sexo["Tasa desempleo"].map("{:.1%}".format)
print(res_sexo)

print("\n--- Por etnia ---")
res_etnia = df_pea.groupby("etnia")["desempleado"].agg(["mean","count"])
res_etnia.columns = ["Tasa desempleo", "N"]
res_etnia = res_etnia.sort_values("Tasa desempleo", ascending=False)
res_etnia["Tasa desempleo"] = res_etnia["Tasa desempleo"].map("{:.1%}".format)
print(res_etnia)

print("\n--- Por área ---")
res_area = df_pea.groupby("area")["desempleado"].agg(["mean","count"])
res_area.columns = ["Tasa desempleo", "N"]
res_area["Tasa desempleo"] = res_area["Tasa desempleo"].map("{:.1%}".format)
print(res_area)

print("\n--- Por nivel educativo ---")
res_educ = df_pea.groupby("nivel_educativo_label")["desempleado"].agg(["mean","count"])
res_educ.columns = ["Tasa desempleo", "N"]
res_educ = res_educ.sort_values("Tasa desempleo", ascending=False)
res_educ["Tasa desempleo"] = res_educ["Tasa desempleo"].map("{:.1%}".format)
print(res_educ)

print("\n--- Ingreso laboral promedio (solo ocupados) ---")
ocupados = df_pea[df_pea["desempleado"] == 0]
print(f"  Ingreso laboral promedio: ${ocupados['ingreso_laboral'].mean():,.2f}")
print(f"  Ingreso per cápita promedio: ${ocupados['ingreso_percapita'].mean():,.2f}")
print(f"  Jóvenes en situación de pobreza: {df_pea['es_pobre'].mean():.1%}")
print(f"  Jóvenes en pobreza extrema: {df_pea['es_pobre_extremo'].mean():.1%}")

# --- 8. Guardar en SQLite ---
engine = create_engine("sqlite:///desempleo_juvenil.db")
df_pea.to_sql("personas_joven", engine, if_exists="replace", index=False)
print(f"\nDatos guardados en SQLite ✓  ({len(df_pea):,} registros)")
print("Base de datos: desempleo_juvenil.db")


############################MODELAMIENTO PREDICTIVO############################

# ============================================================
# ETAPA 4: MODELADO PREDICTIVO
# ============================================================


warnings.filterwarnings("ignore")

# ============================================================
# ETAPAS 4 + 5: MODELADO Y ANÁLISIS DE EQUIDAD
# ============================================================

engine = create_engine("sqlite:///desempleo_juvenil.db")
df = pd.read_sql("SELECT * FROM personas_joven", engine)

features_modelo  = ["edad", "nivel_educativo", "area_cod",
                    "asiste_clases", "estado_civil", "tiene_seguro_social"]
vars_sensibles   = ["sexo", "etnia", "area"]
target           = "desempleado"

df_model = df[features_modelo + [target] + vars_sensibles].copy()
for col in features_modelo:
    df_model[col] = pd.to_numeric(df_model[col], errors="coerce")
    df_model[col] = df_model[col].fillna(df_model[col].median())
df_model.dropna(subset=[target], inplace=True)

X = df_model[features_modelo]
y = df_model[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
df_test_sens = df_model.loc[X_test.index, vars_sensibles].copy()

# Mejor modelo: Random Forest con class_weight balanceado
rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                             random_state=42, class_weight="balanced",
                             n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
auc    = roc_auc_score(y_test, y_prob)

print("="*55)
print(f"RANDOM FOREST — AUC-ROC: {auc:.4f}")
print("="*55)
print(classification_report(y_test, y_pred,
      target_names=["Empleado","Desempleado"], digits=3))

# ============================================================
# FIGURA 1: Importancia de variables + Curva ROC
# ============================================================
importancias = pd.Series(rf.feature_importances_,
                          index=features_modelo).sort_values(ascending=True)

etiquetas_legibles = {
    "edad":               "Edad",
    "nivel_educativo":    "Nivel educativo",
    "area_cod":           "Área (urbano/rural)",
    "asiste_clases":      "Asiste a clases",
    "estado_civil":       "Estado civil",
    "tiene_seguro_social":"Tiene seguro social",
}
importancias.index = [etiquetas_legibles[i] for i in importancias.index]

fig1, axes = plt.subplots(1, 2, figsize=(13, 5))
fig1.suptitle("Random Forest — Resultados del modelo", fontsize=13, y=1.01)

# Panel izq: importancia
colores = ["#7F77DD" if v >= importancias.max()*0.5 else "#AFA9EC"
           for v in importancias]
bars = importancias.mul(100).plot(kind="barh", ax=axes[0],
                                   color=colores, alpha=0.9)
axes[0].set_title("Importancia de variables (%)", fontsize=11)
axes[0].set_xlabel("Importancia (%)")
axes[0].axvline(x=importancias.mul(100).mean(), color="#D85A30",
                linestyle="--", alpha=0.7, label="Promedio")
axes[0].legend(fontsize=9)
for i, v in enumerate(importancias.mul(100)):
    axes[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)

# Panel der: curva ROC
# Panel der: curva ROC
from sklearn.metrics import roc_curve
fpr_curve, tpr_curve, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr_curve, tpr_curve, color="#7F77DD",
             label=f"Random Forest (AUC={auc:.3f})")
axes[1].plot([0,1],[0,1],"--", color="#B4B2A9", label="Aleatorio")
axes[1].set_xlabel("Tasa de falsos positivos")
axes[1].set_ylabel("Tasa de verdaderos positivos")
axes[1].set_title("Curva ROC", fontsize=11)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig("fig1_modelo.png", dpi=150, bbox_inches="tight")
plt.show()
print("Guardado: fig1_modelo.png")

# ============================================================
# FIGURA 2: Análisis de equidad
# ============================================================
df_eq = df_test_sens.copy()
df_eq["real"]        = y_test.values
df_eq["prediccion"]  = y_pred
df_eq["probabilidad"]= y_prob.round(4)

def calcular_equidad(df_eval, col_grupo, grupo_ref):
    rows = []
    for grupo in sorted(df_eval[col_grupo].dropna().unique()):
        sub = df_eval[df_eval[col_grupo] == grupo]
        if len(sub) < 10:
            continue
        pos = sub[sub["real"] == 1]
        neg = sub[sub["real"] == 0]
        tasa_pred  = sub["prediccion"].mean()
        tpr = (pos["prediccion"] == 1).mean() if len(pos) > 0 else np.nan
        fpr = (neg["prediccion"] == 1).mean() if len(neg) > 0 else np.nan
        rows.append({"Grupo": grupo, "N": len(sub),
                     "Tasa predicha": tasa_pred,
                     "TPR (recall)":  tpr,
                     "FPR":           fpr})
    df_res = pd.DataFrame(rows).set_index("Grupo")
    ref    = df_res.loc[grupo_ref, "Tasa predicha"] if grupo_ref in df_res.index else 1
    df_res["Ratio paridad"] = (df_res["Tasa predicha"] / ref).round(3)
    df_res["Equitativo"]    = df_res["Ratio paridad"].apply(
        lambda r: "✓ OK" if 0.8 <= r <= 1.25 else "✗ ALERTA")
    return df_res

eq_sexo  = calcular_equidad(df_eq, "sexo",  "Hombre")
eq_etnia = calcular_equidad(df_eq, "etnia", "Mestizo")
eq_area  = calcular_equidad(df_eq, "area",  "Urbano")

print("\n=== EQUIDAD POR SEXO ===")
print(eq_sexo[["N","Tasa predicha","TPR (recall)","FPR",
               "Ratio paridad","Equitativo"]].to_string())
print("\n=== EQUIDAD POR ETNIA ===")
print(eq_etnia[["N","Tasa predicha","TPR (recall)","FPR",
                "Ratio paridad","Equitativo"]].to_string())
print("\n=== EQUIDAD POR ÁREA ===")
print(eq_area[["N","Tasa predicha","TPR (recall)","FPR",
               "Ratio paridad","Equitativo"]].to_string())

# Gráfico de brechas de equidad
fig2, axes2 = plt.subplots(1, 3, figsize=(14, 5))
fig2.suptitle("Análisis de equidad del modelo — métricas por grupo", fontsize=13)

colores_tpr = "#7F77DD"
colores_fpr = "#D85A30"

for ax, (df_e, titulo, ref) in zip(axes2, [
    (eq_sexo,  "Por sexo",  "Hombre"),
    (eq_etnia, "Por etnia", "Mestizo"),
    (eq_area,  "Por área",  "Urbano"),
]):
    x   = np.arange(len(df_e))
    w   = 0.35
    tpr = df_e["TPR (recall)"].fillna(0) * 100
    fpr = df_e["FPR"].fillna(0) * 100

    ax.bar(x - w/2, tpr, width=w, label="Recall (TPR)",
           color=colores_tpr, alpha=0.85)
    ax.bar(x + w/2, fpr, width=w, label="Falsos positivos (FPR)",
           color=colores_fpr, alpha=0.85)

    # Línea de referencia del grupo base
    if ref in df_e.index:
        ref_tpr = df_e.loc[ref, "TPR (recall)"] * 100
        ax.axhline(ref_tpr, color=colores_tpr, linestyle="--",
                   alpha=0.5, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(df_e.index, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Tasa (%)")
    ax.set_title(titulo, fontsize=11)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig("fig2_equidad.png", dpi=150, bbox_inches="tight")
plt.show()
print("Guardado: fig2_equidad.png")

# Guardar en SQLite
df_eq.to_sql("predicciones_equidad", engine, if_exists="replace", index=False)
print("\nPredicciones guardadas en SQLite ✓")
print("\nResumen para el informe:")
print(f"  Mejor modelo:   Random Forest")
print(f"  AUC-ROC:        {auc:.4f}")
print(f"  Recall desempleados: {(y_pred[y_test==1]==1).mean():.1%}")
print(f"  Alertas de equidad: revisar grupos con ratio < 0.8 o > 1.25")


# ============================================================
# ETAPA 6: INTEGRACIÓN CON MongoDB (NoSQL)
# Base de datos: desempleo_juvenil_ec
# Colecciones: perfiles_joven, metricas_equidad, resumen_modelo
# ============================================================

from pymongo import MongoClient, DESCENDING
from sqlalchemy import create_engine
import pandas as pd
import numpy as np
import datetime

# --- 1. Conexión a MongoDB ---
# Opción A: MongoDB local (si tienes instalado MongoDB Community)
client = MongoClient("mongodb://localhost:27017/")

# Opción B: MongoDB Atlas (nube gratuita — recomendado para el proyecto)
# Regístrate en https://cloud.mongodb.com y reemplaza la cadena:
# client = MongoClient("mongodb+srv://<usuario>:<password>@cluster0.xxxxx.mongodb.net/")

db = client["desempleo_juvenil_ec"]
print("Conexión a MongoDB establecida ✓")
print(f"Base de datos: desempleo_juvenil_ec")
print(f"Colecciones existentes: {db.list_collection_names()}")

# --- 2. Cargar datos desde SQLite ---
engine = create_engine("sqlite:///desempleo_juvenil.db")

df_personas = pd.read_sql("SELECT * FROM personas_joven", engine)
df_pred     = pd.read_sql("SELECT * FROM predicciones_equidad", engine)

print(f"\nDatos cargados desde SQLite:")
print(f"  personas_joven:       {len(df_personas):,} registros")
print(f"  predicciones_equidad: {len(df_pred):,} registros")

# --- 3. Preparar y limpiar datos para MongoDB ---
# MongoDB no acepta NaN — reemplazar por None (null en BSON)
def limpiar_para_mongo(df):
    df = df.copy()
    # Reemplazar NaN e Inf por None
    df = df.replace([np.nan, np.inf, -np.inf], None)
    # Convertir tipos numpy a Python nativos
    for col in df.columns:
        if df[col].dtype in ["int64", "int32"]:
            df[col] = df[col].apply(lambda x: int(x) if x is not None else None)
        elif df[col].dtype in ["float64", "float32"]:
            df[col] = df[col].apply(lambda x: round(float(x), 4) if x is not None else None)
    return df

df_personas_clean = limpiar_para_mongo(df_personas)
df_pred_clean     = limpiar_para_mongo(df_pred)

# ============================================================
# COLECCIÓN 1: perfiles_joven
# Cada documento = un joven encuestado con sus características
# ============================================================
col_perfiles = db["perfiles_joven"]
col_perfiles.drop()  # Limpiar antes de insertar

# Enriquecer con metadatos del proyecto
fecha_proceso = datetime.datetime.utcnow()
documentos_perfiles = []

for _, row in df_personas_clean.iterrows():
    doc = row.to_dict()
    doc["_metadata"] = {
        "fuente":         "ENEMDU 2025 — INEC Ecuador",
        "fecha_proceso":  fecha_proceso,
        "version":        "v1.0",
        "proyecto":       "Desempleo Juvenil Ecuador — Maestría UIDE"
    }
    documentos_perfiles.append(doc)

# Insertar en lotes de 1000 para eficiencia
batch_size = 1000
for i in range(0, len(documentos_perfiles), batch_size):
    lote = documentos_perfiles[i:i + batch_size]
    col_perfiles.insert_many(lote)
    print(f"  Insertados {min(i+batch_size, len(documentos_perfiles)):,} / "
          f"{len(documentos_perfiles):,} perfiles...", end="\r")

print(f"\nColección 'perfiles_joven': {col_perfiles.count_documents({}):,} documentos ✓")

# Crear índices para consultas eficientes
col_perfiles.create_index("sexo")
col_perfiles.create_index("etnia")
col_perfiles.create_index("area")
col_perfiles.create_index("desempleado")
col_perfiles.create_index([("etnia", 1), ("desempleado", 1)])
col_perfiles.create_index([("area", 1), ("desempleado", 1)])
print("Índices creados en 'perfiles_joven' ✓")

# ============================================================
# COLECCIÓN 2: predicciones_equidad
# Predicciones del modelo Random Forest con variables sensibles
# ============================================================
col_pred = db["predicciones_equidad"]
col_pred.drop()

documentos_pred = []
for _, row in df_pred_clean.iterrows():
    doc = row.to_dict()
    # Añadir etiqueta legible de la predicción
    doc["prediccion_label"] = "Desempleado" if doc.get("prediccion") == 1 else "Empleado"
    doc["real_label"]       = "Desempleado" if doc.get("real") == 1 else "Empleado"
    doc["acierto"]          = doc.get("prediccion") == doc.get("real")
    doc["_metadata"] = {
        "modelo":        "Random Forest",
        "auc_roc":       0.7964,
        "recall_desempleado": 0.788,
        "fecha_modelo":  fecha_proceso,
        "n_estimators":  300,
        "max_depth":     8,
        "class_weight":  "balanced"
    }
    documentos_pred.append(doc)

col_pred.insert_many(documentos_pred)
col_pred.create_index("sexo")
col_pred.create_index("etnia")
col_pred.create_index("area")
col_pred.create_index("prediccion")
col_pred.create_index("probabilidad")
print(f"Colección 'predicciones_equidad': {col_pred.count_documents({}):,} documentos ✓")

# ============================================================
# COLECCIÓN 3: metricas_equidad
# Resultados del análisis de fairness por dimensión
# ============================================================
col_metricas = db["metricas_equidad"]
col_metricas.drop()

# Calcular métricas de equidad directamente desde MongoDB
def calcular_metricas_mongo(col, campo_grupo):
    """Calcula TPR, FPR y paridad demográfica por grupo desde MongoDB."""
    grupos = col.distinct(campo_grupo)
    resultados = []

    for grupo in sorted([g for g in grupos if g is not None]):
        total     = col.count_documents({campo_grupo: grupo})
        pos_real  = col.count_documents({campo_grupo: grupo, "real": 1})
        neg_real  = col.count_documents({campo_grupo: grupo, "real": 0})
        pred_pos  = col.count_documents({campo_grupo: grupo, "prediccion": 1})
        tp        = col.count_documents({campo_grupo: grupo, "real": 1, "prediccion": 1})
        fp        = col.count_documents({campo_grupo: grupo, "real": 0, "prediccion": 1})

        tpr = round(tp / pos_real, 4) if pos_real > 0 else None
        fpr = round(fp / neg_real, 4) if neg_real > 0 else None
        tasa_pred = round(pred_pos / total, 4) if total > 0 else None

        resultados.append({
            "grupo":       grupo,
            "dimension":   campo_grupo,
            "N":           total,
            "tasa_pred":   tasa_pred,
            "TPR":         tpr,
            "FPR":         fpr,
        })

    # Calcular ratio de paridad (referencia: primer grupo alfabéticamente)
    ref_tasa = resultados[0]["tasa_pred"] if resultados else 1
    refs = {"sexo": "Hombre", "etnia": "Mestizo", "area": "Urbano"}
    grupo_ref = refs.get(campo_grupo, resultados[0]["grupo"])

    ref_doc = next((r for r in resultados if r["grupo"] == grupo_ref), None)
    ref_tasa = ref_doc["tasa_pred"] if ref_doc else 1

    for r in resultados:
        ratio = round(r["tasa_pred"] / ref_tasa, 3) if ref_tasa and r["tasa_pred"] else None
        r["ratio_paridad"]  = ratio
        r["grupo_referencia"] = grupo_ref
        r["alerta_equidad"] = ratio is not None and (ratio < 0.8 or ratio > 1.25)

    return resultados

for dimension, ref in [("sexo", "Hombre"), ("etnia", "Mestizo"), ("area", "Urbano")]:
    metricas = calcular_metricas_mongo(col_pred, dimension)
    doc_dimension = {
        "dimension":      dimension,
        "grupo_ref":      ref,
        "fecha_calculo":  fecha_proceso,
        "modelo":         "Random Forest",
        "grupos":         metricas,
        "n_alertas":      sum(1 for m in metricas if m["alerta_equidad"]),
        "conclusion":     (
            f"Se detectaron {sum(1 for m in metricas if m['alerta_equidad'])} "
            f"alertas de inequidad en la dimensión '{dimension}'. "
            f"Grupos con ratio < 0.8 son subrepresentados en las predicciones positivas."
        )
    }
    col_metricas.insert_one(doc_dimension)
    alertas = [m["grupo"] for m in metricas if m["alerta_equidad"]]
    print(f"  Dimensión '{dimension}': {len(metricas)} grupos, "
          f"alertas: {alertas if alertas else 'ninguna'}")

print(f"Colección 'metricas_equidad': {col_metricas.count_documents({})} documentos ✓")

# ============================================================
# COLECCIÓN 4: resumen_modelo
# Documento único con los KPIs del proyecto completo
# ============================================================
col_resumen = db["resumen_modelo"]
col_resumen.drop()

resumen = {
    "proyecto": "Predicción de Desempleo Juvenil en Ecuador",
    "institucion": "UIDE — Maestría en Ciencia de Datos y ML con mención en IA",
    "autor": "Edison [apellido]",
    "fecha": fecha_proceso,
    "fuente_datos": {
        "nombre":    "ENEMDU 2025 — anual",
        "institucion": "INEC Ecuador",
        "total_encuestados": 334786,
        "jovenes_15_29":     81342,
        "pea_joven":         40959,
    },
    "estadisticas_descriptivas": {
        "tasa_desempleo_global": 0.095,
        "tasa_por_sexo":  {"Hombre": 0.078, "Mujer": 0.119},
        "tasa_por_etnia": {"Afroecuatoriano": 0.193, "Mestizo": 0.097,
                           "Indígena": 0.047, "Montubio": 0.059, "Blanco": 0.091},
        "tasa_por_area":  {"Urbano": 0.111, "Rural": 0.058},
        "ingreso_laboral_promedio": 610.80,
        "ingreso_percapita_promedio": 366.81,
        "tasa_pobreza": 0.133,
        "tasa_pobreza_extrema": 0.048,
    },
    "modelo": {
        "algoritmo":      "Random Forest Classifier",
        "n_estimators":   300,
        "max_depth":      8,
        "class_weight":   "balanced",
        "features":       ["edad", "nivel_educativo", "area_cod",
                           "asiste_clases", "estado_civil", "tiene_seguro_social"],
        "vars_sensibles": ["sexo", "etnia", "area"],
        "train_size":     32767,
        "test_size":      8192,
        "metricas": {
            "AUC_ROC":          0.7964,
            "recall_desempleado": 0.788,
            "precision_empleado": 0.966,
            "accuracy":          0.651,
        },
    },
    "equidad": {
        "alertas_totales": 3,
        "grupos_alerta":   ["Indígena (ratio=0.545)",
                            "Montubio (ratio=0.629)",
                            "Rural (ratio=0.316)"],
        "conclusion_etica": (
            "El modelo subestima el desempleo en jóvenes indígenas, montubios y rurales "
            "debido a que la informalidad y el subempleo en estos grupos no se captura "
            "en la variable condact=7 (desocupado abierto). Esto refleja una limitación "
            "estructural de los datos, no del algoritmo. Se recomienda usar el modelo "
            "exclusivamente para focalización de programas de capacitación, y nunca "
            "como criterio de selección en procesos de contratación."
        ),
    },
}

col_resumen.insert_one(resumen)
print(f"Colección 'resumen_modelo': documento maestro insertado ✓")

# ============================================================
# CONSULTAS DE EJEMPLO (demostrar uso del NoSQL)
# ============================================================
print("\n" + "="*55)
print("CONSULTAS DE EJEMPLO SOBRE MongoDB")
print("="*55)

# Consulta 1: Jóvenes desempleados con alta probabilidad, por área
print("\n1. Top 5 perfiles de alto riesgo en área Rural:")
cursor = col_pred.find(
    {"area": "Rural", "real": 1, "probabilidad": {"$gte": 0.70}},
    {"_id": 0, "sexo": 1, "etnia": 1, "probabilidad": 1, "prediccion_label": 1}
).sort("probabilidad", DESCENDING).limit(5)
for doc in cursor:
    print(f"   {doc}")

# Consulta 2: Tasa de acierto por grupo étnico (aggregation pipeline)
print("\n2. Tasa de acierto del modelo por etnia:")
pipeline = [
    {"$group": {
        "_id": "$etnia",
        "total":   {"$sum": 1},
        "aciertos": {"$sum": {"$cond": ["$acierto", 1, 0]}}
    }},
    {"$project": {
        "etnia": "$_id",
        "total": 1,
        "tasa_acierto": {"$round": [{"$divide": ["$aciertos", "$total"]}, 3]}
    }},
    {"$sort": {"tasa_acierto": -1}}
]
for doc in col_pred.aggregate(pipeline):
    print(f"   {doc['etnia']:20s} → acierto: {doc['tasa_acierto']:.1%}  (n={doc['total']})")

# Consulta 3: Alertas de equidad registradas
print("\n3. Grupos con alerta de inequidad:")
for dim_doc in col_metricas.find({}, {"_id": 0, "dimension": 1, "grupos": 1}):
    for g in dim_doc["grupos"]:
        if g["alerta_equidad"]:
            print(f"   [{dim_doc['dimension']}] {g['grupo']:20s} "
                  f"ratio={g['ratio_paridad']}  TPR={g['TPR']}")

# Consulta 4: Resumen del modelo
print("\n4. KPIs del modelo (desde resumen_modelo):")
res = col_resumen.find_one({}, {"_id": 0, "modelo.metricas": 1})
for k, v in res["modelo"]["metricas"].items():
    print(f"   {k:30s}: {v}")

print("\n" + "="*55)
print("RESUMEN FINAL — MongoDB")
print("="*55)
for nombre_col in ["perfiles_joven", "predicciones_equidad",
                   "metricas_equidad", "resumen_modelo"]:
    n = db[nombre_col].count_documents({})
    print(f"  {nombre_col:30s}: {n:,} documentos")

client.close()
print("\nConexión cerrada ✓")
print("Script MongoDB completado exitosamente.")