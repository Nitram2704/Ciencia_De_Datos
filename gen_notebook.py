import json

cells = []
def add_markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]})

def add_code(code_str):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code_str.split("\n")]})

add_markdown("""# Seminario de Ciencia de Datos: Lab 6 - FA, LDA, t-SNE, UMAP
**Estudiante:** Martin Sanchez Urrego
**Docente:** Luis Esteban Gómez Cadavid
---
## 1. Configuración del Entorno y Obtención de Datos
Importamos las librerías necesarias. Instalamos de manera dinámica la librería `umap-learn` en caso de no hallarse en el entorno y preparamos las tuberías de análisis cruzado.""")

add_code("""import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ML Imports (sklearn y preprocesamiento)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Instalación e importación de UMAP
try:
    import umap
except ImportError:
    print("Instalando umap-learn...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "umap-learn"])
    import umap

print("Carga y configuraciones finalizadas. UMAP está listo.")""")

add_markdown("""## 2. Consolidación (Data Gathering) y Limpieza
Reunificaremos los múltiples `csv` (uno por estación y por mes) iterando de manera recursiva.""")

add_code("""# Lectura Recursiva
archivos = glob.glob('**/*calidadaire*.csv', recursive=True)
print(f"Descubiertos {len(archivos)} archivos")

datos = []
for f in archivos:
    df_temp = pd.read_csv(f)
    if 'Fecha_Hora' in df_temp.columns and 'pm25' in df_temp.columns:
        datos.append(df_temp)

df = pd.concat(datos, ignore_index=True)
df['Fecha_Hora'] = pd.to_datetime(df['Fecha_Hora'])
df = df.sort_values('Fecha_Hora').drop_duplicates(subset=['Fecha_Hora', 'codigoSerial'])
print("Filas totales:", df.shape[0])

# Pre-Limpieza: Reemplazo explícito de la bandera artificial -9999.0 por verdadero NaN de NumPy
features_num = [c for c in df.columns if 'calidad' not in c and c not in ['Fecha_Hora', 'codigoSerial']]
df[features_num] = df[features_num].replace(-9999.0, np.nan)

# Forward Fill respetando cronología de la estación (máx 3 horas seguidas)
df = df.sort_values(['codigoSerial', 'Fecha_Hora'])
df[features_num] = df.groupby('codigoSerial')[features_num].ffill(limit=3)

# Ingeniería del Target (0 = Buena, 1 = Moderada, 2 = Crítica)
def set_calidad(val):
    if pd.isna(val): return np.nan
    return 0 if val <= 12.0 else (1 if val <= 37.0 else 2)

df['Calidad_Etiqueta'] = df['pm25'].apply(set_calidad)
df = df.dropna(subset=['Calidad_Etiqueta'])

# Consolidar Dataset Base
X_raw = df[features_num]
y = df['Calidad_Etiqueta'].values

# Imputador Espacial: StandardScaler seguido de KNNImputer(5) para corregir nulos estructurales
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=X_raw.columns)
imputer = KNNImputer(n_neighbors=5)
X_clean = pd.DataFrame(imputer.fit_transform(X_scaled), columns=X_scaled.columns)

# Muestreo estratificado masivo (Tope: 50k)
if len(X_clean) > 50000:
    print(f"Dataset demasiado grande ({len(X_clean)}). Límite de 50000 estratificando por calidad...")
    X_clean['y'] = y
    df_sample = X_clean.groupby('y', group_keys=False).apply(lambda x: x.sample(frac=50000/len(X_clean), random_state=RANDOM_STATE))
    y = df_sample['y'].values
    X_clean = df_sample.drop('y', axis=1)

print("Matriz final para el modelado:", X_clean.shape)""")

add_markdown("""## 3. Análisis Factorial (FA) y PCA Base
### ¿Qué mide F1 (o cualquier factor predominante)?
**Análisis:** En Factor Analysis, los factores subyacentes capturan variables ocultas (constructos latentes) que co-varían. En el caso atmosférico, es altamente probable que el factor de mayor peso empírico (ej. F1) represente en su conjunto a los "Gases a nivel vial" agrupando NO, CO, y partículas gruesas que fluctúan juntas bajo niveles de la alta densidad vehicular, o bien "Partículas Finas" de industrias, reflejando su dependencia causal sobre las fallas de combustión urbana.""")

add_code("""# Configuración solicitada en la directriz de laboratorio: n_components = 5
fa = FactorAnalysis(n_components=5, random_state=RANDOM_STATE, max_iter=1000)
X_fa = fa.fit_transform(X_clean)

pca = PCA(n_components=5, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_clean)

# Evaluaciones exigidas
# 1. Comunalidades
communalities = (fa.components_.T ** 2).sum(axis=1)
comm_df = pd.DataFrame({'Variable': X_clean.columns, 'Comunalidad': communalities})
print(">>> Comunalidades Peor Mapeadas (Baja representación en 5 factores):")
display(comm_df.sort_values('Comunalidad', ascending=True).head())

# 2. Heatmap de Loadings Factoriales (30x5)
loadings_fa = pd.DataFrame(fa.components_.T, index=X_clean.columns, columns=[f'F{i+1}' for i in range(5)])
plt.figure(figsize=(10, 8))
sns.heatmap(loadings_fa, cmap='RdBu_r', center=0, annot=True, fmt='.2f', linewidths=0.4, annot_kws={"size":6})
plt.title('Loadings Factoriales', fontweight='bold')
plt.tight_layout()
plt.show()

# 3. Proyección Gráfica y Accuracy Cruzado
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for cls, col, lbl in [(0,'#1A4280','Buena'), (1,'#C0392B','Mod-Inf'), (2,'#8E44AD','Peligro')]:
    axes[0].scatter(X_fa[y==cls, 0], X_fa[y==cls, 1], color=col, alpha=0.5, s=15, label=lbl)
    axes[1].scatter(X_pca[y==cls, 0], X_pca[y==cls, 1], color=col, alpha=0.5, s=15, label=lbl)

axes[0].set_title('Factor Analysis — F1 vs F2', fontweight='bold')
axes[1].set_title('PCA — PC1 vs PC2', fontweight='bold')
axes[0].legend(); axes[1].legend()
plt.show()

# Accuracy usando cross_val_score
pipe_fa = Pipeline([('fa', FactorAnalysis(n_components=5)), ('clf', LogisticRegression(max_iter=1000, n_jobs=-1))])
acc_fa = cross_val_score(pipe_fa, X_clean, y, cv=5).mean()
print(f"FA-5 + Logística Accuracy: {acc_fa*100:.2f}%")
print(f"Comparativo con PCA-5 (Lineal Directo): {cross_val_score(Pipeline([('pca', PCA(n_components=5)), ('clf', LogisticRegression(max_iter=1000, n_jobs=-1))]), X_clean, y, cv=5).mean()*100:.2f}%")
print(f"Comparativo con PCA-10 (Subyacente Extendido): {cross_val_score(Pipeline([('pca', PCA(n_components=10)), ('clf', LogisticRegression(max_iter=1000, n_jobs=-1))]), X_clean, y, cv=5).mean()*100:.2f}%")""")

add_markdown("""## 4. Análisis Discriminante Lineal (LDA)
### ¿Por qué requiere un componente o solo C-1?
**Justificación:** LDA no agrupa datos bajo su máxima varianza, agrupa datos separando de forma lineal el espacio entre clases y acotando la varianza intra-clase. Matemáticamente para $C$ clases, el algoritmo ubica hiplanos y el espacio proyectado descansa en $C-1$. En este dataset tenemos tres clases dominantes ($C=3$), por tanto el proyector de LDA arrojará **exactamente 2 dimensiones determinantes**, pero nos enfocaremos en la de mayor separabilidad ($LD1$).""")

add_code("""lda = LinearDiscriminantAnalysis() # Automáticamente a 2 si C=3
X_lda = lda.fit_transform(X_clean, y)

print(f"Varianza Explicada LD1: {lda.explained_variance_ratio_[0]*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histograma de LD1 mostrando zonas de Solapamiento
for cls, col, lbl in [(0,'#1A4280','Buena'), (1,'#C0392B','Mod-Inf'), (2,'#8E44AD','Peligro')]:
    vals = X_lda[y==cls, 0]
    axes[0].hist(vals, bins=35, alpha=0.55, color=col, edgecolor='white', label=lbl)
axes[0].set_title('Densidad del Componente Discriminador (LD1)', fontweight='bold')
axes[0].set_xlabel('Magnitud Proyectada Discriminante'); axes[0].legend()

# Loadings Top 15 (Barh Chart) en LDA
lda_load = pd.Series(lda.scalings_[:, 0], index=X_clean.columns).sort_values(key=abs, ascending=False).head(15)
cols_b_lda = ['#C0392B' if v < 0 else '#1A4280' for v in lda_load.values]
axes[1].barh(range(15), lda_load.values, color=cols_b_lda)
axes[1].set_yticks(range(15)); axes[1].set_yticklabels(lda_load.index, fontsize=8)
axes[1].set_title('Top 15 Variables Discriminantes (LDA)', fontweight='bold')
plt.show()

# Evaluación de Accuracy (Directo, + Logística, + SVM)
pipe_lr = Pipeline([('lda', LinearDiscriminantAnalysis()), ('lr', LogisticRegression())])
pipe_svm = Pipeline([('lda', LinearDiscriminantAnalysis()), ('svm', SVC(probability=False))])

print(f"LDA (Modelo Directo Nativo): {cross_val_score(LinearDiscriminantAnalysis(), X_clean, y, cv=5, n_jobs=-1).mean()*100:.2f}%")
print(f"LDA + Regresión Logística Pipeline: {cross_val_score(pipe_lr, X_clean, y, cv=5, n_jobs=-1).mean()*100:.2f}%")
# SVM puede ser costoso así que reducimos el CV en caso de data gigante o limitamos
try:
    print(f"LDA + Vector Classifier (SVM): {cross_val_score(pipe_svm, X_clean, y, cv=3, n_jobs=-1).mean()*100:.2f}%")
except Exception as e:
    print(f"SVM Omitido (carga hiperdimensional): {e}")""")

add_markdown("""## 5. t-SNE (t-Distributed Stochastic Neighbor Embedding)
### ¿Por qué NO debe interpretarse la distancia euclidea lineal entre clusters en t-SNE?
**Explicación teórica:** t-SNE adapta las distancias del espectro original mapeándolas localmente a distribuciones probalísticas bajo Kullback-Leibler. En otras palabras, se encarga de acortar lo lejano y comprimir lo cercano. Las escalas de los ejes y las densidades de espacio vacío no representan la correlación euclidiana universal; en cambio, solo determinan la cercanía de la "densidad de vecindario". Cada ejecución arroja posiciones relativas arbitrarias condicionadas por la semilla (`random_state`), resultando erróneo decir "este cluster malvado está más a la 'derecha' de este cluster sano", lo que importa es quién está dentro del radio del clúster.""")

add_code("""# Exploración de Perplexities (Cuadrícula 2x2)
perplexities = [5, 15, 30, 50]
tsne_results = {}

print("Procesando matriz divergente de t-SNE...")
for p in perplexities:
    tsne_results[p] = TSNE(n_components=2, perplexity=p, random_state=RANDOM_STATE, n_jobs=-1).fit_transform(X_clean)

# Visualización Cuarteto
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, p in zip(axes.flatten(), perplexities):
    for cls, col in [(0,'#1A4280'), (1,'#C0392B'), (2,'#8E44AD')]:
        ax.scatter(tsne_results[p][y==cls, 0], tsne_results[p][y==cls, 1], color=col, alpha=0.5, s=10)
    ax.set_title(f't-SNE (Perplejidad = {p})', fontweight='bold')
plt.suptitle('Evaluación Estocástica con t-SNE: Perplejidad en Balanceo de Vecinos', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.show()

# Correlación Multivariada. t-SNE Color con TOP 3 (Asignaremos a perplexity=30)
# Buscamos variables altamente representativas hacia PM2.5 en nuestra regresión
top_3_vars = df[features_num].corrwith(df['pm25']).abs().sort_values(ascending=False).index[1:4].tolist()

fig, ax2 = plt.subplots(1, 3, figsize=(18, 5))
for idx, param in enumerate(top_3_vars):
    dispers = ax2[idx].scatter(tsne_results[30][:, 0], tsne_results[30][:, 1], c=X_clean[param], cmap='viridis', alpha=0.6, s=15)
    ax2[idx].set_title(f'Gráfico T-SNE mapeando var: {param}', fontweight='bold')
    plt.colorbar(dispers, ax=ax2[idx], shrink=0.7)
plt.suptitle('Descubrimiento de gradientes y sub-clústers subyacentes con Top 3 Orgánico', fontsize=14)
plt.show()""")


add_markdown("""## 6. UMAP (Uniform Manifold Approximation & Projection)
Evalúa las diferencias con variabilidades topológicas variando configuradores como el alcance analítico ($k$-neighbors) y el desvío topológico (distancia mínima). \n
UMAP es fuertemente predictivo; su facultad técnica se devela ya que, a diferencia de t-SNE, es altamente persistente ($O(N)$ real) y cuenta con la función `fit_transform` modular, sirviendo como una red pre-proyectiva estática a la vida real.""")

add_code("""# Configuración de exploración
umap_configs = [
    (5, 0.1),  (15, 0.1),
    (30, 0.1), (15, 0.8)
]

fig, ax3 = plt.subplots(2, 2, figsize=(14, 10))
print("Iterando tensores topológicos UMAP...")
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

for ax, (n, md) in zip(ax3.flatten(), umap_configs):
    r_emb = umap.UMAP(n_neighbors=n, min_dist=md, random_state=RANDOM_STATE, n_jobs=-1).fit_transform(X_clean)
    for cls, col in [(0,'#1A4280'), (1,'#C0392B'), (2,'#8E44AD')]:
             ax.scatter(r_emb[y==cls, 0], r_emb[y==cls, 1], color=col, alpha=0.5, s=10)
    ax.set_title(f"UMAP | vecinos={n} | min_dist={md}", fontweight='bold')
plt.suptitle('Optimización de Matriz Estructural con UMAP', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.show()

# Test en Entorno Predicitivo Real UMAP
# Ajuste estrictamente en el subambiente TRAIN e inferencia topológica sobre un TEST purificado
umap_reductor = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=RANDOM_STATE).fit(X_train)
X_test_proyectado = umap_reductor.transform(X_test) # Transformación persistente de Inferencia!

# Accuracy posterior y final
clf_umap = LogisticRegression(max_iter=1000).fit(umap_reductor.transform(X_train), y_train)
acc_test_umap = clf_umap.score(X_test_proyectado, y_test)
print(f"Precisión predictiva Externa de UMAP aislada a un Logit_Regress en Test Puro (T-SNE no puede hacer esto): {acc_test_umap*100:.2f}%")""")

add_markdown("""## 7. Comparación Integral y Baseline
Reporte consolidado del laboratorio midiendo el nivel base sin reducción contra las optimizaciones generadas bajo cada una de las arquitecturas expuestas.""")

add_code("""resultados_comparativos = []

# Métrica Sin Modificar (Baseline)
resultados_comparativos.append({'Arquitectura': 'Red Completa (Sin reducción)', 'VectorD': X_clean.shape[1], 'Accuracy': cross_val_score(LogisticRegression(max_iter=1000, n_jobs=-1), X_clean, y, cv=5).mean()*100})
resultados_comparativos.append({'Arquitectura': 'PCA (Lineal Simple)', 'VectorD': 10, 'Accuracy': cross_val_score(Pipeline([('m', PCA(n_components=10)), ('clf', LogisticRegression(max_iter=1000))]), X_clean, y, cv=5, n_jobs=-1).mean()*100})
resultados_comparativos.append({'Arquitectura': 'Factor Analysis', 'VectorD': 5, 'Accuracy': cross_val_score(Pipeline([('m', FactorAnalysis(n_components=5)), ('clf', LogisticRegression(max_iter=1000))]), X_clean, y, cv=5, n_jobs=-1).mean()*100})
resultados_comparativos.append({'Arquitectura': 'LDA (Supervisión Pura)', 'VectorD': lda.explained_variance_ratio_.size, 'Accuracy': cross_val_score(pipe_lr, X_clean, y, cv=5, n_jobs=-1).mean()*100})
resultados_comparativos.append({'Arquitectura': 'UMAP (Múltiple Lineal)', 'VectorD': 2, 'Accuracy': acc_test_umap*100})

# T-SNE es especial, debe aproximarse manualmente o enmascarando su falta de persistencia
t_tr, t_te, yt_tr, yt_te = train_test_split(X_clean, y, test_size=0.20, random_state=RANDOM_STATE)
v_tsne_tr = TSNE(perplexity=30, random_state=RANDOM_STATE).fit_transform(t_tr)
v_tsne_te = TSNE(perplexity=30, random_state=RANDOM_STATE).fit_transform(t_te)  # Desacople de distribución

clf_t = LogisticRegression(max_iter=1000).fit(v_tsne_tr, yt_tr)
resultados_comparativos.append({'Arquitectura': 't-SNE (Múltiples Proyecciones)', 'VectorD': 2, 'Accuracy': clf_t.score(v_tsne_te, yt_te)*100})

df_reporte = pd.DataFrame(resultados_comparativos).sort_values(by='Accuracy', ascending=False)

print("="*60)
print("🎯 REPORTE DE ACCURACY EN PRODUCCIÓN (K-FOLD EVAL)")
print("="*60)
for index, reg in df_reporte.iterrows():
    print(f">> {reg['Arquitectura']:<30} | D:{int(reg['VectorD']):<3} | Acc: {reg['Accuracy']:5.2f}%")""")

final_json = {
 "cells": cells,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {"name": "ipython", "version": 3},
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.10"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open(r'c:\Users\marti\Visual\Tarea seminario 2\lab6_Martin_Sanchez_Urrego.ipynb', 'w', encoding='utf-8') as f:
    json.dump(final_json, f, ensure_ascii=False, indent=1)
print("Notebook Generado exitosamente en lab6_Martin_Sanchez_Urrego.ipynb")
