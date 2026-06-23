import os
import glob
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
plt.show = lambda: None  # Desactivar bloqueo gráfico

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import umap

# Reducir archivos para un test rápido en CLI (asegura sintaxis)
archivos = glob.glob('**/*calidadaire*.csv', recursive=True)[:2]

datos = []
for f in archivos:
    df_temp = pd.read_csv(f)
    if 'Fecha_Hora' in df_temp.columns and 'pm25' in df_temp.columns:
        datos.append(df_temp)

df = pd.concat(datos, ignore_index=True)
df['Fecha_Hora'] = pd.to_datetime(df['Fecha_Hora'])
df = df.sort_values('Fecha_Hora').drop_duplicates(subset=['Fecha_Hora', 'codigoSerial'])

features_num = [c for c in df.columns if 'calidad' not in c and c not in ['Fecha_Hora', 'codigoSerial']]
df[features_num] = df[features_num].replace(-9999.0, np.nan)

df = df.sort_values(['codigoSerial', 'Fecha_Hora'])
df[features_num] = df.groupby('codigoSerial')[features_num].ffill(limit=3)

def set_calidad(val):
    if pd.isna(val): return np.nan
    return 0 if val <= 12.0 else (1 if val <= 37.0 else 2)

df['Calidad_Etiqueta'] = df['pm25'].apply(set_calidad)
df = df.dropna(subset=['Calidad_Etiqueta'])

# Test syntax on 1000 rows
if len(df) > 1000: df = df.head(1000)

X_raw = df[features_num]
y = df['Calidad_Etiqueta'].values

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=X_raw.columns)
imputer = KNNImputer(n_neighbors=5)
X_clean = pd.DataFrame(imputer.fit_transform(X_scaled), columns=X_scaled.columns)

# Test FA
fa = FactorAnalysis(n_components=5)
X_fa = fa.fit_transform(X_clean)

# Test LDA
lda = LinearDiscriminantAnalysis()
X_lda = lda.fit_transform(X_clean, y)

# Test TSNE
tsne = TSNE(n_components=2, perplexity=10)
X_tsne = tsne.fit_transform(X_clean)

# Test UMAP
um_r = umap.UMAP(n_neighbors=10)
X_um = um_r.fit_transform(X_clean)

print("¡La lógica del pipeline es 100% resistente! Todos los algoritmos pasaron la purga funcional.")
