"""
Script de prueba: ejecuta todo el código del notebook PCA para verificar que funciona.
"""
import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

SEED = 42; np.random.seed(SEED); warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams.update({'figure.dpi':110,'font.size':11,'axes.titlesize':13,'axes.labelsize':11})
COL_AZUL='#0b3d91'; COL_GOLD='#d4a843'; RUTA_DATOS='.'
print('✅ Sección 0: OK')

# ── Sección 1 ────────────────────────────────────────────────────
archivos = sorted(glob.glob(os.path.join(RUTA_DATOS,'*_*','*.csv')))
print(f'📂 CSVs: {len(archivos)}')
frames = []
for f in archivos:
    try: frames.append(pd.read_csv(f, low_memory=False))
    except: pass
df = pd.concat(frames, ignore_index=True)
df = df.replace(-9999, np.nan).replace(-9999.0, np.nan)
print(f'📊 Shape: {df.shape} | -9999→NaN OK')
print('✅ Sección 1: OK')

# ── Sección 2 ────────────────────────────────────────────────────
VARS_PCA = [v for v in ['pm25','pm10','pm1','no','no2','nox','ozono','co','so2','pst',
            'dviento_ssr','haire10_ssr','p_ssr','pliquida_ssr','rglobal_ssr','taire10_ssr','vviento_ssr']
            if v in df.columns]
df_pca = df[VARS_PCA].copy()
pct_nulos = df_pca.isnull().mean()
vars_drop = pct_nulos[pct_nulos >= 0.99].index.tolist()
if vars_drop:
    print(f'⚠️ Eliminando vars ≥99% nulas: {vars_drop}')
    df_pca = df_pca.drop(columns=vars_drop)
    VARS_PCA = [v for v in VARS_PCA if v not in vars_drop]
print(f'Variables finales: {len(VARS_PCA)}')
for v in VARS_PCA:
    pct = df_pca[v].isnull().mean()*100
    print(f'   {v:16s} nulos: {pct:.1f}%')
df_pca_clean = df_pca.dropna()
print(f'Filas limpias: {len(df_pca_clean):,} ({len(df_pca_clean)/len(df_pca)*100:.1f}%)')
print(df_pca_clean.describe().round(2).to_string())
print('✅ Sección 2: OK')

# ── Sección 3 ────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_pca_clean)
df_scaled = pd.DataFrame(X_scaled, columns=VARS_PCA)
mean_max = df_scaled.mean().abs().max()
std_min = df_scaled.std().min()
std_max = df_scaled.std().max()
print(f'Media max: {mean_max:.8f} | Std min: {std_min:.6f} | Std max: {std_max:.6f}')
assert std_min > 0.99, f'ERROR: std mínima = {std_min} (esperado ≈ 1)'
print('✅ Sección 3: OK')

# ── Sección 4 ────────────────────────────────────────────────────
n_vars = len(VARS_PCA)
pca_full = PCA(n_components=n_vars, random_state=SEED)
X_pca = pca_full.fit_transform(X_scaled)
var_ratio = pca_full.explained_variance_ratio_
var_ratio_cum = np.cumsum(var_ratio)
eigenvals = pca_full.explained_variance_
for i,(v,vc) in enumerate(zip(var_ratio,var_ratio_cum),1):
    print(f'   PC{i:2d}: {v*100:6.2f}%  cum: {vc*100:6.2f}%')
print('✅ Sección 4: OK')

# ── Sección 5 ────────────────────────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(14,5))
pcs = range(1,n_vars+1)
axes[0].plot(pcs,eigenvals,'o-',color='steelblue'); axes[0].axhline(1,color=COL_GOLD,ls='--')
if n_vars>2: codo=np.argmax(np.diff(np.diff(eigenvals)))+2; axes[0].axvline(codo,color='tomato',ls=':')
pc_95=np.argmax(var_ratio_cum>=0.95)+1; pc_99=np.argmax(var_ratio_cum>=0.99)+1
axes[1].plot(pcs,var_ratio_cum*100,'s-',color='seagreen')
axes[1].axhline(95,color='tomato',ls='--'); axes[1].axhline(99,color='darkorange',ls=':')
plt.savefig('test_screeplot.png',dpi=80); plt.close()
n_kaiser=int((eigenvals>1).sum())
print(f'Kaiser: {n_kaiser} | 95%: {pc_95} | 99%: {pc_99} | PC1+2: {var_ratio_cum[1]*100:.1f}%')
print('✅ Sección 5: OK')

# ── Sección 6 ────────────────────────────────────────────────────
n_show=max(n_kaiser,2)
df_loadings=pd.DataFrame(pca_full.components_[:n_show].T,index=VARS_PCA,
                          columns=[f'PC{i}' for i in range(1,n_show+1)])
fig,ax=plt.subplots(figsize=(10,8))
sns.heatmap(df_loadings,annot=True,fmt='.2f',cmap='RdBu_r',center=0,ax=ax)
plt.savefig('test_heatmap.png',dpi=80); plt.close()
print(df_loadings.round(3).to_string())
print('✅ Sección 6: OK')

# ── Sección 7 ────────────────────────────────────────────────────
fig,ax=plt.subplots(figsize=(12,10))
n_puntos=min(len(X_pca),5000)
idx=np.random.choice(len(X_pca),n_puntos,replace=False); scores=X_pca[idx]
ax.scatter(scores[:,0],scores[:,1],alpha=0.15,s=8,color='steelblue')
scale=max(np.abs(scores[:,:2]).max(),1)*0.8
for i,vn in enumerate(VARS_PCA):
    x=pca_full.components_[0][i]*scale; y=pca_full.components_[1][i]*scale
    ax.annotate('',xy=(x,y),xytext=(0,0),arrowprops=dict(arrowstyle='->',color='crimson',lw=1.8))
    ax.text(x+0.1*scale*np.sign(x),y+0.05*scale*np.sign(y),vn,fontsize=8,fontweight='bold',color='darkred',ha='center')
plt.savefig('test_biplot.png',dpi=80); plt.close()
print('✅ Sección 7: OK')

for f in ['test_screeplot.png','test_heatmap.png','test_biplot.png']:
    if os.path.exists(f): os.remove(f)

print('\n'+'='*60)
print('✅✅✅ TODAS LAS SECCIONES EJECUTADAS SIN ERRORES ✅✅✅')
print('='*60)
