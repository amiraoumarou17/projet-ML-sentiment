# ============================================================
#  MINI PROJET MACHINE LEARNING — Analyse de Sentiments
#  Filière : 1ère MR-BC | AU : 2025/2026
#  Problématique : Classification d'avis clients e-commerce
#  Méthodes : Random Forest vs Arbre de Décision
#  Dataset  : Amazon Customer Reviews (3.6M avis)
#  AMÉLIORATIONS : Nettoyage texte + 50k avis + tuning auto
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re, time, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             precision_score, recall_score, f1_score)

# ══════════════════════════════════════════════════════════
#  ÉTAPE 1 : NETTOYAGE DU TEXTE
# ══════════════════════════════════════════════════════════
STOPWORDS = set([
    'i','me','my','myself','we','our','ours','ourselves','you','your',
    'yours','yourself','yourselves','he','him','his','himself','she','her',
    'hers','herself','it','its','itself','they','them','their','theirs',
    'themselves','what','which','who','whom','this','that','these','those',
    'am','is','are','was','were','be','been','being','have','has','had',
    'having','do','does','did','doing','a','an','the','and','but','if',
    'or','because','as','until','while','of','at','by','for','with',
    'about','against','between','into','through','during','before','after',
    'above','below','to','from','up','down','in','out','on','off','over',
    'under','again','further','then','once','here','there','when','where',
    'why','how','all','both','each','few','more','most','other','some',
    'such','no','nor','not','only','own','same','so','than','too','very',
    's','t','can','will','just','don','should','now','d','ll','m','re',
    've','y','ain','aren','couldn','didn','doesn','hadn','hasn','haven',
    'isn','ma','mightn','mustn','needn','shan','shouldn','wasn','weren',
    'won','wouldn','also','would','could','one','get','got','even','still',
    'though','however','really','much','many','well','way','make','made'
])

def nettoyer_texte(texte):
    texte = str(texte).lower()
    texte = re.sub(r'<.*?>', ' ', texte)         # supprimer HTML
    texte = re.sub(r'http\S+', ' ', texte)       # supprimer URLs
    texte = re.sub(r'[^a-z\s]', ' ', texte)      # garder lettres seulement
    texte = re.sub(r'\s+', ' ', texte).strip()   # espaces multiples
    mots  = [m for m in texte.split()
             if m not in STOPWORDS and len(m) > 2]
    return ' '.join(mots)

# ══════════════════════════════════════════════════════════
#  ÉTAPE 2 : CHARGEMENT + NETTOYAGE DU DATASET
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("   SYSTEME D'ANALYSE DE SENTIMENTS — Avis Clients Amazon")
print("   Random Forest vs Arbre de Decision")
print("=" * 60)

print("\nChargement du dataset Amazon...")
df = pd.read_csv('train.csv', header=None, names=['label','title','review'])
df['label']  = df['label'].map({1: 0, 2: 1})
df['review'] = df['review'].fillna('')

print(f"Dataset complet : {len(df):,} avis")
print(f"  Negatif : {(df['label']==0).sum():,}")
print(f"  Positif : {(df['label']==1).sum():,}")

# Echantillon de 50 000 (Random Forest peut gérer ça rapidement)
print("\nEchantillonnage de 50 000 avis...")
df_sample = df.sample(n=50000, random_state=42)

print("Nettoyage du texte en cours (quelques minutes)...")
t0 = time.time()
df_sample['review_clean'] = df_sample['review'].apply(nettoyer_texte)
print(f"Nettoyage termine en {time.time()-t0:.0f} secondes")

print("\nExemple avant/apres nettoyage :")
idx = df_sample.index[0]
print(f"  Avant : {df_sample.loc[idx,'review'][:80]}...")
print(f"  Apres : {df_sample.loc[idx,'review_clean'][:80]}...")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 3 : SPLIT TRAIN / TEST
# ══════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    df_sample['review_clean'], df_sample['label'],
    test_size=0.2, random_state=42, stratify=df_sample['label']
)
print(f"\nTrain : {len(X_train):,} avis | Test : {len(X_test):,} avis")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 4 : VECTORISATION TF-IDF
# ══════════════════════════════════════════════════════════
print("\nVectorisation TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=10000,       # plus de features = plus précis
    stop_words='english',
    ngram_range=(1, 2),       # unigrammes + bigrammes
    min_df=3,                 # ignorer mots très rares
    sublinear_tf=True         # normalisation logarithmique
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print(f"Matrice TF-IDF : {X_train_tfidf.shape[0]:,} x {X_train_tfidf.shape[1]:,}")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 5 : TUNING AUTOMATIQUE — ARBRE DE DECISION
# ══════════════════════════════════════════════════════════
print("\n" + "-" * 50)
print("  TUNING AUTOMATIQUE — Arbre de Decision")
print("  Test de plusieurs profondeurs...")
print("-" * 50)

meilleures_profondeurs = {}
for depth in [5, 10, 15, 20, None]:
    dt_tmp = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt_tmp.fit(X_train_tfidf, y_train)
    acc = accuracy_score(y_test, dt_tmp.predict(X_test_tfidf))
    label = str(depth) if depth else "illimitee"
    meilleures_profondeurs[label] = acc
    print(f"  Profondeur {label:>10} : Accuracy = {acc:.4f}")

best_depth_label = max(meilleures_profondeurs, key=meilleures_profondeurs.get)
best_depth_val   = None if best_depth_label == "illimitee" else int(best_depth_label)
print(f"\n  Meilleure profondeur : {best_depth_label} (Accuracy={meilleures_profondeurs[best_depth_label]:.4f})")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 6 : MODÈLE 1 — ARBRE DE DÉCISION (meilleur config)
# ══════════════════════════════════════════════════════════
print("\n" + "-" * 50)
print("  MODELE 1 : Arbre de Decision (config optimale)")
print("-" * 50)
dt = DecisionTreeClassifier(max_depth=best_depth_val, random_state=42)
dt.fit(X_train_tfidf, y_train)
y_pred_dt = dt.predict(X_test_tfidf)
acc_dt  = accuracy_score(y_test, y_pred_dt)
prec_dt = precision_score(y_test, y_pred_dt)
rec_dt  = recall_score(y_test, y_pred_dt)
f1_dt   = f1_score(y_test, y_pred_dt)
print(f"Accuracy  : {acc_dt:.4f} ({acc_dt:.1%})")
print(classification_report(y_test, y_pred_dt, target_names=['Negatif','Positif']))

# ══════════════════════════════════════════════════════════
#  ÉTAPE 7 : MODÈLE 2 — RANDOM FOREST
# ══════════════════════════════════════════════════════════
print("-" * 50)
print("  MODELE 2 : Random Forest (100 arbres)")
print("  Entrainement... (2-4 minutes)")
print("-" * 50)
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=100,    # 100 arbres
    max_depth=20,        # profondeur max par arbre
    min_samples_split=5,
    random_state=42,
    n_jobs=-1            # utilise tous les coeurs du processeur
)
rf.fit(X_train_tfidf, y_train)
y_pred_rf = rf.predict(X_test_tfidf)
acc_rf  = accuracy_score(y_test, y_pred_rf)
prec_rf = precision_score(y_test, y_pred_rf)
rec_rf  = recall_score(y_test, y_pred_rf)
f1_rf   = f1_score(y_test, y_pred_rf)
print(f"Entrainement termine en {time.time()-t0:.0f} secondes")
print(f"Accuracy  : {acc_rf:.4f} ({acc_rf:.1%})")
print(classification_report(y_test, y_pred_rf, target_names=['Negatif','Positif']))

best_name  = "Random Forest" if acc_rf >= acc_dt else "Arbre de Decision"
best_preds = y_pred_rf if acc_rf >= acc_dt else y_pred_dt
best_acc   = max(acc_rf, acc_dt)
print(f"\nMeilleur modele : {best_name} (Accuracy={best_acc:.2%})")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 8 : EXTRACTION DES MOTS-CLÉS NÉGATIFS
# ══════════════════════════════════════════════════════════
print("\n" + "-" * 50)
print("  EXTRACTION DES MOTS-CLES NEGATIFS")
print("-" * 50)

X_test_list = list(X_test)
y_test_list = list(y_test)
avis_negatifs = [X_test_list[i] for i in range(len(y_test_list)) if y_test_list[i] == 0]

count_vec = CountVectorizer(max_features=2000, stop_words='english', ngram_range=(1,1))
count_vec.fit(avis_negatifs)
counts = count_vec.transform(avis_negatifs).toarray().sum(axis=0)
words  = count_vec.get_feature_names_out()

top_indices = counts.argsort()[-15:][::-1]
top_words   = [words[i] for i in top_indices]
top_counts  = [counts[i] for i in top_indices]

print("Top 15 mots dans les avis negatifs :")
for w, c in zip(top_words, top_counts):
    print(f"  '{w}' : {int(c)} fois")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 9 : RECOMMANDATIONS AUTOMATIQUES
# ══════════════════════════════════════════════════════════
print("\n" + "-" * 50)
print("  RECOMMANDATIONS AUTOMATIQUES")
print("-" * 50)

regles = {
    'qualite': {
        'mots': ['broken','defective','quality','cheap','fake','poor',
                 'bad','worst','terrible','horrible','useless','cheap',
                 'disappointing','disappointed','waste','awful'],
        'recommandation': "Revoir le controle qualite des produits avant expedition",
        'priorite': 'HAUTE'
    },
    'livraison': {
        'mots': ['delivery','shipping','late','delayed','arrived','slow',
                 'weeks','days','never','missing','shipped','arrived'],
        'recommandation': "Ameliorer les delais de livraison et le suivi des commandes",
        'priorite': 'HAUTE'
    },
    'emballage': {
        'mots': ['packaging','package','box','damaged','wrapped','broken',
                 'open','seal','crushed','dented'],
        'recommandation': "Renforcer l'emballage pour eviter les dommages durant le transport",
        'priorite': 'MOYENNE'
    },
    'service_client': {
        'mots': ['customer','service','support','refund','return','response',
                 'contact','help','seller','return','exchange'],
        'recommandation': "Ameliorer la reactivite du service client et simplifier les retours",
        'priorite': 'MOYENNE'
    },
    'description': {
        'mots': ['described','expected','picture','photo','different',
                 'misleading','accurate','looks','size','color','colour'],
        'recommandation': "Mettre a jour les descriptions et photos produits",
        'priorite': 'BASSE'
    }
}

top_words_set = set(top_words)
recommandations_actives = []
for categorie, info in regles.items():
    mots_detectes = [m for m in info['mots'] if m in top_words_set]
    if mots_detectes:
        recommandations_actives.append({
            'categorie'     : categorie.upper().replace('_',' '),
            'mots_detectes' : mots_detectes,
            'recommandation': info['recommandation'],
            'priorite'      : info['priorite']
        })

ordre_priorite = {'HAUTE': 0, 'MOYENNE': 1, 'BASSE': 2}
recommandations_actives.sort(key=lambda x: ordre_priorite[x['priorite']])

if recommandations_actives:
    for r in recommandations_actives:
        print(f"\n  [{r['priorite']}] {r['categorie']}")
        print(f"  Mots detectes : {', '.join(r['mots_detectes'])}")
        print(f"  Action        : {r['recommandation']}")
else:
    print("  Aucun probleme majeur detecte dans les avis negatifs.")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 10 : DASHBOARD VISUEL COMPLET
# ══════════════════════════════════════════════════════════
print("\nGeneration du dashboard...")

fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    "Dashboard — Analyse de Sentiments Avis Clients Amazon\n"
    "Random Forest vs Arbre de Decision  |  50 000 avis  |  TF-IDF 10k features",
    fontsize=14, fontweight='bold', y=1.01
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

# Graphique 1 : Camembert répartition
ax1 = fig.add_subplot(gs[0, 0])
n_pos = int(best_preds.sum())
n_neg = len(best_preds) - n_pos
ax1.pie([n_pos, n_neg],
        labels=[f'Positif\n{n_pos}', f'Negatif\n{n_neg}'],
        colors=['#1D9E75','#E24B4A'],
        autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':2})
ax1.set_title(f'Repartition des avis\n({best_name})', fontsize=11)

# Graphique 2 : Matrice confusion DT
ax2 = fig.add_subplot(gs[0, 1])
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Oranges', ax=ax2,
            xticklabels=['Neg','Pos'], yticklabels=['Neg','Pos'])
ax2.set_title(f'Arbre de Decision\nAccuracy : {acc_dt:.1%}', fontsize=11)
ax2.set_ylabel('Reel'); ax2.set_xlabel('Predit')

# Graphique 3 : Matrice confusion RF
ax3 = fig.add_subplot(gs[0, 2])
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax3,
            xticklabels=['Neg','Pos'], yticklabels=['Neg','Pos'])
ax3.set_title(f'Random Forest\nAccuracy : {acc_rf:.1%}', fontsize=11)
ax3.set_ylabel('Reel'); ax3.set_xlabel('Predit')

# Graphique 4 : Courbes ROC
ax4 = fig.add_subplot(gs[1, 0:2])
prob_dt = dt.predict_proba(X_test_tfidf)[:, 1]
prob_rf = rf.predict_proba(X_test_tfidf)[:, 1]
fpr_dt, tpr_dt, _ = roc_curve(y_test, prob_dt)
fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf)
auc_dt = auc(fpr_dt, tpr_dt)
auc_rf = auc(fpr_rf, tpr_rf)
ax4.plot(fpr_dt, tpr_dt, color='#E07B39', lw=2,
         label=f'Arbre de Decision (AUC={auc_dt:.3f})')
ax4.plot(fpr_rf, tpr_rf, color='#1D9E75', lw=2,
         label=f'Random Forest (AUC={auc_rf:.3f})')
ax4.plot([0,1],[0,1],'--',color='gray',lw=1,label='Aleatoire')
ax4.fill_between(fpr_rf, tpr_rf, alpha=0.05, color='#1D9E75')
ax4.set_xlabel('Taux Faux Positifs')
ax4.set_ylabel('Taux Vrais Positifs')
ax4.set_title('Courbes ROC', fontsize=11)
ax4.legend()

# Graphique 5 : Comparaison métriques
ax5 = fig.add_subplot(gs[1, 2])
metrics_labels = ['Accuracy','Precision','Recall','F1']
scores_dt_ = [acc_dt, prec_dt, rec_dt, f1_dt]
scores_rf_ = [acc_rf, prec_rf, rec_rf, f1_rf]
x = np.arange(len(metrics_labels)); w = 0.35
b1 = ax5.bar(x-w/2, scores_dt_, w, label='Arbre Decision', color='#E07B39')
b2 = ax5.bar(x+w/2, scores_rf_, w, label='Random Forest',  color='#1D9E75')
ax5.set_xticks(x); ax5.set_xticklabels(metrics_labels, fontsize=9)
ax5.set_ylim(0.4, 1.1)
ax5.set_title('Metriques comparees', fontsize=11)
ax5.legend(fontsize=8)
for bar in list(b1)+list(b2):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
             f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

# Graphique 6 : Top mots négatifs
ax6 = fig.add_subplot(gs[2, 0:2])
colors_bars = ['#E24B4A' if i < 5 else '#F09595' for i in range(len(top_words))]
bars = ax6.barh(top_words[::-1], top_counts[::-1], color=colors_bars[::-1])
ax6.set_title('Top 15 mots dans les avis negatifs (apres nettoyage)', fontsize=11)
ax6.set_xlabel("Nombre d'occurrences")
for i, (w, c) in enumerate(zip(top_words[::-1], top_counts[::-1])):
    ax6.text(c + 1, i, str(int(c)), va='center', fontsize=8)

# Graphique 7 : Recommandations
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis('off')
couleurs_prio = {'HAUTE': '#E24B4A', 'MOYENNE': '#E07B39', 'BASSE': '#1D9E75'}
y_pos = 0.97
ax7.text(0.02, y_pos, "RECOMMANDATIONS PRIORITAIRES",
         fontsize=10, fontweight='bold',
         transform=ax7.transAxes, va='top')
y_pos -= 0.10
for r in recommandations_actives[:4]:
    couleur = couleurs_prio.get(r['priorite'], '#888')
    ax7.text(0.02, y_pos,
             f"[{r['priorite']}] {r['categorie']}",
             fontsize=9, fontweight='bold', color=couleur,
             transform=ax7.transAxes, va='top')
    y_pos -= 0.09
    # Couper le texte si trop long
    reco = r['recommandation']
    if len(reco) > 45:
        mid = reco[:45].rfind(' ')
        ax7.text(0.04, y_pos, reco[:mid],
                 fontsize=7.5, color='#333',
                 transform=ax7.transAxes, va='top')
        y_pos -= 0.08
        ax7.text(0.04, y_pos, reco[mid:],
                 fontsize=7.5, color='#333',
                 transform=ax7.transAxes, va='top')
    else:
        ax7.text(0.04, y_pos, reco,
                 fontsize=7.5, color='#333',
                 transform=ax7.transAxes, va='top')
    y_pos -= 0.12

plt.savefig('dashboard_amazon.png', dpi=150, bbox_inches='tight')
print("Dashboard sauvegarde : dashboard_amazon.png")

# ══════════════════════════════════════════════════════════
#  ÉTAPE 11 : TEST SUR NOUVEAUX AVIS
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  TEST EN CONDITIONS REELLES — Nouveaux avis clients")
print("=" * 60)

nouveaux_avis = [
    "Great product, fast delivery, exactly as described. Very happy!",
    "Terrible quality, broke after one day. Total waste of money.",
    "Amazing value for money, works perfectly. Highly recommend!",
    "Very disappointed, packaging was damaged and item missing parts.",
    "Shipping took 3 weeks, customer service never responded to me.",
    "Exactly as pictured, good quality material. Will buy again!"
]

nouveaux_nettoyes = [nettoyer_texte(a) for a in nouveaux_avis]
X_new = vectorizer.transform(nouveaux_nettoyes)
pred_dt_new = dt.predict(X_new)
pred_rf_new = rf.predict(X_new)

for avis, pdt, prf in zip(nouveaux_avis, pred_dt_new, pred_rf_new):
    print(f'\nAvis : "{avis}"')
    print(f"  Arbre de Decision : {'POSITIF ✅' if pdt==1 else 'NEGATIF ❌'}")
    print(f"  Random Forest     : {'POSITIF ✅' if prf==1 else 'NEGATIF ❌'}")
    if prf == 0:
        avis_lower = avis.lower()
        for categorie, info in regles.items():
            if any(m in avis_lower for m in info['mots']):
                print(f"  Action suggeree   : {info['recommandation']}")
                break

# ══════════════════════════════════════════════════════════
#  RÉSUMÉ FINAL
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  RESUME FINAL")
print("=" * 60)
print(f"  Dataset            : Amazon Reviews (50 000 avis)")
print(f"  Features TF-IDF    : 10 000")
print(f"  Arbre de Decision  : Accuracy={acc_dt:.2%} | F1={f1_dt:.2%}")
print(f"  Random Forest      : Accuracy={acc_rf:.2%} | F1={f1_rf:.2%}")
print(f"  Meilleur modele    : {best_name}")
print(f"  Recommandations    : {len(recommandations_actives)} actions identifiees")
print("=" * 60)
print("  FIN DU PROJET")
print("=" * 60)