# Guide de publication sur GitHub

Ce guide te conduit du dossier local au dépôt GitHub public, en moins de 10 minutes.

## Prérequis

```bash
# Vérifier que Git est installé
git --version

# Si non, installer :
#   Windows  : https://git-scm.com/download/win
#   macOS    : brew install git
#   Linux    : sudo apt install git
```

Configurer ton identité Git (à faire une seule fois sur la machine) :

```bash
git config --global user.name "EYEGHE BOULINGUI Joan"
git config --global user.email "ton-email@example.com"
```

## Étape 1 — Créer le dépôt sur GitHub

1. Va sur https://github.com/new (connecté en tant que `Joan-EYEGHE` ou ton compte)
2. **Repository name** : `projet-ml-m2cdsd`
3. **Description** : `Détection de fraude bancaire (XGBoost) et segmentation client (GMM) avec architecture MLOps complète — M2 CDSD ISM Dakar 2025-2026`
4. **Visibilité** : Public (pour que le jury puisse consulter)
5. **NE PAS** cocher "Add a README", "Add .gitignore", "Choose a license" — tu as déjà tout localement
6. Clique sur **Create repository**

GitHub t'affiche maintenant une page d'instructions. Tu vas suivre la section "push an existing repository from the command line".

## Étape 2 — Initialiser Git localement et premier commit

Ouvre un terminal à la racine du dossier `projet-ml-m2cdsd/`.

```bash
# 1. Vérifier qu'on est à la racine du projet (doit voir README.md, requirements.txt, etc.)
ls

# 2. Vérifier que le dataset volumineux est bien exclu
cat .gitignore | grep detection_fraude
# Doit afficher : data/detection_fraude.csv

# 3. Initialiser le dépôt
git init -b main

# 4. Vérifier ce qui va être ajouté (le CSV de 80 Mo NE doit PAS apparaître)
git status

# 5. Ajouter tous les fichiers (sauf ceux du .gitignore)
git add .

# 6. Vérifier la taille totale qui va être commitée
git status --short | wc -l   # nombre de fichiers à pousser

# 7. Premier commit
git commit -m "feat: initial commit — projet ML M2 CDSD complet

- Exo 1 : détection de fraude XGBoost (AUPRC=0.913, seuil F2-max=0.769)
- Exo 2 : segmentation client GMM K=4 (Silhouette=0.222, 4 segments)
- Architecture MLOps : FastAPI + Streamlit + Docker Compose + GitHub Actions
- 8 tests pytest verts
- Rapport technique (21 pages) + slides de soutenance (18 slides)"
```

## Étape 3 — Lier au dépôt distant et pousser

```bash
# Remplacer 'Joan-EYEGHE' par ton vrai nom d'utilisateur GitHub si différent
git remote add origin https://github.com/Joan-EYEGHE/projet-ml-m2cdsd.git

# Pousser sur main
git push -u origin main
```

Si GitHub te demande de t'authentifier :
- **Username** : ton nom d'utilisateur GitHub
- **Password** : un **Personal Access Token** (PAS ton mot de passe GitHub — c'est désactivé depuis 2021)
  - Pour générer un PAT : https://github.com/settings/tokens → "Generate new token (classic)" → cocher `repo` → générer → copier le token et le coller comme mot de passe

**Alternative recommandée** : installer GitHub CLI une fois pour toutes :

```bash
# Installer gh (https://cli.github.com)
gh auth login
# Suivre les instructions (choisir HTTPS, login via browser)

# Puis le push fonctionne sans demander de credentials
git push -u origin main
```

## Étape 4 — Vérifier le rendu

1. Rafraîchis https://github.com/Joan-EYEGHE/projet-ml-m2cdsd
2. Tu dois voir :
   - Le README.md s'affiche avec les badges et les liens vers le rapport/slides
   - Le dossier `docs/` contient le rapport et les slides téléchargeables
   - Le workflow GitHub Actions se lance automatiquement (onglet **Actions**) et doit passer au vert en 2-3 minutes
3. Vérifie que **`data/detection_fraude.csv` n'est PAS dans le dépôt** (sinon ton dépôt fait 80 Mo, GitHub râle au-delà de 100 Mo).

## Étape 5 — Ajouter une description et des topics

Sur la page du dépôt GitHub :
1. Clique sur l'icône ⚙️ à droite de "About" (en haut à droite)
2. **Description** : `Détection de fraude bancaire (XGBoost) et segmentation client (GMM) avec architecture MLOps complète — M2 CDSD ISM Dakar`
3. **Topics** (mots-clés) : `machine-learning`, `mlops`, `fraud-detection`, `clustering`, `xgboost`, `gaussian-mixture-models`, `fastapi`, `streamlit`, `docker`, `data-science`
4. Coche "Releases", "Packages" pour les masquer si tu n'en as pas

## Étape 6 — Vérifier la CI/CD

Onglet **Actions** sur GitHub :
- Tu dois voir un workflow "CI" déclenché par ton push
- Il exécute : install deps → lint ruff → pytest (8 tests) → docker build
- Tous doivent passer au vert ✅

Si un test échoue, regarde les logs et corrige avant la soutenance. Un badge rouge dans le README, c'est très visible pour un jury.

## Pour les commits futurs

```bash
git add .
git commit -m "docs: ajout des captures d'écran de la démo"
git push
```

## Checklist avant soutenance

- [ ] Le dépôt est en ligne et public
- [ ] Le README s'affiche correctement avec badges et liens
- [ ] Les fichiers `docs/Rapport_*.docx` et `docs/Slides_*.pptx` sont téléchargeables
- [ ] Le workflow CI est au vert
- [ ] `data/detection_fraude.csv` n'est PAS dans le dépôt (taille du repo < 5 Mo)
- [ ] Topics et description renseignés
- [ ] L'URL `https://github.com/Joan-EYEGHE/projet-ml-m2cdsd` correspond bien à celle citée dans le rapport (annexe C) et les slides
