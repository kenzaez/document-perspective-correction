# Correction de perspective d'un document

Mini-projet de vision artificielle, 5IADY G1, sujet 11.

A partir d'une photo de document prise de biais, le programme trouve les 4 coins de la feuille et redresse l'image. Le travail est dans `Projet_Correction_Perspective.ipynb`, et `app.py` est une petite interface pour tester sur ses propres photos.

## Lancer le notebook

```
pip install -r requirements.txt
```

Ensuite ouvrir le notebook (VS Code ou Jupyter) et exécuter toutes les cellules. Il faut compter environ 7 minutes.

## Interface

```
python -m streamlit run app.py
```

Une page s'ouvre dans le navigateur. On choisit une photo et on peut télécharger le document redressé.

## Dataset

SmartDoc 2015, Challenge 1 : https://github.com/jchazalon/smartdoc15-ch1-dataset

Les images doivent être dans `data/smartdoc`. Si le dossier n'existe pas, le notebook télécharge le dataset (environ 1 Go).
