# Big Data : Python pour l'analyse de données (version formateur)

Même contenu que le dépôt apprenants, **plus les corrigés et les supports**. Ne pas diffuser aux apprenants avant la fin des TP.

## Télécharger

```
https://github.com/COMPTE/bigdata-python-formateur/archive/refs/heads/main.zip
```

Clic droit sur le zip, **Extraire tout**, dans un dossier simple (par exemple `C:\formation`).

## Contenu

| Dossier | Contenu |
|---|---|
| `jour1_TP/notebooks/` | TP M1, M2, M3 en version apprenant (cellules à remplir) |
| `jour1_TP/corriges/` | Les mêmes TP remplis et exécutés |
| `jour2_parcours/notebooks/` | D1 à D5 sans résultats |
| `jour2_parcours/corriges/` | D1 à D5 exécutés : les résultats attendus |
| `jour3_spark/notebooks/` | S1 à S5 version apprenant |
| `jour3_spark/corriges/` | S1 à S5 exécutés |
| `supports/` | PowerPoint J1, J2, J3 et fiche formateur Spark |
| `00_verification_environnement.ipynb` | Test de la machine (aussi en `.py`) |

Les corrigés sont rangés au même niveau que `notebooks/` : ils lisent les mêmes données avec `../donnees`.

## Rappels pour la machine distante (Windows)

- Lancer d'abord la vérification. Les lignes `[KO]` sont à corriger avant la séance.
- Si `pip install` échoue avec « from versions: none », la machine n'a pas accès à PyPI : demander l'installation au support PLB.
- Spark sous Windows : Java + `JAVA_HOME`. L'écriture Parquet demande `winutils.exe` et `HADOOP_HOME` (le script de vérification le teste).
- Yahoo Finance peut refuser les requêtes (« rate limit ») : le D4 bascule alors seul sur `cours_secours.csv`.
- MNIST (Jour 3) se télécharge au premier lancement : sans Internet, copier `mnist.npz` dans `%USERPROFILE%\.keras\datasets\`.

## À venir

TP guidés du Jour 2 au format « à remplir », TP Jour 3 M6 (régression, classification) et M7 (deep learning MNIST).
"# bigdata-python-formateur" 
