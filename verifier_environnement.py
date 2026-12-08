# -*- coding: utf-8 -*-
"""
Vérification de l'environnement : formation Big Data - Python pour l'analyse de données
Lancer :  python verifier_environnement.py      (ou exécuter la cellule du notebook)
Chaque test affiche [OK], [ATTENTION] ou [KO], puis un bilan final.
"""
import sys, os, io, time, shutil, socket, platform, tempfile, importlib, subprocess, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BILAN = []

def note(statut, titre, detail=""):
    BILAN.append((statut, titre, detail))
    print(f"[{statut}] {titre}" + (f"  ->  {detail}" if detail else ""))

def essai(titre, fonction, conseil="", bloquant=True):
    t0 = time.time()
    try:
        res = fonction()
        note("OK", titre, f"{res or ''} ({time.time() - t0:.1f} s)".strip())
        return True
    except Exception as e:
        note("KO" if bloquant else "ATTENTION", titre, f"{type(e).__name__}: {str(e)[:150]}" + (f" | {conseil}" if conseil else ""))
        return False

def section(nom):
    print("\n" + "=" * 70 + f"\n{nom}\n" + "=" * 70)

# ---------------------------------------------------------------------
section("1. Machine")
print("Système :", platform.system(), platform.release(), "|", platform.machine())
print("Python  :", sys.version.split()[0], "|", sys.executable)
if sys.version_info >= (3, 9):
    note("OK", "Version de Python", sys.version.split()[0])
else:
    note("KO", "Version de Python", "3.9 minimum conseillé (3.10 à 3.12 idéal)")

cpu = os.cpu_count() or 0
note("OK" if cpu >= 2 else "ATTENTION", "Processeurs", f"{cpu} cœurs")

try:
    import psutil
    ram = psutil.virtual_memory().total / 1e9
except ImportError:
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, AttributeError, OSError):
        try:
            import ctypes
            class M(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("c", ctypes.c_ulong), ("t", ctypes.c_ulonglong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(6)]
            m = M(); m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            ram = m.t / 1e9
        except Exception:
            ram = None
if ram is None:
    note("ATTENTION", "Mémoire vive", "impossible à mesurer (installez psutil)")
else:
    note("OK" if ram >= 8 else "ATTENTION", "Mémoire vive", f"{ram:.1f} Go (8 Go conseillés pour TensorFlow + Spark)")

libre = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
note("OK" if libre >= 5 else "ATTENTION", "Espace disque libre", f"{libre:.1f} Go (5 Go conseillés)")

# ---------------------------------------------------------------------
section("2. Bibliothèques installées")
PAQUETS = [
    # (nom d'import, nom pip, jour d'usage)
    ("numpy", "numpy", "J1-J3"),
    ("pandas", "pandas<3", "J1-J3"),
    ("scipy", "scipy", "J2"),
    ("matplotlib", "matplotlib", "J1-J3"),
    ("requests", "requests", "J1"),
    ("yfinance", "yfinance", "J2 atelier finance"),
    ("sklearn", "scikit-learn", "J3 M6"),
    ("tensorflow", "tensorflow", "J3 M7"),
    ("pyspark", "pyspark", "J3 M8"),
    ("ipykernel", "ipykernel", "noyau Jupyter (Jupyter ou VS Code)"),
]
manquants = []
for imp, pip_nom, jour in PAQUETS:
    try:
        m = importlib.import_module(imp)
        v = getattr(m, "__version__", "?")
        if imp == "pandas" and v.split(".")[0] >= "3":
            note("ATTENTION", f"pandas {v}", "les TP sont écrits pour pandas 2.x : pip install \"pandas<3\"")
        else:
            note("OK", f"{imp} {v}", jour)
    except Exception as e:
        note("KO", f"{imp}", f"absent ({jour})")
        manquants.append(pip_nom)

try:
    importlib.import_module("jupyterlab"); note("OK", "JupyterLab présent")
except Exception:
    try:
        importlib.import_module("notebook"); note("OK", "Jupyter Notebook présent")
    except Exception:
        note("ATTENTION", "Ni JupyterLab ni Notebook", "OK si vous utilisez VS Code avec ipykernel ; sinon : pip install jupyterlab")

if manquants:
    print("\nCommande pour installer ce qui manque :")
    print('   python -m pip install ' + " ".join(f'"{p}"' if "<" in p else p for p in manquants))

# ---------------------------------------------------------------------
section("3. Tests fonctionnels hors ligne")

def t_pandas():
    import pandas as pd
    df = pd.read_csv(io.StringIO("dpt;nombre\n01;5\n13;8\n59;150\n"), sep=";", dtype={"dpt": str})
    assert list(df["dpt"]) == ["01", "13", "59"]
    return f"read_csv + dtype OK, somme = {df['nombre'].sum()}"
essai("Pandas : lecture CSV", t_pandas)

def t_numpy_scipy():
    import numpy as np
    from scipy import stats
    x = np.array([20, 25, 30, 35, 90])
    assert round(float(x.std()), 1) == 25.5
    s = stats.skew(x)
    from scipy.cluster.vq import kmeans2, whiten
    _, lab = kmeans2(whiten(np.random.default_rng(0).normal(size=(50, 2))), 3, seed=42, minit="++")
    return f"écart-type 25.5, asymétrie {s:.2f}, k-means OK"
essai("NumPy / SciPy", t_numpy_scipy)

def t_matplotlib():
    import matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 4, 9])
    chemin = os.path.join(tempfile.gettempdir(), "test_graphique.png")
    fig.savefig(chemin); plt.close(fig)
    assert os.path.getsize(chemin) > 0
    return f"backend {matplotlib.get_backend()}, image enregistrée"
essai("Matplotlib : tracé d'un graphique", t_matplotlib)

def t_sklearn():
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    X, y = make_classification(n_samples=300, random_state=0)
    m = LogisticRegression(max_iter=500).fit(X, y)
    cm = confusion_matrix(y, m.predict(X))
    return f"régression logistique OK, exactitude {m.score(X, y):.2f}"
essai("scikit-learn : entraînement", t_sklearn)

def t_tensorflow():
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    X = np.random.rand(256, 20).astype("float32"); y = (X.sum(1) > 10).astype("int32")
    m = keras.Sequential([keras.Input((20,)), keras.layers.Dense(16, activation="relu"),
                          keras.layers.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    m.fit(X, y, epochs=2, verbose=0)
    gpu = len(tf.config.list_physical_devices("GPU"))
    return f"TF {tf.__version__}, mini-réseau entraîné, GPU : {gpu} (le CPU suffit)"
essai("TensorFlow / Keras : mini-réseau", t_tensorflow)

def t_java():
    java = shutil.which("java")
    if not java and os.environ.get("JAVA_HOME"):
        java = os.path.join(os.environ["JAVA_HOME"], "bin", "java")
    if not java:
        raise RuntimeError("Java introuvable (ni dans le PATH ni JAVA_HOME). Spark en a besoin")
    out = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=30)
    lignes = (out.stderr or out.stdout).splitlines()
    return next((l for l in lignes if "version" in l.lower()), lignes[-1] if lignes else "?")
essai("Java (requis par Spark)", t_java, "installer un JDK 17 et définir JAVA_HOME")

os.environ["PYSPARK_PYTHON"] = sys.executable          # indispensable sous Windows
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

def t_spark():
    from pyspark.sql import SparkSession, functions as F
    spark = (SparkSession.builder.master("local[*]").appName("verif")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    df = spark.createDataFrame([("a", 1), ("b", 2), ("a", 3)], ["cle", "val"])
    res = {r["cle"]: r["s"] for r in df.groupBy("cle").agg(F.sum("val").alias("s")).collect()}
    assert res == {"a": 4, "b": 2}
    ui = spark.sparkContext.uiWebUrl
    rdd = spark.sparkContext.parallelize("le chat et le chien".split()).map(lambda m: (m, 1)).reduceByKey(lambda a, b: a + b).collect()
    return f"groupBy + MapReduce OK, Spark UI : {ui}"
essai("PySpark : session locale", t_spark, "vérifier Java et la variable JAVA_HOME")

def t_spark_parquet():
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()
    chemin = os.path.join(tempfile.gettempdir(), "verif_parquet")
    spark.range(10).write.mode("overwrite").parquet(chemin)
    n = spark.read.parquet(chemin).count()
    spark.stop(); shutil.rmtree(chemin, ignore_errors=True)
    return f"écriture et relecture Parquet OK ({n} lignes)"
essai("PySpark : écriture Parquet (J3 M8)", t_spark_parquet,
      "sous Windows : installer winutils.exe + hadoop.dll et définir HADOOP_HOME", bloquant=False)

def t_ecriture():
    d = os.path.join(os.getcwd(), "_test_ecriture"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "x.txt"); open(f, "w", encoding="utf-8").write("é")
    shutil.rmtree(d)
    return f"dossier {os.getcwd()}"
essai("Droits d'écriture dans le dossier courant", t_ecriture)

# ---------------------------------------------------------------------
section("4. Accès Internet (utile, pas bloquant : chaque TP a une solution de secours)")

def t_dns():
    socket.create_connection(("pypi.org", 443), timeout=8).close()
    return "pypi.org joignable"
essai("Connexion sortante HTTPS", t_dns, "pas d'Internet : prévoir les paquets et données en local", bloquant=False)

def t_api():
    import requests
    r = requests.get("https://geo.api.gouv.fr/communes", params={"nom": "Lyon", "fields": "nom,population"}, timeout=10)
    r.raise_for_status()
    return f"{len(r.json())} réponses (TP M3, partie API publique)"
essai("API publique geo.api.gouv.fr (J1)", t_api, "facultatif : le TP M3 continue sans", bloquant=False)

def t_yfinance():
    import yfinance as yf
    d = yf.download("AAPL", period="1mo", progress=False, auto_adjust=True)
    if d is None or len(d) == 0:
        raise RuntimeError("aucune donnée reçue (Yahoo bloqué ?) : le TP utilisera cours_secours.csv")
    return f"{len(d)} séances AAPL téléchargées (atelier finance J2)"
essai("Yahoo Finance via yfinance (J2)", t_yfinance, bloquant=False)

def t_mnist():
    from tensorflow import keras
    (xa, ya), (xt, yt) = keras.datasets.mnist.load_data()
    return f"MNIST : {xa.shape[0]} images d'entraînement, {xt.shape[0]} de test (J3 M7)"
essai("Téléchargement de MNIST (J3)", t_mnist, "sans Internet, copier mnist.npz dans ~/.keras/datasets/", bloquant=False)

# ---------------------------------------------------------------------
section("BILAN")
nb = {s: sum(1 for b in BILAN if b[0] == s) for s in ("OK", "ATTENTION", "KO")}
print(f"OK : {nb['OK']}   ATTENTION : {nb['ATTENTION']}   KO : {nb['KO']}")
for s, t, d in BILAN:
    if s != "OK":
        print(f"  [{s}] {t} : {d}")
if nb["KO"] == 0:
    print("\nEnvironnement prêt pour les trois jours.")
else:
    print("\nCorriger les lignes KO ci-dessus avant mercredi.")
