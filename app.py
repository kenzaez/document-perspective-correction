# Interface pour tester la correction de perspective sur une photo
# Lancer avec : python -m streamlit run app.py
# Les fonctions sont celles du notebook.

import itertools
import cv2
import numpy as np
import streamlit as st

HAUTEUR = 500

def pretraiter(image, lissage="median", seuils=(6, 18), fermeture=27, k=5):
    ratio = image.shape[0] / HAUTEUR
    petite = cv2.resize(image, (round(image.shape[1] / ratio), HAUTEUR), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)

    if lissage == "gaussien":
        lisse = cv2.GaussianBlur(gris, (k, k), 0)
    elif lissage == "moyenneur":
        lisse = cv2.blur(gris, (k, k))
    elif lissage == "median":
        lisse = cv2.medianBlur(gris, k)
    else:
        lisse = gris

    # efface le texte
    if fermeture > 0:
        lisse = cv2.morphologyEx(lisse, cv2.MORPH_CLOSE, np.ones((fermeture, fermeture), np.uint8))

    if seuils == "otsu":
        otsu, _ = cv2.threshold(lisse, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        seuils = (0.5 * otsu, otsu)
    bords = cv2.Canny(lisse, seuils[0], seuils[1])
    bords_dil = cv2.dilate(bords, np.ones((3, 3), np.uint8))

    return dict(petite=petite, ratio=ratio, gris=gris, lisse=lisse, bords=bords, bords_dil=bords_dil)

def ordonner(pts):
    # ordre : haut gauche, haut droit, bas droit, bas gauche
    pts = np.array(pts, np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0)

def candidats_contours(bords_dil):
    contours, _ = cv2.findContours(bords_dil, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    quads = []
    for c in contours:
        c = cv2.convexHull(c)
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            quads.append(ordonner(approx))
    return np.array(quads, np.float32).reshape(-1, 4, 2)

def detecter_lignes(bords, angle=0, nb_max=10):
    # deux groupes : lignes à moins de 45 degrés de la direction "angle", et les autres
    segments = cv2.HoughLinesP(bords, 1, np.pi / 180, threshold=30, minLineLength=30, maxLineGap=10)
    groupe1, groupe2 = [], []
    if segments is None:
        return groupe1, groupe2
    segments = segments.reshape(-1, 4).astype(float)
    longueurs = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])

    h, w = bords.shape
    for x1, y1, x2, y2 in segments[np.argsort(-longueurs)]:
        theta = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        ecart = abs((theta - angle + 90) % 180 - 90)
        groupe = groupe1 if ecart <= 45 else groupe2

        # droite a*x + b*y + c = 0
        a, b = np.sin(np.radians(theta)), -np.cos(np.radians(theta))
        c = -(a * x1 + b * y1)
        dist = a * w / 2 + b * h / 2 + c     # distance au centre de l'image

        deja_vue = False
        for a2, b2, c2 in groupe:
            dist2 = a2 * w / 2 + b2 * h / 2 + c2
            cos = a * a2 + b * b2
            if abs(cos) > 0.997 and abs(dist - np.sign(cos) * dist2) < 8:
                deja_vue = True
        if not deja_vue and len(groupe) < nb_max:
            groupe.append((a, b, c))
    return groupe1, groupe2

def intersection(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1 + 1e-9
    return (b1 * c2 - b2 * c1) / det, (a2 * c1 - a1 * c2) / det

def candidats_hough(bords, angles=(0, 45)):
    quads = []
    for angle in angles:
        groupe1, groupe2 = detecter_lignes(bords, angle)
        for l1, l2 in itertools.combinations(groupe1, 2):
            for m1, m2 in itertools.combinations(groupe2, 2):
                quads.append([intersection(l1, m1), intersection(l1, m2),
                              intersection(l2, m2), intersection(l2, m1)])
    return np.array(quads, np.float32).reshape(-1, 4, 2)

def calculer_aires(q):
    x, y = q[:, :, 0], q[:, :, 1]
    return np.abs((x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum(axis=1)) / 2

def filtrer(q, forme):
    if len(q) == 0:
        return q
    h, w = forme
    cotes = np.roll(q, -1, axis=1) - q
    longueurs = np.linalg.norm(cotes, axis=2) + 1e-9
    u = cotes / longueurs[:, :, None]
    suivant = np.roll(u, -1, axis=1)

    produit_vect = u[:, :, 0] * suivant[:, :, 1] - u[:, :, 1] * suivant[:, :, 0]
    convexe = (produit_vect > 0).all(axis=1) | (produit_vect < 0).all(axis=1)
    cosinus = np.abs((u * suivant).sum(axis=2)).max(axis=1)     # 0.5 = angle de 60 degrés
    rapport = longueurs[:, :2] / longueurs[:, 2:]
    rapport = np.maximum(rapport, 1 / rapport).max(axis=1)
    dim1 = longueurs[:, 0] + longueurs[:, 2]
    dim2 = longueurs[:, 1] + longueurs[:, 3]
    format_feuille = np.maximum(dim1 / dim2, dim2 / dim1)      # 1.41 pour une A4 vue de face
    aire = calculer_aires(q) / (h * w)
    dedans = ((q > -10) & (q < [w + 10, h + 10])).all(axis=(1, 2))

    return q[convexe & (cosinus < 0.5) & (rapport < 1.6) & (format_feuille < 2)
             & (aire > 0.05) & (aire < 0.9) & dedans]

def calculer_appui(q, bords_dil, n=50):
    h, w = bords_dil.shape
    t = np.linspace(0.03, 0.97, n)[:, None]
    points = q[:, :, None] * (1 - t) + np.roll(q, -1, axis=1)[:, :, None] * t
    x = np.clip(points[..., 0].round().astype(int), 0, w - 1)
    y = np.clip(points[..., 1].round().astype(int), 0, h - 1)
    return (bords_dil[y, x] > 0).mean(axis=(1, 2))

def trouver_coins(r, methode="les deux", angles=(0, 45)):
    quads = []
    if methode != "hough":
        quads.append(candidats_contours(r["bords_dil"]))
    if methode != "contours":
        quads.append(candidats_hough(r["bords"], angles))
    quads = filtrer(np.concatenate(quads), r["bords"].shape)
    if len(quads) == 0:
        return None
    score = calculer_appui(quads, r["bords_dil"]) ** 4 * calculer_aires(quads)
    # retour à la taille de l'image d'origine
    return ordonner(quads[score.argmax()]) * r["ratio"]

def calculer_matrice(coins):
    hg, hd, bd, bg = coins
    largeur = max(np.linalg.norm(hd - hg), np.linalg.norm(bd - bg))
    hauteur = max(np.linalg.norm(bg - hg), np.linalg.norm(bd - hd))
    if hauteur >= largeur:
        hauteur = max(hauteur, largeur * np.sqrt(2))
        largeur = hauteur / np.sqrt(2)
    else:
        largeur = max(largeur, hauteur * np.sqrt(2))
        hauteur = largeur / np.sqrt(2)
    w, h = round(largeur), round(hauteur)

    arrivee = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(coins.astype(np.float32), arrivee)
    return M, (w, h), arrivee

def redresser(image):
    r = pretraiter(image)
    coins = trouver_coins(r)
    if coins is None:
        return None, None
    M, taille, _ = calculer_matrice(coins)
    return cv2.warpPerspective(image, M, taille, flags=cv2.INTER_CUBIC), coins

st.set_page_config(page_title="Correction de perspective", layout="wide")
st.title("Correction de perspective d'un document")
st.write("Choisis une photo d'une feuille A4 prise de biais. La feuille doit être entière, "
         "sans objet dessus, et posée sur une table plus foncée.")

fichier = st.file_uploader("Photo du document", type=["jpg", "jpeg", "png"])

if fichier is not None:
    image = cv2.imdecode(np.frombuffer(fichier.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Impossible de lire cette image.")
        st.stop()

    doc, coins = redresser(image)
    if doc is None:
        st.error("Aucune feuille trouvée. Essaie avec un fond plus foncé.")
        st.stop()

    rotation = st.radio("Tourner le résultat", [0, 90, 180, 270], horizontal=True,
                        format_func=lambda d: f"{d}°")
    doc = np.ascontiguousarray(np.rot90(doc, -rotation // 90))

    vue = image.copy()
    epaisseur = max(2, image.shape[0] // 200)
    cv2.polylines(vue, [coins.astype(np.int32)], True, (0, 0, 255), epaisseur)

    gauche, droite = st.columns(2)
    gauche.subheader("Coins trouvés")
    gauche.image(vue, channels="BGR")
    droite.subheader("Document redressé")
    droite.image(doc, channels="BGR")

    _, png = cv2.imencode(".png", doc)
    st.download_button("Télécharger le document", png.tobytes(), "document_redresse.png", "image/png")
    st.caption("Si le cadre rouge n'est pas sur la feuille, la détection a échoué.")

    with st.expander("Voir les étapes"):
        r = pretraiter(image)
        c1, c2, c3 = st.columns(3)
        c1.image(r["gris"], caption="Niveaux de gris")
        c2.image(r["lisse"], caption="Médian + fermeture")
        c3.image(r["bords"], caption="Canny")
