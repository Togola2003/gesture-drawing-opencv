# Vision gestuelle · dessiner dans l'air

> Une webcam, deux mains, aucun contact : la main gauche choisit le mode, l'index droit dessine, déplace ou lance des effets.

![Python](https://img.shields.io/badge/Python-0B1A2E?style=flat-square&logo=python&logoColor=22D3EE)
![OpenCV](https://img.shields.io/badge/OpenCV-0B1A2E?style=flat-square&logo=opencv&logoColor=22D3EE)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0B1A2E?style=flat-square&logo=mediapipe&logoColor=22D3EE)
![Projet](https://img.shields.io/badge/projet-personnel-0B1A2E?style=flat-square)
![Licence](https://img.shields.io/badge/licence-MIT-8E8E93?style=flat-square)

![Schéma : les 21 points de la main suivis par MediaPipe, l'index trace un dessin](assets/schema-points-main.svg)

<sub>Schéma de principe. Démonstration filmée : `[À COMPLÉTER PAR NLT]` (GIF de quelques secondes à ajouter dans `assets/`).</sub>

**Fiche détaillée sur mon portfolio :** [togola-portfolio.vercel.app](https://togola-portfolio.vercel.app/fr/projects/vision-gestuelle)

## En bref

| | |
|---|---|
| Contexte | Projet personnel, depuis 08/2026 |
| Mon rôle | Conception de l'interaction (modes, gestes, machine à états), essais et réglages ; programme développé avec des assistants IA |
| Résultat | Suivi des deux mains en temps réel, 3 modes, 4 gestes de pince pour manipuler des objets |
| Stack | Python · OpenCV · MediaPipe Hand Landmarker · NumPy |

## Le problème

Interagir avec un ordinateur sans souris ni écran tactile, uniquement avec les mains devant une webcam : il faut distinguer des gestes proches et éviter les déclenchements accidentels.

## Ma démarche

1. **Suivi de main** avec MediaPipe Hand Landmarker : 21 points par main, deux mains à la fois.
2. **La main gauche choisit le mode**, la main droite agit : une séparation simple qui évite les confusions.
3. **Machine à états** : un mode ne change qu'après 8 images consécutives qui le confirment.
4. **Pinces avec hystérésis** : une pince s'active sous un seuil de 0,35 et ne se relâche qu'au-dessus de 0,55, confirmée sur 2 images.

```mermaid
stateDiagram-v2
    [*] --> PAUSE
    PAUSE --> DESSIN: 0 ou 1 doigt
    PAUSE --> FX: 2 doigts
    DESSIN --> PAUSE: 4 ou 5 doigts
    DESSIN --> FX: 2 doigts
    FX --> PAUSE: 4 ou 5 doigts
    FX --> DESSIN: 0 ou 1 doigt
```

<sub>Doigts levés de la main gauche. Chaque changement doit être confirmé sur 8 images consécutives.</sub>

| Mode | Main gauche | Main droite |
|---|---|---|
| Dessin | fermée (0 ou 1 doigt) | l'index dessine |
| Pause / objets | ouverte (4 ou 5 doigts) | pouce + index : déplacer · pouce + majeur : redimensionner · pouce + annulaire : tourner · pouce + auriculaire : supprimer |
| Effets | 2 doigts | pouce + index : charger · mouvement rapide : puissance · relâchement : lancer · impact : explosion |

Touches : `Q` ou `Échap` pour quitter, `C` pour effacer, `Z` pour annuler le dernier objet.

## Risques et parades dans le code

| Risque | Parade |
|---|---|
| Changer de mode au moindre tremblement | Confirmation sur 8 images avant tout changement de mode |
| Une pince qui s'ouvre et se ferme en boucle près du seuil | Hystérésis : activation sous 0,35, relâchement au-dessus de 0,55, confirmation sur 2 images |
| Mains gauche et droite inversées selon la webcam | Réglage `SWAP_HANDS` en tête de programme |
| Ce qui a réellement résisté pendant le développement | `[À COMPLÉTER PAR NLT]` |

## Ce que j'en retiens

`[À COMPLÉTER PAR NLT]` (une ou deux phrases à toi).

## Limites et suite

- Un seul fichier d'environ 2 150 lignes : à découper en modules (suivi, gestes, dessin, effets).
- Pas de tests automatiques pour l'instant.
- Testé sous Windows avec une webcam intégrée ; sous Linux, le backend caméra par défaut est utilisé.

## Lancer le projet

1. Télécharger le modèle **Hand Landmarker** de Google MediaPipe (licence Apache 2.0) et le placer à côté du programme, sous le nom `hand_landmarker.task` :
   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python gesture_drawing.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
python gesture_drawing.py
```

Réglages en tête de `gesture_drawing.py` : `CAM_INDEX` (numéro de webcam), `FRAME_W` et `FRAME_H` (résolution), `SWAP_HANDS` (si les mains sont inversées).

## English summary

Personal project (since August 2026): draw in the air with your hands in front of a webcam, using Python, OpenCV and MediaPipe Hand Landmarker (21 landmarks per hand, two hands tracked).
The number of raised left-hand fingers selects the mode (draw, pause/objects, effects) and the right hand acts; pinch gestures move, resize, rotate or delete objects.
Robustness comes from a state machine that needs 8 consecutive frames to switch modes and from pinch hysteresis (0.35 on, 0.55 off).
The program was developed with AI assistants; I designed the interaction, tested and tuned it. Single 2,150-line script, no automated tests yet.
