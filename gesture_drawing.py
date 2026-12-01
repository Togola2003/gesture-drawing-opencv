"""
GESTURE INTERFACE - BOOSTED VERSION

MODES :
    Main gauche fermée  -> DESSIN
    Main gauche ouverte -> PAUSE / OBJETS
    2 doigts             -> FX

DESSIN :
    Index droit = dessin

PAUSE / OBJETS :
    Pouce + index       = déplacer
    Pouce + majeur      = redimensionner
    Pouce + annulaire   = rotation
    Pouce + auriculaire = supprimer

FX :
    Index droit = énergie
    Pouce + index = charger
    Mouvement rapide = puissance
    Relâchement = lancer
    Impact = explosion

TOUCHES :
    Q / ESC = quitter
    C       = effacer
    Z       = annuler dernier objet
"""

import math
import sys
import random
import time

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "hand_landmarker.task"

CAM_INDEX = 0

# DirectShow sous Windows ; backend par défaut ailleurs (Linux, macOS)
CAM_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

FRAME_W = 1280
FRAME_H = 720

MIRROR_VIEW = True

# Ton installation actuelle fonctionne avec ce réglage.
# Si un jour les mains sont inversées, change uniquement ceci.
SWAP_HANDS = True


# ============================================================
# MODES
# ============================================================

FRAMES_NEEDED = 8


# ============================================================
# PINCES
# ============================================================

PINCH_ON = 0.35
PINCH_OFF = 0.55

PINCH_CONFIRM_FRAMES = 2


# ============================================================
# OBJETS
# ============================================================

SELECT_TOLERANCE = 40
MIN_POINT_DIST = 3

MIN_SCALE = 0.25
MAX_SCALE = 4.0


# ============================================================
# COULEURS BGR
# ============================================================

BLUE_HALO = (255, 80, 0)
BLUE_MAIN = (255, 0, 0)

WHITE = (255, 255, 255)

CYAN = (255, 255, 0)

GREEN = (0, 255, 0)

YELLOW = (0, 255, 255)

ORANGE = (0, 165, 255)

RED = (0, 0, 255)


# ============================================================
# RENDU
# ============================================================

TH_HALO = 12
TH_MAIN = 5


# ============================================================
# LANDMARKS
# ============================================================

WRIST = 0

THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

MIDDLE_MCP = 9

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]


# ============================================================
# OUTILS GEOMETRIQUES
# ============================================================

def dist(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def angle_between(a, b):
    return math.atan2(
        b[1] - a[1],
        b[0] - a[0]
    )


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2 * math.pi

    while angle < -math.pi:
        angle += 2 * math.pi

    return angle


def lm_px(landmark, width, height):
    return (
        int(landmark.x * width),
        int(landmark.y * height)
    )


def point_segment_distance(p, a, b):

    ax, ay = a
    bx, by = b

    px, py = p

    dx = bx - ax
    dy = by - ay

    if dx == 0 and dy == 0:
        return dist(p, a)

    t = (
        ((px - ax) * dx + (py - ay) * dy)
        / (dx * dx + dy * dy)
    )

    t = max(0.0, min(1.0, t))

    proj = (
        ax + t * dx,
        ay + t * dy
    )

    return dist(p, proj)


# ============================================================
# OBJETS
# ============================================================

def object_bbox(obj):

    points = obj["points"]

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    return (
        min(xs),
        min(ys),
        max(xs),
        max(ys)
    )


def object_center(obj):

    xmin, ymin, xmax, ymax = object_bbox(obj)

    return (
        (xmin + xmax) / 2,
        (ymin + ymax) / 2
    )


def distance_to_object(point, obj):

    points = obj["points"]

    if len(points) == 1:
        return dist(point, points[0])

    best = float("inf")

    for i in range(len(points) - 1):

        d = point_segment_distance(
            point,
            points[i],
            points[i + 1]
        )

        if d < best:
            best = d

    return best


def find_object_at(point, objects, tolerance):

    for i in range(
        len(objects) - 1,
        -1,
        -1
    ):

        obj = objects[i]

        xmin, ymin, xmax, ymax = object_bbox(obj)

        if not (
            xmin - tolerance <= point[0] <= xmax + tolerance
            and
            ymin - tolerance <= point[1] <= ymax + tolerance
        ):
            continue

        if distance_to_object(
            point,
            obj
        ) <= tolerance:

            return i

    return None


def translate_object(obj, dx, dy):

    obj["points"] = [
        (
            x + dx,
            y + dy
        )
        for x, y in obj["points"]
    ]


def scale_object(obj, factor):

    cx, cy = object_center(obj)

    factor = max(
        MIN_SCALE,
        min(MAX_SCALE, factor)
    )

    obj["points"] = [
        (
            int(cx + (x - cx) * factor),
            int(cy + (y - cy) * factor)
        )
        for x, y in obj["points"]
    ]


def rotate_object(obj, delta_angle):

    cx, cy = object_center(obj)

    cos_a = math.cos(delta_angle)
    sin_a = math.sin(delta_angle)

    new_points = []

    for x, y in obj["points"]:

        dx = x - cx
        dy = y - cy

        nx = (
            cx
            + dx * cos_a
            - dy * sin_a
        )

        ny = (
            cy
            + dx * sin_a
            + dy * cos_a
        )

        new_points.append(
            (
                int(nx),
                int(ny)
            )
        )

    obj["points"] = new_points


# ============================================================
# ANALYSE MAIN
# ============================================================

def fingers_extended(landmarks):

    wrist = (
        landmarks[WRIST].x,
        landmarks[WRIST].y
    )

    count = 0

    for tip_id, pip_id in zip(
        FINGER_TIPS,
        FINGER_PIPS
    ):

        tip = (
            landmarks[tip_id].x,
            landmarks[tip_id].y
        )

        pip = (
            landmarks[pip_id].x,
            landmarks[pip_id].y
        )

        if dist(
            tip,
            wrist
        ) > dist(
            pip,
            wrist
        ) * 1.10:

            count += 1

    return count


def pinch_ratio(landmarks, finger_tip_id):

    thumb = (
        landmarks[THUMB_TIP].x,
        landmarks[THUMB_TIP].y
    )

    finger = (
        landmarks[finger_tip_id].x,
        landmarks[finger_tip_id].y
    )

    wrist = (
        landmarks[WRIST].x,
        landmarks[WRIST].y
    )

    middle_mcp = (
        landmarks[MIDDLE_MCP].x,
        landmarks[MIDDLE_MCP].y
    )

    scale = dist(
        wrist,
        middle_mcp
    )

    if scale < 1e-6:
        return 999

    return dist(
        thumb,
        finger
    ) / scale


def split_hands(result):

    left_hand = None
    right_hand = None

    if result is None:
        return left_hand, right_hand

    if not result.hand_landmarks:
        return left_hand, right_hand

    for hand_landmarks, handedness in zip(
        result.hand_landmarks,
        result.handedness
    ):

        label = handedness[0].category_name

        if SWAP_HANDS:

            label = (
                "Left"
                if label == "Right"
                else "Right"
            )

        if label == "Right":

            right_hand = hand_landmarks

        elif label == "Left":

            left_hand = hand_landmarks

    return left_hand, right_hand


# ============================================================
# RENDU OBJET
# ============================================================

def draw_object(
    image,
    obj,
    highlight=None
):

    points = np.array(
        obj["points"],
        dtype=np.int32
    )

    if len(points) < 2:

        cv2.circle(
            image,
            tuple(points[0]),
            TH_MAIN,
            BLUE_MAIN,
            -1,
            cv2.LINE_AA
        )

        return

    cv2.polylines(
        image,
        [points],
        False,
        BLUE_HALO,
        TH_HALO,
        cv2.LINE_AA
    )

    cv2.polylines(
        image,
        [points],
        False,
        BLUE_MAIN,
        TH_MAIN,
        cv2.LINE_AA
    )

    if highlight is not None:

        xmin, ymin, xmax, ymax = object_bbox(obj)

        margin = 12

        cv2.rectangle(
            image,
            (
                xmin - margin,
                ymin - margin
            ),
            (
                xmax + margin,
                ymax + margin
            ),
            highlight,
            2,
            cv2.LINE_AA
        )


# ============================================================
# PARTICULES
# ============================================================

class Particle:

    def __init__(
        self,
        x,
        y,
        color,
        vx=None,
        vy=None,
        life=None,
        size=None
    ):

        self.x = float(x)
        self.y = float(y)

        self.vx = (
            float(vx)
            if vx is not None
            else random.uniform(-4, 4)
        )

        self.vy = (
            float(vy)
            if vy is not None
            else random.uniform(-4, 4)
        )

        self.life = (
            life
            if life is not None
            else random.randint(30, 70)
        )

        self.max_life = self.life

        self.size = (
            size
            if size is not None
            else random.randint(2, 6)
        )

        self.color = color

    def update(self):

        self.x += self.vx
        self.y += self.vy

        self.vx *= 0.985
        self.vy *= 0.985

        self.vy += 0.05

        self.life -= 1

    def draw(self, image):

        if self.life <= 0:
            return

        alpha = (
            self.life
            / self.max_life
        )

        radius = max(
            1,
            int(self.size * alpha)
        )

        cv2.circle(
            image,
            (
                int(self.x),
                int(self.y)
            ),
            radius,
            self.color,
            -1,
            cv2.LINE_AA
        )


def spawn_particle_trail(
    particles,
    x,
    y,
    vx,
    vy,
    amount
):

    colors = [
        BLUE_MAIN,
        CYAN,
        WHITE,
        ORANGE
    ]

    for _ in range(amount):

        spread_x = random.uniform(
            -2,
            2
        )

        spread_y = random.uniform(
            -2,
            2
        )

        particles.append(
            Particle(
                x,
                y,
                random.choice(colors),
                vx * random.uniform(0.2, 0.6)
                + spread_x,
                vy * random.uniform(0.2, 0.6)
                + spread_y,
                random.randint(20, 55),
                random.randint(2, 5)
            )
        )


def explosion(
    particles,
    x,
    y,
    power=10
):

    colors = [
        BLUE_MAIN,
        CYAN,
        WHITE,
        ORANGE,
        YELLOW
    ]

    for _ in range(
        int(power * 10)
    ):

        angle = random.uniform(
            0,
            math.tau
        )

        speed = random.uniform(
            power * 0.4,
            power
        )

        particles.append(
            Particle(
                x,
                y,
                random.choice(colors),
                math.cos(angle) * speed,
                math.sin(angle) * speed,
                random.randint(35, 90),
                random.randint(2, 7)
            )
        )


# ============================================================
# ENERGY ORB
# ============================================================

def draw_energy_orb(
    image,
    center,
    radius,
    charge
):

    x, y = center

    # Halo
    for r in range(
        radius + 30,
        radius,
        -5
    ):

        alpha = (
            radius + 30 - r
        ) / 30

        color = (
            int(255 * alpha),
            int(100 * alpha),
            int(255 * alpha)
        )

        cv2.circle(
            image,
            center,
            r,
            color,
            2,
            cv2.LINE_AA
        )

    # Anneaux
    cv2.circle(
        image,
        center,
        radius,
        BLUE_MAIN,
        3,
        cv2.LINE_AA
    )

    cv2.circle(
        image,
        center,
        max(2, radius - 7),
        CYAN,
        2,
        cv2.LINE_AA
    )

    # Coeur blanc
    cv2.circle(
        image,
        center,
        max(4, radius // 3),
        WHITE,
        -1,
        cv2.LINE_AA
    )

    # Anneau de charge
    cv2.ellipse(
        image,
        center,
        (
            radius + 10,
            radius + 10
        ),
        0,
        -90,
        -90 + 360 * charge,
        YELLOW,
        4,
        cv2.LINE_AA
    )


# ============================================================
# PROJECTILE
# ============================================================

class EnergyProjectile:

    def __init__(
        self,
        x,
        y,
        vx,
        vy
    ):

        self.x = float(x)
        self.y = float(y)

        self.vx = float(vx)
        self.vy = float(vy)

        self.radius = 18

        self.life = 180

        self.trail = []

    def update(self):

        self.trail.append(
            (
                int(self.x),
                int(self.y)
            )
        )

        if len(self.trail) > 18:
            self.trail.pop(0)

        self.x += self.vx
        self.y += self.vy

        self.vx *= 0.998
        self.vy *= 0.998

        self.life -= 1

    def draw(self, image):

        for i, point in enumerate(
            self.trail
        ):

            alpha = (
                i
                / max(1, len(self.trail))
            )

            r = max(
                1,
                int(
                    self.radius
                    * alpha
                    * 0.5
                )
            )

            cv2.circle(
                image,
                point,
                r,
                BLUE_MAIN,
                -1,
                cv2.LINE_AA
            )

        cv2.circle(
            image,
            (
                int(self.x),
                int(self.y)
            ),
            self.radius + 8,
            BLUE_MAIN,
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            image,
            (
                int(self.x),
                int(self.y)
            ),
            self.radius,
            CYAN,
            2,
            cv2.LINE_AA
        )

        cv2.circle(
            image,
            (
                int(self.x),
                int(self.y)
            ),
            6,
            WHITE,
            -1,
            cv2.LINE_AA
        )


# ============================================================
# HUD
# ============================================================

def draw_hud(
    image,
    mode,
    objects,
    selected,
    hovered,
    manipulation,
    fx_speed,
    charge
):

    h, w = image.shape[:2]

    overlay = image.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (w, 108),
        (18, 18, 18),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.55,
        image,
        0.45,
        0,
        image
    )

    if mode == "DESSIN":

        mode_color = YELLOW

    elif mode == "FX":

        mode_color = CYAN

    else:

        mode_color = WHITE

    cv2.putText(
        image,
        f"MODE : {mode}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        mode_color,
        2,
        cv2.LINE_AA
    )

    if mode == "FX":

        state = (
            f"FX  vitesse={fx_speed:.1f} "
            f"charge={int(charge * 100)}%"
        )

        color = CYAN

    elif manipulation == "MOVE":

        state = "OBJET : DEPLACEMENT"

        color = GREEN

    elif manipulation == "SCALE":

        state = "OBJET : SCALE"

        color = YELLOW

    elif manipulation == "ROTATE":

        state = "OBJET : ROTATION"

        color = ORANGE

    elif manipulation == "DELETE":

        state = "OBJET : SUPPRESSION"

        color = RED

    elif hovered is not None:

        state = (
            f"OBJET {hovered + 1} SURVOLE"
        )

        color = CYAN

    else:

        state = "MAIN DROITE LIBRE"

        color = WHITE

    cv2.putText(
        image,
        state,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"OBJETS : {len(objects)}",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        WHITE,
        1,
        cv2.LINE_AA
    )


# ============================================================
# MAIN
# ============================================================

def main():

    options = vision.HandLandmarkerOptions(

        base_options=mp_tasks.BaseOptions(
            model_asset_path=MODEL_PATH
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_hands=2,

        min_hand_detection_confidence=0.6,

        min_hand_presence_confidence=0.6,

        min_tracking_confidence=0.6
    )

    landmarker = (
        vision.HandLandmarker
        .create_from_options(options)
    )

    camera = cv2.VideoCapture(
        CAM_INDEX,
        CAM_BACKEND
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_W
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_H
    )

    if not camera.isOpened():

        print(
            "Impossible d'ouvrir la webcam."
        )

        landmarker.close()

        return


    # ========================================================
    # ETATS
    # ========================================================

    objects = []

    current_stroke = []

    mode = "PAUSE"

    candidate_mode = None

    candidate_count = 0


    # ========================================================
    # MANIPULATION OBJETS
    # ========================================================

    selected_index = None

    hovered_index = None

    manipulation = None

    last_manip_position = None

    last_scale_distance = None

    last_rotation_angle = None

    pinch_counters = {
        "index": 0,
        "middle": 0,
        "ring": 0,
        "pinky": 0
    }


    # ========================================================
    # FX
    # ========================================================

    particles = []

    projectiles = []

    orb_position = None

    orb_radius = 35

    charge = 0.0

    fx_speed = 0.0

    last_fx_position = None

    was_charging = False

    last_explosion = 0


    # ========================================================
    # TEMPS
    # ========================================================

    last_ts = -1


    # ========================================================
    # BOUCLE
    # ========================================================

    while True:

        ok, frame = camera.read()

        if not ok:
            break


        if MIRROR_VIEW:

            frame = cv2.flip(
                frame,
                1
            )

        h, w = frame.shape[:2]


        # ====================================================
        # MEDIAPIPE
        # ====================================================

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            time.perf_counter() * 1000
        )

        if timestamp <= last_ts:

            timestamp = last_ts + 1

        last_ts = timestamp

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        left_hand, right_hand = split_hands(
            result
        )


        # ====================================================
        # MAIN GAUCHE : MODE
        # ====================================================

        desired_mode = None

        if left_hand is not None:

            number_fingers = fingers_extended(
                left_hand
            )

            if number_fingers <= 1:

                desired_mode = "DESSIN"

            elif number_fingers == 2:

                desired_mode = "FX"

            elif number_fingers >= 4:

                desired_mode = "PAUSE"


        if (
            desired_mode is not None
            and desired_mode != mode
        ):

            if desired_mode == candidate_mode:

                candidate_count += 1

            else:

                candidate_mode = desired_mode

                candidate_count = 1

            if candidate_count >= FRAMES_NEEDED:

                # Terminer le dessin
                if (
                    mode == "DESSIN"
                    and
                    len(current_stroke) >= 2
                ):

                    objects.append({
                        "points": current_stroke.copy()
                    })

                current_stroke = []

                mode = desired_mode

                candidate_mode = None

                candidate_count = 0

                selected_index = None

                hovered_index = None

                manipulation = None

                last_manip_position = None

                last_scale_distance = None

                last_rotation_angle = None

        else:

            candidate_mode = None
            candidate_count = 0


        # ====================================================
        # MAIN DROITE : POSITIONS
        # ====================================================

        index_pos = None
        thumb_pos = None
        middle_pos = None
        ring_pos = None
        pinky_pos = None

        if right_hand is not None:

            index_pos = lm_px(
                right_hand[INDEX_TIP],
                w,
                h
            )

            thumb_pos = lm_px(
                right_hand[THUMB_TIP],
                w,
                h
            )

            middle_pos = lm_px(
                right_hand[MIDDLE_TIP],
                w,
                h
            )

            ring_pos = lm_px(
                right_hand[RING_TIP],
                w,
                h
            )

            pinky_pos = lm_px(
                right_hand[PINKY_TIP],
                w,
                h
            )


        # ====================================================
        # MODE DESSIN
        # ====================================================

        if mode == "DESSIN":

            if index_pos is not None:

                if (
                    not current_stroke
                    or
                    dist(
                        index_pos,
                        current_stroke[-1]
                    ) >= MIN_POINT_DIST
                ):

                    current_stroke.append(
                        index_pos
                    )

            else:

                if len(current_stroke) >= 2:

                    objects.append({
                        "points": current_stroke.copy()
                    })

                current_stroke = []


        # ====================================================
        # MODE PAUSE : OBJETS
        # ====================================================

        elif mode == "PAUSE":

            if right_hand is None:

                hovered_index = None

                manipulation = None

                selected_index = None

                last_manip_position = None

                last_scale_distance = None

                last_rotation_angle = None

            else:

                # ---------------------------------------------
                # SURVOL
                # ---------------------------------------------

                hovered_index = find_object_at(
                    index_pos,
                    objects,
                    SELECT_TOLERANCE
                )


                # ---------------------------------------------
                # RATIOS DE PINCE
                # ---------------------------------------------

                pinch_index = pinch_ratio(
                    right_hand,
                    INDEX_TIP
                )

                pinch_middle = pinch_ratio(
                    right_hand,
                    MIDDLE_TIP
                )

                pinch_ring = pinch_ratio(
                    right_hand,
                    RING_TIP
                )

                pinch_pinky = pinch_ratio(
                    right_hand,
                    PINKY_TIP
                )


                # ---------------------------------------------
                # Détection de l'action
                # ---------------------------------------------

                action = None

                if pinch_index < PINCH_ON:

                    action = "MOVE"

                elif pinch_middle < PINCH_ON:

                    action = "SCALE"

                elif pinch_ring < PINCH_ON:

                    action = "ROTATE"

                elif pinch_pinky < PINCH_ON:

                    action = "DELETE"


                # ---------------------------------------------
                # Début interaction
                # ---------------------------------------------

                if action is not None:

                    if selected_index is None:

                        selected_index = find_object_at(
                            index_pos,
                            objects,
                            SELECT_TOLERANCE
                        )

                    if selected_index is not None:

                        manipulation = action


                        # -------------------------------------
                        # MOVE
                        # -------------------------------------

                        if action == "MOVE":

                            if last_manip_position is None:

                                last_manip_position = index_pos

                            else:

                                dx = (
                                    index_pos[0]
                                    - last_manip_position[0]
                                )

                                dy = (
                                    index_pos[1]
                                    - last_manip_position[1]
                                )

                                translate_object(
                                    objects[selected_index],
                                    dx,
                                    dy
                                )

                                last_manip_position = index_pos


                        # -------------------------------------
                        # SCALE
                        # -------------------------------------

                        elif action == "SCALE":

                            center = object_center(
                                objects[selected_index]
                            )

                            current_distance = dist(
                                middle_pos,
                                center
                            )

                            if (
                                last_scale_distance
                                is None
                            ):

                                last_scale_distance = (
                                    current_distance
                                )

                            else:

                                if last_scale_distance > 1:

                                    factor = (
                                        current_distance
                                        /
                                        last_scale_distance
                                    )

                                    factor = max(
                                        0.94,
                                        min(
                                            1.06,
                                            factor
                                        )
                                    )

                                    scale_object(
                                        objects[selected_index],
                                        factor
                                    )

                                last_scale_distance = (
                                    current_distance
                                )


                        # -------------------------------------
                        # ROTATION
                        # -------------------------------------

                        elif action == "ROTATE":

                            center = object_center(
                                objects[selected_index]
                            )

                            current_angle = angle_between(
                                center,
                                ring_pos
                            )

                            if (
                                last_rotation_angle
                                is None
                            ):

                                last_rotation_angle = (
                                    current_angle
                                )

                            else:

                                delta = normalize_angle(
                                    current_angle
                                    -
                                    last_rotation_angle
                                )

                                if abs(delta) > 0.005:

                                    rotate_object(
                                        objects[selected_index],
                                        delta
                                    )

                                last_rotation_angle = (
                                    current_angle
                                )


                        # -------------------------------------
                        # DELETE
                        # -------------------------------------

                        elif action == "DELETE":

                            del objects[
                                selected_index
                            ]

                            selected_index = None

                            manipulation = None


                else:

                    manipulation = None

                    last_manip_position = None

                    last_scale_distance = None

                    last_rotation_angle = None

                    selected_index = None


        # ====================================================
        # MODE FX
        # ====================================================

        elif mode == "FX":

            if right_hand is None:

                last_fx_position = None

                fx_speed = 0

            else:

                # ---------------------------------------------
                # Calcul de vitesse
                # ---------------------------------------------

                if last_fx_position is None:

                    last_fx_position = index_pos

                else:

                    dx = (
                        index_pos[0]
                        - last_fx_position[0]
                    )

                    dy = (
                        index_pos[1]
                        - last_fx_position[1]
                    )

                    movement = math.hypot(
                        dx,
                        dy
                    )

                    fx_speed = (
                        0.75 * fx_speed
                        +
                        0.25 * movement
                    )

                    last_fx_position = index_pos


                # ---------------------------------------------
                # Orb
                # ---------------------------------------------

                if orb_position is None:

                    orb_position = index_pos

                else:

                    orb_position = (
                        int(
                            0.82 * orb_position[0]
                            +
                            0.18 * index_pos[0]
                        ),

                        int(
                            0.82 * orb_position[1]
                            +
                            0.18 * index_pos[1]
                        )
                    )


                # ---------------------------------------------
                # PINCE = CHARGE
                # ---------------------------------------------

                index_pinch = pinch_ratio(
                    right_hand,
                    INDEX_TIP
                )

                charging = (
                    index_pinch < PINCH_ON
                )

                if charging:

                    was_charging = True

                    charge = min(
                        1.0,
                        charge + 0.025
                    )

                    orb_radius = int(
                        35
                        +
                        charge * 70
                    )

                    spawn_particle_trail(
                        particles,
                        orb_position[0],
                        orb_position[1],
                        0,
                        0,
                        int(
                            2
                            +
                            fx_speed / 4
                        )
                    )


                # ---------------------------------------------
                # Si on relâche après une charge
                # ---------------------------------------------

                elif was_charging:

                    was_charging = False


                    power = (
                        8
                        +
                        charge * 20
                        +
                        fx_speed * 0.8
                    )


                    # direction du dernier geste
                    if last_fx_position is not None:

                        vx = (
                            index_pos[0]
                            - last_fx_position[0]
                        )

                        vy = (
                            index_pos[1]
                            - last_fx_position[1]
                        )

                    else:

                        vx = 1
                        vy = 0


                    direction_norm = math.hypot(
                        vx,
                        vy
                    )

                    if direction_norm < 1:

                        vx = 1
                        vy = 0
                        direction_norm = 1


                    vx /= direction_norm
                    vy /= direction_norm


                    projectile = EnergyProjectile(
                        orb_position[0],
                        orb_position[1],
                        vx * power,
                        vy * power
                    )

                    projectiles.append(
                        projectile
                    )


                    explosion(
                        particles,
                        orb_position[0],
                        orb_position[1],
                        max(
                            4,
                            charge * 10
                        )
                    )


                    charge = 0

                    orb_radius = 35


        # ====================================================
        # PARTICULES
        # ====================================================

        alive_particles = []

        for particle in particles:

            particle.update()

            if particle.life > 0:

                alive_particles.append(
                    particle
                )

        particles = alive_particles


        # ====================================================
        # PROJECTILES
        # ====================================================

        alive_projectiles = []

        for projectile in projectiles:

            projectile.update()

            # Sortie de l'écran
            if (
                -100 < projectile.x < w + 100
                and
                -100 < projectile.y < h + 100
                and
                projectile.life > 0
            ):

                alive_projectiles.append(
                    projectile
                )

            else:

                explosion(
                    particles,
                    projectile.x,
                    projectile.y,
                    5
                )

        projectiles = alive_projectiles


        # ====================================================
        # RENDU OBJETS
        # ====================================================

        for i, obj in enumerate(objects):

            if i == selected_index:

                draw_object(
                    frame,
                    obj,
                    GREEN
                )

            elif i == hovered_index:

                draw_object(
                    frame,
                    obj,
                    CYAN
                )

            else:

                draw_object(
                    frame,
                    obj
                )


        # ====================================================
        # RENDU TRACE ACTUEL
        # ====================================================

        if len(current_stroke) >= 2:

            draw_object(
                frame,
                {
                    "points": current_stroke
                }
            )


        # ====================================================
        # RENDU FX
        # ====================================================

        if mode == "FX":

            if orb_position is not None:

                draw_energy_orb(
                    frame,
                    orb_position,
                    orb_radius,
                    charge
                )


        # ====================================================
        # PARTICULES
        # ====================================================

        for particle in particles:

            particle.draw(
                frame
            )


        # ====================================================
        # PROJECTILES
        # ====================================================

        for projectile in projectiles:

            projectile.draw(
                frame
            )


        # ====================================================
        # CURSEUR MAIN DROITE
        # ====================================================

        if right_hand is not None:

            if mode == "DESSIN":

                cv2.circle(
                    frame,
                    index_pos,
                    9,
                    WHITE,
                    2,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    index_pos,
                    4,
                    BLUE_MAIN,
                    -1,
                    cv2.LINE_AA
                )


            elif mode == "PAUSE":

                if manipulation == "MOVE":

                    cursor_color = GREEN

                elif manipulation == "SCALE":

                    cursor_color = YELLOW

                elif manipulation == "ROTATE":

                    cursor_color = ORANGE

                elif manipulation == "DELETE":

                    cursor_color = RED

                else:

                    cursor_color = WHITE


                cv2.circle(
                    frame,
                    index_pos,
                    10,
                    cursor_color,
                    2,
                    cv2.LINE_AA
                )


                # Dessiner les pinces potentielles
                cv2.line(
                    frame,
                    thumb_pos,
                    index_pos,
                    cursor_color,
                    2,
                    cv2.LINE_AA
                )

                cv2.line(
                    frame,
                    thumb_pos,
                    middle_pos,
                    cursor_color,
                    1,
                    cv2.LINE_AA
                )


            elif mode == "FX":

                # curseur
                cv2.circle(
                    frame,
                    index_pos,
                    int(
                        15
                        +
                        fx_speed * 0.7
                    ),
                    CYAN,
                    2,
                    cv2.LINE_AA
                )

                # cœur
                cv2.circle(
                    frame,
                    index_pos,
                    4,
                    WHITE,
                    -1,
                    cv2.LINE_AA
                )

                # charge
                if charge > 0:

                    cv2.putText(
                        frame,
                        "CHARGE",
                        (
                            index_pos[0] + 15,
                            index_pos[1]
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        YELLOW,
                        2,
                        cv2.LINE_AA
                    )


        # ====================================================
        # HUD
        # ====================================================

        draw_hud(
            frame,
            mode,
            objects,
            selected_index,
            hovered_index,
            manipulation,
            fx_speed,
            charge
        )


        # ====================================================
        # AFFICHAGE
        # ====================================================

        cv2.imshow(
            "GESTURE INTERFACE - BOOSTED",
            frame
        )


        # ====================================================
        # CLAVIER
        # ====================================================

        key = cv2.waitKey(1) & 0xFF


        if key in (
            ord("q"),
            27
        ):

            break


        elif key == ord("c"):

            objects.clear()

            current_stroke = []

            particles.clear()

            projectiles.clear()

            selected_index = None

            hovered_index = None

            charge = 0

            orb_position = None


        elif key == ord("z"):

            if objects:

                objects.pop()

            selected_index = None


    # ========================================================
    # FERMETURE
    # ========================================================

    camera.release()

    cv2.destroyAllWindows()

    landmarker.close()


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()