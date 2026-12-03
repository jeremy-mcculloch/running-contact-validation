"""BIO-03 verification fixture: an illustrative marker mapping and IK settings.

**Not approved scientific settings.** The marker set, weights, coordinate
locking and bounds are open (issue #30 approval gate; spec Section 36 gate 1,
Section 33.1 gates 3-4). This fixture only exercises the solver:

* markers: the Rajagopal 2016 template's surface markers (virtual joint-centre
  markers ``*JC`` and the tibial-plateau markers are excluded), each mapped to
  an experimental label of the same name; weight 1, except 10 on the pelvis
  markers, to exercise non-uniform weights;
* coordinates: the 16 approved sagittal coordinates (spec Section 33) are
  free, except ``mtp_angle_r/l`` (no toe marker on the template, so they are
  not observable; Section 33.1 gate 3) which are locked at 0; every other
  coordinate is locked at its Section 33.1 configuration value.

It is shared by ``tests/unit/test_bio03_inverse_kinematics.py`` and
``scripts/bio03_opensim_ik_reference.py`` (which imports it by path).
"""

from __future__ import annotations

import math

SAGITTAL = (
    "pelvis_tilt", "pelvis_tx", "pelvis_ty", "lumbar_extension",
    "hip_flexion_r", "knee_angle_r", "ankle_angle_r", "mtp_angle_r", "arm_flex_r", "elbow_flex_r",
    "hip_flexion_l", "knee_angle_l", "ankle_angle_l", "mtp_angle_l", "arm_flex_l", "elbow_flex_l",
)
PRO_SUP_STINGEL_WELD_RAD = 1.48353
CONFIGURATION = {  # spec Section 33.1 (scripts/bio00_template.py STINGEL_CONFIGURATION)
    "pelvis_list": 0.0, "pelvis_rotation": 0.0, "lumbar_bending": 0.0, "lumbar_rotation": 0.0,
    "pelvis_tz": 0.0,
    "hip_adduction_r": 0.0, "hip_rotation_r": 0.0, "hip_adduction_l": 0.0, "hip_rotation_l": 0.0,
    "subtalar_angle_r": 0.0, "subtalar_angle_l": 0.0,
    "arm_add_r": 0.0, "arm_rot_r": 0.0, "arm_add_l": 0.0, "arm_rot_l": 0.0,
    "pro_sup_r": PRO_SUP_STINGEL_WELD_RAD, "pro_sup_l": PRO_SUP_STINGEL_WELD_RAD,
    "wrist_flex_r": 0.0, "wrist_dev_r": 0.0, "wrist_flex_l": 0.0, "wrist_dev_l": 0.0,
}
LOCKED = {**CONFIGURATION, "mtp_angle_r": 0.0, "mtp_angle_l": 0.0}
FREE = tuple(c for c in SAGITTAL if c not in LOCKED)

EXCLUDED_MARKERS = ("RSJC", "LSJC", "RHJC", "LHJC", "RKJC", "LKJC", "RAJC", "LAJC", "REJC", "LEJC",
                    "R_tibial_plateau", "L_tibial_plateau")
PELVIS_MARKERS = ("RASI", "LASI", "RPSI", "LPSI")


def marker_weights(template_markers) -> dict[str, float]:
    return {m: (10.0 if m in PELVIS_MARKERS else 1.0) for m in template_markers if m not in EXCLUDED_MARKERS}


def running_poses(n_frames: int, rate_hz: float) -> list[dict[str, float]]:
    """Smooth synthetic running-like sagittal poses inside the template ranges (rad, m)."""
    poses = []
    for k in range(n_frames):
        t = k / rate_hz
        ph = 2.0 * math.pi * t / 0.7  # 0.7 s stride
        poses.append({
            "pelvis_tx": 0.4 + 3.5 * t, "pelvis_ty": 0.95 + 0.04 * math.sin(2 * ph),
            "pelvis_tilt": -0.12 + 0.05 * math.sin(2 * ph), "lumbar_extension": -0.15 + 0.04 * math.cos(2 * ph),
            "hip_flexion_r": 0.35 + 0.55 * math.sin(ph), "hip_flexion_l": 0.35 - 0.55 * math.sin(ph),
            "knee_angle_r": 0.9 + 0.75 * math.sin(ph + 1.2), "knee_angle_l": 0.9 - 0.75 * math.sin(ph + 1.2),
            "ankle_angle_r": 0.05 + 0.3 * math.sin(ph - 0.6), "ankle_angle_l": 0.05 - 0.3 * math.sin(ph - 0.6),
            "arm_flex_r": -0.5 * math.sin(ph), "arm_flex_l": 0.5 * math.sin(ph),
            "elbow_flex_r": 1.4 + 0.2 * math.sin(ph), "elbow_flex_l": 1.4 - 0.2 * math.sin(ph),
        })
    return poses
