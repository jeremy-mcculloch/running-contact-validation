# Motion-capture input schema (BIO-01)

**Status:** implementation of issue #28. It defines how motion-capture data are stored and ingested. It adds no physics. The two data-source questions raised during review (§7) were approved in spec Section 34.

Code:
- `src/running_contact_validation/biomechanics/mocap.py`: the schema.
- `src/running_contact_validation/biomechanics/mocap_adapters.py`: the lab-export adapter boundary and the TRC reader/writer.
- `src/running_contact_validation/validation/force_data.py`: the validation-only force record.

Tests: `tests/unit/test_mocap_schema.py`, `tests/unit/test_mocap_boundary.py`, `tests/unit/test_mocap_c3d.py`.

## 1. Scope

| In scope | Not in scope (later issues / open decisions) |
|---|---|
| Versioned schema for marker labels, raw 3D positions, units, timestamps, sampling rate, missing-sample flags, trial metadata, subject anthropometry and the source coordinate frame | Filtering, interpolation, gap filling, resampling (BIO-04, D13) |
| Explicit unit conversion and exact re-expression in the project frame `L` | OpenSim IK and marker-to-model mapping (BIO-03; marker set open, spec §33 gate 4) |
| Adapter boundary for lab exports; a dependency-free TRC reader | Model scaling (BIO-02) |
| Separation of force/COP channels into a validation-only object; a C3D reader via `ezc3d` (spec §34) | |

Raw marker samples are never modified. `in_units` and `in_project_frame` return new objects and leave the original unchanged.

## 2. `MarkerTrial` (schema `rcv-mocap-input/1`)

| Field | Type / shape | Unit | Rule |
|---|---|---|---|
| `schema_version` | str | — | Must equal `rcv-mocap-input/1`. Other versions are rejected. |
| `metadata` | `TrialMetadata` | — | See §3. |
| `anthropometry` | `SubjectAnthropometry` | kg, m | See §3. Its `subject_id` must match the metadata. |
| `frame` | `FrameDeclaration` | — | See §4. |
| `marker_labels` | `n_markers` str | — | Non-empty, no surrounding whitespace, unique ignoring case, not force-like (§5). |
| `timestamps` | `(n_frames,)` float64 | `time_unit` | Finite and **strictly increasing**. Nonuniform spacing is allowed and reported. |
| `positions` | `(n_frames, n_markers, 3)` float64 | `position_unit` | Raw samples in `frame`. A missing sample is NaN in all three components. Partially NaN or infinite samples are rejected. |
| `position_unit` | `"m"`, `"cm"`, `"mm"` | — | Anything else raises `UnitError`. |
| `time_unit` | `"s"`, `"ms"` | — | Anything else raises `UnitError`. |
| `nominal_rate_hz` | float or None | Hz | The declared capture rate. It is used only for status reporting. |
| `provenance` | `DataProvenance` | — | Source kind/name/SHA-256, adapter, the label renames applied, and the `(label, kind)` of every ignored source channel. Only names are recorded, never data. |

Arrays are read-only copies. Prediction-side consumers call `require_si()`. It raises unless the trial is in (m, s), so units are never converted silently.

**Serialization.** `save`/`load` (or `to_npz_bytes`/`from_npz_bytes`) write an uncompressed `.npz` with exactly three entries: `schema` (the JSON header with sorted keys), `timestamps` and `positions`. Loading uses `allow_pickle=False`. It rejects any other array (a force-like name raises `ProhibitedChannelError`), any unknown header field and any other schema version. The round trip is bitwise, and missing samples stay NaN. `content_sha256()` hashes the header plus the raw sample bytes.

## 3. Metadata and anthropometry (closed schemas)

`TrialMetadata`:
- `trial_id`, `subject_id`, `shoe_id`: pseudonymous identifiers matching `[A-Za-z0-9][A-Za-z0-9_.-]*`.
- `mode`: `overground` or `treadmill`.
- `belt_speed_m_s`: `V_belt >= 0` of spec §27. It is required for treadmill trials and forbidden for overground trials.
- `nominal_speed_m_s` and `speed_source`: given together. The source is one of `treadmill_setting`, `timing_gates`, `marker_derived`, `synthetic`.
- `capture_system`, `notes`: free text.

`SubjectAnthropometry`:
- `body_mass_kg`: the measured `m_subject` of spec §33.1 S3(i).
- `height_m`: optional.
- Additional `AnthropometricMeasurement`s, in `m` or `kg` only (convert explicitly before construction).
- Every value states a source from `ANTHROPOMETRY_SOURCES`: `scale`, `force_plate_static` (masses only: static standing weighing, `m = W/g`, spec §34), `stadiometer`, `anthropometer`, `tape`, `caliper`, `static_marker_trial`, `self_report`, `literature`, `synthetic`.

Unknown fields are rejected, so no extra channel can enter through the metadata.

## 4. Frames

The project lab frame `L` is that of spec §§3 and 27:
- `x` is forward, the direction the runner faces.
- `y` is upward.
- `z = x × y` points to the runner's right, as in the OpenSim ground frame.

A `FrameDeclaration` names the direction of each source axis using the words `forward`/`backward`, `up`/`down` and `right`/`left`. For example:
- A typical z-up lab frame is `("forward", "left", "up")`.
- An overground trial run towards the lab's `−X` with `Y` up is `("backward", "up", "left")`.

The three axes must cover each direction pair once and form a right-handed frame. Left-handed declarations are rejected.

`matrix_to_project()` returns the signed permutation `Q` with `p_L = Q p_src`. `in_project_frame()` applies it by reordering components and changing signs, so the result is exact. The origin, a translation gauge, is not changed.

## 5. Time base, missing samples, labels: status and rejection rules

| Condition | Handling |
|---|---|
| Duplicate, decreasing or non-finite timestamps | Rejected (`TimestampError`). |
| Nonuniform spacing (dropped frames, jitter, a declared rate that disagrees with the timestamps) | Kept as recorded. `data_status()` reports `time_base = "nonuniform"`, the indices of the irregular intervals and the maximum deviation. An interval is irregular if `|dt_k − T| > rtol·T`. `T` is `1/nominal_rate_hz`, or the median interval if no rate is declared. The default `rtol` is 1e-3. This is a bookkeeping threshold that changes no data. |
| Missing marker sample | All-NaN sample. `missing`, `data_status().missing_per_marker` and `fully_missing_markers` report it. Nothing is filled. |
| Partially missing or infinite sample | Rejected (`MocapSchemaError`). |
| Duplicate labels, including labels that differ only in case or collide after aliasing | Rejected (`DuplicateMarkerError`). |
| Label aliases | Applied only through an explicit `MarkerAliasMap` and recorded in the provenance. Ambiguous chains are rejected. `strict=True` rejects any unmapped label. No canonical marker set is implied (spec §33 gate 4). |
| Invalid units | Rejected (`UnitError`). |

## 6. Adapter boundary and prediction/validation separation

```
lab file ──reader──► LabExport ─┬─► marker_trial_from_export ──► MarkerTrial      (prediction)
 (TRC, C3D…)        points+kinds │     markers only; analog never accessed
                    analog       └─► validation_record_from_export ──► ValidationForceRecord
                                       force/moment/COP points, selected analog   (validation only)
```

- **`LabExport`** is the neutral content of a lab file. It holds point channels, each with a kind (`marker`, `virtual_marker`, `model_output`, `force`, `moment`, `cop`), timestamps in seconds, the point rate, and opaque analog channels.
- **Prediction route.** Only `marker`-kind points are imported. Every other channel is recorded as ignored, by name and kind only. The analog object is never accessed; a test passes a sentinel that fails on any access.
- **Name screen.** A `marker`-kind channel whose label looks like a GRF, moment, COP, power or force-derived event channel is refused with `ProhibitedChannelError`. The same screen applies to anthropometric measurement names, unknown header fields and serialized array names. The screen is `looks_like_force_channel`, based on `PROHIBITED_CHANNEL_TOKENS` and short names such as `COP`, `Fx1`, `FP2`. It is defence in depth; the primary safeguards are routing by kind and the absence of any force field in `MarkerTrial`.
- **Validation route.** Force data are held in `validation.force_data.ValidationForceRecord`. Samples are read only through `read(label, purpose=...)` with `purpose` in `{"validation", "reporting"}`. Any other purpose raises `ValidationAccessError`, for example `prediction`, `initialization`, `scaling` or `inverse_kinematics`.
- **Import boundary.** The prediction-side packages (`biomechanics`, `contact`, `dynamics`, `fe`, `solvers`) never import `running_contact_validation.validation`. `test_prediction_packages_never_import_validation_package` enforces this.
- **Limits of the boundary.** It is an interface control, not a security boundary.
- **Events.** Gait events are not part of the schema. A reader must not import C3D `EVENT` data, which may be force-derived.

**Readers.**
- **TRC:** `read_trc` and `write_trc`, plain text with no dependency. `write_trc` uses the shortest round-trip float repr, so a TRC round trip is exact.
- **C3D:** `read_c3d(path, marker_unit=None, point_kinds=None)`, via `ezc3d` (approved in spec §34; imported only inside this function). It works as follows:
  - **Marker units** come from `POINT:UNITS`. If the file declares none, they must be passed as `marker_unit`; no default is assumed. If both are given and they disagree, the file is rejected.
  - **Non-marker kinds.** Points listed in the `POINT` parameters `ANGLES`, `POWERS` and `SCALARS` become `model_output`. Those in `FORCES` and `REACTIONS` become `force`, and those in `MOMENTS` become `moment`. Their units come from the matching `*_UNITS` parameter.
  - **Unlisted force-like points.** Unlisted points whose labels look force-like (e.g. `LCOP`) become `force`. They therefore never reach the prediction input.
  - **Overrides.** `point_kinds` overrides the classification per label. Even so, a force-like label forced to `marker` is still refused by the schema.
  - **Missing samples.** Samples that are NaN or have a negative residual are missing.
  - **Values and timestamps.** Stored C3D floats are copied exactly into float64. Timestamps are `(first_frame + k)/POINT:RATE`, with ezc3d's zero-based first frame.
  - **Analog channels** are returned as opaque `AnalogChannels`.
  - **Events.** `EVENT` data is never read.

## 7. Resolved data-source questions (spec Section 34)

- **Q1. Force-plate body weighing: approved.** It is approved for masses only, from a static standing trial. The source label is `force_plate_static`, and the label is rejected for heights and lengths. Force data from running trials stay validation-only.
- **Q2. C3D import: approved.** Files are read directly with `ezc3d` (see §6). TRC import remains supported.

## 8. Known limitations

- Units are taken as declared. A file that labels metre data as `mm` cannot be detected by the schema; no magnitude-based check is made.
- Only constant, signed-axis-permutation frame declarations are supported. A capture frame rotated by a non-right angle relative to the running direction is rejected, because no direction word fits it, rather than rotated.
- The TRC reader supports the common tab-separated layout (`PathFileType 4`). It does not read vendor variants with extra header lines.
- Per-sample marker residuals or quality values from capture systems are not stored.
