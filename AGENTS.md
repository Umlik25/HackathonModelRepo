# AGENTS.md — OpenWave (Narimanov District Smart-Maintenance Platform)

> This file is the single source of truth for the project. Keep it structured,
> clear, and up to date. Read it at the start of every session.

---

## 1. What This Project Is

**OpenWave** is a hackathon project for **Narimanov District (Baku)**.

**The challenge (from the official rules):** build a system to **identify,
record, prioritize, and monitor the resolution** of territorial / urban-maintenance
problems in the district.

**Our angle (the innovation):** most teams will build a "citizen complaint app"
where a human must notice and report each problem. We go one step further — the
city **scans itself automatically**. Cameras on municipal vehicles (that already
drive every street daily) feed an AI that detects, categorizes, prioritizes,
assigns, and even verifies the fix — with no human reporting required.

This directly satisfies the rule's #1 requirement:
*"systematic, planned, route-based inspection of the territory."*

---

## 2. Full Requirements (from the rules PDF)

### 2.1 Core functional requirements
The system must provide:

1. **Route-based territory inspection** — systematic, planned, route-optimized surveys.
2. **Electronic problem registration** — fast recording of detailed problem data + routing to responsible institutions.
3. **Mobile reporting** — mobile app with **photo + geolocation + category**.
4. **Live "situation map"** — real-time map of all problems across the district.
5. **Management dashboard** — analytics + interactive reporting for decision-makers.
6. **Digital archive + audit trail** — full traceable history of every action.
7. **Prioritization** — rank problems by importance/urgency.
8. **Task lifecycle** — assign executor + responsible person, set deadlines, track status to full resolution.
9. **Automatic delay alerts** — notify when deadlines are missed/at risk.
10. **Utility-service coordination** — preventive + operational action plan using **weather forecasts** and other data (water/gas/electricity outages, tree falls, flooding, road icing, etc.).

### 2.2 The 16 official problem categories
`building_facade`, `green_zone`, `fallen_tree`, `flooding`, `icing`,
`street_cleanliness`, `garbage_container`, `unrestored_asphalt`,
`road_resurfacing`, `advertising_board`, `storefront`, `park_equipment`,
`fountain`, `sidewalk_curb`, `construction_fence`, `lighting`.

(See `docs/requirements_en.md` for the full English description of each — this is
also the only surviving copy of the rules, as the original PDF is no longer on disk.)

### 2.3 Judging criteria — total 100 points
| # | Criterion | Points | Focus |
|---|-----------|:------:|-------|
| 1 | Problem Solving & Relevance | 20 | Solves a real Narimanov problem? Fully answers the case? |
| 2 | **Technical Implementation (Working Prototype)** | **30** | A real working product, good code, right tech. **Highest weight.** |
| 3 | Innovation & Creativity | 15 | New idea? Creative use of AI? |
| 4 | UX/UI | 15 | Clean & usable for citizens + government staff. |
| 5 | Feasibility | 10 | Realistically deployable & integrable by a government body. |
| 6 | Presentation | 10 | Clear 5-min pitch + solid Q&A. |

---

## 3. Solution Architecture

```
                 ┌────────────────────────────────────────────────┐
   INPUT         │           DETECTORS (per frame, local)          │
 ───────────►    │  RoadDamageDetector  (pothole YOLO + RDD2022)→9 │
 • Dashcam video │  LitterDetector      (TACO YOLOv8)           →6 │
 • Patrol cam    │  optional: bins→7, sidewalk→14, wall→1          │
 • CCTV frame    │  → normalize → Detection{label,category,bbox,…} │
                 └───────────────────────┬────────────────────────┘
                                         ▼
                 ┌────────────────────────────────────────────────┐
                 │  TRACKING  (BoT-SORT, fallback ByteTrack)       │
                 │  all detectors merged → one persistent track_id │
                 │  TrackletBuilder → group by track_id + category │
                 │  IssueFusionAggregator: confirm (≥3 frames,     │
                 │     avg conf ≥0.35) + dedup → UNIQUE issues     │
                 └───────────────────────┬────────────────────────┘
                                         ▼
                 ┌────────────────────────────────────────────────┐
                 │  OUTPUTS                                        │
                 │  • output/issues.json (one entry per problem)   │
                 │  • evidence photo + rule-based priority/deadline│
                 │  • output/<video_id>_tracked.mp4 with issue boxes│
                 └────────────────────────────────────────────────┘

   CORE RULE: a raw detection is NOT an issue. One real problem in the video =
   ONE issue (verified: a pothole in 92 frames → 1 issue, evidence_count=92).
```

**No-training, no cloud LLM.** Gemini Vision was dropped (free tier 20 req/day +
live rate-limit risk). The core is **pretrained YOLO only**, fully local & free.
We cover only categories that have a STRONG pretrained model — not all 16:
- **category 9 (road)** — ensemble of `pothole_yolov8.pt` (fires every frame at
  0.85–0.90 on our footage) + RDD2022 YOLOv8 (adds crack types). Strongest signal.
- **category 6 (litter)** — TACO YOLOv8 (60 litter classes → "litter").
- **categories 7 / 14 / 1** — optional Roboflow exports (bins / sidewalk / wall);
  inactive unless you drop an exported `.pt` in `models/` (never blocks the app).

We do **not** claim all 16 categories are reliably detectable without training.

---

## 4. Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Language | **Python 3.9** | Team comfortable with it; great CV ecosystem. |
| Detectors | pretrained **YOLOv8** (`ultralytics`): RDD2022 + pothole + TACO litter | No-training, local, free; strongest available per category. |
| Tracking | **BoT-SORT** → **ByteTrack** fallback (ultralytics, needs `lap`) | Persistent `track_id` → same object counted once. |
| Fusion | custom `TrackletBuilder` + `IssueFusionAggregator` | Raw detections → confirmed UNIQUE issues. |
| Priority | rule-based (category tier + evidence + confidence) | Explainable, no ML. |
| GPS | simulated Narimanov route (`src/gps.py`) | Real video has burned-in GPS overlay → OCR is a future option. |
| Backend / DB | minimal **FastAPI** + **SQLite** (planned) | Lightweight; expose issues per the integration contract. |

---

## 5. Project Structure

```
Hackathon/
├── AGENTS.md                # ← this file: source of truth
├── requirements.txt         # Python dependencies
├── .gitignore
├── src/
│   ├── pipeline.py          # CORE orchestrator: video → detectors → track → fuse → issues.json
│   ├── categories.py        # 16 categories + SELECTED subset + priority/deadline/review rules
│   ├── detectors/
│   │   ├── base.py          # Detection dataclass + Detector ABC
│   │   ├── yolo_detector.py # generic local-YOLO detector (weights → one category)
│   │   ├── road_damage.py   # RoadDamageDetector: pothole + RDD2022 ensemble → cat 9
│   │   ├── litter.py        # LitterDetector: TACO YOLOv8 → cat 6
│   │   └── roboflow.py      # optional exports (cat 7/14/1) — active only if .pt present
│   ├── tracking.py          # MultiDetectorTracker: merged detections → BoT-SORT/ByteTrack
│   ├── tracklet_builder.py  # group tracked detections by (video_id, track_id, category)
│   ├── issue_fusion.py      # IssueFusionAggregator + Issue (confirm + dedup → unique issues)
│   ├── stream_service.py    # frame-by-frame microservice session: frames+GPS → issues
│   ├── backend_client.py    # sends confirmed issues to the main backend
│   ├── api.py               # FastAPI: legacy outputs + streaming run/frame/finish endpoints
│   └── gps.py               # simulated Narimanov route (real-extraction TODO)
├── models/                  # YOLO weights (gitignored, large; downloaded)
│   ├── road_damage_rdd.pt   # RDD2022 (crack types + potholes)
│   ├── pothole_yolov8.pt    # strong pothole detector (carries the demo)
│   └── litter_taco.pt       # TACO litter
├── docs/
│   ├── requirements_en.md   # full English translation of the rules
│   └── integration_contract.md  # REST API spec for the teammate's map
├── samples/                 # test INPUT media (videos), gitignored
└── output/                  # issues.json + issues/<id>.jpg + tracked MP4, gitignored
```
The pipeline reads a video from anywhere and writes results into `output/` by default.
The FastAPI service can also accept encoded frames with per-frame GPS and push
confirmed unique issues to the main backend.

---

## 6. Setup & Run

```bash
cd /Users/muradnuraliyev/Desktop/Hackathon
pip3 install -r requirements.txt        # ultralytics, lap, opencv, numpy

# Weights (gitignored) — fetch once into models/:
#  • pothole_yolov8.pt  — huggingface peterhdd/pothole-detection-yolov8
#  • road_damage_rdd.pt — github.com/oracl4/RoadDamageDetection (models/YOLOv8_Small_RDD.pt)
#  • litter_taco.pt     — github.com/jeremy-rico/litter-detection (runs/.../yolov8m_100epochs/best.pt)
# (optional cat 7/14/1: drop a Roboflow-exported .pt as models/garbage_container.pt etc.)

# Run the pipeline (writes output/issues.json + output/issues/<id>.jpg + tracked MP4):
python3 src/pipeline.py samples/video.mp4                # all available detectors, every frame
python3 src/pipeline.py samples/video.mp4 --stride 2     # process every 2nd frame (faster)
python3 src/pipeline.py samples/video.mp4 --no-litter    # road damage only
python3 src/pipeline.py samples/video.mp4 --tracker bytetrack
python3 src/pipeline.py samples/demo.mp4 --scene-cuts 10,20

# Run the microservice:
python3 -m uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000
```

**No API key needed** — detection runs fully locally. CPU note: use `--stride 2`/`3`
for faster iteration on a long video.

**Backend push config:** put these in `.env` (see `.env.example`) when the
microservice should POST issues to the main backend:
`BACKEND_BASE_URL`, `BACKEND_ISSUES_PATH`, optional `BACKEND_API_KEY`,
`BACKEND_TIMEOUT_SEC`, and `OPENWAVE_SOURCE`.
Optional VLM review can be enabled per run with `verify_mode=off|suspicious|all`;
provider keys such as `NVIDIA_API_KEY` also live in `.env`. VLM runs only on
final issue candidates after fusion, never on every frame.

---

## 7. Pipeline (`src/pipeline.py`)

**The demo:** a Narimanov dashcam video. Car drives → pretrained detectors find
problems → tracking + fusion collapse them so **each real problem becomes exactly
one issue** → `issues.json` and the teammate's map show unique issues, never
one-per-frame.

**Stages (each its own module):**
```
video frame
  → detectors/  RoadDamageDetector (pothole+RDD →9) + LitterDetector (TACO →6)
                + optional Roboflow exports (7/14/1)
                each returns Detection{label, category_id, confidence, bbox,
                                       frame_number, source_detector}
  → tracking.py merge ALL detectors' boxes → BoT-SORT → persistent track_id
  → tracklet_builder.py  group by (video_id, track_id, category_id)
  → issue_fusion.py  CONFIRM (≥3 frames & avg conf ≥0.35 & selected category)
                     + DEDUP (id-switch by frame-gap+center; GPS proximity)
                     → unique Issue + rule-based priority/deadline/review
  → pipeline.py  render best-frame evidence photo + tracked MP4 → output/issues.json
```

**Verified on the real video** (stride 2): 118 frames → **4 unique road issues**;
the worst pothole appeared in **92 frames → still ONE issue** (evidence_count=92,
duplicate_count=91). Litter detector ran but correctly produced 0 issues (no litter
in this clean street).

**Dedup rules (issue_fusion.py):** same `scene_id`+`track_id`+category = one
tracklet; a track-id switch merges only within the same scene if category, frame
gap, and bbox center match; GPS proximity merges same-scene same-category
detections. Confirmation: `--min-frames` (default 3), avg conf ≥ 0.35. Long-lived
camera-fixed artifacts are filtered only when bbox center and area are stable.

**Priority (rule-based, not ML):** category tier (fallen tree / flooding / icing =
very high; road / sidewalks / lighting = high; litter / bins / playgrounds = medium;
facades / fountains / billboards = low) + small bonuses for evidence & confidence →
0–100 + a deadline. **Human review** flagged for low confidence or hard-to-verify
categories (facades, fountains, billboards, storefronts).

**Empirical model note:** on our footage `pothole_yolov8.pt` is far stronger
(0.85–0.90 every frame) than RDD2022 (sporadic); we ensemble both for category 9
(potholes + crack types). Litter on a moving dashcam is small/distant → low conf →
review. We do not pretend all 16 categories are reliable without training.

**GPS:** simulated Narimanov route; the dashcam burns real GPS into the frame
(`Degrees: …`) → OCR extraction is a future upgrade.

---

## 8. Scope & Ownership (IMPORTANT)

**We own the detection ENGINE only. A teammate builds the map / dashboard.**

- ✅ **Our job:** the video → detection pipeline that outputs structured UNIQUE
  issues (category, priority, deadline, bbox, evidence photo, GPS, review flag),
  plus a clean **integration interface** the teammate's map consumes.
- ❌ **Not our job:** the map UI, the dashboard UI (the teammate writes those).

**Integration contract: REST API (FastAPI).** Full spec in
`docs/integration_contract.md`. The teammate's map calls `GET /problems`
(+ `/photos/{id}.jpg`). The live microservice flow is `POST /runs`, repeated
`POST /runs/{run_id}/frames` with encoded frame bytes + GPS query params, then
`POST /runs/{run_id}/finish` to finalize and optionally send issues to the backend.
For simpler integration, `POST /video-runs` accepts a full raw `.mp4` upload and
runs the existing core pipeline internally before returning/sending final issues.

## 9. Roadmap

- [x] **Step 0** — Evaluate approaches. **Dropped cloud LLM (Gemini, 20 req/day cap)
  for no-training local YOLO.**
- [x] **Step 1** — Integration contract: REST API (`docs/integration_contract.md`).
- [x] **Step 2** — Multi-detector no-training pipeline (`src/pipeline.py`): pretrained
  road (pothole + RDD2022) + TACO litter detectors → BoT-SORT tracking →
  TrackletBuilder → IssueFusionAggregator → **unique `issues.json`** + evidence
  photos + tracked MP4 + rule-based priority/deadline/review. Verified on the
  real video (4 unique road issues; a 92-frame pothole stays one issue). Optional
  Roboflow detectors (cat 7/14/1) wired but inactive until weights are dropped in.
- [x] **Step 3** — Expose `issues.json` via REST API (FastAPI) per the contract,
  and add streaming run/frame/finish endpoints for a microservice flow.
- [x] **Step 4** — Live detection mode foundation: `StreamDetectionSession`
  accepts frames + GPS, fuses unique issues, and can POST them to the backend.
- [ ] **Step 5** — Integrate with the teammate's map & test end-to-end.
- [ ] **Step 6** — Demo polish + 5-minute pitch.
- [ ] **(stretch)** — Add the optional Roboflow weights (bins/sidewalk/wall); tune
  thresholds to cut false positives; real GPS via overlay OCR.

---

## 10. Working Conventions

- **Prove the risky part first.** Validate the detection core before building UI.
- **Working prototype > polish.** 30 points ride on something that actually runs.
- **Runs fully locally.** No API keys or cloud calls — nothing to leak, nothing to rate-limit.
- **Keep this file updated.** When the structure or plan changes, edit `AGENTS.md`
  and tick the roadmap so context stays accurate across sessions.
- **Keep it demoable.** Every step should produce something we can show on screen.
