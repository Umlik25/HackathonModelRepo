# CLAUDE.md — OpenWave (Narimanov District Smart-Maintenance Platform)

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
                 ┌──────────────────────────────────────────┐
   INPUT         │           AI DETECTION CORE                │
 ───────────►    │  image/frame → Gemini Vision → JSON         │
 • Patrol cam    │  {category, severity, description, conf}    │
 • Citizen photo └───────────────────┬────────────────────────┘
 • CCTV frame                        │
                                     ▼
                 ┌──────────────────────────────────────────┐
                 │           AGENT PIPELINE                   │
                 │  1. Deduplicate (same geo + category?)     │
                 │  2. Prioritize (severity × freq × location)│
                 │  3. Auto-assign service + deadline         │
                 │  4. Track status                           │
                 │  5. Auto-verify fix (before/after compare) │
                 └───────────────────┬────────────────────────┘
                                     ▼
                 ┌──────────────────────────────────────────┐
                 │              OUTPUTS                        │
                 │  • Live situation map                       │
                 │  • Management dashboard + analytics         │
                 │  • Deadline / delay alerts                  │
                 │  • Digital archive + audit trail            │
                 └──────────────────────────────────────────┘

   PREVENTIVE LAYER: weather API → auto-generate preventive tasks
   (icing / flooding / tree-fall risk) before problems happen.
```

---

## 4. Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Language | **Python 3.9** | Fast AI integration, team comfortable with it. |
| AI / Vision | **Google Gemini** (`gemini-2.5-flash`) via `google-genai` | Free tier, no card, strong vision. |
| Backend | **FastAPI** (planned) | Lightweight, async, auto API docs. |
| Database | **SQLite** (planned) | Zero-setup for a hackathon; easy to demo. |
| Frontend / Map | **Leaflet + HTML/JS** (planned) | Simple live map without heavy framework. |
| Config | `python-dotenv` + `.env` | Keeps the API key out of code & git. |

---

## 5. Project Structure

```
Hackathon/
├── CLAUDE.md                # ← this file: source of truth
├── requirements.txt         # Python dependencies
├── .env                     # GEMINI_API_KEY=... (gitignored, you create this)
├── .gitignore
├── src/
│   ├── detector.py          # core: image → Gemini → problems + bbox; draw boxes
│   ├── gps.py               # GPS: simulated Narimanov route (real-extraction TODO)
│   └── pipeline.py          # video → frames → detect → dedup → photos + problems.json
├── docs/
│   ├── requirements_en.md   # full English translation of the rules
│   └── integration_contract.md  # REST API spec for the teammate's map
├── samples/                 # test INPUT media (photos/videos), gitignored
└── output/                  # generated results: problems.json + photos/, gitignored
```
The pipeline reads inputs from anywhere and writes results into `output/` by default.
*(The REST API server that exposes the contract will be added under `src/` next.)*

---

## 6. Setup & Run

```bash
cd /Users/muradnuraliyev/Desktop/Hackathon
pip3 install -r requirements.txt        # install deps (already done)
echo "GEMINI_API_KEY=your_key_here" > .env   # create .env with your Gemini key

python3 src/pipeline.py samples/test_clip.mp4        # video → output/problems.json + output/photos/
python3 src/pipeline.py samples/test_clip.mp4 --fps 1.0   # sample rate (frames/sec)
python3 src/pipeline.py --image samples/test.jpg     # single-image mode (quick test)
```

Get a free key at https://aistudio.google.com → **Get API Key**.

---

## 7. Video Pipeline Plan (agreed 2026-05-29)

**The demo:** a dashcam video filmed in Narimanov district. Car drives → AI
auto-detects every urban problem → results appear on the map/dashboard
automatically. (Dashboard is built later; for now assume it exists.)

**Flow:**
```
Narimanov dashcam video
  → [1] sample ~1 frame/sec (NOT every frame — avoids duplicates & cost)
  → [2] each frame → Gemini → problems[] {category, severity,
                                           bbox [ymin,xmin,ymax,xmax] 0–1000,
                                           confidence}
  → [3] deduplicate (same object across frames: GPS proximity + category,
                     and/or bounding-box IoU)
  → [4] pick best frame, draw bbox + label → evidence photo (+ GPS + timestamp)
  → [5] push to dashboard / live map
```

**Agreed decisions:**
| Topic | Decision |
|-------|----------|
| **GPS source** | Extract embedded GPS from the video (EXIF / GPMF / subtitle track). ⚠️ Verify the real video has it; fallback = simulated route along a real Narimanov street. |
| **Demo mode** | Build **BOTH**: (1) pre-processed + synced replay = safe primary, looks live; (2) true live detection during the pitch = wow-factor, riskier. |
| **Evidence photo** | Full freeze-frame with a **bounding box + label** drawn per problem; color by severity. |

**Bounding boxes:** Gemini returns normalized `[ymin,xmin,ymax,xmax]` (0–1000);
draw with PIL. **Verify this on one frame (test.jpg) before building the pipeline.**

**Rate limits / cost:** free tier caps requests-per-minute → sampling at ~1 fps
keeps calls low; pre-processing offline avoids hitting limits live during the demo.

---

## 8. Scope & Ownership (IMPORTANT)

**We own the detection ENGINE only. A teammate builds the map / dashboard.**

- ✅ **Our job:** the video → AI detection pipeline that outputs structured
  problems (category, severity, bounding box, annotated photo, GPS, timestamp),
  plus a clean **integration interface** the teammate's map consumes.
- ❌ **Not our job:** the map UI, the dashboard UI (the teammate writes those).

**Integration contract: REST API (FastAPI).** Full spec in
`docs/integration_contract.md`. The teammate's map calls `GET /problems`
(+ `/photos/{id}.jpg`, and optional `/problems/stream` for live mode).

## 9. Roadmap

- [x] **Step 0** — Validate AI detection on a single photo (`src/detect.py`).
- [x] **Step 0.5** — Verify Gemini returns bounding boxes; draw them (`src/detect_boxes.py`).
- [x] **Step 1** — Agree the integration contract: REST API (`docs/integration_contract.md`).
- [x] **Step 2** — Video ingestion (`src/pipeline.py`): frames → **local scene-change filter (skips near-identical frames, no API call)** → AI → temporal dedup → annotated photos + GPS → `problems.json`. Tested end-to-end.
- [ ] **Step 3** — Expose output via REST API (FastAPI) per the contract: `GET /problems`, `/photos/{id}.jpg`.
- [ ] **Step 4** — Live detection mode (process video during the pitch).
- [ ] **Step 5** — Integrate with the teammate's map & test end-to-end.
- [ ] **Step 6** — Demo polish + 5-minute pitch.

---

## 10. Working Conventions

- **Prove the risky part first.** Validate the AI core before building UI.
- **Working prototype > polish.** 30 points ride on something that actually runs.
- **Never commit secrets.** `.env` is gitignored; keep it that way.
- **Keep this file updated.** When the structure or plan changes, edit `CLAUDE.md`
  and tick the roadmap so context stays accurate across sessions.
- **Keep it demoable.** Every step should produce something we can show on screen.
