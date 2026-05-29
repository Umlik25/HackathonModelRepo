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

(See `Hackathon_Requirements_EN.md` for the full English description of each.)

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
├── CLAUDE.md                     # ← this file: source of truth
├── START_HERE.md                 # Step 0 quickstart for the human
├── Hackathon_Requirements_EN.md  # full English translation of the rules
├── Hackathon_Rules.pdf           # original rules (Azerbaijani)
├── detect.py                     # STEP 0: image → Gemini → JSON problems
├── requirements.txt              # Python dependencies
├── .env.example                  # template for the API key
├── .env                          # real key (gitignored, you create this)
└── .gitignore
```
*(Backend, DB, and frontend folders will be added as we build the slices.)*

---

## 6. Setup & Run

```bash
cd /Users/muradnuraliyev/Desktop/Hackathon
pip3 install -r requirements.txt        # install deps (already done)
cp .env.example .env                    # then paste your Gemini key into .env
python3 detect.py test.jpg              # Step 0: detect problems in one photo
```

Get a free key at https://aistudio.google.com → **Get API Key**.

---

## 7. Roadmap

- [x] **Step 0** — Validate AI detection on a single photo (`detect.py`).
- [ ] **Step 1** — End-to-end slice: `photo → AI → SQLite → point on a map`.
- [ ] **Step 2** — Video support: split into frames, run pipeline per frame.
- [ ] **Step 3** — Agent pipeline: dedupe → prioritize → auto-assign → track.
- [ ] **Step 4** — Dashboard + live situation map (UI polish).
- [ ] **Step 5** — Preventive layer (weather API) + auto-verification of fixes.
- [ ] **Step 6** — Demo data + 5-minute pitch.

---

## 8. Working Conventions

- **Prove the risky part first.** Validate the AI core before building UI.
- **Working prototype > polish.** 30 points ride on something that actually runs.
- **Never commit secrets.** `.env` is gitignored; keep it that way.
- **Keep this file updated.** When the structure or plan changes, edit `CLAUDE.md`
  and tick the roadmap so context stays accurate across sessions.
- **Keep it demoable.** Every step should produce something we can show on screen.
