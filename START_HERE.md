# 🚀 START HERE — Step 0 (Google Gemini, free)

The goal of Step 0: **prove the AI can find problems in a street photo.**
Do this BEFORE building anything else.

## 1. Install dependencies (one time)
```bash
cd /Users/muradnuraliyev/Desktop/Hackathon
pip3 install -r requirements.txt
```

## 2. Add your FREE Gemini key
1. Go to https://aistudio.google.com → sign in with Google → **Get API Key** → **Create API key**
   (no credit card, no payment needed).
2. Copy the example env file and paste your key:
```bash
cp .env.example .env
```
3. Open `.env` and replace the placeholder with your real key (starts with `AI...`).

## 3. Get ONE test photo
Any street photo with a visible problem (pothole, litter, broken bench).
- Download one from Google Images, OR
- Take one on your phone outside and copy it into this folder.
Save it as e.g. `test.jpg`.

## 4. Run the magic 🪄
```bash
python3 detect.py test.jpg
```

You should see a JSON list of detected problems with category + severity.

---

### ✅ If it works
The core idea is validated. Next we build the end-to-end slice:
`photo → AI → database → live map`.

### ❌ If it doesn't work
Tell me the exact error and we fix it (key issue or install issue).
