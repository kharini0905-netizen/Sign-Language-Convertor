# Sign Language → Letters & Words

Webcam hand-sign recognition: **MediaPipe Hands** extracts 21 landmarks per hand,
a **scikit-learn classifier** predicts the letter, and a small state machine turns
held signs into letters and words (with optional text-to-speech).

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Collect data
```bash
python collect_data.py            # add --hands 2 for two-handed signs (e.g. ISL)
```
Press a letter key (A–Z) to choose a label, press SPACE to record ~300 samples while
you slowly move/tilt your hand a little. Press `1` for the **space** gesture and `2`
for the **del** gesture. Repeat for every sign. Re-run any time to add more data.

Tips: record with different people/lighting/distances, and keep similar signs
(e.g. A/E/M/N/S) well represented.

## 2. Train
```bash
python train.py
```
Prints test accuracy and a per-letter report, saves `model.pkl`.

## 3. Run
```bash
python app.py
```
Hold a sign steady (green bar fills) to type the letter. Show the *space* gesture to
finish a word (it is spoken aloud), *del* to delete. Keys: `c` clear, `s` speak, `q` quit.

## Notes & next steps
- Static signs only: letters that need motion (ASL J and Z, many ISL words) need a
  sequence model — collect short landmark sequences and train an LSTM/GRU or 1D-CNN.
- Word-level signs: same idea, one label per word, using sequences of ~30 frames.
- Autocorrect: pass the typed word through a spell-checker / wordlist (e.g. `difflib`).
- Web version: MediaPipe Hands also runs in-browser (JS), so this can become a
  deployable demo for your portfolio.
