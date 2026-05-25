# TODO - AI vs Real Image Detector (Flask)

- [x] Create Flask backend (`app.py`) with routes:
  - [x] `GET /` homepage
  - [x] `POST /predict` upload handler + validation + JSON response
  - [x] Heuristic AI detection logic (sharpness, noise, texture consistency, EXIF)
- [x] Create frontend:
  - [x] `templates/index.html` (glassmorphism UI, drag/drop, preview, spinner, progress, result cards, confidence meter, reset button)
  - [x] `static/css/style.css` (dark glass UI, glowing buttons, particles background, animations)
  - [x] `static/js/script.js` (XHR upload progress, spinner/loading state, error handling, confidence meter animation)
- [x] Create `uploads/` directory and ensure backend saves uploaded files safely

- [ ] Add project setup instructions:
  - [ ] Create `README.md` with step-by-step venv + run commands
  - [ ] (Optional) Add `.gitignore`

- [ ] Visual bonus upgrade:
  - [ ] Replace debug heatmap canvas with real heatmap/attention overlay from a deep learning model
  