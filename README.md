# AI vs Real Image Detector (Flask)

A beginner-friendly web app that estimates whether an uploaded image looks **AI-generated** or **Real**.

> Note: The current detector uses **heuristics** (sharpness/noise/texture/EXIF) as a starter. It’s designed to be upgraded later with a deep learning model.

## Project structure

```text
project/
├── app.py
├── uploads/
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
├── requirements.txt
└── TODO.md
```

## Setup (Windows / VS Code)

### 1) Create a virtual environment

From the project folder:

```bat
python -m venv venv
```

### 2) Activate it

```bat
venv\Scripts\activate
```

### 3) Install dependencies

```bat
pip install -r requirements.txt
```

## Run the app

```bat
python app.py
```

Then open:

- <http://127.0.0.1:5000>

## How to use

1. Drag & drop an image (png/jpg/jpeg/webp)
2. Preview is shown
3. Click **Upload & Predict**
4. See result cards with confidence

## API

- `POST /predict`
  - form field: `image`
  - returns JSON:
    - `prediction`: `AI Generated` or `Real Image`
    - `confidence`: number (0-100)
    - `features`: debug features used by the heuristic
