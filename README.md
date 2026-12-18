# PC Parts Recommendation AI

A Python machine-learning project that recommends PC builds based on selected hardware characteristics.

The repository contains component datasets, preprocessing utilities, trained model artifacts and a Flask API for generating recommendations.

## How it works

The recommendation API accepts hardware feature values and uses a fitted scaler and K-nearest-neighbors model to find similar builds in the build dataset.

The current API uses these input features:

- `CPU_Core_Count`
- `CPU_Performance_Core_Clock`
- `Memory_Speed`
- `Video Card_Memory`
- `Power Supply_Wattage`

If a feature is omitted, the API fills it using the corresponding dataset median.

## Tech stack

- Python
- Flask and Flask-CORS
- pandas and NumPy
- scikit-learn
- joblib
- Jupyter notebooks for experimentation

## Getting started

### Requirements

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/yassinecher/PcPartsRecommendationAi.git
cd PcPartsRecommendationAi
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The application expects the trained artifacts and build dataset under `models/`, including the scaler, build table and KNN model referenced by `main.py`.

Start the API:

```bash
python main.py
```

The Flask development server listens on port `5000`.

## API

### `POST /recommend`

Example request:

```json
{
  "CPU_Core_Count": 8,
  "CPU_Performance_Core_Clock": 4.5,
  "Memory_Speed": 6000,
  "Video Card_Memory": 12,
  "Power Supply_Wattage": 750
}
```

The response contains a list of recommended builds with their titles and corresponding hardware feature values.

## Repository contents

- `main.py` — Flask recommendation endpoint.
- `model.py` and `componentsCleaner.py` — model and data-processing code.
- `models/` — fitted preprocessing and recommendation artifacts.
- `*.csv` — component and build datasets.
- `*.ipynb` — model experimentation notebooks.
- `requirements.txt` — Python dependencies.

## Notes

- Model files loaded with joblib should only be used when their source is trusted.
- Dataset provenance, licensing and model evaluation should be documented before production use.
- The current endpoint uses KNN for recommendations; additional model artifacts in the repository do not necessarily mean they are part of the active request path.

## Author

Developed by [Yassine Cherni](https://github.com/yassinecher).
