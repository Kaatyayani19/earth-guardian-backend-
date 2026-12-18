# Earth Guardian Backend

The REST API behind the [Earth Guardian App](https://github.com/Kaatyayani19/earth-guardian-app). It uses satellite imagery and machine learning to detect deforestation and to predict glacier changes, including how human activity may affect them.

## Features

- **Deforestation detection:** fetches Sentinel-2 satellite imagery for any coordinates and runs a deep learning segmentation model to estimate forest and deforested area.
- **Glacier prediction:** predicts glacier values for supported regions from temperature, snow, and elevation.
- **Glacier impact simulation:** estimates how emissions from cars and carbon offsets from trees change temperature and the glacier prediction.
- **CORS enabled:** ready to be called from the frontend.

## Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python |
| Web Framework | [Flask](https://flask.palletsprojects.com/) and Flask-CORS |
| Deep Learning | [PyTorch](https://pytorch.org/) and [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (DeepLabV3+ with ResNet50) |
| Classical ML | scikit-learn linear regression models, loaded with joblib |
| Satellite Data | [Copernicus Data Space](https://dataspace.copernicus.eu/) (Sentinel Hub API, Sentinel-2 L2A) |
| Image Processing | OpenCV, Pillow, NumPy |
| Model Hosting | [Hugging Face Hub](https://huggingface.co/Kaatyayani/earth-guardian-model) |

## Project Structure

```
earth-guardian-backend/
├── app.py                           # Flask application and API routes
├── ACN_linear_regression_model.pkl  # Glacier model (ACN region)
├── ACS_linear_regression_model.pkl  # Glacier model (ACS region)
├── ALA_linear_regression_model.pkl  # Glacier model (ALA region)
├── scaler.pkl                       # Fitted scaler
├── Procfile                         # Process definition for deployment
├── requirements.txt                 # Python dependencies
└── .gitignore
```

## How It Works

**Deforestation (`/predict`)**

1. The API receives a latitude and longitude.
2. It authenticates with Copernicus Data Space and requests a 512x512 true-color Sentinel-2 image of the area (about 0.1 degrees around the point, 2023 to 2024, up to 50% cloud cover).
3. A DeepLabV3+ (ResNet50) model segments the image into forest and non-forest. The weights are downloaded automatically from Hugging Face on startup.
4. The API returns the forest and deforestation percentages, plus the satellite image and the predicted mask as base64 PNGs.

**Glacier (`/glacier`, `/glacier-impact`)**

Region-specific linear regression models predict from temperature, snow, and elevation. The impact endpoint first adjusts the temperature using a simple estimate of CO2 from cars and trees, then re-runs the prediction.

## Getting Started

### Prerequisites

- Python 3.9 or higher
- A free [Copernicus Data Space](https://dataspace.copernicus.eu/) account with Sentinel Hub OAuth credentials (client ID and client secret)
- An internet connection (the first run downloads the model from Hugging Face)

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Kaatyayani19/earth-guardian-backend-.git
   cd earth-guardian-backend-
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate      # macOS/Linux
   venv\Scripts\activate         # Windows
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your Sentinel Hub credentials as environment variables:

   ```bash
   export SH_CLIENT_ID="your-client-id"          # macOS/Linux
   export SH_CLIENT_SECRET="your-client-secret"
   ```

   On Windows (PowerShell):

   ```powershell
   $env:SH_CLIENT_ID="your-client-id"
   $env:SH_CLIENT_SECRET="your-client-secret"
   ```

   Never commit your credentials to GitHub.

5. Start the server:

   ```bash
   python app.py
   ```

   The API runs at `http://localhost:5001`.

## API Reference

### `GET /`

Health check.

```json
{ "status": "Backend running 🚀" }
```

### `POST /predict`

Estimates forest and deforested area for a location.

**Request body**

```json
{ "lat": -3.4653, "lon": -62.2159 }
```

**Response**

```json
{
  "forest": 72.41,
  "deforestation": 27.59,
  "image": "<base64 PNG of the satellite image>",
  "mask": "<base64 PNG of the predicted mask>"
}
```

**Errors:** `400` if coordinates are missing, `500` if authentication or the satellite request fails.

### `POST /glacier`

Predicts a glacier value for a region.

**Request body**

```json
{
  "region": "ALA",
  "temperature": -2.5,
  "snow": 120,
  "elevation": 1500
}
```

`region` must be one of `ALA`, `ACS`, or `ACN`.

**Response**

```json
{ "prediction": -0.42 }
```

### `POST /glacier-impact`

Simulates the effect of human activity on the glacier prediction.

**Request body**

```json
{
  "region": "ALA",
  "temperature": -2.5,
  "snow": 120,
  "elevation": 1500,
  "cars": 100,
  "trees": 500
}
```

**Response**

```json
{
  "new_prediction": -0.55,
  "adjusted_temp": -2.04
}
```

**Errors:** `400` for an invalid region.

The values in the examples above are illustrative.

## Example Request

```bash
curl -X POST http://localhost:5001/glacier \
  -H "Content-Type: application/json" \
  -d '{"region": "ALA", "temperature": -2.5, "snow": 120, "elevation": 1500}'
```

## Deployment

The included `Procfile` allows deployment on platforms such as Render or Heroku. Set `SH_CLIENT_ID` and `SH_CLIENT_SECRET` in the platform's environment variable settings. For production, run the app with a production server such as Gunicorn rather than Flask's built-in debug server.

## Related Repositories

- [earth-guardian-app](https://github.com/Kaatyayani19/earth-guardian-app) - the frontend for this API

## Author

**Kaatyayani**
GitHub: [@Kaatyayani19](https://github.com/Kaatyayani19)

## License

This project is for educational purposes.
