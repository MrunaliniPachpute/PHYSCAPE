# PHYSCAPE

PHYSCAPE is a software-only, privacy-preserving WiFi CSI occupancy research prototype. It supports real WiMANS dataset replay, optional ThingSpeak ingestion, and a clearly labelled synthetic fallback.

## Requirements

- Windows 10/11
- Python 3.10-3.12
- Approximately 8 GB RAM

## Setup

```powershell
cd C:\Users\mruna\Desktop\Physcape
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## WiMANS dataset

The official README links the complete WiMANS archive to Kaggle:

https://www.kaggle.com/datasets/shuokanghuang/wimans

The repository includes the authentic annotation file at `data/raw/dataset/annotation.csv` (11,286 annotation rows). It does not include CSI recordings. The full Kaggle ZIP is 52,890,482,919 bytes (52.9 GB) and requires signing into Kaggle and accepting the dataset terms before downloading. That action is not available in this environment, so the full archive was not downloaded.

After signing in to Kaggle and accepting the terms, download and extract the archive so the following paths exist:

```text
data/raw/dataset/annotation.csv
data/raw/dataset/wifi_csi/amp/act_1_1.npy
# or data/raw/dataset/wifi_csi/mat/act_1_1.mat
```

Then open **Live CSI Data Monitor**, confirm that CSI files and label matches are nonzero, and start **Real Dataset Replay**. The loader matches samples by their annotation `label`, processes a bounded subset, and does not read or process videos. It never substitutes zeros or synthetic measurements when CSI files are missing.

**Synthetic Demo** is a separate, explicit mode. Its values are generated for demonstration and are never described as measured sensor readings.

## Data handling

The ingestion schema includes timestamp, node, optional zone, Wi-Fi band, amplitude features, phase variance, entropy, RSSI, optional occupancy count/class, and data-source provenance. WiMANS environment or scenario annotations are not assigned to building zones unless an actual source field establishes that relationship.

The spatial dashboard shows a connected 3D cutaway digital-twin floor plan for the Entrance, Lobby, Corridor, and Conference Room. Zone assignments, occupancy states, virtual sensor nodes, and coverage rings use **SIMULATED DEMONSTRATION DATA**. It does not show measured occupancy counts, RSSI, or zone-level confidence.

WiMANS dataset license: CC BY-NC-SA 4.0. Cite Huang et al., *WiMANS: A Benchmark Dataset for WiFi-based Multi-user Activity Sensing* (ECCV 2024), and follow the dataset license and Kaggle terms.

## Machine learning

The primary model is a reproducible random forest classifier with median imputation and class balancing. A stratified train/test split is used. Reported metrics come from that split and are not hardcoded. A saved model is created with joblib.

## ThingSpeak

Set optional environment variables:

```powershell
set THINGSPEAK_CHANNEL_ID=your_channel_id
set THINGSPEAK_READ_API_KEY=your_read_key
set THINGSPEAK_WRITE_API_KEY=your_write_key
```

Placeholders are provided in `.env.example`. No credentials are required for startup.

## Testing

```powershell
pytest -q
```

## Known limitations

- This prototype has no physical ESP32, Raspberry Pi, or camera validation.
- Counts are reported only when the source annotation contains a valid count.
- The annotation CSV is available, but the CSI measurements are not yet present locally. Real CSI replay and real-data model training remain blocked until the Kaggle archive is downloaded and extracted.
- Zone assignments in the floor plan are simulated because the dataset does not provide reliable indoor-zone ground truth.
- The application can calculate genuine evaluation metrics, but values depend on the selected real dataset and class availability.
