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

### Synthetic CSI demonstration files

The project can generate 90 small amplitude-only `.npy` records from 90 distinct IDs in the annotation CSV:

```powershell
python -m core.synthetic_dataset
```

The files are placed in `data/raw/dataset/wifi_csi/amp/` and use the loader-compatible shape `(128,)` and dtype `float32`. `data/raw/dataset/synthetic_csi_manifest.json` lists each ID, annotation-derived class, array schema, and SHA-256 digest. The generator does not modify `annotation.csv`, fabricate phase, or overwrite unmarked CSI files. Re-running it is deterministic for the same seed.

These are **SYNTHETIC CSI DATA – NOT REAL WIFI MEASUREMENTS**. The filenames and labels exist only for pipeline compatibility; the samples are generated signals and are not from Wi-Fi hardware or the original WiMANS archive. Select **Synthetic Demonstration Dataset** explicitly in the monitor or model page. Real replay and real-data training exclude files marked by the manifest. No automatic source fallback occurs.

The ML evaluation groups samples by the annotation recording prefix (for example, `act_1`) when that identifier is available. The scaler is not needed for the Random Forest; median imputation is fitted inside the training pipeline only. Accuracy, macro precision/recall/F1, classification report, and confusion matrix are calculated from held-out predictions. A 90-record synthetic evaluation is for demonstrating pipeline behavior, not a statistically reliable estimate of real-world performance.

## Data handling

The ingestion schema includes timestamp, node, optional zone, Wi-Fi band, amplitude features, phase variance, entropy, RSSI, optional occupancy count/class, and data-source provenance. WiMANS environment or scenario annotations are not assigned to building zones unless an actual source field establishes that relationship.

The spatial dashboard shows a connected 3D cutaway digital-twin floor plan for the Entrance, Lobby, Corridor, and Conference Room. Zone assignments, occupancy states, virtual sensor nodes, and coverage rings use **SIMULATED DEMONSTRATION DATA**. It does not show measured occupancy counts, RSSI, or zone-level confidence.

WiMANS dataset license: CC BY-NC-SA 4.0. Cite Huang et al., *WiMANS: A Benchmark Dataset for WiFi-based Multi-user Activity Sensing* (ECCV 2024), and follow the dataset license and Kaggle terms.

## Machine learning

The primary model is a reproducible random forest classifier with training-only median imputation and class balancing. Recording-aware stratified group folds are used when sample group identifiers exist; otherwise a stratified train/test split is used. Reported metrics come from actual held-out predictions and are not hardcoded. Saved model artifacts include a feature-schema version and data provenance.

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
- The annotation CSV is available. Genuine CSI measurements are not present locally; only generated synthetic demonstration files are available until the Kaggle archive is downloaded and extracted.
- Zone assignments in the floor plan are simulated because the dataset does not provide reliable indoor-zone ground truth.
- The application can calculate genuine evaluation metrics, but values depend on the selected real dataset and class availability.
