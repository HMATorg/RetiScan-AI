# RetiScan-AI FYP App

Run locally: `pip install -r requirements.txt` followed by `streamlit run app.py`.

The trained model compares EfficientNet-B0 and ResNet50 on APTOS and EyePACS, selected by validation. It uses five-grade and binary DR heads. Messidor-1 is held out for optional original external binary evaluation. The image-quality threshold and probabilities are not clinically calibrated. Prototype only—not for diagnosis or care decisions.
