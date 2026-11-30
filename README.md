# Deepfake Image Classifier

A basic binary image classifier that tells **real photos** apart from **AI-generated images**, with a small Streamlit web app for trying it out.

- **Model:** EfficientNet-B0 pretrained on ImageNet, with a new single-logit head, fine-tuned end to end
- **Dataset:** [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images): 60k real images (from CIFAR-10) and 60k Stable Diffusion images
- **Stack:** PyTorch, torchvision, scikit-learn, Streamlit

## Project structure

```
deepfake-classifier/
├── train.ipynb             # Colab notebook: download data, train, evaluate, save weights
├── model.py                # build_model(), transforms, load_model(), predict()
├── app.py                  # Streamlit upload page
├── models/classifier.pt    # trained weights (produced by the notebook, not committed yet)
├── reports/                # metrics, confusion matrix, training curves
├── scripts/build_notebook.py  # regenerates train.ipynb from model.py
└── requirements.txt
```

## 1. Train (Google Colab)

1. Open `train.ipynb` in [Google Colab](https://colab.research.google.com/). Use *File → Upload notebook*, or *File → Open notebook → GitHub* and tick "Include private repos".
2. Go to *Runtime → Change runtime type → T4 GPU*.
3. Go to *Runtime → Run all*. The dataset downloads automatically through `kagglehub`. If it asks for credentials, add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets. You can get them at kaggle.com → Settings → API → *Create New Token*.
4. Training takes about 30 to 45 minutes. The last cell downloads `classifier.pt` and the report files.
5. Put `classifier.pt` in `models/` and the report files in `reports/`.

For a quick trial run, set `TRAIN_SUBSET = 20000` in the settings cell.

## 2. Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, upload a JPG or PNG, and the app shows **Real** or **AI-generated** with a confidence score.

## How it works

| Step | Details |
| --- | --- |
| Preprocessing | Resize to 224×224 and apply ImageNet normalisation. Training images also get a random horizontal flip and a light brightness/contrast jitter |
| Split | 90% of CIFAKE's 100k training images for training and 10% for validation. The official 20k test split is used only for final evaluation |
| Training | AdamW (lr 1e-4, weight decay 1e-4), cosine LR schedule, `BCEWithLogitsLoss`, batch 64, 4 epochs, mixed precision. The checkpoint with the best validation accuracy is kept |
| Output | `sigmoid(logit)` gives P(real). At 0.5 or above the image is labelled REAL, below that FAKE |
| Evaluation | Accuracy, precision, recall and F1 per class, plus a confusion matrix, on the test set |

## Results

The notebook writes `reports/classification_report.txt` and `reports/confusion_matrix.png` once you've run it.

## Limitations

CIFAKE images are 32×32 pixels, so the model is most reliable on small, low-detail images like those. On high-resolution photos or images from newer generators, its predictions are much less trustworthy. To fix that, you'd train on a higher-resolution dataset. `model.py` and the app don't need to change.

## Editing the model

`train.ipynb` embeds a copy of `model.py`. If you change `model.py`, regenerate the notebook:

```bash
pip install nbformat
python scripts/build_notebook.py
```
