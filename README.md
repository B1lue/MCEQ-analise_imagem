# Image Distortion Analysis with Deep Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

An academic computer vision project investigating how image distortions affect the classification performance of a pretrained ResNet-50 model on the Imagenette dataset.

## Research objective

Image quality can influence the reliability of machine learning predictions. This project examines that relationship by applying controlled transformations, measuring structural similarity and comparing classification metrics.

The goal is to explore model robustness and identify how different distortions influence predictions, rather than to train a new classification model from scratch.

## Methodology

1. Prepare training and validation images organized by class.
2. Apply image distortions using image processing functions.
3. Evaluate images with a pretrained ResNet-50 classifier.
4. Calculate structural similarity and classification metrics.
5. Analyze results with statistical visualizations and an interactive notebook.

## Image distortions

| Transformation | Description | Documented parameters |
| --- | --- | --- |
| Gaussian noise | Adds random noise | Mean = 10, standard deviation = 10 |
| Gaussian blur | Reduces image detail | Kernel = (11, 11) |
| Grayscale | Removes color information | — |
| Negative | Inverts colors | — |
| Zoom | Enlarges the image | Factor = 1.5 |

## Evaluation metrics

| Metric | Meaning |
| --- | --- |
| SSIM | Structural similarity between original and transformed images |
| Top-1 accuracy | Fraction of predictions whose highest-scoring class is correct |
| Precision | Fraction of predicted positives that are correct |
| F1-score | Harmonic mean of precision and recall |

## Tech stack

- Python and Jupyter Notebook for experimentation.
- TensorFlow/Keras and ResNet-50 for classification.
- OpenCV and scikit-image for image processing and SSIM.
- Pandas for data manipulation.
- scikit-learn for evaluation metrics.
- Matplotlib and Seaborn for visualization.

## Repository structure

```text
.
├── train/                  # Training images by class
├── val/                    # Validation images by class
├── distorted-images/       # Distorted image data
├── Pipeline_distortion.py  # Experiment pipeline
├── classifier.py           # Classification and similarity functions
├── image_distortion.py      # Image transformations
├── graficos.py              # Visualization functions
├── noisy_imagenette.csv     # Experiment data
├── test_run.ipynb           # Interactive analysis
├── requirements.txt        # Python dependencies
└── Trabalho final-1.pdf    # Academic report
```

## Getting started

Clone the project and install its dependencies in an isolated Python environment:

```bash
git clone https://github.com/B1lue/MCEQ-analise_imagem.git
cd MCEQ-analise_imagem
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows Command Prompt or `source .venv/bin/activate` on Linux/macOS), then run:

```bash
python -m pip install -r requirements.txt
```

Keep the image dataset organized by class, for example:

```text
train/n01440764/
val/n01440764/
```

Run the pipeline:

```bash
python Pipeline_distortion.py
```

Open `test_run.ipynb` in a Jupyter-compatible environment for further analysis. The pretrained model weights may require a download.

## Results and visualization

The project includes bar charts for class-level performance, violin plots for distributions and density plots for exploring the relationship between SSIM and classification performance. The color scale in the density plots indicates relative observation density.

See the [experiment notebook](test_run.ipynb), [experiment data](noisy_imagenette.csv) and [academic report](Trabalho%20final-1.pdf) for the existing research material. No numerical conclusions are asserted here without reproducing the experiments.

## Future improvements

- Reproducible experiments with fixed random seeds and documented versions.
- Evaluation across additional distortion intensities and model architectures.
- Automated comparison of clean and distorted datasets.
