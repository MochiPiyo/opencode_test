# MNIST MLP Project

![MNIST Model Evaluation GUI](app_gui_sample.png)

A simple Multi-Layer Perceptron (MLP) for MNIST digit classification with a web-based GUI for evaluation.



## Run Commands

### Train the model
```bash
uv run python src/train.py
```

### Run the GUI evaluation tool
```bash
uv run python src/app.py
```
Then open http://localhost:5000 in your browser.

---

## Project Structure

```
opencode_test/
├── src/
│   ├── model.py      # MLP architecture definition
│   ├── train.py      # Training script with progress bars
│   └── app.py        # Flask GUI application
├── templates/
│   └── index.html    # HTML template for the web interface
├── out/              # Output directory
│   ├── model.pt          # Trained model weights
│   └── training_results.png  # Training curves plot
├── mnist_data/       # MNIST dataset (auto-downloaded)
├── pyproject.toml    # Project dependencies
└── README.md         # This file
```

## Features

- **MLP Model**: 3-layer neural network (784 → 128 → 64 → 10)
- **Training**: SGD optimizer with momentum, CrossEntropy loss
- **GUI**: Interactive web interface showing:
  - 9 random MNIST samples in a 3x3 grid
  - Ground truth vs predicted labels
  - Prediction logits as bar charts (Chart.js)
  - "Load New Images" button for fresh samples

## Dependencies

See `pyproject.toml` for full list. Main dependencies:
- torch, torchvision
- flask
- matplotlib
- pillow
- tqdm
