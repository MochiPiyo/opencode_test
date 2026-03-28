import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template
from PIL import Image
from torchvision import datasets, transforms
from model import MLP

app = Flask(__name__, template_folder=Path(__file__).parent.parent / "templates")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)
model.load_state_dict(torch.load("out/model.pt", map_location=device))
model.eval()

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)
test_dataset = datasets.MNIST(
    root="mnist_data", train=False, download=True, transform=transform
)


def get_random_samples(num_samples=9):
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    samples = []
    for idx in indices:
        image, label = test_dataset[idx]
        with torch.no_grad():
            input_tensor = image.unsqueeze(0).to(device)
            output = model(input_tensor)
            logits = output.cpu().squeeze().numpy()
            prediction = int(torch.argmax(output))

        img_np = image.squeeze().cpu().numpy()
        img_denorm = img_np * 0.3081 + 0.1307
        img_pil = Image.fromarray((img_denorm * 255).astype(np.uint8))
        img_pil = img_pil.resize((56, 56), resample=Image.BILINEAR)

        buffered = BytesIO()
        img_pil.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        samples.append(
            {
                "image": img_base64,
                "ground_truth": int(label),
                "prediction": prediction,
                "logits": logits.tolist(),
            }
        )
    return samples


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict")
def predict():
    samples = get_random_samples(9)
    return jsonify(samples)


if __name__ == "__main__":
    print("Starting GUI evaluation server...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)
