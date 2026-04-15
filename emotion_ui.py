import os
import subprocess
import joblib
import gradio as gr

MODEL_PATH = "emotion_classifier_joblib.pkl"
TRAIN_SCRIPT = "train_emotion_classifier.py"


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return

    if not os.path.exists(TRAIN_SCRIPT):
        raise FileNotFoundError(
            f"Cannot train model because {TRAIN_SCRIPT} is missing."
        )

    print("Model file not found. Training now...")
    subprocess.run(["python", TRAIN_SCRIPT], check=True)


def load_model():
    ensure_model()
    model_data = joblib.load(MODEL_PATH)
    return model_data["pipeline"], model_data["label_encoder"]


pipeline, label_encoder = load_model()


def predict_emotion(text):
    text = text.strip()
    if not text:
        return "Please enter a sentence to classify.", {}

    probabilities = pipeline.predict_proba([text])[0]
    classes = label_encoder.inverse_transform(range(len(probabilities)))

    result = {classes[i]: float(probabilities[i]) for i in range(len(probabilities))}
    best_label = max(result, key=result.get)
    return best_label, result


with gr.Blocks(title="Emotion Classifier UI") as demo:
    gr.Markdown("# Emotion Classifier\nEnter a sentence and see the predicted emotion with probabilities.")
    text_input = gr.Textbox(lines=5, placeholder="Type a sentence here...")
    label_output = gr.Label(label="Predicted emotion")
    prob_output = gr.Label(label="Probabilities")

    text_input.submit(predict_emotion, text_input, [label_output, prob_output])
    gr.Button("Classify").click(predict_emotion, text_input, [label_output, prob_output])


demo.launch(server_name="127.0.0.1", share=False)
