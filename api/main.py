# main.py
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import zipfile
import io

app = FastAPI(title="PathAI Diagnostic API")

# Allow the React frontend to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load BiLSTM Model and Artifacts
print("Loading BiLSTM model into memory...")

import pickle
import h5py
import tensorflow as tf
import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    SpatialDropout1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    Concatenate,
    Flatten,
    Multiply,
    Permute,
    RepeatVector,
    Activation,
)


def apply_mask(x, mask):
    return x * tf.cast(mask, x.dtype)


def build_bilstm_model():
    text_input = Input(shape=(512,), dtype="int32", name="text_input")
    gene_input = Input(shape=(1,), dtype="int32", name="gene_input")
    var_input = Input(shape=(1,), dtype="int32", name="var_input")

    text_emb = Embedding(60000, 256, mask_zero=True, name="text_embedding")(text_input)
    text_emb = SpatialDropout1D(0.2, name="spatial_dropout1d")(text_emb)

    bilstm_out = Bidirectional(
        LSTM(256, return_sequences=True, zero_output_for_mask=True), name="bilstm"
    )(text_emb)

    attention_score = Dense(1, name="attention_score")(bilstm_out)
    attention_flat = Flatten(name="flatten")(attention_score)
    attention_weights = Activation("softmax", name="attention_weights")(attention_flat)
    attention_weights = RepeatVector(512, name="repeat_vector")(attention_weights)
    attention_weights = Permute((2, 1), name="permute")(attention_weights)

    gene_emb = Embedding(239, 32, name="gene_embedding")(gene_input)
    var_emb = Embedding(1918, 32, name="var_embedding")(var_input)

    text_vector = Multiply(name="multiply")([bilstm_out, attention_weights])
    text_vector = keras.ops.sum(text_vector, axis=1)

    gene_flat = Flatten(name="flatten_1")(gene_emb)
    var_flat = Flatten(name="flatten_2")(var_emb)

    gene_flat = Dropout(0.3, name="dropout")(gene_flat)
    gene_dense = Dense(32, name="gene_dense")(gene_flat)
    var_dense = Dense(32, name="var_dense")(var_flat)

    merged = Concatenate(name="merge")([text_vector, gene_dense, var_dense])
    merged = Dense(128, activation="relu", name="dense")(merged)
    merged = Dropout(0.3, name="dropout_1")(merged)
    output = Dense(9, activation="softmax", name="output")(merged)

    model = Model(inputs=[text_input, gene_input, var_input], outputs=output)
    return model


def load_weights_and_save_clean():
    model = build_bilstm_model()

    model_path = os.path.join(
        os.path.dirname(__file__), "BiLTSM_model", "bilstm_cancer_model.keras"
    )
    clean_path = os.path.join(
        os.path.dirname(__file__), "BiLTSM_model", "bilstm_cancer_model_clean.keras"
    )

    with zipfile.ZipFile(model_path, "r") as z:
        weights_data = z.read("model.weights.h5")

    f = io.BytesIO(weights_data)
    with h5py.File(f, "r") as hf:
        model_prefix = "layers/"

        weight_map = {
            "text_embedding": "embedding",
            "gene_embedding": "embedding_1",
            "var_embedding": "embedding_2",
            "bilstm": "bidirectional",
            "attention_score": "dense",
            "gene_dense": "dense_1",
            "var_dense": "dense_2",
            "dense": "dense_3",
            "output": "dense_4",
        }

        for new_name, old_name in weight_map.items():
            layer = model.get_layer(new_name)
            for i, var in enumerate(layer.trainable_variables):
                h5_name = f"{model_prefix}{old_name}/vars/{i}"
                try:
                    dataset = hf.get(h5_name)
                    if dataset is not None:
                        var.assign(dataset[:])
                        print(f"Loaded {h5_name}")
                except:
                    pass

    model.save(clean_path)
    print(f"Clean model saved to {clean_path}")
    return model


model = load_weights_and_save_clean()
print("BiLSTM model loaded successfully!")

# Load the tokenizer
tokenizer_path = os.path.join(
    os.path.dirname(__file__), "BiLTSM_model", "bilstm_tokenizer.pkl"
)
with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)
print("Tokenizer loaded!")

# Load the gene encoder
gene_encoder_path = os.path.join(
    os.path.dirname(__file__), "BiLTSM_model", "bilstm_gene_encoder_new.pkl"
)
with open(gene_encoder_path, "rb") as f:
    gene_encoder = pickle.load(f)
print("Gene encoder loaded!")

# Load the variation encoder
var_encoder_path = os.path.join(
    os.path.dirname(__file__), "BiLTSM_model", "bilstm_var_encoder_new.pkl"
)
with open(var_encoder_path, "rb") as f:
    var_encoder = pickle.load(f)
print("Variation encoder loaded!")


def safe_encode(encoder, value, default=0):
    try:
        return encoder.transform([value])[0]
    except:
        return default


# Load model config
config_path = os.path.join(
    os.path.dirname(__file__), "BiLTSM_model", "bilstm_config.pkl"
)
with open(config_path, "rb") as f:
    config = pickle.load(f)
MAX_LEN = config.get("MAX_LEN", 512)
print(f"Model config loaded! MAX_LEN={MAX_LEN}")

# Model metadata for frontend
MODEL_INFO = {
    "name": "BiLSTM Cancer Classifier",
    "version": "1.0.0",
    "type": "Bidirectional LSTM",
    "architecture": "BiLSTM with Text Embeddings + Categorical Features",
    "inputSpec": {
        "text": {"maxLen": MAX_LEN, "vocabSize": config.get("VOCAB_SIZE", 60000)},
        "gene": {"type": "Label Encoded"},
        "variation": {"type": "Label Encoded"},
    },
    "outputClasses": 9,
    "classLabels": {
        1: "Likely Loss of Function",
        2: "Likely Gain of Function",
        3: "Neutral / Unknown",
        4: "Loss of Function",
        5: "Likely Neutral",
        6: "Inconclusive",
        7: "Gain of Function",
        8: "Likely Switch of Function",
        9: "Switch of Function",
    },
    "framework": "TensorFlow/Keras",
}


# 2. Define the expected incoming JSON structure
class PatientData(BaseModel):
    gene: str
    variation: str
    evidence: str


@app.get("/")
def health_check():
    return {"status": "Clinical API is online", "model": MODEL_INFO["name"]}


@app.get("/model-info")
def get_model_info():
    return MODEL_INFO


@app.get("/recent-cases")
def get_recent_cases():
    return {"cases": [], "totalCases": 0, "analyzedToday": 0}


@app.post("/predict")
async def predict_mutation(data: PatientData):
    try:
        # Step A: Tokenize the clinical evidence text
        text_sequences = tokenizer.texts_to_sequences([data.evidence])
        text_padded = np.zeros((1, MAX_LEN), dtype="int32")
        seq = text_sequences[0][:MAX_LEN]
        text_padded[0, : len(seq)] = seq

        # Step B: Encode the gene
        gene_encoded = np.array(
            [[safe_encode(gene_encoder, data.gene, 0)]], dtype="int32"
        )

        # Step C: Encode the variation
        var_encoded = np.array(
            [[safe_encode(var_encoder, data.variation, 0)]], dtype="int32"
        )

        # Step D: Predict using the BiLSTM model
        predictions = model.predict([text_padded, gene_encoded, var_encoded], verbose=0)

        # Get the probability array for all 9 classes
        probs_percentage = [round(float(p) * 100, 1) for p in predictions[0]]

        # Get the predicted class (1-indexed)
        predicted_class = int(np.argmax(predictions[0]) + 1)
        confidence = max(probs_percentage)

        # Step E: Return the result structure
        return {
            "classId": predicted_class,
            "confidence": confidence,
            "probs": probs_percentage,
            "gene": data.gene,
            "variation": data.variation,
            "model": MODEL_INFO["name"],
            "modelType": MODEL_INFO["type"],
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
