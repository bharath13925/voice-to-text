from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import soundfile as sf
from flask import Flask, request, jsonify
import tempfile
import os

application = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "AventIQ-AI/whisper-audio-to-text"
model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
processor = WhisperProcessor.from_pretrained(model_name)

def load_audio(file_path, target_sampling_rate=16000):
    waveform, sample_rate = sf.read(file_path)

    # Convert to tensor
    waveform = torch.tensor(waveform)

    # Convert stereo to mono
    if len(waveform.shape) > 1:
        waveform = waveform.mean(dim=1)

    # Resample if needed
    if sample_rate != target_sampling_rate:
        resampler = torch.nn.functional.interpolate(
            waveform.unsqueeze(0).unsqueeze(0),
            size=int(len(waveform) * target_sampling_rate / sample_rate),
            mode="linear",
            align_corners=False
        )
        waveform = resampler.squeeze()

    return waveform.numpy()


@application.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "file" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["file"]

    if audio_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        audio_file.save(temp_audio.name)
        temp_path = temp_audio.name

    try:
        audio_array = load_audio(temp_path)

        input_features = processor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(device, dtype=model.dtype)

        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language="en",
            task="transcribe"
        )

        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids
            )

        transcription = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        return jsonify({
            "success": True,
            "transcription": transcription
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        os.remove(temp_path)


if __name__ == "__main__":
    application.run(host="0.0.0.0", port=5000, debug=True)
