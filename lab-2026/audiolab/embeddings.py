"""CLAP embeddings for the offline demo of chapter 5.

Runs the pretrained CLAP model on three course sounds and four text phrases,
and saves the audio and text embeddings used by the lesson.
"""

import csv
import inspect
import json
from pathlib import Path

from .paths import AUDIO_DIR, DATASETS_DIR, MATERIALS_DIR, PROJECT_ROOT

CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"

#: Directory of the precomputed embeddings and local model checkpoint.
OFFLINE_DIR = MATERIALS_DIR / "05-clap"
CLAP_MODEL_DIR = OFFLINE_DIR / "clap-htsat-unfused"

#: The text phrases compared with the sounds.
PHRASES = [
    "The sound of a person speaking.",
    "The sound of a guitar playing a note.",
    "The sound of a dog barking.",
    "The sound of a siren.",
]

#: Default audio files used in Lesson 5 CLAP demo.
DEFAULT_FILES = [
    AUDIO_DIR / "speech1.wav",
    AUDIO_DIR / "Guitar_C4.wav",
    DATASETS_DIR / "UrbanSound8K/audio/fold5/100032-3-0-0.mp3",
]


def _ensure_transformers_path():
    import sys
    for extra in (
        str(PROJECT_ROOT / ".venv-generazione/lib/python3.12/site-packages"),
        str(Path.home() / "Library/Python/3.12/lib/python/site-packages"),
    ):
        if Path(extra).is_dir() and extra not in sys.path:
            sys.path.append(extra)


def download_clap_model(model_dir=None):
    """Scarica da Hugging Face i pesi di CLAP nella cartella locale sotto ``lab-2026/materiali``.

    Salva in ``lab-2026/materiali/05-clap/clap-htsat-unfused`` tutti i file del
    checkpoint (``pytorch_model.bin``, ``config.json``, ``preprocessor_config.json``
    e vocabolario BPE di RoBERTa), così il modello può essere importato
    esplicitamente da quella cartella locale anche offline.

    Parameters
    ----------
    model_dir : str or pathlib.Path or None, default None
        Cartella di destinazione (default: ``lab-2026/materiali/05-clap/clap-htsat-unfused``).

    Returns
    -------
    pathlib.Path
        Percorso della cartella locale contenente i pesi del modello.
    """
    _ensure_transformers_path()
    from huggingface_hub import snapshot_download

    dest = Path(model_dir or CLAP_MODEL_DIR)
    if (dest / "config.json").is_file() and (
        (dest / "pytorch_model.bin").is_file() or (dest / "model.safetensors").is_file()
    ):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=CLAP_MODEL_ID,
        revision=CLAP_REVISION,
        local_dir=str(dest),
    )
    return dest


def compute_clap_embeddings(files=None, phrases=None, model_dir=None, duration=5.0):
    """Calcola gli embedding audio e testuali importando i pesi di CLAP da una cartella locale.

    Carica ``ClapProcessor`` e ``ClapModel`` direttamente dalla cartella locale
    ``model_dir`` (default: ``lab-2026/materiali/05-clap/clap-htsat-unfused``; se
    non ancora presente sul PC la scarica automaticamente da Hugging Face), legge
    le forme d'onda a 48 kHz e restituisce le matrici normalizzate
    ``(audio_emb, testo_emb)`` di dimensione ``(N_audio, 512)`` e ``(N_frasi, 512)``.

    Parameters
    ----------
    files : sequence of (str or pathlib.Path) or None, default None
        File audio da codificare (default: parlato, chitarra e abbaio del corso).
    phrases : sequence of str or None, default None
        Frasi candidate da codificare con RoBERTa (default: ``al.PHRASES``).
    model_dir : str or pathlib.Path or None, default None
        Cartella locale da cui importare i pesi del modello CLAP
        (default: ``lab-2026/materiali/05-clap/clap-htsat-unfused``).
    duration : float, default 5.0
        Durata massima in secondi letta per ciascun clip audio.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        Coppia ``(audio_emb, testo_emb)`` con righe normalizzate a norma unitaria.
    """
    _ensure_transformers_path()
    import numpy as np
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    file_list = [Path(p) for p in (files if files is not None else DEFAULT_FILES)]
    text_list = list(phrases if phrases is not None else PHRASES)
    local_dir = download_clap_model(model_dir)

    processor = ClapProcessor.from_pretrained(str(local_dir), local_files_only=True)
    model = ClapModel.from_pretrained(
        str(local_dir), local_files_only=True, weights_only=True
    ).eval()

    torch.set_num_threads(4)
    sr = processor.feature_extractor.sampling_rate
    clips = [librosa.load(p, sr=sr, mono=True, duration=duration)[0] for p in file_list]
    keyword = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"
    inputs = processor(**{keyword: clips}, text=text_list, sampling_rate=sr,
                       padding=True, return_tensors="pt")
    with torch.inference_mode():
        out = model(**inputs)
    audio = out.audio_embeds.numpy()
    text = out.text_embeds.numpy()
    audio = audio / np.linalg.norm(audio, axis=1, keepdims=True)
    text = text / np.linalg.norm(text, axis=1, keepdims=True)
    return audio, text


def prepare_clap_embeddings(output_dir=None):
    """Compute and save the CLAP embeddings of the demo sounds and phrases.

    Writes ``embedding.npz`` (keys "audio" and "testo") and
    ``provenienza.json`` in the output folder.

    Parameters
    ----------
    output_dir : str or pathlib.Path or None, default None
        Destination folder (default: ``lab-2026/materiali/05-clap``).

    Returns
    -------
    pathlib.Path
        The folder written.

    Examples
    --------
    >>> al.prepare_clap_embeddings()
    """
    import numpy as np
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor
    from huggingface_hub import model_info

    out_dir = Path(output_dir or OFFLINE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = CLAP_MODEL_ID
    revision = model_info(model_id).sha
    processor = ClapProcessor.from_pretrained(model_id, revision=revision)
    model = ClapModel.from_pretrained(model_id, revision=revision, weights_only=True).eval()
    torch.set_num_threads(4)
    rows = list(csv.DictReader(
        (DATASETS_DIR / "UrbanSound8K/metadata/UrbanSound8K.csv").open()))
    bark = next(x["filename"] for x in rows if x["classID"] == "3")
    files = [AUDIO_DIR / "speech1.wav", AUDIO_DIR / "Guitar_C4.wav", DATASETS_DIR / bark]
    sr = processor.feature_extractor.sampling_rate
    clips = [librosa.load(p, sr=sr, mono=True, duration=5)[0] for p in files]
    # transformers 4.56 exposes audios; later versions may use audio.
    keyword = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"
    inputs = processor(**{keyword: clips}, text=PHRASES, sampling_rate=sr, padding=True,
                        return_tensors="pt")
    with torch.inference_mode():
        out = model(**inputs)
    audio = out.audio_embeds.numpy()
    text = out.text_embeds.numpy()
    np.savez_compressed(out_dir / "embedding.npz", audio=audio, testo=text)
    meta = dict(model_id=model_id, revision=revision, sampling_rate=sr,
                files=[str(p.relative_to(PROJECT_ROOT)) for p in files],
                frasi=PHRASES, torch=str(torch.__version__), librosa=librosa.__version__)
    (out_dir / "provenienza.json").write_text(json.dumps(meta, indent=2))
    print(audio @ text.T, flush=True)
    return out_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    prepare_clap_embeddings(args.output)
