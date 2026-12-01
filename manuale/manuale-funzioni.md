# Guida alla libreria audiolab

La libreria accompagna i laboratori del corso. Parti da un’attività; usa l’[indice alfabetico](indice-funzioni.html) quando conosci già il nome della funzione.

## Scegli l’attività

- [File, percorsi e ascolto](#01-file-ascolto) — Aprire una registrazione, controllarne i dati e ascoltarla.
- [Misure e grafici](#02-misure-grafici) — Misurare livelli e frequenze; confrontare forme d’onda e curve.
- [Segnali sintetici e onde](#03-segnali-onde) — Creare toni, rumori e inviluppi; esplorare la fisica del suono.
- [Spettro e spettrogrammi](#04-spettro-stft) — Analizzare le frequenze e la loro evoluzione nel tempo.
- [Filtri ed effetti](#05-filtri-effetti) — Applicare ritardi, filtri, riverbero e catene di elaborazione.
- [Feature audio](#06-feature) — Calcolare descrittori, rappresentazioni Mel, MFCC e chroma.
- [Classificazione](#07-classificazione) — Preparare dati, addestrare modelli e valutarne le previsioni.
- [Modelli IA preaddestrati](#08-modelli-ia) — Usare CLAP, ricostruzione con RAVE e generazione audio.
- [Analisi portabile nel browser](#09-analisi-portabile) — Calcolare STFT, feature e conversioni con NumPy e SciPy nelle demo Pyodide.
- [Fusione audio-video](#10-fusione-audio-video) — Estrarre embedding CLAP e VideoMAE dai video e addestrare classificatori MLP.

## Il primo esperimento

Nel notebook, con l’ambiente Python del corso attivo:

```python
import audiolab as al

y, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
al.plot_waveform(y, sr)
from IPython.display import display
display(al.listen(y, sr))
al.plot_spectrogram(y, sr)
```

Se il notebook è nella radice `lab-2026`, il pacchetto è disponibile direttamente. Da una cartella diversa, aggiungi a `sys.path` il percorso di `lab-2026` prima dell’importazione, come nelle celle iniziali della dispensa.

## Convenzioni da conoscere

- `y` o `signal`: campioni del segnale; `sr`: frequenza di campionamento in hertz. Mantienili sempre insieme.
- Un segnale mono è un vettore; le funzioni che mantengono i canali restituiscono una matrice campioni × canali. Controlla la scheda della funzione.
- Le funzioni `plot_*` e `spectrogram_levels` mostrano automaticamente il grafico nel notebook e restituiscono `None`. Con `show=False` restituiscono la figura Plotly senza mostrarla.
- Le demo del modulo `waves` (`longitudinal_wave`, `space_time_demo`, `sinusoid_demo`, `same_amplitude_demo`, `phase_interference`) restituiscono una figura: usa `display(fig)` o lasciala come ultima espressione della cella. Queste funzioni non hanno il parametro `show`.
- Leggi il riferimento dei decibel: livello digitale, pressione sonora e valori relativi di uno spettrogramma non sono intercambiabili.
- Le funzioni dei modelli IA possono richiedere pesi, rete o un ambiente dedicato. Consulta parametri e note prima di eseguirle.

## Conservare e modificare una figura

Per visualizzare un grafico basta chiamare la funzione, anche quando nella stessa cella ci sono altri comandi. Non aggiungere `.show()` alla chiamata predefinita: il risultato è `None`.

Se vuoi modificare o salvare la figura, usa `show=False` come argomento con nome:

```python
fig = al.plot_waveform(y, sr, show=False)
fig.update_layout(title="La mia registrazione")
fig.show()
fig.write_html("forma-onda.html")
```

## Percorso per le lezioni

| Lezione | Parti del manuale |
|---|---|
| 1 · Suono | File e ascolto; misure; segnali e onde |
| 2 · Analisi spettrale | File e ascolto; spettro e spettrogrammi |
| 3 · DSP | Filtri ed effetti; misure e grafici |
| 4 · Riconoscimento | Feature audio; classificazione |
| 5 · IA | Modelli preaddestrati |
| Fusione audio-video | Manifest UCF101, embedding audio/video e classificatori MLP |

## Le demo nel browser

Il modulo `al.analysis` offre le operazioni di analisi usate dalle demo Pyodide, con NumPy e SciPy. Nei laboratori desktop le funzioni di servizio continuano a usare librosa. Le funzioni portabili si chiamano con il nome del modulo, per esempio `al.analysis.stft(y)`; controlla i valori predefiniti nella scheda, perché possono differire da quelli delle funzioni `al.*`.

Per consultare esperimenti di classificazione già registrati usa `al.load_classification_results()` e `al.classification_metrics()`. `al.load_result_clip()` è asincrona: nei notebook si usa con `await al.load_result_clip(...)` per caricare il campione associato a una previsione.

## Embedding e fusione audio-video

`al.download_clap_model()` prepara i pesi locali di CLAP; `al.compute_clap_embeddings()` calcola gli embedding di file audio e frasi. `al.plot_similarity()` mostra la matrice delle similarità. Per confrontare log-Mel e MFCC nella CNN usa `al.prepare_cnn_inputs()`, che calcola la normalizzazione sul solo training set.

Il modulo `al.multimodal` gestisce i video di UCF101: manifest, estrazione di audio e fotogrammi, embedding CLAP e VideoMAE, addestramento e previsione con un MLP. L’estrazione richiede `ffmpeg` e `ffprobe`; gli encoder richiedono PyTorch, Transformers e i pesi indicati nelle schede. `load_ucf_embeddings()` avvia l’estrazione se l’archivio non esiste ancora.

Il manuale documenta `audiolab`, non tutte le API delle librerie esterne usate nelle lezioni 6 e 7.

## Come leggere una scheda

Ogni funzione ha una firma, una descrizione, i parametri, il risultato e gli esempi disponibili nel codice. Le intestazioni e la navigazione sono in italiano; le descrizioni tecniche restano nella lingua delle docstring, così non introduciamo una seconda versione che possa diventare incoerente.

Per cercare un nome usa la ricerca del sito oppure l’[indice alfabetico](indice-funzioni.html). La [versione Markdown completa](manuale-funzioni.md) resta disponibile per ricerca testuale e consultazione fuori dal sito.


# File, percorsi e ascolto {#01-file-ascolto}

Aprire una registrazione, controllarne i dati e ascoltarla.

## In questa sezione

- [`project_root`](#fn-project_root) — Return the root directory of the course workspace.
- [`load_audio`](#fn-load_audio) — Load an audio file and return the signal and its sampling rate.
- [`load_channels`](#fn-load_channels) — Load a file keeping the channels separate.
- [`file_info`](#fn-file_info) — Read the data sheet of a file without loading its samples.
- [`size_mb`](#fn-size_mb) — Size of an uncompressed audio file from its parameters.
- [`duration_seconds`](#fn-duration_seconds) — Duration in seconds of a signal already in memory.
- [`listen`](#fn-listen) — Build the audio player for a cell.
- [`safe_audio`](#fn-safe_audio) — Like `listen`, but attenuates the signal when its peak exceeds 1.
- [`compare_audio`](#fn-compare_audio) — Comparative listening: same gain for every version, measures printed.
- [`save_audio`](#fn-save_audio) — Write a signal to a WAV file.

## Modulo `paths`

| Nome | Valore |
|---|---|
| `al.PROJECT_ROOT` | `PROJECT_ROOT` |
| `al.LAB_DIR` | `PROJECT_ROOT / 'lab-2026'` |
| `al.MATERIALS_DIR` | `PROJECT_ROOT / 'lab-2026/materiali'` |
| `al.AUDIO_DIR` | `PROJECT_ROOT / 'audio-file'` |
| `al.DATASETS_DIR` | `PROJECT_ROOT / 'datasets'` |

### `project_root` {#fn-project_root}

```python
al.project_root() -> pathlib.Path
```

Return the root directory of the course workspace.

#### Risultato

- **pathlib.Path**: The `InfoMM-local` directory.

#### Esempio

```python
import audiolab as al
al.project_root().name
# 'InfoMM-local'
```


## Modulo `constants`

| Nome | Valore |
|---|---|
| `al.SAMPLE_RATE` | `44100` |
| `al.STANDARD_RATES` | `[8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000]` |
| `al.SPEED_OF_SOUND_AIR` | `343.0` |
| `al.P_REF` | `2e-05` |
| `al.I_REF` | `1e-12` |
| `al.NOTE_NAMES` | `['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']` |
| `al.TIMBRE_CLASSES` | `['flauto', 'clarinetto', 'archi', 'percussioni']` |
| `al.SYNTHETIC_CLASSES` | `['clacson', 'sirena', 'abbaiare', 'trapano']` |
| `al.URBAN_CLASSES` | `['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling', 'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']` |
| `al.URBAN_CLASSES_BY_ID` | `{0: 'air_conditioner', 1: 'car_horn', 2: 'children_playing', 3: 'dog_bark', 4: 'drilling', 5: 'engine_idling', 6: 'gun_shot', 7: 'jackhammer', 8: 'siren', 9: 'street_music'}` |
| `al.URBAN_CONFIG` | `{'sr': 22050, 'duration': 4.0, 'n_fft': 1024, 'hop_length': 512, 'n_mels': 64, 'n_mfcc': 13, 'htk': False, 'norm': 'slaney', 'seed': 42, 'train_per_class': 60, 'val_per_class': 10, 'test_per_class': 15}` |


## Modulo `io`

### `load_audio` {#fn-load_audio}

```python
al.load_audio(path, mono=True, sr=None, seconds=None)
```

Load an audio file and return the signal and its sampling rate.

Samples are returned as `float32`. With `mono=True` a multi-channel file
is reduced to mono by averaging the channels; with `mono=False` the
channels are kept in a matrix (mono files become a single column). With
`sr` the signal is resampled to that rate (handy to work at 22050 Hz in
lesson 2); with `seconds` only the beginning of the file is read.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Path of the audio file. |
| `mono` | bool | `True` | If True, reduce a multi-channel file to mono by averaging the channels; with False keep the channels in a matrix (mono files stay a column). |
| `sr` | int or None | `None` | If given, resample the signal to this rate in Hz. |
| `seconds` | float or None | `None` | If given, read only the first `seconds` seconds. |

#### Risultato

- **(numpy.ndarray, int)**: The signal and its sampling rate in Hz.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Flute_C4.wav", sr=22050)
print(sr, "Hz,", round(al.duration_seconds(signal, sr), 2), "s")
voice, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav", seconds=3)
```

### `load_channels` {#fn-load_channels}

```python
al.load_channels(path)
```

Load a file keeping the channels separate.

The signal has one column per channel; a mono file becomes a single column.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Path of the audio file. |

#### Risultato

- **(numpy.ndarray, int)**: The two-dimensional signal (samples x channels) and the rate in Hz.

#### Esempio

```python
signal, sr = al.load_channels(al.AUDIO_DIR / "Guitar_C4.wav")
print(signal.shape)   # (samples, 2)
```

### `file_info` {#fn-file_info}

```python
al.file_info(path)
```

Read the data sheet of a file without loading its samples.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Path of the audio file. |

#### Risultato

- **dict**: Dictionary with the keys `nome`, `durata_s`, `frequenza_hz`, `canali`, `bit` (None for non-PCM formats) and `formato`.

#### Esempio

```python
sheet = al.file_info(al.AUDIO_DIR / "Piano_C4.wav")
for key, value in sheet.items():
    print(f"{key:14s} {value}")
```

### `size_mb` {#fn-size_mb}

```python
al.size_mb(sr, bits, channels, seconds)
```

Size of an uncompressed audio file from its parameters.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sr` | int | Obbligatorio | Sampling rate in Hz. |
| `bits` | int | Obbligatorio | Bit depth per sample. |
| `channels` | int | Obbligatorio | Number of channels. |
| `seconds` | float | Obbligatorio | Duration in seconds. |

#### Risultato

- **float**: The size in megabytes (1 MB = 1024 squared bytes).

#### Esempio

```python
print(f"{al.size_mb(44100, 16, 2, 180):.0f} MB per 3 minuti di stereo")
```

### `duration_seconds` {#fn-duration_seconds}

```python
al.duration_seconds(signal, sr)
```

Duration in seconds of a signal already in memory.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | Its sampling rate in Hz. |

#### Risultato

- **float**: The duration in seconds.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
print(round(al.duration_seconds(signal, sr), 3), "s")
```

### `listen` {#fn-listen}

```python
al.listen(signal, sr)
```

Build the audio player for a cell.

Use it as the last expression of the cell, or inside `display(...)`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal to listen to. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |

#### Risultato

- **IPython.display.Audio**: An audio player to show in the cell.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Guitar_C4.wav")
al.listen(signal, sr)
```

### `safe_audio` {#fn-safe_audio}

```python
al.safe_audio(signal, sr=44100, normalize=True)
```

Like `listen`, but attenuates the signal when its peak exceeds 1.

With `normalize=False` the signal is played at its digital level, without
normalisation: useful for comparisons at equal loudness (it requires finite
samples between -1 and 1, otherwise it raises an error).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal to listen to. |
| `sr` | int | `44100` | The sampling rate in Hz. |
| `normalize` | bool | `True` | With False respect the digital level (no normalisation). |

#### Risultato

- **IPython.display.Audio**: The audio player.

#### Esempio

```python
total = al.sine(440, 0.5) + al.sine(660, 0.5)   # peak above 1
al.safe_audio(total)
```

### `compare_audio` {#fn-compare_audio}

```python
al.compare_audio(samples, sr=44100)
```

Comparative listening: same gain for every version, measures printed.

The gain is applied to all the versions (so level differences do not
mislead), the measures are printed and the players are shown one after the
other.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `samples` | list of (str, numpy.ndarray) pairs | Obbligatorio | The versions to compare. |
| `sr` | int | `44100` | Sampling rate in Hz. |

#### Risultato

- **None**: Prints the measures and shows the players in the cell.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Guitar_C4.wav")
al.compare_audio([("originale", signal), ("8 bit", al.quantize(signal, 8))], sr)
```

### `save_audio` {#fn-save_audio}

```python
al.save_audio(path, signal, sr=44100, subtype='PCM_16')
```

Write a signal to a WAV file.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Destination file (the folder must exist). |
| `signal` | numpy.ndarray | Obbligatorio | The signal, mono or multichannel. |
| `sr` | int | `44100` | Sampling rate. |
| `subtype` | str | `'PCM_16'` | Soundfile subtype: "PCM_16", "PCM_24", "FLOAT", ... |

#### Risultato

- **pathlib.Path**: The path written.

#### Esempio

```python
al.save_audio(al.OUTPUT_DIR / "esempio.wav", voce, sr)
```



# Misure e grafici {#02-misure-grafici}

Misurare livelli e frequenze; confrontare forme d’onda e curve.

## In questa sezione

- [`rms`](#fn-rms) — Root mean square of the signal (its "average loudness").
- [`to_db`](#fn-to_db) — Convert an amplitude (or a ratio of amplitudes) to decibels: 20 log10.
- [`to_dbfs`](#fn-to_dbfs) — RMS level of the signal relative to full scale.
- [`crest_factor`](#fn-crest_factor) — Difference between peak and RMS value, in decibels.
- [`zero_crossing_rate`](#fn-zero_crossing_rate) — How many zero crossings happen in one second.
- [`estimate_frequency`](#fn-estimate_frequency) — Frequency of a tone estimated from zero crossings (half their rate).
- [`snr`](#fn-snr) — Distance between the signal and the added noise (or the error), in dB.
- [`db_pressure`](#fn-db_pressure) — Sound pressure level of an RMS pressure: 20 log10(p / 20 uPa).
- [`db_intensity`](#fn-db_intensity) — Level of an intensity (or a power) relative to 1 pW/m2: 10 log10(I / I0).
- [`peak_rms`](#fn-peak_rms) — The two basic level measures: peak and RMS value.
- [`block_rms`](#fn-block_rms) — RMS value computed on non-overlapping blocks.
- [`plot_waveform`](#fn-plot_waveform) — Plot the waveform with Plotly.
- [`plot_waveforms`](#fn-plot_waveforms) — Plot several signals overlaid in the same figure.
- [`plot_channels`](#fn-plot_channels) — Plot the channels of a stereo file overlaid, on a short portion.
- [`plot_signal_rows`](#fn-plot_signal_rows) — Plot one or more signals, each on a row.
- [`plot_curves`](#fn-plot_curves) — Plot one or more curves (name, x, y), overlaid or in a grid.
- [`plot_similarity`](#fn-plot_similarity) — Plot a 2D similarity matrix as an annotated heatmap.

## Modulo `measures`

### `rms` {#fn-rms}

```python
al.rms(signal)
```

Root mean square of the signal (its "average loudness").

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |

#### Risultato

- **float**: The root mean square value.

#### Esempio

```python
tone = al.sine(440, 0.5)
print(f"RMS {al.rms(tone):.3f}")
```

### `to_db` {#fn-to_db}

```python
al.to_db(amplitude, floor=1e-12)
```

Convert an amplitude (or a ratio of amplitudes) to decibels: 20 log10.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `amplitude` | float or numpy.ndarray | Obbligatorio | The amplitude (or amplitudes). |
| `floor` | float | `1e-12` | Lower bound applied before the logarithm, to avoid `log10(0)`. |

#### Risultato

- **float or numpy.ndarray**: The value in decibels (same shape as the input).

#### Esempio

```python
print(round(float(al.to_db(10)), 1), "dB")     # +20
print(round(float(al.to_db(0.1)), 1), "dB")    # -20
```

### `to_dbfs` {#fn-to_dbfs}

```python
al.to_dbfs(signal)
```

RMS level of the signal relative to full scale.

Full scale (0 dBFS) corresponds to a square wave that uses the whole
available range.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |

#### Risultato

- **float**: The level in dBFS (normally negative; below full scale).

#### Esempio

```python
tone = al.sine(440, 0.5)
print(f"{al.to_dbfs(tone):.1f} dBFS")
```

### `crest_factor` {#fn-crest_factor}

```python
al.crest_factor(signal)
```

Difference between peak and RMS value, in decibels.

Tells how impulsive the sound is (high for sharp hits, low for continuous
sounds).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |

#### Risultato

- **float**: The crest factor in decibels.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
print(f"cresta {al.crest_factor(signal):.1f} dB (una nota sostenuta: circa 18)")
```

### `zero_crossing_rate` {#fn-zero_crossing_rate}

```python
al.zero_crossing_rate(signal, sr)
```

How many zero crossings happen in one second.

For a pure tone it is about twice the frequency.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |

#### Risultato

- **float**: The number of crossings per second.

#### Esempio

```python
tone = al.sine(440, 0.5)
print(f"{al.zero_crossing_rate(tone, al.SAMPLE_RATE):.0f} attraversamenti al secondo")
```

### `estimate_frequency` {#fn-estimate_frequency}

```python
al.estimate_frequency(signal, sr)
```

Frequency of a tone estimated from zero crossings (half their rate).

The estimate is approximated: it counts whole oscillations and does not
know the phase at the beginning and at the end.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (one tone at a time). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |

#### Risultato

- **float**: The estimated frequency in Hz.

#### Esempio

```python
tone = al.sine(1000, 1.0)
print(f"{al.estimate_frequency(tone, al.SAMPLE_RATE):.0f} Hz")
```

### `snr` {#fn-snr}

```python
al.snr(original, reconstructed)
```

Distance between the signal and the added noise (or the error), in dB.

Tells how far the noise sits below the signal.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `original` | numpy.ndarray | Obbligatorio | The reference signal. |
| `reconstructed` | numpy.ndarray | Obbligatorio | The version compared, of the same length. |

#### Risultato

- **float**: The signal-to-noise ratio in decibels.

#### Esempio

```python
tone = al.sine(440, 0.5)
rough = al.quantize(tone, 6)
print(f"SNR {al.snr(tone, rough):.1f} dB")
```

### `db_pressure` {#fn-db_pressure}

```python
al.db_pressure(p_rms, p_ref=2e-05)
```

Sound pressure level of an RMS pressure: 20 log10(p / 20 uPa).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `p_rms` | float or numpy.ndarray | Obbligatorio | RMS pressure, in pascal. |
| `p_ref` | float | `2e-05` | The reference pressure. |

#### Risultato

- **float or numpy.ndarray**: The level in dB SPL.

#### Esempio

```python
p = 0.2   # RMS pascal
print(f"{float(al.db_pressure(p)):.1f} dB SPL")
```

### `db_intensity` {#fn-db_intensity}

```python
al.db_intensity(intensity, i_ref=1e-12)
```

Level of an intensity (or a power) relative to 1 pW/m2: 10 log10(I / I0).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `intensity` | float or numpy.ndarray | Obbligatorio | The intensity, in W/m2. |
| `i_ref` | float | `1e-12` | The reference intensity. |

#### Risultato

- **float or numpy.ndarray**: The level in decibels.

#### Esempio

```python
i = 1e-6   # watt per square metre
print(f"{float(al.db_intensity(i)):.1f} dB")
```

### `peak_rms` {#fn-peak_rms}

```python
al.peak_rms(signal)
```

The two basic level measures: peak and RMS value.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |

#### Risultato

- **(float, float)**: The pair (peak, RMS).

#### Esempio

```python
peak, level = al.peak_rms(al.sine(440, 0.5))
print(peak, level)
```

### `block_rms` {#fn-block_rms}

```python
al.block_rms(signal, block)
```

RMS value computed on non-overlapping blocks.

Used to follow the level envelope with a declared resolution: for example
10 ms (10 periods of a 1 kHz tone).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `block` | int | Obbligatorio | Block length, in samples (for example `round(0.01 * sr)`). |

#### Risultato

- **numpy.ndarray**: One RMS value per block.

#### Esempio

```python
block = round(0.01 * sr)
envelope = al.block_rms(probe, block)
```


## Modulo `plotting`

### `plot_waveform` {#fn-plot_waveform}

```python
al.plot_waveform(signal, sr, title="Forma d'onda", seconds=None, name='segnale', *, show: bool = True)
```

Plot the waveform with Plotly.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal to plot. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `title` | str | `"Forma d'onda"` | Title of the figure. |
| `seconds` | float or None | `None` | If given, show only the first `seconds` seconds. |
| `name` | str | `'segnale'` | Label of the trace in the legend. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
tone = al.sine(440, 0.05)
al.plot_waveform(tone, al.SAMPLE_RATE, "Tono a 440 Hz", seconds=0.02)
```

### `plot_waveforms` {#fn-plot_waveforms}

```python
al.plot_waveforms(signals, sr, labels=None, title='Confronto', *, show: bool = True)
```

Plot several signals overlaid in the same figure.

Useful to compare channels, versions of the same sound or signals with
different characteristics.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signals` | list of numpy.ndarray | Obbligatorio | The signals to compare. |
| `sr` | int | Obbligatorio | The shared sampling rate. |
| `labels` | list of str or None | `None` | Trace names; when absent it uses "segnale 1", "segnale 2", ... |
| `title` | str | `'Confronto'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_waveforms([al.sine(220, 0.02, amplitude=0.9),
                   al.sine(220, 0.02, amplitude=0.09)],
                  al.SAMPLE_RATE, ["0,9", "0,09"],
                  "Stessa frequenza, ampiezza diversa")
```

### `plot_channels` {#fn-plot_channels}

```python
al.plot_channels(signal, sr, title='Canali del file', seconds=0.05, *, show: bool = True)
```

Plot the channels of a stereo file overlaid, on a short portion.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The two-column signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `title` | str | `'Canali del file'` | Title of the figure. |
| `seconds` | float | `0.05` | Duration of the portion shown, in seconds. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
signal, sr = al.load_channels(al.AUDIO_DIR / "Guitar_C4.wav")
al.plot_channels(signal, sr)
```

### `plot_signal_rows` {#fn-plot_signal_rows}

```python
al.plot_signal_rows(rows, sr, seconds=None, start=None, title='I segnali, uno per riga', row_height=150, *, show: bool = True)
```

Plot one or more signals, each on a row.

Every row can contain a single trace or several overlaid traces (with a
legend). It accepts a single signal, a row (name, signal) or (name, time,
signal), or a list of rows; a row with several traces is written
(name, [traces]).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `rows` | ndarray or row or list of rows | Obbligatorio | The signals to plot; a row is (name, signal), (name, time, signal) or (name, [traces]) with traces of the same shape, without the row name. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `seconds` | float or None | `None` | If given, show only a portion of `seconds` seconds. |
| `start` | float or None | `None` | Initial instant of the portion shown, in seconds. |
| `title` | str | `'I segnali, uno per riga'` | Title of the figure. |
| `row_height` | int | `150` | Height in pixels of each row. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_signal_rows([("originale", voice), ("elaborata", voice_eq)], sr, seconds=3)
al.plot_signal_rows([("nota", note),
                     ("livelli", [("inviluppo", env), ("RMS", times, rms)])], sr)
```

### `plot_curves` {#fn-plot_curves}

```python
al.plot_curves(series, x_title=None, y_title=None, x_scale=None, y_scale=None, x_range=None, y_range=None, hlines=None, vlines=None, mode='lines', columns=None, styles=None, title='Curve a confronto', height=None, *, show: bool = True)
```

Plot one or more curves (name, x, y), overlaid or in a grid.

For frequency responses, filter curves and comparisons of measures. It
accepts a single triple or a list of triples. With `columns` each curve
gets its own panel; with `mode="bars"` the series become histograms
(line spectra).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `series` | (str, ndarray, ndarray) or list of triples | Obbligatorio | The curves: name, abscissas and ordinates. |
| `x_title` | str or None | `None` | Axis titles. |
| `y_title` | str or None | `None` | Axis titles. |
| `x_scale` | str or None | `None` | "log" for a logarithmic axis. |
| `y_scale` | str or None | `None` | "log" for a logarithmic axis. |
| `x_range` | list or None | `None` | Axis limits (for a log axis, the real values). |
| `y_range` | list or None | `None` | Axis limits (for a log axis, the real values). |
| `hlines` | list of float or None | `None` | Dashed horizontal lines. |
| `vlines` | list or None | `None` | Vertical lines: values, or pairs (value, label). |
| `mode` | str | `'lines'` | "lines", "markers", "lines+markers" or "bars". |
| `columns` | int or None | `None` | Number of columns of the grid; with None the curves are overlaid. |
| `styles` | list of dict or None | `None` | Style for each curve: items of go.Scatter, or of go.Bar with mode="bars". |
| `title` | str | `'Curve a confronto'` | Title of the figure. |
| `height` | int or None | `None` | Height in pixels; when absent, 380 (or 320 per row in a grid). |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
from scipy import signal
sos = signal.butter(4, 800, "lowpass", fs=al.SAMPLE_RATE, output="sos")
f, gain = al.sos_response(sos)
al.plot_curves([("passa-basso 800 Hz", f[1:], gain[1:])],
               x_title="Frequenza [Hz]", y_title="Guadagno [dB]",
               x_scale="log", x_range=[50, 20000], hlines=[-3])
```

### `plot_similarity` {#fn-plot_similarity}

```python
al.plot_similarity(sim, row_labels=None, col_labels=None, title='Matrice di similarità coseno', x_title='Descrizione testuale candidata', y_title='File audio', decimals=3, height=360, *, show: bool = True)
```

Plot a 2D similarity matrix as an annotated heatmap.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sim` | numpy.ndarray | Obbligatorio | 2D similarity matrix of shape `(n_rows, n_cols)`. |
| `row_labels` | sequence of (str or pathlib.Path) or None | `None` | Labels for the rows (e.g. audio file paths or names). |
| `col_labels` | sequence of str or None | `None` | Labels for the columns (e.g. candidate text phrases). |
| `title` | str | `'Matrice di similarità coseno'` | Title of the figure. |
| `x_title` | str | `'Descrizione testuale candidata'` | Axis titles. |
| `y_title` | str | `'File audio'` | Axis titles. |
| `decimals` | int | `3` | Number of decimal digits shown inside each cell. |
| `height` | int | `360` | Height of the figure in pixels. |
| `show` | bool | `True` | Display the figure in the notebook and return None. With False, return the Plotly figure without displaying it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with `show=True` the figure is displayed in the notebook and `None` is returned.

#### Esempio

```python
al.plot_similarity(sim_live, files_clap, frasi_clap)
```



# Segnali sintetici e onde {#03-segnali-onde}

Creare toni, rumori e inviluppi; esplorare la fisica del suono.

## In questa sezione

- [`time_axis`](#fn-time_axis) — Time axis in seconds for a synthetic signal of a given duration.
- [`sine`](#fn-sine) — Generate a pure tone at a given frequency.
- [`sum_tones`](#fn-sum_tones) — Sum several pure tones, all with the same amplitude.
- [`chirp`](#fn-chirp) — Linearly swept tone: a chirp from one frequency to another.
- [`envelope`](#fn-envelope) — Follow the level of the signal over time, averaging over a short window.
- [`quantize`](#fn-quantize) — Reduce the amplitude resolution to a given number of bits, on [-1, 1].
- [`downsample`](#fn-downsample) — Take one sample every `factor`, without filtering.
- [`resample`](#fn-resample) — Change the sampling rate, filtering before reducing (anti-aliasing).
- [`nyquist_rate`](#fn-nyquist_rate) — Minimum sampling rate required by the Nyquist-Shannon theorem.
- [`standard_rate_for`](#fn-standard_rate_for) — First standard rate of the course that satisfies the sampling theorem.
- [`white_noise`](#fn-white_noise) — A white noise of `n` samples: independent Gaussian samples, flat spectrum.
- [`pink_noise`](#fn-pink_noise) — A pink noise of `n` samples: power falling as 1/f (-3 dB per octave).
- [`sum_harmonics`](#fn-sum_harmonics) — Sum of the harmonics of a fundamental, with amplitude 1/n and peak normalisation.
- [`decaying_tone`](#fn-decaying_tone) — Synthetic note with a linear attack and an exponential decay of time constant `tau`.
- [`fade_edges`](#fn-fade_edges) — Apply short ramps at the beginning and at the end, to avoid edge clicks.
- [`tone_with_envelope`](#fn-tone_with_envelope) — Synthetic note with an attack and an exponential decay.
- [`add_silence`](#fn-add_silence) — Append a silence tail: makes reverbs and delays ring to the end on export.
- [`midi_to_frequency`](#fn-midi_to_frequency) — Frequency in Hz of a MIDI note (note 69 is middle A, 440 Hz).
- [`synthetic_timbre`](#fn-synthetic_timbre) — A synthetic sound in one of the four timbre families of the chapter.
- [`synthetic_chord`](#fn-synthetic_chord) — A synthetic chord: the sum of some harmonics of each note, with a random
- [`synthetic_event`](#fn-synthetic_event) — A synthetic sound event from one of the four toy classes used in the
- [`longitudinal_wave`](#fn-longitudinal_wave) — A longitudinal wave at one instant.
- [`space_time_demo`](#fn-space_time_demo) — Snapshot in space and measurement at one point of the same tone.
- [`sinusoid_demo`](#fn-sinusoid_demo) — A sinusoid to plot, to isolate the effect of amplitude, frequency and phase.
- [`same_amplitude_demo`](#fn-same_amplitude_demo) — Sinusoids at equal amplitude for different frequencies, one below the other.
- [`phase_interference`](#fn-phase_interference) — Two copies of the same tone summed with a phase difference.

## Modulo `synth`

### `time_axis` {#fn-time_axis}

```python
al.time_axis(duration, sr=44100)
```

Time axis in seconds for a synthetic signal of a given duration.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `duration` | float | Obbligatorio | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The sample instants, from 0 to just below `duration`.

#### Esempio

```python
t = al.time_axis(0.02)
print(len(t), "istanti, da", t[0], "a", round(t[-1], 4))
```

### `sine` {#fn-sine}

```python
al.sine(frequency, duration, sr=44100, amplitude=0.5)
```

Generate a pure tone at a given frequency.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `frequency` | float | Obbligatorio | Frequency of the tone in Hz. |
| `duration` | float | Obbligatorio | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate of the generated signal. |
| `amplitude` | float | `0.5` | Peak amplitude (0-1). |

#### Risultato

- **numpy.ndarray**: The tone as `float32`.

#### Esempio

```python
tone = al.sine(440, 0.5)
print(len(tone), "campioni")
```

### `sum_tones` {#fn-sum_tones}

```python
al.sum_tones(frequencies, duration, sr=44100, amplitude=0.5)
```

Sum several pure tones, all with the same amplitude.

The overall amplitude is divided by the number of tones, so the sum does
not saturate.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `frequencies` | list of float | Obbligatorio | The tone frequencies, in Hz. |
| `duration` | float | Obbligatorio | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |
| `amplitude` | float | `0.5` | Overall amplitude (shared between the tones). |

#### Risultato

- **numpy.ndarray**: The sum of the tones as `float32`.

#### Esempio

```python
beat = al.sum_tones([440, 443], 1.0)
al.listen(beat, al.SAMPLE_RATE)
```

### `chirp` {#fn-chirp}

```python
al.chirp(f0=200.0, f1=2000.0, duration=1.0, sr=44100, amplitude=0.5)
```

Linearly swept tone: a chirp from one frequency to another.

The phase is quadratic, `x(t) = cos(2*pi*(f0*t + k*t**2/2))` with
`k = (f1 - f0) / duration`; the instantaneous frequency
`f(t) = f0 + k*t` moves from `f0` to `f1` in `duration` seconds.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f0` | float | `200.0` | Starting frequency, in Hz. |
| `f1` | float | `2000.0` | Ending frequency, in Hz. |
| `duration` | float | `1.0` | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate of the generated signal. |
| `amplitude` | float | `0.5` | Peak amplitude (0-1). |

#### Risultato

- **numpy.ndarray**: The chirp as `float32`.

#### Esempio

```python
sweep = al.chirp(300, 2400, 1.0, sr=16000)
al.listen(sweep, 16000)
```

#### Note

`k` is expressed in Hz/s. The signal behaves like a sine whose
frequency grows (or shrinks) linearly: in a spectrogram it appears as a
diagonal line with slope `k`.

### `envelope` {#fn-envelope}

```python
al.envelope(signal, sr, window=0.02)
```

Follow the level of the signal over time, averaging over a short window.

Useful to see beats and the energy trend.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `window` | float | `0.02` | Length of the averaging window, in seconds. |

#### Risultato

- **numpy.ndarray**: The envelope (root of the moving average of the square).

#### Esempio

```python
beat = al.sum_tones([440, 443], 1.5)
env = al.envelope(beat, al.SAMPLE_RATE, 0.05)
al.plot_waveform(env, al.SAMPLE_RATE, "Inviluppo del battimento")
```

### `quantize` {#fn-quantize}

```python
al.quantize(signal, bits)
```

Reduce the amplitude resolution to a given number of bits, on [-1, 1].

It is the quantisation noise, for those who want to hear it.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (values in [-1, 1]). |
| `bits` | int | Obbligatorio | Number of bits of the quantisation. |

#### Risultato

- **numpy.ndarray**: The quantised signal, `float32`.

#### Esempio

```python
rough = al.quantize(al.sine(440, 0.5), 4)
al.listen(rough, al.SAMPLE_RATE)
```

### `downsample` {#fn-downsample}

```python
al.downsample(signal, factor)
```

Take one sample every `factor`, without filtering.

Shows what happens when the number of samples is reduced without
anti-aliasing.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `factor` | int | Obbligatorio | Decimation step (1 = no reduction). |

#### Risultato

- **numpy.ndarray**: The shortened signal, without filtering.

#### Esempio

```python
reduced = al.downsample(al.sine(440, 0.1), 4)
print(len(reduced), "campioni")
```

### `resample` {#fn-resample}

```python
al.resample(signal, orig_sr, target_sr)
```

Change the sampling rate, filtering before reducing (anti-aliasing).

The comparison with `downsample` shows the difference between resampling
and throwing samples away.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `orig_sr` | int | Obbligatorio | Its sampling rate. |
| `target_sr` | int | Obbligatorio | The desired rate. |

#### Risultato

- **numpy.ndarray**: The resampled signal, `float32`.

#### Esempio

```python
down = al.resample(al.sine(440, 0.5), al.SAMPLE_RATE, 8000)
print(len(down), "campioni a 8 kHz")
```

### `nyquist_rate` {#fn-nyquist_rate}

```python
al.nyquist_rate(max_frequency)
```

Minimum sampling rate required by the Nyquist-Shannon theorem.

It is twice the maximum frequency.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `max_frequency` | float | Obbligatorio | The maximum frequency to represent, in Hz. |

#### Risultato

- **float**: The minimum rate in Hz.

#### Esempio

```python
print(al.nyquist_rate(4000), "Hz per un suono fino a 4 kHz")
```

### `standard_rate_for` {#fn-standard_rate_for}

```python
al.standard_rate_for(max_frequency)
```

First standard rate of the course that satisfies the sampling theorem.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `max_frequency` | float | Obbligatorio | The maximum frequency to represent, in Hz. |

#### Risultato

- **int or None**: The suitable standard rate (8, 11.025, 16, 22.05, 32, 44.1, 48, 96 kHz) or None if none is enough.

#### Esempio

```python
print(al.standard_rate_for(5000), "Hz")   # 11025
```

### `white_noise` {#fn-white_noise}

```python
al.white_noise(n, seed=None)
```

A white noise of `n` samples: independent Gaussian samples, flat spectrum.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n` | int | Obbligatorio | Number of samples. |
| `seed` | int or None | `None` | Generator seed for reproducible results. |

#### Risultato

- **numpy.ndarray**: The noise (Gaussian values with standard deviation 1).

#### Esempio

```python
x = al.white_noise(22050, seed=42)
al.listen(0.1 * x, 22050)
```

### `pink_noise` {#fn-pink_noise}

```python
al.pink_noise(n, seed=None)
```

A pink noise of `n` samples: power falling as 1/f (-3 dB per octave).

Built by spectral synthesis: the frequency components are generated with an
amplitude scaled as 1/sqrt(f) and the signal is brought back to time with
the inverse transform.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n` | int | Obbligatorio | Number of samples. |
| `seed` | int or None | `None` | Generator seed for reproducible results. |

#### Risultato

- **numpy.ndarray**: The pink noise.

#### Esempio

```python
x = al.pink_noise(22050, seed=42)
al.listen(0.1 * x, 22050)
```

### `sum_harmonics` {#fn-sum_harmonics}

```python
al.sum_harmonics(harmonics, f0=220.0, duration=1.0, sr=44100)
```

Sum of the harmonics of a fundamental, with amplitude 1/n and peak normalisation.

With only the odd harmonics the spectrum is sparser and the sound resembles
a stopped-pipe instrument (clarinet); with all the harmonics it is fuller.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `harmonics` | list of int | Obbligatorio | The order numbers of the harmonics to sum (1 = fundamental). |
| `f0` | float | `220.0` | The frequency of the fundamental, in Hz. |
| `duration` | float | `1.0` | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The signal, normalised to a peak of 1.

#### Esempio

```python
odd = al.sum_harmonics([1, 3, 5, 7])
al.listen(odd, al.SAMPLE_RATE)
```

### `decaying_tone` {#fn-decaying_tone}

```python
al.decaying_tone(f0=261.63, tau=0.15, attack=0.02, duration=2.0, sr=44100)
```

Synthetic note with a linear attack and an exponential decay of time constant `tau`.

After `tau` the tail is about one third; to fall by 20 dB it takes about
2.303 tau seconds. Useful to verify decay measurements on the RMS.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f0` | float | `261.63` | Frequency of the note, in Hz. |
| `tau` | float | `0.15` | Time constant of the decay, in seconds. |
| `attack` | float | `0.02` | Duration of the linear attack, in seconds. |
| `duration` | float | `2.0` | Total duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The times and the signal of the note.

#### Esempio

```python
t, y = al.decaying_tone()
al.plot_waveform(y, al.SAMPLE_RATE, "Nota con decadimento", seconds=0.5)
```

### `fade_edges` {#fn-fade_edges}

```python
al.fade_edges(signal, sr, ms=10)
```

Apply short ramps at the beginning and at the end, to avoid edge clicks.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `ms` | float | `10` | Duration of the ramps, in milliseconds. |

#### Risultato

- **numpy.ndarray**: The signal with the ramps applied.

#### Esempio

```python
soft = al.fade_edges(al.sine(440, 0.5), al.SAMPLE_RATE)
```

### `tone_with_envelope` {#fn-tone_with_envelope}

```python
al.tone_with_envelope(f=261.63, duration=1.6, attack=0.02, release=0.8, sr=44100)
```

Synthetic note with an attack and an exponential decay.

A sound more realistic than a pure tone, useful to study the energy in
time.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f` | float | `261.63` | Frequency of the note, in Hz (261.63 = middle C). |
| `duration` | float | `1.6` | Duration in seconds. |
| `attack` | float | `0.02` | Duration of the attack, in seconds. |
| `release` | float | `0.8` | Decay time, in seconds. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray, numpy.ndarray)**: The times, the note and its envelope.

#### Esempio

```python
t, note, env = al.tone_with_envelope()
al.plot_waveform(note, al.SAMPLE_RATE, "Nota con inviluppo", seconds=0.4)
```

### `add_silence` {#fn-add_silence}

```python
al.add_silence(signal, seconds, sr=44100)
```

Append a silence tail: makes reverbs and delays ring to the end on export.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `seconds` | float | Obbligatorio | Duration of the tail, in seconds. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The lengthened signal.

#### Esempio

```python
longer = al.add_silence(al.sine(440, 0.2), 0.5)
print(len(longer))
```

### `midi_to_frequency` {#fn-midi_to_frequency}

```python
al.midi_to_frequency(m)
```

Frequency in Hz of a MIDI note (note 69 is middle A, 440 Hz).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `m` | int | Obbligatorio | The MIDI note number. |

#### Risultato

- **float**: The frequency in Hz.

#### Esempio

```python
print(al.midi_to_frequency(69))   # 440.0
```

### `synthetic_timbre` {#fn-synthetic_timbre}

```python
al.synthetic_timbre(kind, midi_note=None, duration=0.8, sr=44100, seed=None, noise=0.02)
```

A synthetic sound in one of the four timbre families of the chapter.

All the families are built on the same note (when specified), to isolate the
effect of the harmonic content: flauto (pure sine), clarinetto (odd
harmonics only), archi (all the harmonics), percussioni (noise with a fast
decaying envelope). The level is normalised by energy.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `kind` | str | Obbligatorio | "flauto", "clarinetto", "archi" or "percussioni". |
| `midi_note` | int or None | `None` | The note (MIDI number); when absent a random one is chosen. |
| `duration` | float | `0.8` | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |
| `seed` | int, numpy.random.Generator or None | `None` | Generator seed, for reproducible results; an existing generator can be passed too (successive calls produce different variants). |
| `noise` | float | `0.02` | Standard deviation of the background noise added. |

#### Risultato

- **numpy.ndarray**: The synthetic signal (`float32`).

#### Esempio

```python
y = al.synthetic_timbre("flauto", midi_note=64, seed=0)
```

### `synthetic_chord` {#fn-synthetic_chord}

```python
al.synthetic_chord(midi_notes, duration=1.2, sr=44100, seed=None)
```

A synthetic chord: the sum of some harmonics of each note, with a random
phase for each partial (so the timbre does not sound too "clean").

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `midi_notes` | list of int | Obbligatorio | The notes of the chord (MIDI numbers), for example [60, 64, 67] for a C major. |
| `duration` | float | `1.2` | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |
| `seed` | int, numpy.random.Generator or None | `None` | Generator seed, for reproducible results. |

#### Risultato

- **numpy.ndarray**: The signal of the chord (`float32`).

#### Esempio

```python
c_major = al.synthetic_chord([60, 64, 67], seed=2)
```

### `synthetic_event` {#fn-synthetic_event}

```python
al.synthetic_event(kind, duration=1.0, sr=44100, seed=None)
```

A synthetic sound event from one of the four toy classes used in the
metric demos: clacson, sirena, abbaiare, trapano.

Every call produces a slightly different variant (like different real
recordings of the same category); the level is normalised by energy, not by
peak, so the average loudness does not become a class clue.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `kind` | str | Obbligatorio | "clacson", "sirena", "abbaiare" or "trapano". |
| `duration` | float | `1.0` | Duration in seconds. |
| `sr` | int | `44100` | Sampling rate. |
| `seed` | int, numpy.random.Generator or None | `None` | Generator seed, for reproducible results. |

#### Risultato

- **numpy.ndarray**: The signal of the event (`float32`).

#### Esempio

```python
y = al.synthetic_event("sirena", seed=7)
```


## Modulo `waves`

### `longitudinal_wave` {#fn-longitudinal_wave}

```python
al.longitudinal_wave(frame=0.0, wavelength=1.8, displacement=0.075)
```

A longitudinal wave at one instant.

Particles as coloured dots (red = compression, blue = rarefaction) and the
overpressure below.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `frame` | float | `0.0` | The instant, in fractions of a period. |
| `wavelength` | float | `1.8` | Wavelength, in metres. |
| `displacement` | float | `0.075` | Maximum displacement of the particles. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure; show it with display(fig) or leave it as the last expression of the cell.

#### Esempio

```python
al.longitudinal_wave(frame=0.25)
```

### `space_time_demo` {#fn-space_time_demo}

```python
al.space_time_demo(freq=200.0, temperature=20.0)
```

Snapshot in space and measurement at one point of the same tone.

Shows how period and wavelength are linked by the speed of sound
(c = lambda f).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `freq` | float | `200.0` | Frequency of the tone in Hz. |
| `temperature` | float | `20.0` | Air temperature in degrees: c = 331.3 + 0.606 T m/s. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure; show it with display(fig) or leave it as the last expression of the cell.

#### Esempio

```python
al.space_time_demo(freq=200)
```

### `sinusoid_demo` {#fn-sinusoid_demo}

```python
al.sinusoid_demo(A=1.0, f=5.0, phi=0.0)
```

A sinusoid to plot, to isolate the effect of amplitude, frequency and phase.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `A` | float | `1.0` | Amplitude. |
| `f` | float | `5.0` | Frequency, in cycles per second of the figure. |
| `phi` | float | `0.0` | Phase, in radians. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure; show it with display(fig) or leave it as the last expression of the cell.

#### Esempio

```python
al.sinusoid_demo(A=2, f=5, phi=0)
```

### `same_amplitude_demo` {#fn-same_amplitude_demo}

```python
al.same_amplitude_demo(freqs=(220, 440, 880), amp=0.15, duration=0.02)
```

Sinusoids at equal amplitude for different frequencies, one below the other.

Shows that at equal amplitude only the period changes.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `freqs` | tuple of float | `(220, 440, 880)` | The frequencies to show. |
| `amp` | float | `0.15` | Common amplitude. |
| `duration` | float | `0.02` | Duration shown, in seconds. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure; show it with display(fig) or leave it as the last expression of the cell.

#### Esempio

```python
al.same_amplitude_demo()
```

### `phase_interference` {#fn-phase_interference}

```python
al.phase_interference(delta_phi=0.0)
```

Two copies of the same tone summed with a phase difference.

Shows the components and the sum, with the theoretical peak
2 |cos(delta_phi / 2)|.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `delta_phi` | float | `0.0` | Phase difference between the two copies, in radians (pi = antiphase). |

#### Risultato

- **plotly.graph_objects.Figure**: The figure; show it with display(fig) or leave it as the last expression of the cell.

#### Esempio

```python
al.phase_interference(np.pi)
```



# Spettro e spettrogrammi {#04-spettro-stft}

Analizzare le frequenze e la loro evoluzione nel tempo.

## In questa sezione

- [`amplitude_spectrum`](#fn-amplitude_spectrum) — One-sided spectrum in linear amplitude.
- [`db_spectrum`](#fn-db_spectrum) — Spectrum in decibels: 20 log10 of the amplitude, with an initial offset in seconds.
- [`plot_spectrum`](#fn-plot_spectrum) — Spectrum in linear amplitude, decibels, or both.
- [`plot_spectra`](#fn-plot_spectra) — Spectra of one or more signals, overlaid or in a grid.
- [`plot_spectrograms`](#fn-plot_spectrograms) — Grid of spectrograms with the same colour scale.
- [`plot_spectrogram`](#fn-plot_spectrogram) — Plotly-style spectrogram: time-frequency map with colours in decibels.
- [`spectrogram_levels`](#fn-spectrogram_levels) — Time-frequency map in dB of an already computed STFT, with fixed reference and scale.
- [`fundamental_frequency`](#fn-fundamental_frequency) — Frequency of the highest spectral peak in a band around the expected value.
- [`harmonic_levels`](#fn-harmonic_levels) — Amplitude of the first harmonics in decibels, relative to the fundamental.
- [`spectrum_slope`](#fn-spectrum_slope) — Slope of the spectrum in dB per octave, in the given band.

## Modulo `spectrum`

### `amplitude_spectrum` {#fn-amplitude_spectrum}

```python
al.amplitude_spectrum(signal, sr, n_fft=None, window='hann')
```

One-sided spectrum in linear amplitude.

Peak values corrected by the window gain, useful for quantitative
comparisons (peaks, harmonic profiles).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The mono signal (at least four samples). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_fft` | int or None | `None` | FFT length; when absent it uses the signal length. |
| `window` | str | `'hann'` | Window name (from scipy.signal names). |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The frequencies in Hz and the peak amplitudes. Raises ValueError if the signal is too short or n_fft truncates the samples.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
f, amplitude = al.amplitude_spectrum(signal, sr)
print(f"picco a {f[amplitude.argmax()]:.1f} Hz")
```

### `db_spectrum` {#fn-db_spectrum}

```python
al.db_spectrum(signal, sr, n=8192, start=0.0)
```

Spectrum in decibels: 20 log10 of the amplitude, with an initial offset in seconds.

Meant to look at the dynamics: peaks, weak harmonics, noise floor.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n` | int | `8192` | Number of samples analysed. |
| `start` | float | `0.0` | Initial instant of the analysis, in seconds. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The frequencies and the levels in dB.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
f, spectrum = al.db_spectrum(signal, sr)
print(f"massimo {spectrum.max():.1f} dB")
```

### `plot_spectrum` {#fn-plot_spectrum}

```python
al.plot_spectrum(signal, sr, n_fft=None, window='hann', title='Spettro', up_to=None, scale='linear', *, show: bool = True)
```

Spectrum in linear amplitude, decibels, or both.

The two readings serve different purposes: the linear one compares the
amplitudes, the logarithmic one shows the dynamics.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_fft` | int or None | `None` | FFT length. |
| `window` | str | `'hann'` | Window name. |
| `title` | str | `'Spettro'` | Title of the figure. |
| `up_to` | float or None | `None` | If given, limit the frequency axis to `up_to` Hz. |
| `scale` | {"linear", "db", "both"} | `'linear'` | `"linear"` (or `"lineare"`) plots only linear amplitude, `"db"` plots only the level in decibels, and `"both"` (or `"entrambi"`) plots both panels. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "Piano_C4.wav")
al.plot_spectrum(signal, sr, up_to=5000)
al.plot_spectrum(signal, sr, up_to=5000, scale="db")
al.plot_spectrum(signal, sr, up_to=5000, scale="both")
```

### `plot_spectra` {#fn-plot_spectra}

```python
al.plot_spectra(versions, sr, up_to=None, scale='db', columns=None, vlines=None, y_range=None, title='Spettri a confronto', *, show: bool = True)
```

Spectra of one or more signals, overlaid or in a grid.

The conventions are those of `db_spectrum()`; with `scale="linear"` the
peak amplitude of `amplitude_spectrum()` is used. With no `columns` the
spectra are overlaid in the same figure; with a number of columns they
become one panel per signal. It accepts a single signal, a pair or a list
of pairs.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `versions` | ndarray or (str, ndarray) or list of pairs | Obbligatorio | The signal or signals to analyse, with their names. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `up_to` | float or None | `None` | If given, limit the frequency axis to `up_to` Hz. |
| `scale` | str | `'db'` | "db" for the level in decibels, "linear" for the peak amplitude. |
| `columns` | int or None | `None` | Number of columns of the grid; with None the spectra are overlaid. |
| `vlines` | list or None | `None` | Vertical reference lines, in Hz; an item can be (Hz, label). |
| `y_range` | list or None | `None` | Limits of the vertical axis, for example [-70, 5]. |
| `title` | str | `'Spettri a confronto'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_spectra([("originale", voice), ("filtrata", voice_hp)], sr, up_to=8000)
al.plot_spectra(versions, sr, columns=3, vlines=[(261.63, "do4")])
```

### `plot_spectrograms` {#fn-plot_spectrograms}

```python
al.plot_spectrograms(versions, sr, nperseg=1024, overlap=768, nfft=None, up_to=5000, floor=-70, columns=2, mel=False, n_mels=80, windows=None, stride=None, title='Spettrogrammi a scala comune', *, show: bool = True)
```

Grid of spectrograms with the same colour scale.

Useful to compare several versions of the same signal without each one
being normalised on its own. It accepts a pair (name, signal) or a list of
pairs. With `mel=True` the maps are Mel spectrograms (nperseg is the FFT
length and the hop is nperseg - overlap); every item of `windows` can fix
(nperseg, overlap) of its own panel. `stride` lightens the figure by
showing one frequency every `stride[0]` and one column every
`stride[1]`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `versions` | (str, ndarray) or list of pairs | Obbligatorio | The signals to plot, with their names. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `nperseg` | int | `1024` | Analysis window length. |
| `overlap` | int | `768` | Samples overlapped between consecutive windows. |
| `nfft` | int or None | `None` | FFT size, when different from nperseg. |
| `up_to` | float or None | `5000` | Upper limit of the frequency axis, in Hz (ignored with mel=True). |
| `floor` | float | `-70` | Bottom of the colour scale, in dB relative to the common maximum. |
| `columns` | int | `2` | Number of columns of the grid. |
| `mel` | bool | `False` | If True, use the Mel scale. |
| `n_mels` | int | `80` | Number of Mel bands (only with mel=True). |
| `windows` | list or None | `None` | (nperseg, overlap) pairs for each panel, when they differ. |
| `stride` | (int, int) or None | `None` | (frequencies, time) step to lighten the figure. |
| `title` | str | `'Spettrogrammi a scala comune'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_spectrograms([("originale", voice), ("filtrata", voice_hp)], sr, up_to=6000)
al.plot_spectrograms(versions, sr, mel=True, n_mels=80, columns=1)
```

### `plot_spectrogram` {#fn-plot_spectrogram}

```python
al.plot_spectrogram(signal, sr, n_fft=2048, hop=None, up_to=None, mel=False, n_mels=80, title='Spettrogramma', *, show: bool = True)
```

Plotly-style spectrogram: time-frequency map with colours in decibels.

With `mel=True` the map is a Mel spectrogram: the ordinates are the bands
instead of the linear STFT grid.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_fft` | int | `2048` | Analysis window length. |
| `hop` | int or None | `None` | Hop between windows; when absent, one quarter of n_fft. |
| `up_to` | float or None | `None` | Upper limit of the frequency axis, in Hz (ignored with mel=True). |
| `mel` | bool | `False` | If True, use the Mel spectrogram. |
| `n_mels` | int | `80` | Number of Mel bands (only with mel=True). |
| `title` | str | `'Spettrogramma'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav")
al.plot_spectrogram(signal, sr, up_to=6000)
al.plot_spectrogram(signal, sr, mel=True, n_mels=80)
```

### `spectrogram_levels` {#fn-spectrogram_levels}

```python
al.spectrogram_levels(A, sr, hop=256, reference=None, floor=-80, axis='linear', title='Spettrogramma a livelli', low=80, up_to=8000, *, show: bool = True)
```

Time-frequency map in dB of an already computed STFT, with fixed reference and scale.

Useful to compare spectrograms on the same scale: the reference can be
common (the given maximum) or the maximum of the matrix itself. With
`axis="log"` the frequencies use a logarithmic scale.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `A` | numpy.ndarray | Obbligatorio | The STFT (one column per instant; complex values are taken in modulus). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `hop` | int | `256` | Hop between windows, in samples. |
| `reference` | float or None | `None` | The reference value for the decibels; when absent, the maximum of the matrix. |
| `floor` | float | `-80` | Bottom of the colour scale, in dB. |
| `axis` | str | `'linear'` | "linear" or "log" for the frequency axis. |
| `title` | str | `'Spettrogramma a livelli'` | Title of the figure. |
| `low` | float | `80` | Frequency range shown, in Hz. |
| `up_to` | float | `8000` | Frequency range shown, in Hz. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
y, sr = al.load_audio(al.AUDIO_DIR / "C-major-scale.wav", sr=22050)
S = librosa.stft(y, n_fft=2048, hop_length=256)
al.spectrogram_levels(abs(S), sr, hop=256, title="Scala di do")
```

### `fundamental_frequency` {#fn-fundamental_frequency}

```python
al.fundamental_frequency(signal, sr, f0=261.63, width=15)
```

Frequency of the highest spectral peak in a band around the expected value.

Useful when the fundamental is not the absolute maximum: only the band
`f0 +/- width` is searched, instead of the global peak.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (mono). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `f0` | float | `261.63` | The expected frequency of the fundamental, in Hz (261.63 = middle C). |
| `width` | float | `15` | Half width of the search band, in Hz. |

#### Risultato

- **float**: The frequency of the peak found, in Hz.

#### Esempio

```python
y, sr = al.load_audio(al.AUDIO_DIR / "Flute_C4.wav", sr=22050)
print(round(al.fundamental_frequency(y, sr), 1), "Hz")
```

### `harmonic_levels` {#fn-harmonic_levels}

```python
al.harmonic_levels(signal, sr, f0=261.63, count=8)
```

Amplitude of the first harmonics in decibels, relative to the fundamental.

For every multiple of `f0` it takes the local maximum of the spectrum in
a small window around the theoretical frequency of the harmonic.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (mono). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `f0` | float | `261.63` | The frequency of the fundamental, in Hz. |
| `count` | int | `8` | How many harmonics to measure. |

#### Risultato

- **numpy.ndarray**: A vector of `count` values in dB, with the fundamental at 0 dB.

#### Esempio

```python
y, sr = al.load_audio(al.AUDIO_DIR / "Trumpet_C4.wav", sr=22050)
profile = al.harmonic_levels(y, sr)
print(np.round(profile, 1), "dB")
```

### `spectrum_slope` {#fn-spectrum_slope}

```python
al.spectrum_slope(signal, sr, low=200, high=4000, n=16384)
```

Slope of the spectrum in dB per octave, in the given band.

Estimated with a regression of 10 log10(P) on log2(f): a white noise has a
slope close to 0, a pink noise close to -3 dB per octave.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (mono). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `low` | float | `200` | Lower end of the measurement band, in Hz. |
| `high` | float | `4000` | Upper end of the measurement band, in Hz. |
| `n` | int | `16384` | Number of samples analysed (padded when the signal is shorter). |

#### Risultato

- **float**: The slope in dB per octave.

#### Esempio

```python
x = al.white_noise(16384, seed=3)
print(round(al.spectrum_slope(x, 22050), 1), "dB per ottava")
```



# Filtri ed effetti {#05-filtri-effetti}

Applicare ritardi, filtri, riverbero e catene di elaborazione.

## In questa sezione

- [`delay_signal`](#fn-delay_signal) — Add to the direct signal a delayed, attenuated copy: the simplest echo.
- [`delay_by`](#fn-delay_by) — Delay the signal by `seconds`, adding zeros at the beginning.
- [`process`](#fn-process) — Process the signal with a Pedalboard chain.
- [`sos_response`](#fn-sos_response) — Frequency response of an SOS filter (second-order sections).
- [`voice_eq_chain`](#fn-voice_eq_chain) — Example equalisation chain for the voice (from demo 2).
- [`synthetic_impulse_response`](#fn-synthetic_impulse_response) — Synthetic impulse response of a room, without direct arrival.
- [`estimate_t20`](#fn-estimate_t20) — Estimate T20 from the Schroeder energy decay curve.
- [`plucked_string`](#fn-plucked_string) — Synthetic string after Karplus-Strong: a recirculated delay with averaging.
- [`frequency_response`](#fn-frequency_response) — Frequency response of a filter given its coefficients `b`, `a`.
- [`filter_signal`](#fn-filter_signal) — Apply a digital filter (coefficients `b`, `a`) to a signal.
- [`design_filter`](#fn-design_filter) — Second-order sections of a Butterworth filter or of a notch.
- [`eq_bell`](#fn-eq_bell) — Bell (peaking) equaliser: centre, bandwidth and gain.
- [`eq_shelf`](#fn-eq_shelf) — Shelving equaliser: a finite gain on the low or on the high band.
- [`convolve`](#fn-convolve) — Full linear convolution: the tail of the impulse response included.
- [`feedback_delay`](#fn-feedback_delay) — Echo with feedback: one copy every `delay_s`, each scaled by `feedback`.
- [`modulated_delay`](#fn-modulated_delay) — Read the signal with a sinusoidal delay: vibrato, chorus, flanger.
- [`tremolo`](#fn-tremolo) — Amplitude modulation: the gain oscillates between `1 - depth` and 1.
- [`saturate`](#fn-saturate) — Soft saturation with `tanh`, normalised so that `peak` stays `peak`.
- [`compress`](#fn-compress) — Dynamic-range compression with one Pedalboard compressor.
- [`schroeder_reverb`](#fn-schroeder_reverb) — Schroeder reverb: four parallel feedback combs and two series all-pass filters.
- [`instantaneous_frequency`](#fn-instantaneous_frequency) — Instantaneous frequency from the analytic signal (Hilbert transform).
- [`filter_sos`](#fn-filter_sos) — Apply a filter in second-order sections (SOS) to a signal.
- [`phaser`](#fn-phaser) — Phaser: the direct signal summed with an all-pass cascade swept by an LFO.
- [`compressor_curve`](#fn-compressor_curve) — Static compression curve: output level for each input level.

## Modulo `dsp`

### `delay_signal` {#fn-delay_signal}

```python
al.delay_signal(signal, delay_s, gain=1.0, sr=44100)
```

Add to the direct signal a delayed, attenuated copy: the simplest echo.

The output is longer than the input by the delay time.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The direct signal. |
| `delay_s` | float | Obbligatorio | Delay of the copy, in seconds. |
| `gain` | float | `1.0` | Attenuation of the copy (1 = same amplitude). |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: Direct + delayed copy.

#### Esempio

```python
ping = al.sine(1000, 0.05)
with_echo = al.delay_signal(ping, 0.08, gain=0.6)
al.safe_audio(with_echo)
```

### `delay_by` {#fn-delay_by}

```python
al.delay_by(signal, seconds, sr=44100)
```

Delay the signal by `seconds`, adding zeros at the beginning.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal (mono or multi-channel). |
| `seconds` | float | Obbligatorio | The delay, in seconds (non-negative). |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The delayed signal, longer than the input by the delay time.

#### Esempio

```python
ping = np.zeros(al.SAMPLE_RATE//10); ping[0] = 1
delayed = al.delay_by(ping, 0.05)
```

### `process` {#fn-process}

```python
al.process(board, signal, sr=44100, tail=0.0)
```

Process the signal with a Pedalboard chain.

The silence tail is passed through the same effects, so the reverb (or the
echo) rings to the end.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `board` | pedalboard.Pedalboard | Obbligatorio | The effect chain. |
| `signal` | numpy.ndarray | Obbligatorio | The signal (mono or two columns). |
| `sr` | int | `44100` | Sampling rate. |
| `tail` | float | `0.0` | Silence added after the signal, in seconds. |

#### Risultato

- **numpy.ndarray**: The output of the chain.

#### Esempio

```python
from pedalboard import Pedalboard, Reverb
reverb = Pedalboard([Reverb(room_size=0.5, wet_level=0.3)])
wet = al.process(reverb, al.sine(440, 0.5), al.SAMPLE_RATE, tail=1.0)
```

### `sos_response` {#fn-sos_response}

```python
al.sos_response(sos, sr=44100)
```

Frequency response of an SOS filter (second-order sections).

The curve to plot or to search for values.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sos` | numpy.ndarray | Obbligatorio | The sections of the filter, as returned by scipy.signal. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The frequencies in Hz and the gain in dB.

#### Esempio

```python
from scipy import signal
sos = signal.butter(4, 1000, "lowpass", fs=al.SAMPLE_RATE, output="sos")
f, gain = al.sos_response(sos)
print(f"a 1000 Hz: {gain[abs(f - 1000).argmin()]:.1f} dB")
```

### `voice_eq_chain` {#fn-voice_eq_chain}

```python
al.voice_eq_chain()
```

Example equalisation chain for the voice (from demo 2).

High-pass at 80 Hz, bell at 1.2 kHz (+5 dB), low shelf (-4 dB) and high
shelf (-3 dB): the parameters are a test to verify, not a universal recipe.

#### Risultato

- **pedalboard.Pedalboard**: The chain ready to be used with `process()`.

#### Esempio

```python
voice, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav", seconds=3)
voice_eq = al.process(al.voice_eq_chain(), voice, sr)
al.compare_audio([("originale", voice), ("equalizzata", voice_eq)], sr)
```

### `synthetic_impulse_response` {#fn-synthetic_impulse_response}

```python
al.synthetic_impulse_response(rt60=0.8, sr=44100, seed=7)
```

Synthetic impulse response of a room, without direct arrival.

Noise filtered with an exponential decay linked to `rt60` and three
discrete reflections; no direct impulse (it is added separately in the
mix). The fixed filter colours the tail, but does not create a different
RT60 per frequency.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `rt60` | float | `0.8` | Nominal decay time, in seconds. |
| `sr` | int | `44100` | Sampling rate. |
| `seed` | int | `7` | Generator seed for reproducible results. |

#### Risultato

- **numpy.ndarray**: The impulse response (`float32`).

#### Esempio

```python
h_room = al.synthetic_impulse_response(rt60=0.8, sr=al.SAMPLE_RATE)
wet = scipy.signal.fftconvolve(Guitar, h_room)
```

### `estimate_t20` {#fn-estimate_t20}

```python
al.estimate_t20(h, sr=44100)
```

Estimate T20 from the Schroeder energy decay curve.

Backward cumulative sum of the squares, regression from -5 to -25 dB and
extrapolation to 60 dB with `T20 = -60/m`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `h` | numpy.ndarray | Obbligatorio | The impulse response. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **(float, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray)**: T20 in seconds, times, curve in dB, mask of the segment used and regression line.

#### Esempio

```python
t20, t, level, segment, line = al.estimate_t20(al.synthetic_impulse_response(rt60=0.45), al.SAMPLE_RATE)
print(round(t20, 2), "s")
```

### `plucked_string` {#fn-plucked_string}

```python
al.plucked_string(f0, duration=1.5, gain=0.995, seed=3, sr=44100)
```

Synthetic string after Karplus-Strong: a recirculated delay with averaging.

The delay sets the pitch, the average and the gain set the decay. A minimal
model, not a complete guitar.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f0` | float | Obbligatorio | Target frequency, in Hz (0 < f0 < Nyquist). |
| `duration` | float | `1.5` | Duration in seconds. |
| `gain` | float | `0.995` | Feedback gain (0 < gain < 1). |
| `seed` | int | `3` | Generator seed for reproducible results. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The string signal (`float32`).

#### Esempio

```python
strings = [(f"{f} Hz", al.plucked_string(f)) for f in (110, 220, 440)]
al.compare_audio(strings)
```

### `frequency_response` {#fn-frequency_response}

```python
al.frequency_response(b, a, sr=44100, worN=8192)
```

Frequency response of a filter given its coefficients `b`, `a`.

The curve to plot, to search for values (cut-off, peak, band) or to compare
with a measured spectrum.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `b` | array_like | Obbligatorio | Numerator and denominator coefficients of the filter. |
| `a` | array_like | Obbligatorio | Numerator and denominator coefficients of the filter. |
| `sr` | int | `44100` | Sampling rate. |
| `worN` | int | `8192` | Number of frequencies computed between 0 and `sr / 2`. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The frequencies in Hz and the gain in dB.

#### Esempio

```python
b = np.ones(8) / 8
f, gain = al.frequency_response(b, [1.0])
al.plot_curves([("media 8", f, gain)], x_title="Hz", y_title="dB")
```

### `filter_signal` {#fn-filter_signal}

```python
al.filter_signal(b, a, signal)
```

Apply a digital filter (coefficients `b`, `a`) to a signal.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `b` | array_like | Obbligatorio | Numerator and denominator coefficients of the filter. |
| `a` | array_like | Obbligatorio | Numerator and denominator coefficients of the filter. |
| `signal` | numpy.ndarray | Obbligatorio | The signal to filter. |

#### Risultato

- **numpy.ndarray**: The filtered signal, same length as the input.

#### Esempio

```python
b, a = al.eq_bell(1700, 500, 9, sr=10000, band_level_db=6)
equalizzata = al.filter_signal(b, a, sinusoide)
```

### `design_filter` {#fn-design_filter}

```python
al.design_filter(kind, cutoff, sr=44100, order=4, q=30.0)
```

Second-order sections of a Butterworth filter or of a notch.

`kind` is `"lowpass"`, `"highpass"`, `"bandpass"` (Butterworth, of
the given order) or `"notch"` (a single section centred on `cutoff` with
quality factor `q`).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `kind` | str | Obbligatorio | `"lowpass"`, `"highpass"`, `"bandpass"` or `"notch"`. |
| `cutoff` | float or tuple | Obbligatorio | Cut-off frequency in Hz; for `"bandpass"` a pair `(low, high)`. |
| `sr` | int | `44100` | Sampling rate. |
| `order` | int | `4` | Order of the Butterworth filter (ignored by the notch). |
| `q` | float | `30.0` | Quality factor of the notch (ignored by the Butterworth filters). |

#### Risultato

- **numpy.ndarray**: The SOS sections, ready for `sos_response()` or `scipy.signal.sosfilt()`.

#### Esempio

```python
sos = al.design_filter("lowpass", 2000)
f, gain = al.sos_response(sos)
al.plot_curves([("passa-basso", f, gain)], x_title="Hz", y_title="dB")
```

### `eq_bell` {#fn-eq_bell}

```python
al.eq_bell(f0, bandwidth, gain_db, sr=44100, band_level_db=None)
```

Bell (peaking) equaliser: centre, bandwidth and gain.

The bandwidth is measured at `band_level_db` when given, otherwise at the
mid-gain level between 0 dB and the peak.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f0` | float | Obbligatorio | Centre frequency in Hz. |
| `bandwidth` | float | Obbligatorio | Width of the bell in Hz, at the level chosen by `band_level_db`. |
| `gain_db` | float | Obbligatorio | Gain at the centre, in dB (positive boost, negative cut). |
| `sr` | int | `44100` | Sampling rate. |
| `band_level_db` | float or None | `None` | Level (in dB) at which `bandwidth` is measured, for example 6 for the band at +6 dB of a +9 dB bell. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The coefficients `b`, `a` of the second-order section.

#### Esempio

```python
b, a = al.eq_bell(1700, 500, 9, sr=10000, band_level_db=6)
f, gain = al.frequency_response(b, a, sr=10000)
```

### `eq_shelf` {#fn-eq_shelf}

```python
al.eq_shelf(cutoff, gain_db, kind='low', sr=44100)
```

Shelving equaliser: a finite gain on the low or on the high band.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `cutoff` | float | Obbligatorio | Corner frequency of the shelf, in Hz. |
| `gain_db` | float | Obbligatorio | Gain of the shelf, in dB. |
| `kind` | str | `'low'` | `"low"` for the low band, `"high"` for the high band. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The coefficients `b`, `a` of the first-order filter.

#### Esempio

```python
b, a = al.eq_shelf(2500, -9, "high")
f, gain = al.frequency_response(b, a)
```

### `convolve` {#fn-convolve}

```python
al.convolve(signal, impulse)
```

Full linear convolution: the tail of the impulse response included.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `impulse` | numpy.ndarray | Obbligatorio | The impulse response. |

#### Risultato

- **numpy.ndarray**: The convolution, with `N + L - 1` samples.

#### Esempio

```python
y = al.convolve(x, h)          # same as np.convolve(x, h)
print(len(y), len(x) + len(h) - 1)
```

### `feedback_delay` {#fn-feedback_delay}

```python
al.feedback_delay(signal, delay_s, feedback=0.5, sr=44100)
```

Echo with feedback: one copy every `delay_s`, each scaled by `feedback`.

The output has the length of the input (the copies are summed inside it): pad
the signal first when the tail has to be heard.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `delay_s` | float | Obbligatorio | Delay between two copies, in seconds. |
| `feedback` | float | `0.5` | Gain of each copy with respect to the previous one (0 < feedback < 1). |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The signal with its repeats.

#### Esempio

```python
x = np.pad(al.sine(440, 0.2), (0, round(2 * al.SAMPLE_RATE)))
eco = al.feedback_delay(x, 0.25, feedback=0.55)
```

### `modulated_delay` {#fn-modulated_delay}

```python
al.modulated_delay(signal, sr=44100, delay_ms=5.0, depth_ms=1.0, rate_hz=5.0, phase=0.0, delay_curve=None)
```

Read the signal with a sinusoidal delay: vibrato, chorus, flanger.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `sr` | int | `44100` | Sampling rate. |
| `delay_ms` | float | `5.0` | Mean delay, in milliseconds. |
| `depth_ms` | float | `1.0` | Peak deviation of the delay, in milliseconds. |
| `rate_hz` | float | `5.0` | Rate of the modulation, in Hz. |
| `phase` | float | `0.0` | Initial phase of the modulation, in radians (for stereo or multi-voice chorus). |
| `delay_curve` | array_like or None | `None` | Optional delay in samples for each input sample. It overrides the sinusoidal parameters, for example for a slowly random chorus. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The delayed signal and the delay curve (in samples), for the figures.

#### Esempio

```python
vibrato, D = al.modulated_delay(tono, delay_ms=5, depth_ms=1, rate_hz=5)
```

### `tremolo` {#fn-tremolo}

```python
al.tremolo(signal, sr=44100, rate_hz=5.0, depth=0.8)
```

Amplitude modulation: the gain oscillates between `1 - depth` and 1.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `sr` | int | `44100` | Sampling rate. |
| `rate_hz` | float | `5.0` | Rate of the modulation, in Hz. |
| `depth` | float | `0.8` | Depth of the modulation, from 0 (no effect) to 1 (full off). |

#### Risultato

- **numpy.ndarray**: The modulated signal.

#### Esempio

```python
tono = al.sine(440, 2.0, amplitude=0.2)
al.compare_audio([("tono", tono), ("tremolo", al.tremolo(tono, rate_hz=5))])
```

### `saturate` {#fn-saturate}

```python
al.saturate(signal, drive=8.0, peak=0.3)
```

Soft saturation with `tanh`, normalised so that `peak` stays `peak`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `drive` | float | `8.0` | Amount of distortion: larger values make the curve steeper. |
| `peak` | float | `0.3` | Reference amplitude: an input at `peak` leaves the saturation at `peak`. |

#### Risultato

- **numpy.ndarray**: The saturated signal.

#### Esempio

```python
x = 0.3 * al.sine(440, 1.0)
y = al.saturate(x, drive=8)
```

### `compress` {#fn-compress}

```python
al.compress(signal, sr=44100, threshold_db=-24.0, ratio=4.0, attack_ms=10.0, release_ms=120.0, makeup_db=0.0)
```

Dynamic-range compression with one Pedalboard compressor.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `sr` | int | `44100` | Sampling rate. |
| `threshold_db` | float | `-24.0` | Threshold of the compressor, in dB. |
| `ratio` | float | `4.0` | Compression ratio (4 = 4:1). |
| `attack_ms` | float | `10.0` | Attack and release times, in milliseconds. |
| `release_ms` | float | `120.0` | Attack and release times, in milliseconds. |
| `makeup_db` | float | `0.0` | Make-up gain applied after the compressor, in dB. |

#### Risultato

- **numpy.ndarray**: The compressed signal.

#### Esempio

```python
voce, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav", seconds=3)
compressa = al.compress(voce, sr, threshold_db=-24, ratio=3)
```

### `schroeder_reverb` {#fn-schroeder_reverb}

```python
al.schroeder_reverb(signal, sr=44100, decay=0.8)
```

Schroeder reverb: four parallel feedback combs and two series all-pass filters.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `sr` | int | `44100` | Sampling rate. |
| `decay` | float | `0.8` | Time, in seconds, for the comb feedback to fall by 60 dB. |

#### Risultato

- **numpy.ndarray**: The reverberated signal.

#### Esempio

```python
y = al.schroeder_reverb(x, al.SAMPLE_RATE)
```

### `instantaneous_frequency` {#fn-instantaneous_frequency}

```python
al.instantaneous_frequency(signal, sr=44100)
```

Instantaneous frequency from the analytic signal (Hilbert transform).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal to analyse. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The instantaneous frequency, in Hz, one value per sample.

#### Esempio

```python
f_i = al.instantaneous_frequency(vibrato, al.SAMPLE_RATE)
print(round(float(f_i.mean()), 1), "Hz")
```

### `filter_sos` {#fn-filter_sos}

```python
al.filter_sos(sos, signal)
```

Apply a filter in second-order sections (SOS) to a signal.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sos` | numpy.ndarray | Obbligatorio | The sections, as returned by `design_filter()` or `scipy.signal.butter`. |
| `signal` | numpy.ndarray | Obbligatorio | The signal to filter. |

#### Risultato

- **numpy.ndarray**: The filtered signal, same length as the input.

#### Esempio

```python
sos = al.design_filter("lowpass", 2000)
filtrata = al.filter_sos(sos, voce)
```

### `phaser` {#fn-phaser}

```python
al.phaser(signal, sr=44100, rate_hz=0.4, depth=0.7, centre_hz=800.0, feedback=0.2, mix=0.5)
```

Phaser: the direct signal summed with an all-pass cascade swept by an LFO.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The input signal. |
| `sr` | int | `44100` | Sampling rate. |
| `rate_hz` | float | `0.4` | Rate of the sweeping LFO, in Hz. |
| `depth` | float | `0.7` | Depth of the sweep (0..1). |
| `centre_hz` | float | `800.0` | Centre frequency of the sweep, in Hz. |
| `feedback` | float | `0.2` | Amount of feedback in the all-pass chain. |
| `mix` | float | `0.5` | Balance between direct and processed signal (0 = dry, 1 = wet). |

#### Risultato

- **numpy.ndarray**: The processed signal.

#### Esempio

```python
y = al.phaser(guit, al.SAMPLE_RATE, rate_hz=0.4, depth=0.7)
```

### `compressor_curve` {#fn-compressor_curve}

```python
al.compressor_curve(levels_db, threshold_db=-20.0, ratio=4.0)
```

Static compression curve: output level for each input level.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `levels_db` | float or numpy.ndarray | Obbligatorio | Input levels, in dB. |
| `threshold_db` | float | `-20.0` | Threshold of the compressor, in dB. |
| `ratio` | float | `4.0` | Compression ratio (4 = 4:1). |

#### Risultato

- **numpy.ndarray**: The output levels, in dB.

#### Esempio

```python
al.compressor_curve(np.array([-12, -30]), -20, 4)
# array([-18., -30.])
```



# Feature audio {#06-feature}

Calcolare descrittori, rappresentazioni Mel, MFCC e chroma.

## In questa sezione

- [`mel_spectrogram`](#fn-mel_spectrogram) — Mel spectrogram in decibels (reference: the maximum of the clip).
- [`stft_power`](#fn-stft_power) — Power spectrogram `|X[k, t]|^2` and the frequencies of its rows.
- [`mel_filterbank`](#fn-mel_filterbank) — The Mel filter bank: one row per band, one column per FFT bin.
- [`mel_frequencies`](#fn-mel_frequencies) — The centre frequencies of the Mel bands, in Hz.
- [`log_mel`](#fn-log_mel) — Log-Mel spectrogram in decibels, with a fixed reference.
- [`mfcc_matrix`](#fn-mfcc_matrix) — MFCC matrix (coefficients x frames) from the log-Mel spectrogram.
- [`delta`](#fn-delta) — First derivative of the coefficients along time: the delta features.
- [`add_noise`](#fn-add_noise) — Add white noise at a chosen signal-to-noise ratio.
- [`chroma_profile`](#fn-chroma_profile) — Average chroma profile: twelve pitch classes, one number each.
- [`plot_mel_filterbank`](#fn-plot_mel_filterbank) — The Mel filter banks plotted with Plotly: how the spectrum is folded to
- [`plot_mfcc`](#fn-plot_mfcc) — The MFCC coefficients as a time-coefficient heat map, Plotly style.
- [`plot_chroma`](#fn-plot_chroma) — The chroma as a time-pitch-class heat map, Plotly style.
- [`time_features`](#fn-time_features) — Two numbers from the time domain: RMS and zero crossings per second.
- [`spectral_features`](#fn-spectral_features) — Four numbers describing the shape of the spectrum: centroid, bandwidth,
- [`mfcc_features`](#fn-mfcc_features) — The vector of MFCCs averaged over time: the aggregation used by the
- [`all_features`](#fn-all_features) — All the features together: time, spectral and MFCC concatenated.
- [`chord_templates`](#fn-chord_templates) — The 24 chord templates: 12 major and 12 minor, as binary vectors on the
- [`recognize_chord`](#fn-recognize_chord) — The chord most similar to a chroma profile, by cosine similarity with the

## Modulo `features`

### `mel_spectrogram` {#fn-mel_spectrogram}

```python
al.mel_spectrogram(signal, sr, n_mels=64, n_fft=1024, hop=512)
```

Mel spectrogram in decibels (reference: the maximum of the clip).

Fixed shape `n_mels` times number of windows: the "image" the network
receives.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mels` | int | `64` | Number of Mel bands. |
| `n_fft` | int | `1024` | Analysis window length. |
| `hop` | int | `512` | Hop between windows. |

#### Risultato

- **numpy.ndarray**: The matrix (Mel bands x windows), in dB (`float32`).

#### Esempio

```python
S = al.mel_spectrogram(al.load_clip(path, sr=22050), sr=22050)
print(S.shape)
```

### `stft_power` {#fn-stft_power}

```python
al.stft_power(signal, sr, n_fft=1024, hop=512)
```

Power spectrogram `|X[k, t]|^2` and the frequencies of its rows.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_fft` | int | `1024` | Analysis window length. |
| `hop` | int | `512` | Hop between windows. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The frequencies in Hz (513 values with `n_fft=1024`) and the power matrix (frequencies x windows).

#### Esempio

```python
f, P = al.stft_power(y, 22050)
print(P.shape)
```

### `mel_filterbank` {#fn-mel_filterbank}

```python
al.mel_filterbank(sr, n_mels=64, n_fft=1024, htk=False, norm='slaney')
```

The Mel filter bank: one row per band, one column per FFT bin.

The matrix to multiply by the power spectrogram: `B @ P` gives the Mel
bands. The default convention is Slaney (`htk=False`), as in librosa.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mels` | int | `64` | Number of Mel bands. |
| `n_fft` | int | `1024` | Analysis window length. |
| `htk` | bool | `False` | Use the HTK Mel formula instead of the Slaney one. |
| `norm` | str or None | `'slaney'` | Area normalisation of the triangles. |

#### Risultato

- **numpy.ndarray**: The matrix (Mel bands x FFT bins).

#### Esempio

```python
B = al.mel_filterbank(22050, n_mels=6, n_fft=1024)
print(B.shape)     # (6, 513)
```

### `mel_frequencies` {#fn-mel_frequencies}

```python
al.mel_frequencies(n_mels=64, sr=44100, fmin=0.0, fmax=None)
```

The centre frequencies of the Mel bands, in Hz.

Returns `n_mels + 2` values (the two edges included), as librosa does.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n_mels` | int | `64` | Number of Mel bands. |
| `sr` | int | `44100` | Sampling rate. |
| `fmin` | float | `0.0` | Lowest frequency of the bank. |
| `fmax` | float or None | `None` | Highest frequency; with None, `sr / 2`. |

#### Risultato

- **numpy.ndarray**: The frequencies in Hz.

#### Esempio

```python
f = al.mel_frequencies(12, 22050)
print(int((f < 1000).sum()), "bande sotto 1 kHz")
```

### `log_mel` {#fn-log_mel}

```python
al.log_mel(signal, sr, n_mels=64, n_fft=1024, hop=512, ref=1.0, top_db=80)
```

Log-Mel spectrogram in decibels, with a fixed reference.

The fixed reference (`ref=1.0`) keeps the levels comparable between
clips; `top_db` sets the floor, 80 dB below the maximum of the matrix.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mels` | int | `64` | Number of Mel bands. |
| `n_fft` | int | `1024` | Analysis window length. |
| `hop` | int | `512` | Hop between windows. |
| `ref` | float | `1.0` | Reference of the decibel scale. |
| `top_db` | float | `80` | Dynamic range kept below the maximum. |

#### Risultato

- **numpy.ndarray**: The matrix (Mel bands x windows), in dB.

#### Esempio

```python
S = al.log_mel(y, 22050)
print(S.shape, S.min().round(1), S.max().round(1))
```

### `mfcc_matrix` {#fn-mfcc_matrix}

```python
al.mfcc_matrix(signal, sr, n_mfcc=13, n_mels=64, n_fft=1024, hop=512)
```

MFCC matrix (coefficients x frames) from the log-Mel spectrogram.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mfcc` | int | `13` | Number of coefficients kept. |
| `n_mels` | int | `64` | Number of Mel bands. |
| `n_fft` | int | `1024` | Analysis window length. |
| `hop` | int | `512` | Hop between windows. |

#### Risultato

- **numpy.ndarray**: The matrix (coefficients x frames); row 0 is the overall energy.

#### Esempio

```python
C = al.mfcc_matrix(y, 22050)
print(C.shape)
```

### `delta` {#fn-delta}

```python
al.delta(coeffs, width=9)
```

First derivative of the coefficients along time: the delta features.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `coeffs` | numpy.ndarray | Obbligatorio | The matrix (coefficients x frames). |
| `width` | int | `9` | Number of frames of the regression window (odd). |

#### Risultato

- **numpy.ndarray**: The deltas, same shape as the input.

#### Esempio

```python
D = al.delta(al.mfcc_matrix(y, 22050))
```

### `add_noise` {#fn-add_noise}

```python
al.add_noise(signal, snr_db=10.0, seed=0)
```

Add white noise at a chosen signal-to-noise ratio.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The clean signal. |
| `snr_db` | float | `10.0` | Signal-to-noise ratio, in dB. |
| `seed` | int | `0` | Seed of the noise generator. |

#### Risultato

- **numpy.ndarray**: The noisy signal, same length as the input.

#### Esempio

```python
rumoroso = al.add_noise(y, snr_db=10)
```

### `chroma_profile` {#fn-chroma_profile}

```python
al.chroma_profile(signal, sr, hop=512)
```

Average chroma profile: twelve pitch classes, one number each.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `hop` | int | `512` | Hop between windows. |

#### Risultato

- **numpy.ndarray**: The twelve values (C, C#, D, ...), averaged over time.

#### Esempio

```python
profilo = al.chroma_profile(accordo, 22050)
print(al.recognize_chord(profilo))
```

### `plot_mel_filterbank` {#fn-plot_mel_filterbank}

```python
al.plot_mel_filterbank(sr, n_mels=12, n_fft=2048, up_to=None, title='Banchi di filtri Mel', *, show: bool = True)
```

The Mel filter banks plotted with Plotly: how the spectrum is folded to
the Mel scale.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mels` | int | `12` | Number of banks. |
| `n_fft` | int | `2048` | FFT length the banks refer to. |
| `up_to` | float or None | `None` | Upper limit of the frequency axis, in Hz. |
| `title` | str | `'Banchi di filtri Mel'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_mel_filterbank(al.SAMPLE_RATE, n_mels=16)
```

### `plot_mfcc` {#fn-plot_mfcc}

```python
al.plot_mfcc(signal, sr, n_mfcc=13, n_fft=2048, hop=None, with_delta=False, columns=None, title='MFCC nel tempo', *, show: bool = True)
```

The MFCC coefficients as a time-coefficient heat map, Plotly style.

With `with_delta=True` the figure has three stacked panels: MFCC, delta
and delta-delta, on the same time axis. It accepts a single signal, a pair
(name, signal) or a list of pairs: with several signals you get a grid,
one panel per signal (with `columns` the number of columns is fixed).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | ndarray or (str, ndarray) or list of pairs | Obbligatorio | The signal(s) to analyse, with their names (used as titles). |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `n_mfcc` | int | `13` | Number of coefficients. |
| `n_fft` | int | `2048` | Analysis window length. |
| `hop` | int or None | `None` | Hop between windows; when absent, one quarter of n_fft. |
| `with_delta` | bool | `False` | If True, also show delta and delta-delta in two panels below (single signal only). |
| `columns` | int or None | `None` | Number of columns of the grid when there is more than one signal. |
| `title` | str | `'MFCC nel tempo'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav")
al.plot_mfcc(signal, sr, with_delta=True)
al.plot_mfcc([("flauto", ya), ("archi", yb)], al.SAMPLE_RATE, columns=1)
```

### `plot_chroma` {#fn-plot_chroma}

```python
al.plot_chroma(signal, sr, hop=512, with_means=False, method='stft', title='Chroma: le dodici classi di altezza', *, show: bool = True)
```

The chroma as a time-pitch-class heat map, Plotly style.

With `with_means=True` it adds the average profile per class below;
`method` chooses the chroma estimate ("stft" or "cqt").

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | Obbligatorio | The sampling rate in Hz. |
| `hop` | int | `512` | Hop between windows, in samples. |
| `with_means` | bool | `False` | If True, also show the per-class means in a bar panel. |
| `method` | str | `'stft'` | "stft" or "cqt". |
| `title` | str | `'Chroma: le dodici classi di altezza'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
signal, sr = al.load_audio(al.AUDIO_DIR / "C-major-scale.wav")
al.plot_chroma(signal, sr, method="cqt", with_means=True)
```

### `time_features` {#fn-time_features}

```python
al.time_features(signal, sr=44100)
```

Two numbers from the time domain: RMS and zero crossings per second.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The vector [RMS, crossings per second].

#### Esempio

```python
print(al.time_features(al.synthetic_timbre("percussioni"), 22050))
```

### `spectral_features` {#fn-spectral_features}

```python
al.spectral_features(signal, sr=44100)
```

Four numbers describing the shape of the spectrum: centroid, bandwidth,
flatness and rolloff, averaged over time.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | `44100` | Sampling rate. |

#### Risultato

- **numpy.ndarray**: The vector [centroid, bandwidth, flatness, rolloff].

#### Esempio

```python
print(al.spectral_features(al.synthetic_timbre("archi"), 22050))
```

### `mfcc_features` {#fn-mfcc_features}

```python
al.mfcc_features(signal, sr=44100, n_mfcc=13)
```

The vector of MFCCs averaged over time: the aggregation used by the
classifier.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | `44100` | Sampling rate. |
| `n_mfcc` | int | `13` | Number of coefficients. |

#### Risultato

- **numpy.ndarray**: The vector of the mean coefficients.

#### Esempio

```python
v = al.mfcc_features(al.synthetic_timbre("clarinetto", midi_note=64), 22050)
```

### `all_features` {#fn-all_features}

```python
al.all_features(signal, sr=44100, n_mfcc=13)
```

All the features together: time, spectral and MFCC concatenated.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The signal. |
| `sr` | int | `44100` | Sampling rate. |
| `n_mfcc` | int | `13` | Number of MFCC coefficients. |

#### Risultato

- **numpy.ndarray**: The vector [time, spectral, MFCC] (19 numbers with the defaults).

#### Esempio

```python
print(len(al.all_features(al.synthetic_timbre("archi"), 22050)))
```

### `chord_templates` {#fn-chord_templates}

```python
al.chord_templates()
```

The 24 chord templates: 12 major and 12 minor, as binary vectors on the
twelve pitch classes (1 on the notes of the chord, 0 elsewhere).

#### Risultato

- **dict**: Chord name (for example "C maggiore") and 12-component vector.

#### Esempio

```python
templates = al.chord_templates()
print(list(templates)[:2])
```

### `recognize_chord` {#fn-recognize_chord}

```python
al.recognize_chord(chroma_profile)
```

The chord most similar to a chroma profile, by cosine similarity with the
templates.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `chroma_profile` | numpy.ndarray | Obbligatorio | The 12-component profile (for example the mean of a chromagram). |

#### Risultato

- **(str, float)**: The name of the recognised chord and the cosine similarity.

#### Esempio

```python
chord = al.synthetic_chord([60, 64, 67], seed=2)
chroma = librosa.feature.chroma_stft(y=chord, sr=22050).mean(axis=1)
print(al.recognize_chord(chroma))
```



# Classificazione {#07-classificazione}

Preparare dati, addestrare modelli e valutarne le previsioni.

## In questa sezione

- [`urban_dataset_dir`](#fn-urban_dataset_dir) — Directory of the UrbanSound8K dataset.
- [`urban_metadata`](#fn-urban_metadata) — Read the metadata of UrbanSound8K, from the official CSV or the course copy.
- [`split_dataset`](#fn-split_dataset) — Split the records into train, validation and test by official folds.
- [`load_clip`](#fn-load_clip) — Load a clip in mono and bring it exactly to `seconds` seconds.
- [`representations`](#fn-representations) — Log-Mel spectrogram and MFCC statistics of a clip.
- [`prepare_features`](#fn-prepare_features) — Compute (or reload) the feature cache for a split.
- [`prepare_cnn_inputs`](#fn-prepare_cnn_inputs) — Prepare log-mel or MFCC matrices for the same small CNN.
- [`build_cnn`](#fn-build_cnn) — A simple CNN for the urban sounds: four convolution+ReLU+pool blocks, an
- [`build_sound_cnn`](#fn-build_sound_cnn) — The small network used by the cached training pipeline of chapter 4.
- [`predict`](#fn-predict) — Class predictions for a batch of spectrograms.
- [`train_or_load_cnn`](#fn-train_or_load_cnn) — Train the small network (or reload the weights from the cache).
- [`prepare_urban_data`](#fn-prepare_urban_data) — Extract a subset of clips for training (folds other than `fold_test`)
- [`train_network`](#fn-train_network) — Train the network and print one line per epoch; return the history.
- [`plot_confusion`](#fn-plot_confusion) — The confusion matrix as a Plotly heat map, with the counts in the cells.
- [`evaluate_features`](#fn-evaluate_features) — Compare several feature sets on the same labelled dataset.
- [`load_classification_results`](#fn-load_classification_results) — Read the versioned chapter-4 results, splits and model predictions.
- [`classification_metrics`](#fn-classification_metrics) — Compute accuracy, macro-F1 and a count confusion matrix on fixed labels.
- [`load_result_clip`](#fn-load_result_clip) — Load the original test audio associated with a recorded prediction.

## Modulo `classification`

### `urban_dataset_dir` {#fn-urban_dataset_dir}

```python
al.urban_dataset_dir()
```

Directory of the UrbanSound8K dataset.

Uses the `URBANSOUND8K` environment variable when set, otherwise the
default `~/Downloads/UrbanSound8K`.

#### Risultato

- **pathlib.Path**: The dataset directory.

#### Esempio

```python
path = al.urban_dataset_dir()
```

### `urban_metadata` {#fn-urban_metadata}

```python
al.urban_metadata(folder)
```

Read the metadata of UrbanSound8K, from the official CSV or the course copy.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `folder` | str or pathlib.Path | Obbligatorio | The dataset directory (the one containing `metadata/UrbanSound8K.csv`). |

#### Risultato

- **list of dict**: One dictionary per clip, with the keys `file` (pathlib.Path string), `fold` (int), `label` (int class id) and `source` (file stem before the first dash, used to detect clips from the same recording).

#### Esempio

```python
records = al.urban_metadata(al.urban_dataset_dir())
print(len(records), "clip")
```

### `split_dataset` {#fn-split_dataset}

```python
al.split_dataset(records, config=al.URBAN_CONFIG)
```

Split the records into train, validation and test by official folds.

Sources appearing on more than one fold are excluded, so clips from the
same recording never end up in different splits.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `records` | list of dict | Obbligatorio | The list produced by `urban_metadata()`. |
| `config` | dict | `al.URBAN_CONFIG` | The pipeline configuration (seeds and per-class caps). |

#### Risultato

- **dict**: The keys "train", "val" and "test", each with a list of records.

#### Esempio

```python
split = al.split_dataset(records)
```

### `load_clip` {#fn-load_clip}

```python
al.load_clip(path, sr=44100, seconds=4.0)
```

Load a clip in mono and bring it exactly to `seconds` seconds.

Shorter files are padded with zeros at the end.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | The audio file. |
| `sr` | int | `44100` | Working sampling rate. |
| `seconds` | float | `4.0` | Requested duration, in seconds. |

#### Risultato

- **numpy.ndarray**: The fixed-length signal (`float32`).

#### Esempio

```python
clip = al.load_clip(records[0]["file"], sr=22050)
print(len(clip) / 22050)   # 4.0
```

### `representations` {#fn-representations}

```python
al.representations(signal, config=al.URBAN_CONFIG)
```

Log-Mel spectrogram and MFCC statistics of a clip.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `signal` | numpy.ndarray | Obbligatorio | The clip. |
| `config` | dict | `al.URBAN_CONFIG` | Analysis parameters. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: The log-Mel spectrogram and the vector of mean and standard deviation of the MFCCs (26 numbers with the defaults).

#### Esempio

```python
logmel, mfcc_stats = al.representations(al.load_clip(path, sr=22050))
```

### `prepare_features` {#fn-prepare_features}

```python
al.prepare_features(split, directory, config=al.URBAN_CONFIG)
```

Compute (or reload) the feature cache for a split.

The cache is invalidated by changes in the configuration, in this module's
code, in the library versions or in the audio files.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `split` | dict | Obbligatorio | The splits produced by `split_dataset()`. |
| `directory` | str or pathlib.Path | Obbligatorio | Where the cache is written. |
| `config` | dict | `al.URBAN_CONFIG` | The pipeline configuration. |

#### Risultato

- **(dict, str)**: The data (keys such as "train_mel", "train_feat", "train_y") and the cache key.

#### Esempio

```python
data, key = al.prepare_features(split, al.project_root() / "output/classificazione")
```

### `prepare_cnn_inputs` {#fn-prepare_cnn_inputs}

```python
al.prepare_cnn_inputs(data, representation='log-mel', n_mfcc=20)
```

Prepare log-mel or MFCC matrices for the same small CNN.

MFCCs are computed from the cached, unstandardised log-mel matrices with
an orthonormal DCT-II along the bands. Time frames are preserved. One
global mean and standard deviation are fitted on training values only,
independently for each representation, and reused on validation and test.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `data` | dict | Obbligatorio | Arrays returned by `prepare_features()`. |
| `representation` | str | `'log-mel'` | Either "log-mel" or "mfcc". |
| `n_mfcc` | int | `20` | Retained coefficients, including coefficient zero; used for "mfcc". At least 16 are needed for the four 2x2 pooling layers of this CNN. |

#### Risultato

- **(dict, dict)**: Inputs keyed by train/val/test, shaped (clips, 1, rows, frames), and normalisation metadata (mean, std, representation, n_mfcc).

#### Esempio

```python
X_mel, norm_mel = al.prepare_cnn_inputs(data, "log-mel")
X_mfcc, norm_mfcc = al.prepare_cnn_inputs(data, "mfcc", n_mfcc=20)
```

### `build_cnn` {#fn-build_cnn}

```python
al.build_cnn(n_classes=10, channels=(16, 32, 64, 128))
```

A simple CNN for the urban sounds: four convolution+ReLU+pool blocks, an
adaptive pooling and a final linear layer.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n_classes` | int | `10` | Number of output classes. |
| `channels` | tuple of int | `(16, 32, 64, 128)` | Number of channels of each block. |

#### Risultato

- **torch.nn.Module**: The network, ready for training (torch is imported inside).

#### Esempio

```python
net = al.build_cnn()
print(sum(p.numel() for p in net.parameters()), "parametri")
```

### `build_sound_cnn` {#fn-build_sound_cnn}

```python
al.build_sound_cnn(n_classes=10, channels=(8, 16, 32, 64))
```

The small network used by the cached training pipeline of chapter 4.

Same idea as `build_cnn()`, with a lighter classifier head suited to the
reduced dataset of the chapter.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n_classes` | int | `10` | Number of output classes. |
| `channels` | tuple of int | `(8, 16, 32, 64)` | Number of channels of each block. |

#### Risultato

- **torch.nn.Module**: The network, ready for training (torch is imported inside).

#### Esempio

```python
net = al.build_sound_cnn()
print(sum(p.numel() for p in net.parameters()), "parametri")
```

### `predict` {#fn-predict}

```python
al.predict(net, X, batch=32)
```

Class predictions for a batch of spectrograms.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `net` | torch.nn.Module | Obbligatorio | The trained network. |
| `X` | numpy.ndarray | Obbligatorio | The spectrograms. |
| `batch` | int | `32` | Batch size. |

#### Risultato

- **numpy.ndarray**: The predicted class ids.

#### Esempio

```python
predicted = al.predict(net, data["val_mel"][:, None])
```

### `train_or_load_cnn` {#fn-train_or_load_cnn}

```python
al.train_or_load_cnn(X_train, y_train, X_val, y_val, directory, key, epochs=8, seed=42)
```

Train the small network (or reload the weights from the cache).

Model selection uses the accuracy of the validation split (first best epoch); the test split is
never touched.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `X_train` | numpy.ndarray | Obbligatorio | Training data and labels. |
| `y_train` | numpy.ndarray | Obbligatorio | Training data and labels. |
| `X_val` | numpy.ndarray | Obbligatorio | Validation data and labels. |
| `y_val` | numpy.ndarray | Obbligatorio | Validation data and labels. |
| `directory` | str or pathlib.Path | Obbligatorio | Where the weights and the training log are written. |
| `key` | str | Obbligatorio | Cache key of the features (from `prepare_features()`). |
| `epochs` | int | `8` | Maximum number of epochs. |
| `seed` | int | `42` | Seed for weights, shuffling and determinism. |

#### Risultato

- **(torch.nn.Module, dict)**: The network (best epoch) and the training metadata.

#### Esempio

```python
net, meta = al.train_or_load_cnn(Xtr, ytr, Xval, yval, cache_dir, key)
```

### `prepare_urban_data` {#fn-prepare_urban_data}

```python
al.prepare_urban_data(metadata, sr=44100, n_mels=64, n_fft=1024, hop=512, n_train=100, n_test=15, fold_test=9, seed=0)
```

Extract a subset of clips for training (folds other than `fold_test`)
and one for testing (the `fold_test` fold), and turn them into tensors of
standardised Mel spectrograms (statistics computed on the training set only).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `metadata` | list of dict | Obbligatorio | The list produced by `urban_metadata()`. |
| `sr` | int | `44100` | Sampling rate in Hz used when loading every clip. |
| `n_mels` | int | `64` | Number of Mel bands (see `mel_spectrogram`). |
| `n_fft` | int | `1024` | FFT window length in samples. |
| `hop` | int | `512` | Hop between analysis frames, in samples. |
| `n_train` | int | `100` | Clips per class in the training and test sets. |
| `n_test` | int | `15` | Clips per class in the training and test sets. |
| `fold_test` | int | `9` | The official fold kept for the test. |
| `seed` | int | `0` | Seed of the random choice of the clips. |

#### Risultato

- **dict**: With "X_train", "y_train", "X_test", "y_test", "mean", "std" and "test_clips" (the test clips, in the same order).

#### Esempio

```python
data = al.prepare_urban_data(records, sr=22050, n_train=60, n_test=10)
print(data["X_train"].shape)
```

### `train_network` {#fn-train_network}

```python
al.train_network(net, X, y, epochs=4, batch=32, lr=0.001, seed=0)
```

Train the network and print one line per epoch; return the history.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `net` | torch.nn.Module | Obbligatorio | The network to train (see `build_cnn`). |
| `X` | torch.Tensor | Obbligatorio | Training data and labels. |
| `y` | torch.Tensor | Obbligatorio | Training data and labels. |
| `epochs` | int | `4` | Number of passes over the whole dataset. |
| `batch` | int | `32` | Batch size. |
| `lr` | float | `0.001` | Adam learning rate. |
| `seed` | int | `0` | Seed for the order of the batches. |

#### Risultato

- **list of (float, float) pairs**: (loss, accuracy) at the end of each epoch.

#### Esempio

```python
history = al.train_network(al.build_cnn(n_classes=4), X, y, epochs=8)
```

### `plot_confusion` {#fn-plot_confusion}

```python
al.plot_confusion(true, predicted, names, labels=None, title='Matrice di confusione', *, show: bool = True)
```

The confusion matrix as a Plotly heat map, with the counts in the cells.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `true` | sequence of int | Obbligatorio | The true and predicted labels (numbers from 0 to `len(names) - 1`). |
| `predicted` | sequence of int | Obbligatorio | The true and predicted labels (numbers from 0 to `len(names) - 1`). |
| `names` | list of str | Obbligatorio | The class names, in label order. |
| `labels` | sequence or None | `None` | The label values (when absent: 0, 1, 2, ...). |
| `title` | str | `'Matrice di confusione'` | Title of the figure. |
| `show` | bool | `True` | Display the figure in the notebook; with `show=False` the function only returns it. |

#### Risultato

- **plotly.graph_objects.Figure**: The figure when `show=False`; with the default `show=True` the figure is displayed and `None` is returned.

#### Esempio

```python
al.plot_confusion(true, predicted, class_names, title="Sul fold di prova")
```

### `evaluate_features` {#fn-evaluate_features}

```python
al.evaluate_features(dataset, feature_sets, test_size=0.3, seed=0)
```

Compare several feature sets on the same labelled dataset.

Trains a random forest for each feature set and prints accuracy and
macro-F1 on the test split (stratified).

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `dataset` | list of (numpy.ndarray, str) pairs | Obbligatorio | The examples: signal and label. |
| `feature_sets` | list of (str, function) pairs | Obbligatorio | Each function turns a signal into a feature vector. |
| `test_size` | float | `0.3` | Fraction of examples used for the check. |
| `seed` | int | `0` | Seed for the split and the classifier. |

#### Risultato

- **dict**: For each name, the pair (accuracy, macro-F1).

#### Esempio

```python
results = al.evaluate_features(dataset, [("tempo", al.time_features),
                                         ("MFCC", al.mfcc_features)])
```


## Modulo `results`

### `load_classification_results` {#fn-load_classification_results}

```python
al.load_classification_results(path)
```

Read the versioned chapter-4 results, splits and model predictions.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Path of the JSON exported by `interattivo/export_results.py`. |

#### Risultato

- **dict**: Recorded experiment, including provenance and the original split order.

### `classification_metrics` {#fn-classification_metrics}

```python
al.classification_metrics(true, predicted, n_classes=10)
```

Compute accuracy, macro-F1 and a count confusion matrix on fixed labels.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `true` | array_like | Obbligatorio | One true and predicted class id per clip, in the same order. |
| `predicted` | array_like | Obbligatorio | One true and predicted class id per clip, in the same order. |
| `n_classes` | int | `10` | Number of labels, including classes without predicted examples. |

#### Risultato

- **dict**: Accuracy, macro-F1, per-class F1, and confusion counts (true rows). Undefined per-class F1 values are set to zero.

### `load_result_clip` {#fn-load_result_clip}

```python
al.load_result_clip(record, directory, base_url=None)
```

Load the original test audio associated with a recorded prediction.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `record` | dict | Obbligatorio | A test-manifest record, including the exported WAV filename `audio`. |
| `directory` | str or pathlib.Path | Obbligatorio | Local directory containing, or caching, the exported WAV clips. |
| `base_url` | str or None | `None` | In Pyodide, the published directory from which to fetch a missing clip. |

#### Risultato

- **(numpy.ndarray, int)**: Original mono samples and their sampling rate, as read by load_audio.

#### Chiamata asincrona

Questa funzione restituisce una coroutine. In un notebook usa `await al.load_result_clip(...)` per ottenere il risultato.



# Modelli IA preaddestrati {#08-modelli-ia}

Usare CLAP, ricostruzione con RAVE e generazione audio.

## In questa sezione

- [`download_clap_model`](#fn-download_clap_model) — Scarica da Hugging Face i pesi di CLAP nella cartella locale sotto `lab-2026/materiali`.
- [`compute_clap_embeddings`](#fn-compute_clap_embeddings) — Calcola gli embedding audio e testuali importando i pesi di CLAP da una cartella locale.
- [`prepare_clap_embeddings`](#fn-prepare_clap_embeddings) — Compute and save the CLAP embeddings of the demo sounds and phrases.
- [`download_model`](#fn-download_model) — Download the model `.ts` file from Hugging Face, when not already there.
- [`mean_mfcc`](#fn-mean_mfcc) — Mean MFCC vector of a signal, used as a compact timbre descriptor.
- [`reconstruction_metrics`](#fn-reconstruction_metrics) — Compare two signals, taking into account the causal delay of the model.
- [`generate_materials`](#fn-generate_materials) — Regenerate the materials (reconstructions, morphing, out of domain, metadata).
- [`load_materials`](#fn-load_materials) — Read the precomputed materials of the lab.
- [`generate`](#fn-generate) — Generate the three clips with AudioLDM-S and write them to `folder`.
- [`load_samples`](#fn-load_samples) — Read the precomputed clips with their provenance.

## Modulo `embeddings`

### `download_clap_model` {#fn-download_clap_model}

```python
al.download_clap_model(model_dir=None)
```

Scarica da Hugging Face i pesi di CLAP nella cartella locale sotto `lab-2026/materiali`.

Salva in `lab-2026/materiali/05-clap/clap-htsat-unfused` tutti i file del
checkpoint (`pytorch_model.bin`, `config.json`, `preprocessor_config.json`
e vocabolario BPE di RoBERTa), così il modello può essere importato
esplicitamente da quella cartella locale anche offline.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `model_dir` | str or pathlib.Path or None | `None` | Cartella di destinazione (default: `lab-2026/materiali/05-clap/clap-htsat-unfused`). |

#### Risultato

- **pathlib.Path**: Percorso della cartella locale contenente i pesi del modello.

### `compute_clap_embeddings` {#fn-compute_clap_embeddings}

```python
al.compute_clap_embeddings(files=None, phrases=None, model_dir=None, duration=5.0)
```

Calcola gli embedding audio e testuali importando i pesi di CLAP da una cartella locale.

Carica `ClapProcessor` e `ClapModel` direttamente dalla cartella locale
`model_dir` (default: `lab-2026/materiali/05-clap/clap-htsat-unfused`; se
non ancora presente sul PC la scarica automaticamente da Hugging Face), legge
le forme d'onda a 48 kHz e restituisce le matrici normalizzate
`(audio_emb, testo_emb)` di dimensione `(N_audio, 512)` e `(N_frasi, 512)`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `files` | sequence of (str or pathlib.Path) or None | `None` | File audio da codificare (default: parlato, chitarra e abbaio del corso). |
| `phrases` | sequence of str or None | `None` | Frasi candidate da codificare con RoBERTa (default: `al.PHRASES`). |
| `model_dir` | str or pathlib.Path or None | `None` | Cartella locale da cui importare i pesi del modello CLAP (default: `lab-2026/materiali/05-clap/clap-htsat-unfused`). |
| `duration` | float | `5.0` | Durata massima in secondi letta per ciascun clip audio. |

#### Risultato

- **tuple of (numpy.ndarray, numpy.ndarray)**: Coppia `(audio_emb, testo_emb)` con righe normalizzate a norma unitaria.

### `prepare_clap_embeddings` {#fn-prepare_clap_embeddings}

```python
al.prepare_clap_embeddings(output_dir=None)
```

Compute and save the CLAP embeddings of the demo sounds and phrases.

Writes `embedding.npz` (keys "audio" and "testo") and
`provenienza.json` in the output folder.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `output_dir` | str or pathlib.Path or None | `None` | Destination folder (default: `lab-2026/materiali/05-clap`). |

#### Risultato

- **pathlib.Path**: The folder written.

#### Esempio

```python
al.prepare_clap_embeddings()
```


## Modulo `vae`

### `download_model` {#fn-download_model}

```python
al.download_model(destination=None)
```

Download the model `.ts` file from Hugging Face, when not already there.

Returns the local path. Uses the commit pinned in `REVISION`.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `destination` | str or pathlib.Path or None | `None` | Where to save the file (default: `MODEL_DIR / MODEL_FILE`). |

#### Risultato

- **pathlib.Path**: The local path of the model file.

#### Esempio

```python
al.download_model()
```

### `mean_mfcc` {#fn-mean_mfcc}

```python
al.mean_mfcc(y, sr=48000)
```

Mean MFCC vector of a signal, used as a compact timbre descriptor.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | numpy.ndarray | Obbligatorio | Mono audio samples. |
| `sr` | int | `48000` | Sampling rate in Hz (48000 for the RAVE materials). |

#### Risultato

- **numpy.ndarray**: Vector of 13 MFCCs, averaged over time with a hop of 512 samples.

#### Esempio

```python
y, sr = al.load_audio(al.AUDIO_DIR / "speech1.wav", sr=48000)
descriptor = al.mean_mfcc(y, sr)
descriptor.shape
# (13,)
```

### `reconstruction_metrics` {#fn-reconstruction_metrics}

```python
al.reconstruction_metrics(reference, reconstruction, sr=48000)
```

Compare two signals, taking into account the causal delay of the model.

The signals are truncated to the shorter length, centred and aligned
using the lag at the largest absolute cross-correlation.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `reference` | numpy.ndarray | Obbligatorio | Original mono signal. |
| `reconstruction` | numpy.ndarray | Obbligatorio | Reconstructed mono signal, at the same sampling rate. |
| `sr` | int | `48000` | Sampling rate of both signals in Hz (48000 for the RAVE materials). |

#### Risultato

- **dict**: "ritardo": estimated lag in samples (positive when the reconstruction is delayed); "inviluppo": correlation of RMS envelopes in blocks of 512 samples after alignment; "mel": cosine similarity between centred log-Mel spectrograms with 80 bands after alignment.

#### Note

Use signals long enough to compare several RMS blocks. Envelope
correlation can be NaN for constant envelopes or too few blocks.

#### Esempio

```python
metrics = al.reconstruction_metrics(originale, ricostruita, sr=48000)
print(metrics["ritardo"], metrics["inviluppo"], metrics["mel"])
```

### `generate_materials` {#fn-generate_materials}

```python
al.generate_materials(folder=None)
```

Regenerate the materials (reconstructions, morphing, out of domain, metadata).

Requires `torch`. Writes to `lab-2026/materiali/05-vae` unless told
otherwise; downloads the model only when missing. Returns the folder
written.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `folder` | str or pathlib.Path or None | `None` | Destination folder. |

#### Risultato

- **pathlib.Path**: The folder written.

#### Esempio

```python
al.vae.generate_materials()
```

### `load_materials` {#fn-load_materials}

```python
al.load_materials(folder=None)
```

Read the precomputed materials of the lab.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `folder` | str or pathlib.Path or None | `None` | The folder written by `generate_materials()`. |

#### Risultato

- **dict**: With "voce1", "voce2", "ricostruite" (list), "morph" (list of (alpha, signal) pairs), "latenti" (dict of arrays), "fuori_dominio" (dict with "originale" and "ricostruito"), "sr", "alpha" and "meta".

#### Esempio

```python
materials = al.vae.load_materials()
len(materials["morph"])
# 9
```


## Modulo `generation`

### `generate` {#fn-generate}

```python
al.generate(folder, device='cpu', steps=25)
```

Generate the three clips with AudioLDM-S and write them to `folder`.

A new folder is required, so previous results are never overwritten. Each
clip comes with a JSON file recording model revision, parameters and
package versions.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `folder` | str or pathlib.Path | Obbligatorio | Destination folder (must not exist). |
| `device` | str | `'cpu'` | "cpu", "cuda" or "mps". |
| `steps` | int | `25` | Number of inference steps. |

#### Risultato

- **pathlib.Path**: The folder written.

#### Esempio

```python
al.generate("tmp/generazione-01", device="cpu", steps=25)
```

### `load_samples` {#fn-load_samples}

```python
al.load_samples(folder=al.generation.OFFLINE_DIR)
```

Read the precomputed clips with their provenance.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `folder` | str or pathlib.Path | `al.generation.OFFLINE_DIR` | The folder written by `generate()`. |

#### Risultato

- **list of (str, numpy.ndarray, int, dict)**: For each clip: name, signal, sampling rate and metadata.

#### Esempio

```python
for name, y, sr, meta in al.load_samples():
    print(name, round(len(y) / sr, 2), "s")
```



# Analisi portabile nel browser {#09-analisi-portabile}

Calcolare STFT, feature e conversioni con NumPy e SciPy nelle demo Pyodide.

## In questa sezione

- [`analysis.stft`](#fn-analysis-stft) — Complex STFT with frequency rows and time columns.
- [`analysis.istft`](#fn-analysis-istft) — Invert a complex STFT by windowed overlap-add and squared-window correction.
- [`analysis.fft_frequencies`](#fn-analysis-fft_frequencies) — Return the nonnegative FFT-bin frequencies.
- [`analysis.frames_to_time`](#fn-analysis-frames_to_time) — Convert frame indices into time instants without adding a window offset.
- [`analysis.midi_to_hz`](#fn-analysis-midi_to_hz) — Convert MIDI note numbers to frequency using A4 = 440 Hz.
- [`analysis.note_to_hz`](#fn-analysis-note_to_hz) — Convert a note name and octave into a frequency.
- [`analysis.power_to_db`](#fn-analysis-power_to_db) — Convert absolute power values to decibels relative to a reference.
- [`analysis.amplitude_to_db`](#fn-analysis-amplitude_to_db) — Convert absolute amplitudes to decibels relative to a reference.
- [`analysis.hz_to_mel`](#fn-analysis-hz_to_mel) — Convert frequencies in Hz to Slaney or HTK Mel coordinates.
- [`analysis.mel_to_hz`](#fn-analysis-mel_to_hz) — Convert Slaney or HTK Mel coordinates to Hz.
- [`analysis.mel_frequencies`](#fn-analysis-mel_frequencies) — Return equally spaced Mel coordinates converted to Hz.
- [`analysis.mel`](#fn-analysis-mel) — Build a triangular Mel filter bank over the nonnegative FFT bins.
- [`analysis.melspectrogram`](#fn-analysis-melspectrogram) — Project a precomputed or newly computed power spectrum onto Mel bands.
- [`analysis.mfcc`](#fn-analysis-mfcc) — Compute orthonormal DCT-II coefficients of a log-Mel matrix.
- [`analysis.spectral_centroid`](#fn-analysis-spectral_centroid) — Compute the magnitude-weighted frequency centroid of each frame.
- [`analysis.spectral_bandwidth`](#fn-analysis-spectral_bandwidth) — Compute the magnitude-weighted standard deviation around each centroid.
- [`analysis.spectral_rolloff`](#fn-analysis-spectral_rolloff) — Find the first FFT bin reaching a fraction of cumulative magnitude.
- [`analysis.spectral_flatness`](#fn-analysis-spectral_flatness) — Compute the geometric-to-arithmetic mean ratio of spectral power.
- [`analysis.rms`](#fn-analysis-rms) — Compute the RMS amplitude in overlapping time-domain frames.
- [`analysis.zero_crossing_rate`](#fn-analysis-zero_crossing_rate) — Measure sign changes as a fraction of each frame length.
- [`analysis.delta`](#fn-analysis-delta) — Compute coefficient derivatives with a Savitzky-Golay filter.
- [`analysis.resample`](#fn-analysis-resample) — Resample audio by a reduced rational ratio with polyphase filtering.
- [`analysis.load`](#fn-analysis-load) — Read float32 audio, optionally average channels, truncate and resample.
- [`analysis.specshow`](#fn-analysis-specshow) — Draw a spectral matrix on Matplotlib axes using pcolormesh.

Le funzioni si chiamano tramite `al.analysis`. Gli oggetti `filters`, `feature` e `display` sono raggruppamenti delle stesse funzioni (per esempio `al.analysis.feature.mfcc` e `al.analysis.filters.mel`). Negli esempi e nelle firme `np` indica NumPy (`import numpy as np`). `specshow` restituisce un oggetto Matplotlib, da visualizzare con `plt.show()`.


## Modulo `analysis`

### `analysis.stft` {#fn-analysis-stft}

```python
al.analysis.stft(y, n_fft=2048, hop_length=None, win_length=None, window='hann', center=True, pad_mode='constant')
```

Complex STFT with frequency rows and time columns.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | Obbligatorio | Mono audio samples; required when no precomputed matrix is supplied. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `None` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `win_length` | int or None | `None` | Window length in samples; None uses n_fft. A shorter window is centred within the FFT frame. |
| `window` | str or array_like | `'hann'` | Periodic window name accepted by scipy.signal.get_window, or window samples of length win_length. |
| `center` | bool | `True` | Whether frames are centred on their time instants. The forward transform pads the signal; the inverse removes the initial half-window. |
| `pad_mode` | str | `'constant'` | Padding mode passed to numpy.pad when center is True. |

#### Risultato

- **numpy.ndarray**: Complex matrix of shape (n_fft // 2 + 1, number of frames). The periodic Hann window, centred padding and frame conventions follow the desktop pipeline.

#### Esempio

```python
import numpy as np
y = al.sine(440, 0.1, sr=22050)
D = al.analysis.stft(y, n_fft=512, hop_length=128)
restored = al.analysis.istft(D, n_fft=512, hop_length=128, length=len(y))
np.allclose(y, restored)
# True
```

### `analysis.istft` {#fn-analysis-istft}

```python
al.analysis.istft(D, hop_length=None, win_length=None, n_fft=None, window='hann', center=True, length=None)
```

Invert a complex STFT by windowed overlap-add and squared-window correction.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `D` | numpy.ndarray | Obbligatorio | Complex STFT matrix, with frequency rows and time columns. |
| `hop_length` | int or None | `None` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `win_length` | int or None | `None` | Window length in samples; None uses n_fft. A shorter window is centred within the FFT frame. |
| `n_fft` | int or None | `None` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `window` | str or array_like | `'hann'` | Periodic window name accepted by scipy.signal.get_window, or window samples of length win_length. |
| `center` | bool | `True` | Whether frames are centred on their time instants. The forward transform pads the signal; the inverse removes the initial half-window. |
| `length` | int or None | `None` | Requested output sample count. None trims the centred padding; a specified length truncates or zero-pads the output after removing initial padding. |

#### Risultato

- **numpy.ndarray**: One-dimensional reconstructed samples. Samples with negligible overlap weights are left unnormalised.

### `analysis.fft_frequencies` {#fn-analysis-fft_frequencies}

```python
al.analysis.fft_frequencies(sr=22050, n_fft=2048)
```

Return the nonnegative FFT-bin frequencies.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sr` | int | `22050` | Sampling rate in Hz. |
| `n_fft` | int | `2048` | FFT length determining n_fft // 2 + 1 nonnegative bins. |

#### Risultato

- **numpy.ndarray**: Vector of n_fft // 2 + 1 frequencies in Hz.

### `analysis.frames_to_time` {#fn-analysis-frames_to_time}

```python
al.analysis.frames_to_time(frames, sr=22050, hop_length=512)
```

Convert frame indices into time instants without adding a window offset.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `frames` | array_like | Obbligatorio | Frame indices to convert to seconds. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |

#### Risultato

- **numpy.ndarray**: Frame indices multiplied by hop_length / sr, in seconds.

### `analysis.midi_to_hz` {#fn-analysis-midi_to_hz}

```python
al.analysis.midi_to_hz(notes)
```

Convert MIDI note numbers to frequency using A4 = 440 Hz.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `notes` | array_like | Obbligatorio | MIDI note numbers; fractional values are allowed. |

#### Risultato

- **numpy.ndarray or numpy scalar**: Frequencies in Hz, with the same shape as notes.

### `analysis.note_to_hz` {#fn-analysis-note_to_hz}

```python
al.analysis.note_to_hz(note)
```

Convert a note name and octave into a frequency.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `note` | str | Obbligatorio | Note name with octave, such as C4, A4, F#3 or Bb-1. Only a single sharp or flat is supported. |

#### Risultato

- **numpy scalar**: Frequency in Hz; C4 is MIDI 60 and A4 is 440 Hz. Invalid names raise ValueError.

### `analysis.power_to_db` {#fn-analysis-power_to_db}

```python
al.analysis.power_to_db(S, ref=1.0, amin=1e-10, top_db=80)
```

Convert absolute power values to decibels relative to a reference.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `S` | array_like or None | Obbligatorio | Precomputed spectral matrix; when None, compute it from y. |
| `ref` | float or callable | `1.0` | Reference value, or a function of the absolute input matrix returning one reference value. |
| `amin` | float | `1e-10` | Positive floor applied before taking logarithms. |
| `top_db` | float or None | `80` | Clip levels below the matrix maximum minus this many dB; None disables clipping. |

#### Risultato

- **numpy.ndarray**: 10 log10 of the floored input relative to the floored reference, optionally clipped using top_db.

### `analysis.amplitude_to_db` {#fn-analysis-amplitude_to_db}

```python
al.analysis.amplitude_to_db(S, ref=1.0, amin=1e-05, top_db=80)
```

Convert absolute amplitudes to decibels relative to a reference.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `S` | array_like or None | Obbligatorio | Precomputed spectral matrix; when None, compute it from y. |
| `ref` | float or callable | `1.0` | Reference value, or a function of the absolute input matrix returning one reference value. |
| `amin` | float | `1e-05` | Positive floor applied before taking logarithms. |
| `top_db` | float or None | `80` | Clip levels below the matrix maximum minus this many dB; None disables clipping. |

#### Risultato

- **numpy.ndarray**: Power-to-dB conversion of squared amplitudes and squared reference; equivalent to 20 log10 above the floor.

### `analysis.hz_to_mel` {#fn-analysis-hz_to_mel}

```python
al.analysis.hz_to_mel(f, htk=False)
```

Convert frequencies in Hz to Slaney or HTK Mel coordinates.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `f` | array_like | Obbligatorio | Frequency values in Hz. |
| `htk` | bool | `False` | Use the HTK Mel formula when True, otherwise the piecewise Slaney formula. |

#### Risultato

- **numpy.ndarray or numpy scalar**: Mel values with the same shape as f.

### `analysis.mel_to_hz` {#fn-analysis-mel_to_hz}

```python
al.analysis.mel_to_hz(m, htk=False)
```

Convert Slaney or HTK Mel coordinates to Hz.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `m` | array_like | Obbligatorio | Mel values to convert to Hz. |
| `htk` | bool | `False` | Use the HTK Mel formula when True, otherwise the piecewise Slaney formula. |

#### Risultato

- **numpy.ndarray or numpy scalar**: Frequency values with the same shape as m.

### `analysis.mel_frequencies` {#fn-analysis-mel_frequencies}

```python
al.analysis.mel_frequencies(n_mels=128, fmin=0.0, fmax=11025.0, htk=False)
```

Return equally spaced Mel coordinates converted to Hz.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `n_mels` | int | `128` | Number of Mel bands or Mel frequency values, depending on the function. |
| `fmin` | float | `0.0` | Lowest frequency in Hz. |
| `fmax` | float | `11025.0` | Highest frequency in Hz; the default is 11025 Hz. |
| `htk` | bool | `False` | Use the HTK Mel formula when True, otherwise the piecewise Slaney formula. |

#### Risultato

- **numpy.ndarray**: n_mels frequency values between fmin and fmax, including both endpoints when n_mels is greater than one.

### `analysis.mel` {#fn-analysis-mel}

```python
al.analysis.mel(sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False, norm='slaney', dtype=np.float32)
```

Build a triangular Mel filter bank over the nonnegative FFT bins.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `sr` | int | Obbligatorio | Sampling rate in Hz. |
| `n_fft` | int or None | Obbligatorio | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `n_mels` | int | `128` | Number of Mel bands or Mel frequency values, depending on the function. |
| `fmin` | float | `0.0` | Lowest frequency in Hz. |
| `fmax` | float or None | `None` | Highest frequency in Hz. In mel, None (and zero) selects sr / 2. |
| `htk` | bool | `False` | Use the HTK Mel formula when True, otherwise the piecewise Slaney formula. |
| `norm` | str or None | `'slaney'` | Use "slaney" for area-normalised triangles or None for unnormalised triangles; other values raise ValueError. |
| `dtype` | numpy.dtype or type | `np.float32` | Data type of the returned filter-bank matrix. |

#### Risultato

- **numpy.ndarray**: Matrix of shape (n_mels, n_fft // 2 + 1), optionally area-normalised and converted to dtype.

### `analysis.melspectrogram` {#fn-analysis-melspectrogram}

```python
al.analysis.melspectrogram(y=None, sr=22050, S=None, n_fft=2048, hop_length=512, power=2.0, **kwargs)
```

Project a precomputed or newly computed power spectrum onto Mel bands.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `S` | array_like or None | `None` | Already computed power spectrum, with n_fft // 2 + 1 rows. When supplied, y, hop_length and power are not used to compute a new STFT. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `power` | float | `2.0` | Exponent applied to the magnitude spectrum. |
| `kwargs` | dict | Obbligatorio | Additional arguments for mel, such as n_mels, fmin, fmax, htk, norm and dtype. |

#### Risultato

- **numpy.ndarray**: Mel matrix with one row per band and one column per frame. No decibel conversion is applied.

### `analysis.mfcc` {#fn-analysis-mfcc}

```python
al.analysis.mfcc(y=None, sr=22050, S=None, n_mfcc=20, **kwargs)
```

Compute orthonormal DCT-II coefficients of a log-Mel matrix.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `S` | array_like or None | `None` | Already computed log-Mel spectrogram in dB. When supplied, the function applies the DCT directly. |
| `n_mfcc` | int | `20` | Maximum number of leading MFCC coefficients returned. |
| `kwargs` | dict | Obbligatorio | Additional melspectrogram parameters when S is absent, such as n_mels, n_fft and hop_length. |

#### Risultato

- **numpy.ndarray**: The first n_mfcc rows of the DCT along the Mel axis. When S is absent, compute a power Mel spectrogram and convert it to dB first.

### `analysis.spectral_centroid` {#fn-analysis-spectral_centroid}

```python
al.analysis.spectral_centroid(y=None, sr=22050, S=None, n_fft=2048, hop_length=512)
```

Compute the magnitude-weighted frequency centroid of each frame.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `S` | array_like or None | `None` | Precomputed spectral matrix; when None, compute it from y. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |

#### Risultato

- **numpy.ndarray**: Centroids in Hz with shape (1, number of frames). Zero-magnitude frames return zero.

### `analysis.spectral_bandwidth` {#fn-analysis-spectral_bandwidth}

```python
al.analysis.spectral_bandwidth(y=None, sr=22050, S=None, n_fft=2048, hop_length=512)
```

Compute the magnitude-weighted standard deviation around each centroid.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `S` | array_like or None | `None` | Precomputed spectral matrix; when None, compute it from y. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |

#### Risultato

- **numpy.ndarray**: Bandwidths in Hz with shape (1, number of frames).

### `analysis.spectral_rolloff` {#fn-analysis-spectral_rolloff}

```python
al.analysis.spectral_rolloff(y=None, sr=22050, S=None, n_fft=2048, hop_length=512, roll_percent=0.85)
```

Find the first FFT bin reaching a fraction of cumulative magnitude.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `S` | array_like or None | `None` | Precomputed spectral matrix; when None, compute it from y. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `roll_percent` | float | `0.85` | Fraction of cumulative spectral magnitude used as the rolloff threshold (normally between 0 and 1). |

#### Risultato

- **numpy.ndarray**: Rolloff frequencies in Hz with shape (1, number of frames).

### `analysis.spectral_flatness` {#fn-analysis-spectral_flatness}

```python
al.analysis.spectral_flatness(y=None, S=None, n_fft=2048, hop_length=512, power=2.0, amin=1e-10)
```

Compute the geometric-to-arithmetic mean ratio of spectral power.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like or None | `None` | Mono audio samples; required when no precomputed matrix is supplied. |
| `S` | array_like or None | `None` | Precomputed spectral matrix; when None, compute it from y. |
| `n_fft` | int or None | `2048` | FFT length in samples. For istft, None infers twice the number of frequency rows minus two; specify n_fft for an odd FFT length. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `power` | float | `2.0` | Exponent applied to the magnitude spectrum. |
| `amin` | float | `1e-10` | Positive floor applied before taking logarithms. |

#### Risultato

- **numpy.ndarray**: Flatness values with shape (1, number of frames), using amin to floor the power values.

### `analysis.rms` {#fn-analysis-rms}

```python
al.analysis.rms(y, frame_length=2048, hop_length=512, center=True)
```

Compute the RMS amplitude in overlapping time-domain frames.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like | Obbligatorio | Mono audio samples. |
| `frame_length` | int | `2048` | Number of samples in each analysis frame. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `center` | bool | `True` | Pad half a frame with zeros on each side before extracting frames. |

#### Risultato

- **numpy.ndarray**: RMS values with shape (1, number of frames). Centred analysis uses zero padding.

### `analysis.zero_crossing_rate` {#fn-analysis-zero_crossing_rate}

```python
al.analysis.zero_crossing_rate(y, frame_length=2048, hop_length=512, center=True)
```

Measure sign changes as a fraction of each frame length.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like | Obbligatorio | Mono audio samples. |
| `frame_length` | int | `2048` | Number of samples in each analysis frame. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `center` | bool | `True` | Pad half a frame by repeating the first and last values before extracting frames. |

#### Risultato

- **numpy.ndarray**: Rates with shape (1, number of frames), divided by frame_length. Centred analysis repeats the edge values when padding.

### `analysis.delta` {#fn-analysis-delta}

```python
al.analysis.delta(data, width=9, order=1, axis=-1, mode='interp')
```

Compute coefficient derivatives with a Savitzky-Golay filter.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `data` | array_like | Obbligatorio | Coefficient matrix whose time derivatives are required. |
| `width` | int | `9` | Savitzky-Golay window length, in frames; must satisfy scipy.signal.savgol_filter constraints. |
| `order` | int | `1` | Both the polynomial order and the derivative order passed to scipy.signal.savgol_filter. |
| `axis` | int | `-1` | Array axis along which the derivative is computed. |
| `mode` | str | `'interp'` | Boundary mode passed to scipy.signal.savgol_filter. |

#### Risultato

- **numpy.ndarray**: Derivatives with the same shape as data, along the selected axis.

### `analysis.resample` {#fn-analysis-resample}

```python
al.analysis.resample(y, orig_sr, target_sr)
```

Resample audio by a reduced rational ratio with polyphase filtering.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `y` | array_like | Obbligatorio | Audio samples; resampling acts along axis 0. |
| `orig_sr` | int | Obbligatorio | Original sampling rate in Hz; cast to an integer before finding the resampling ratio. |
| `target_sr` | int | Obbligatorio | Target sampling rate in Hz; cast to an integer before finding the resampling ratio. |

#### Risultato

- **numpy.ndarray**: Resampled values from scipy.signal.resample_poly along axis 0.

### `analysis.load` {#fn-analysis-load}

```python
al.analysis.load(path, sr=22050, mono=True, duration=None)
```

Read float32 audio, optionally average channels, truncate and resample.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `path` | str or pathlib.Path | Obbligatorio | Audio file path supported by soundfile. |
| `sr` | int or None | `22050` | Target sampling rate in Hz. None (or zero) preserves the original rate. |
| `mono` | bool | `True` | Average channels when True. With False, retain a matrix shaped channels by samples, including one row for a mono file. |
| `duration` | float or None | `None` | Keep only the first duration seconds after reading the file; None keeps the entire signal. |

#### Risultato

- **(numpy.ndarray, int)**: Samples and sampling rate. Mono samples form a vector; mono=False returns channels by samples, unlike al.load_audio(mono=False).

### `analysis.specshow` {#fn-analysis-specshow}

```python
al.analysis.specshow(S, sr=22050, hop_length=512, x_axis=None, y_axis=None, ax=None, **kwargs)
```

Draw a spectral matrix on Matplotlib axes using pcolormesh.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `S` | numpy.ndarray | Obbligatorio | Two-dimensional matrix to display, with frequency or feature rows and time columns. |
| `sr` | int | `22050` | Sampling rate in Hz. |
| `hop_length` | int or None | `512` | Step between frames in samples. For stft and istft, None uses one quarter of win_length (or n_fft when win_length is absent). |
| `x_axis` | str or None | `None` | Use "time" to label the horizontal axis in seconds. Coordinates always use hop_length and sr. |
| `y_axis` | str or None | `None` | "mel" uses Slaney Mel band centres; "linear" or "log" uses frequencies from 0 to sr / 2; other values use row indices. |
| `ax` | matplotlib.axes.Axes or None | `None` | Axes to draw on; None uses matplotlib.pyplot.gca(). |
| `kwargs` | dict | Obbligatorio | Style arguments passed to Matplotlib pcolormesh, such as cmap, vmin and vmax. |

#### Risultato

- **matplotlib.collections.QuadMesh**: The colour mesh, usable with a Matplotlib colour bar. This helper does not display the figure automatically.



# Fusione audio-video {#10-fusione-audio-video}

Estrarre embedding CLAP e VideoMAE dai video e addestrare classificatori MLP.

## In questa sezione

- [`has_audio_stream`](#fn-has_audio_stream) — Controlla se ffprobe rileva una traccia video e una traccia audio.
- [`video_duration_seconds`](#fn-video_duration_seconds) — Legge la durata di un video tramite ffprobe.
- [`load_ucf_manifest`](#fn-load_ucf_manifest) — Scansiona `datasets/UCF101_subset` (train/val/test) e costruisce il manifest.
- [`extract_audio_from_video`](#fn-extract_audio_from_video) — Decodifica l’audio di un video in mono float32 tramite ffmpeg.
- [`extract_frames_from_video`](#fn-extract_frames_from_video) — Estrae fotogrammi RGB distribuiti lungo il video tramite ffmpeg.
- [`load_pretrained_av_encoders`](#fn-load_pretrained_av_encoders) — Carica i processori e gli encoder audio CLAP e video VideoMAE.
- [`extract_av_embeddings_for_clip`](#fn-extract_av_embeddings_for_clip) — Estrae gli embedding audio e video normalizzati di un singolo clip.
- [`prepare_ucf_embeddings`](#fn-prepare_ucf_embeddings) — Estrae e salva gli embedding CLAP e VideoMAE dei clip UCF101.
- [`load_ucf_embeddings`](#fn-load_ucf_embeddings) — Legge gli embedding audio-video UCF101 e i metadati di provenienza.
- [`build_fusion_mlp`](#fn-build_fusion_mlp) — Costruisce il classificatore MLP per feature audio, video o concatenate.
- [`train_mlp_classifier`](#fn-train_mlp_classifier) — Addestra un MLP e seleziona il checkpoint sulla validazione.
- [`predict_mlp`](#fn-predict_mlp) — Calcola classi predette e probabilità softmax con un MLP addestrato.

Il flusso usa gli split `train`, `val` e `test` di `UCF101_subset`. Gli embedding audio e video sono normalizzati separatamente; concatenandoli si ottiene l’ingresso del classificatore di fusione. Il checkpoint del MLP viene scelto sulla validazione. Le funzioni di lettura video richiedono `ffmpeg`/`ffprobe`; l’estrazione degli embedding e il MLP richiedono PyTorch e i modelli descritti nelle schede.


## Modulo `multimodal`

### `has_audio_stream` {#fn-has_audio_stream}

```python
al.has_audio_stream(video_path)
```

Controlla se ffprobe rileva una traccia video e una traccia audio.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `video_path` | str or pathlib.Path | Obbligatorio | Percorso del file video locale. |

#### Risultato

- **bool**: True quando sono presenti entrambi i tipi di traccia; False se ffprobe termina con errore o uno dei due tipi manca.

#### Note

Richiede ffprobe nel PATH. Il controllo riguarda i metadati delle tracce, non prova la decodifica dei campioni.

#### Esempio

```python
contiene_audio = al.has_audio_stream("clip.avi")
```

### `video_duration_seconds` {#fn-video_duration_seconds}

```python
al.multimodal.video_duration_seconds(video_path)
```

Legge la durata di un video tramite ffprobe.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `video_path` | str or pathlib.Path | Obbligatorio | Percorso del file video locale. |

#### Risultato

- **float**: Durata in secondi, limitata inferiormente a 0.5. Restituisce 4.0 se ffprobe termina con errore o la durata non è convertibile in numero.

#### Note

Richiede ffprobe nel PATH. Questa funzione si chiama al.multimodal.video_duration_seconds().

#### Esempio

```python
durata = al.multimodal.video_duration_seconds("clip.avi")
```

### `load_ucf_manifest` {#fn-load_ucf_manifest}

```python
al.load_ucf_manifest(dataset_dir=None, only_with_audio=True)
```

Scansiona `datasets/UCF101_subset` (train/val/test) e costruisce il manifest.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `dataset_dir` | str or pathlib.Path or None | `None` | Cartella radice di `UCF101_subset`. |
| `only_with_audio` | bool | `True` | Se `True` (default), mantiene solo i clip dotati sia di traccia video sia di traccia audio (evitando le 3 classi mute di UCF101 che introdurrebbero una scorciatoia artificiale nel classificatore audio). |

#### Risultato

- **list of dict**: Elenco dei clip con chiavi `video_id`, `split`, `label_id`, `label`, `label_it`, `file`, `path`, `size_bytes`, `has_audio`.

### `extract_audio_from_video` {#fn-extract_audio_from_video}

```python
al.extract_audio_from_video(video_path, sr=48000, max_duration=10.0)
```

Decodifica l’audio di un video in mono float32 tramite ffmpeg.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `video_path` | str or pathlib.Path | Obbligatorio | Percorso del file video locale. |
| `sr` | int | `48000` | Frequenza di campionamento dell’audio estratto, in Hz. |
| `max_duration` | float or None | `10.0` | Durata massima da decodificare, in secondi; None mantiene tutta la traccia. |

#### Risultato

- **numpy.ndarray**: Vettore mono alla frequenza sr. Se la decodifica fallisce o non produce campioni, restituisce un secondo di silenzio (sr zeri).

#### Note

Richiede ffmpeg nel PATH. max_duration limita il tratto iniziale del video. Il silenzio restituito in caso di errore non distingue una traccia assente da un errore di decodifica.

#### Esempio

```python
y = al.extract_audio_from_video("clip.avi", sr=48000, max_duration=5.0)
```

### `extract_frames_from_video` {#fn-extract_frames_from_video}

```python
al.extract_frames_from_video(video_path, n_frames=16, size=(224, 224))
```

Estrae fotogrammi RGB distribuiti lungo il video tramite ffmpeg.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `video_path` | str or pathlib.Path | Obbligatorio | Percorso del file video locale. |
| `n_frames` | int | `16` | Numero di fotogrammi richiesti per ciascun video; usare un valore positivo compatibile con il modello VideoMAE. |
| `size` | tuple of (int, int) | `(224, 224)` | Dimensioni (larghezza, altezza) dei fotogrammi RGB, in pixel. |

#### Risultato

- **list of numpy.ndarray**: Lista di n_frames immagini uint8 di forma (altezza, larghezza, 3). Se i fotogrammi non bastano ripete l’ultimo; se la decodifica fallisce parte da un’immagine nera.

#### Note

Richiede ffmpeg e ffprobe nel PATH. Il filtro fps distribuisce i fotogrammi sulla durata stimata; size viene passato al ridimensionamento di ffmpeg.

#### Esempio

```python
frames = al.extract_frames_from_video("clip.avi", n_frames=16, size=(224, 224))
```

### `load_pretrained_av_encoders` {#fn-load_pretrained_av_encoders}

```python
al.load_pretrained_av_encoders(clap_dir=None, videomae_dir=None)
```

Carica i processori e gli encoder audio CLAP e video VideoMAE.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `clap_dir` | str or pathlib.Path or None | `None` | Cartella dei pesi CLAP; None usa al.embeddings.CLAP_MODEL_DIR. I pesi mancanti vengono scaricati tramite download_clap_model. |
| `videomae_dir` | str or pathlib.Path or None | `None` | Cartella dei pesi VideoMAE; None usa al.VIDEOMAE_MODEL_DIR. I pesi devono essere già presenti. |

#### Risultato

- **tuple**: (clap_processor, clap_model, videomae_processor, videomae_model). I modelli PyTorch sono caricati su CPU e impostati in modalità eval().

#### Note

Richiede PyTorch, Transformers e huggingface_hub. CLAP viene scaricato se manca; VideoMAE viene caricato solo da file locali e genera FileNotFoundError se config.json non esiste. La funzione imposta a quattro i thread di PyTorch.

#### Esempio

```python
encoders = al.load_pretrained_av_encoders()
```

### `extract_av_embeddings_for_clip` {#fn-extract_av_embeddings_for_clip}

```python
al.extract_av_embeddings_for_clip(video_path, clap_processor, clap_model, videomae_processor, videomae_model, n_frames=16)
```

Estrae gli embedding audio e video normalizzati di un singolo clip.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `video_path` | str or pathlib.Path | Obbligatorio | Percorso del file video locale. |
| `clap_processor` | transformers.ClapProcessor | Obbligatorio | Processore CLAP restituito da load_pretrained_av_encoders. |
| `clap_model` | transformers.ClapModel | Obbligatorio | Encoder CLAP su CPU, in modalità di valutazione. |
| `videomae_processor` | transformers.VideoMAEImageProcessor | Obbligatorio | Processore VideoMAE restituito da load_pretrained_av_encoders. |
| `videomae_model` | transformers.VideoMAEModel | Obbligatorio | Encoder VideoMAE su CPU, in modalità di valutazione. |
| `n_frames` | int | `16` | Numero di fotogrammi richiesti per ciascun video; usare un valore positivo compatibile con il modello VideoMAE. |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: (e_audio, e_video), due vettori float32: 512 e 384 componenti con i modelli predefiniti. L’audio silenzioso restituisce un vettore nullo; gli altri embedding sono normalizzati L2.

#### Note

L’audio è decodificato alla frequenza attesa da CLAP, per un massimo di 10 secondi. VideoMAE analizza n_frames fotogrammi distribuiti sul video; il suo embedding è la media dei token spazio-temporali. Richiede ffmpeg, ffprobe, PyTorch e gli encoder su CPU.

#### Esempio

```python
e_audio, e_video = al.extract_av_embeddings_for_clip("clip.avi", *encoders)
```

### `prepare_ucf_embeddings` {#fn-prepare_ucf_embeddings}

```python
al.prepare_ucf_embeddings(dataset_dir=None, output_dir=None, only_with_audio=True, n_frames=16)
```

Estrae e salva gli embedding CLAP e VideoMAE dei clip UCF101.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `dataset_dir` | str or pathlib.Path or None | `None` | Radice delle cartelle train/val/test; None usa al.UCF_SUBSET_DIR (datasets/UCF101_subset). |
| `output_dir` | str or pathlib.Path or None | `None` | Cartella in cui scrivere embedding e provenienza; None usa al.AV_MATERIALS_DIR (lab-2026/materiali/06-fusione-av). |
| `only_with_audio` | bool | `True` | Se True, mantiene solo i file in cui ffprobe rileva sia una traccia video sia una traccia audio. |
| `n_frames` | int | `16` | Numero di fotogrammi richiesti per ciascun video; usare un valore positivo compatibile con il modello VideoMAE. |

#### Risultato

- **pathlib.Path**: Percorso di embeddings_ucf_av.npz. L’archivio contiene audio, video, labels, splits, video_ids e files; provenienza_ucf.json registra modelli, dimensioni e nomi delle classi.

#### Note

Scansiona i file AVI nelle cartelle train/val/test, poi carica gli encoder dai percorsi predefiniti. Scrive nella cartella di destinazione e sostituisce gli archivi omonimi. Richiede almeno un clip, ffmpeg, ffprobe, PyTorch, Transformers e i pesi VideoMAE locali; CLAP può essere scaricato se manca.

#### Esempio

```python
archivio = al.prepare_ucf_embeddings(only_with_audio=True, n_frames=16)
```

### `load_ucf_embeddings` {#fn-load_ucf_embeddings}

```python
al.load_ucf_embeddings(materials_dir=None)
```

Legge gli embedding audio-video UCF101 e i metadati di provenienza.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `materials_dir` | str or pathlib.Path or None | `None` | Cartella dell’archivio e dei metadati; None usa al.AV_MATERIALS_DIR. |

#### Risultato

- **dict**: Chiavi audio, video, labels, splits, video_ids, files, class_names_en, class_names_it e meta. Le righe di audio e video corrispondono agli stessi clip e allo stesso ordine delle etichette.

#### Note

Se embeddings_ucf_av.npz non esiste, avvia automaticamente prepare_ucf_embeddings(output_dir=base) usando dataset e modelli predefiniti. Se l’archivio esiste, legge i materiali senza caricare gli encoder. provenienza_ucf.json deve essere presente insieme all’archivio.

#### Esempio

```python
import numpy as np
data = al.load_ucf_embeddings()
fused = np.concatenate([data["audio"], data["video"]], axis=1)
```

### `build_fusion_mlp` {#fn-build_fusion_mlp}

```python
al.build_fusion_mlp(input_dim, num_classes, hidden_dim=128, dropout=0.3)
```

Costruisce il classificatore MLP per feature audio, video o concatenate.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `input_dim` | int | Obbligatorio | Numero di feature per esempio: 512 per CLAP, 384 per VideoMAE-small, 896 per la concatenazione dei due modelli predefiniti. |
| `num_classes` | int | Obbligatorio | Numero di classi. Le etichette intere devono essere comprese tra 0 e num_classes - 1. |
| `hidden_dim` | int | `128` | Numero di unità nello strato nascosto. |
| `dropout` | float | `0.3` | Probabilità di dropout durante l’addestramento. |

#### Risultato

- **torch.nn.Sequential**: Rete non addestrata: Linear(input_dim, hidden_dim), ReLU, Dropout(dropout), Linear(hidden_dim, num_classes). L’uscita contiene logits, senza softmax.

#### Note

Richiede PyTorch. Gli embedding audio e video sono normalizzati separatamente prima dell’eventuale concatenazione; questa funzione non normalizza i dati.

#### Esempio

```python
net = al.build_fusion_mlp(input_dim=896, num_classes=7)
```

### `train_mlp_classifier` {#fn-train_mlp_classifier}

```python
al.train_mlp_classifier(X_train, y_train, X_val, y_val, num_classes, hidden_dim=128, dropout=0.3, lr=0.001, weight_decay=0.01, epochs=100, seed=42)
```

Addestra un MLP e seleziona il checkpoint sulla validazione.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `X_train` | numpy.ndarray | Obbligatorio | Matrice delle feature di training, di forma (esempi, input_dim), convertita in float32. |
| `y_train` | array_like | Obbligatorio | Etichette intere del training, nello stesso ordine di X_train. |
| `X_val` | numpy.ndarray | Obbligatorio | Matrice delle feature di validazione, con lo stesso numero di colonne del training. |
| `y_val` | array_like | Obbligatorio | Etichette intere della validazione, nello stesso ordine di X_val. |
| `num_classes` | int | Obbligatorio | Numero di classi. Le etichette intere devono essere comprese tra 0 e num_classes - 1. |
| `hidden_dim` | int | `128` | Numero di unità nello strato nascosto. |
| `dropout` | float | `0.3` | Probabilità di dropout durante l’addestramento. |
| `lr` | float | `0.001` | Learning rate dell’ottimizzatore AdamW. |
| `weight_decay` | float | `0.01` | Coefficiente di weight decay dell’ottimizzatore AdamW. |
| `epochs` | int | `100` | Numero di epoche; ogni epoca usa l’intero training set in un solo batch. |
| `seed` | int | `42` | Seed impostato per PyTorch e NumPy. |

#### Risultato

- **(torch.nn.Module, dict)**: Modello con i pesi del miglior checkpoint, in modalità eval(), e storico con train_loss, val_loss, train_acc, val_acc (una voce per epoca).

#### Note

Richiede PyTorch. Usa AdamW e cross-entropy, con un aggiornamento full-batch per epoca. Seleziona la massima accuracy di validazione e, a parità, la minima loss di validazione; il test non viene usato. Reimposta i seed globali di PyTorch e NumPy. Le feature non sono normalizzate dalla funzione.

#### Esempio

```python
net, history = al.train_mlp_classifier(X_train, y_train, X_val, y_val, num_classes=7)
```

### `predict_mlp` {#fn-predict_mlp}

```python
al.predict_mlp(model, X)
```

Calcola classi predette e probabilità softmax con un MLP addestrato.

#### Parametri

| Parametro | Tipo | Valore predefinito | Descrizione |
|---|---|---|---|
| `model` | torch.nn.Module | Obbligatorio | MLP addestrato su CPU; la funzione lo imposta in modalità di valutazione. |
| `X` | array_like | Obbligatorio | Matrice delle feature da classificare, di forma (esempi, input_dim). |

#### Risultato

- **(numpy.ndarray, numpy.ndarray)**: (y_pred, probs): etichette argmax di forma (esempi,) e probabilità softmax di forma (esempi, num_classes).

#### Note

Richiede PyTorch. Converte X in float32 su CPU e lascia il modello in modalità eval(). Le probabilità softmax sono i punteggi del modello, senza una calibrazione aggiuntiva.

#### Esempio

```python
predicted, probabilities = al.predict_mlp(net, X_test)
```

