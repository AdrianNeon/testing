# MFCC + BiLSTM + CTC: Exam Study Guide

This guide explains the local project’s two main Python files:

- `train_ctc.py` prepares the recordings, trains the speech recognizer, prints training metrics, and saves a checkpoint.
- `evaluate_ctc.py` loads that checkpoint and evaluates it on recordings that were held out from training.

The code excerpts below come from those local scripts. In this GitHub repository, this guide is uploaded by itself under `deep_learning/`; the scripts, recordings, and checkpoint are not included in the repository.

## 1. Project layout

This tree shows the local training project layout used for the examples; it is not the contents of the GitHub `deep_learning/` folder.

```text
.
├── train_ctc.py
├── evaluate_ctc.py
├── requirements.txt
├── recordings_data/
│   ├── train/                 # 404 training WAV files and matching TXT labels
│   ├── test/                  # 22 held-out WAV files and matching TXT labels
│   ├── train_manifest.csv    # audio_path,transcript rows for training
│   └── test_manifest.csv     # audio_path,transcript rows for evaluation
└── checkpoints/
    └── ctc_mfcc_lstm.pt      # saved model checkpoint
```

The manifest is an index: each row pairs one recording with the text spoken in it. Paths in these manifests are relative to the manifest file.

**Important for this dataset:** the training labels contain five transcript variants, including `天地玄黄，宇宙洪荒。`. The model is trained to transcribe all five variants. The labels include the final Chinese full stop, so it is part of the text target.

## 2. The full data and training flow

```text
WAV + transcript
      ↓
Dataset reads audio and creates MFCC features
      ↓
DataLoader forms batches and pads different-length recordings
      ↓
BiLSTM reads feature frames; Linear scores characters per frame
      ↓
CTC loss compares frame scores with the transcript
      ↓
backward() calculates gradients; Adam updates model parameters
      ↺ repeat for every batch and every epoch
```

## 3. Character vocabulary

The neural network consumes numeric class IDs rather than Chinese strings. `make_vocabulary()` creates the two conversions used by the program:

```python
def make_vocabulary(transcripts):
    chars = sorted({char for text in transcripts for char in text})
    char_to_id = {char: i + 1 for i, char in enumerate(chars)}
    id_to_char = {i: char for char, i in char_to_id.items()}
    return char_to_id, id_to_char
```

- `char_to_id` converts transcript characters to integer targets for training.
- `id_to_char` converts predicted class IDs back to readable characters.
- IDs start at `1`. ID `0` is reserved as the **CTC blank** class.

The model has `len(char_to_id) + 1` output classes because the character classes need one additional class for blank.

## 4. Dataset: loading one recording at a time

`SpeechDataset` is a PyTorch `Dataset`. Its job is to return an audio feature sequence and its transcript for a requested row.

### Reading one row from the manifest

```python
with self.manifest.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        audio = Path(row["audio_path"].strip())
        if not audio.is_absolute():
            audio = self.manifest.parent / audio
        transcript = (row.get("transcript") or "").strip() or default_transcript
        self.rows.append((audio.resolve(), transcript))
```

The CSV provides the audio path and the correct transcript. Relative paths are resolved against the folder containing the CSV. If a transcript cell is empty, the configured default transcript is used.

### The three standard Dataset methods

```python
def __len__(self):
    return len(self.rows)

def __getitem__(self, index):
    path, transcript = self.rows[index]
    waveform, sr = load_pcm_wav(path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if sr != self.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
    features = self.mfcc(waveform).squeeze(0).transpose(0, 1).contiguous()
    target = torch.tensor([self.char_to_id[c] for c in transcript], dtype=torch.long)
    return features, target, transcript
```

- `__init__()` runs once to read the manifest and prepare the MFCC transform.
- `__len__()` tells PyTorch the number of examples.
- `__getitem__(index)` prepares and returns one example when the DataLoader requests it.
- `waveform` is the sound signal. The code makes it mono and resamples it to the configured sample rate if necessary.
- `features` is shaped like `[frames, 40]`: one row per moment in time and 40 MFCC measurements per row.
- `target` is the transcript converted into character IDs.

### PCM WAV loader

```python
with wave.open(str(path), "rb") as wav:
    channels = wav.getnchannels()
    width = wav.getsampwidth()
    sample_rate = wav.getframerate()
    raw = wav.readframes(wav.getnframes())
```

`load_pcm_wav()` reads uncompressed PCM samples without relying on TorchCodec. It converts samples into floating-point PyTorch tensors, then returns `[channels, samples]` and the sample rate. The current recordings are mono, 16 kHz PCM WAV files.

## 5. MFCC feature extraction

The transform is configured in the dataset constructor:

```python
self.mfcc = torchaudio.transforms.MFCC(
    sample_rate=sample_rate,
    n_mfcc=n_mfcc,
    melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 64},
)
```

MFCC turns the raw waveform into a smaller set of frequency-related features. Here:

- `n_mfcc=40`: retain 40 coefficients for each frame.
- `n_fft=400`: analyze 400 samples at a time, which is 25 ms at 16 kHz.
- `hop_length=160`: move forward 160 samples between frames, or 10 ms at 16 kHz.
- `n_mels=64`: use 64 Mel frequency bands as an intermediate representation.

An intuitive description: MFCC turns a long sound wave into a sequence of compact snapshots of its changing sound characteristics.

## 6. DataLoader and variable-length batches

Recordings have different durations, but a batch is represented as a rectangular tensor. `collate_batch()` pads the shorter feature sequences and records their true lengths:

```python
input_lengths = torch.tensor([x.size(0) for x in features], dtype=torch.long)
target_lengths = torch.tensor([x.numel() for x in targets], dtype=torch.long)
padded_features = nn.utils.rnn.pad_sequence(features, batch_first=True)
flat_targets = torch.cat(targets)
return padded_features, input_lengths, flat_targets, target_lengths, list(transcripts)
```

- `padded_features`: batch of MFCC sequences, with zeros added after shorter recordings.
- `input_lengths`: number of real audio frames in each recording.
- `flat_targets`: all character IDs joined together in the format used by CTC.
- `target_lengths`: number of target characters for each recording.

Lengths are essential: they tell the model and CTC which positions are real and which positions were only added for batching.

## 7. Model structure: bidirectional LSTM plus Linear

The architecture is defined by `CTCRecognizer`:

```python
self.lstm = nn.LSTM(
    input_size=n_mfcc,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True,
    bidirectional=True,
    dropout=0.2 if num_layers > 1 else 0.0,
)
self.classifier = nn.Linear(hidden_size * 2, num_classes)
```

- **LSTM** processes the feature frames in time order and learns patterns across them.
- **Bidirectional** means it reads in both directions: forward and backward.
- **Linear** maps each LSTM output to scores for every character class and the blank class.
- The Linear input has `hidden_size * 2` because the two LSTM directions are combined.
- **Dropout** randomly disables some internal signals during training to discourage over-reliance on a few signals.

The updated `forward()` packs sequences so the backward LSTM does not treat padding as real audio:

```python
packed = pack_padded_sequence(
    features,
    lengths.detach().cpu(),
    batch_first=True,
    enforce_sorted=False,
)
packed_encoded, _ = self.lstm(packed)
encoded, _ = pad_packed_sequence(
    packed_encoded,
    batch_first=True,
    total_length=features.size(1),
)
return self.classifier(encoded)
```

`pack_padded_sequence()` tells the LSTM each recording’s real length. `pad_packed_sequence()` restores a regular batch shape after the LSTM. This changes how padding is handled; it does not change the learned LSTM or Linear layer sizes.

## 8. CTC loss and decoding

### CTC loss

The model produces a score for each class at every audio frame. The transcript has far fewer positions than the audio, and the exact time at which each character occurs is unknown. CTC handles the possible alignments between those frame scores and the transcript.

```python
criterion = nn.CTCLoss(blank=0, zero_infinity=True)
log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
loss = criterion(log_probs, targets, input_lengths, target_lengths)
```

CTC expects scores shaped `[time, batch, classes]`, which is why the code transposes the model output. `blank=0` matches the reserved blank ID. `zero_infinity=True` sets impossible infinite losses to zero; impossible alignments can happen if an input sequence is too short for its target.

### Greedy decoding

```python
best = log_probs.argmax(dim=-1)
if token != 0 and token != previous:
    sequence.append(id_to_char[token])
```

Greedy decoding chooses the highest-scoring class at each frame, removes blank tokens, and collapses repeated neighboring tokens. For example, a path like `blank, 天, 天, blank, 地` becomes `天地`.

## 9. The training loop: the most important exam section

This is the forward pass, loss calculation, and parameter update in `run_epoch()`:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features, input_lengths)
log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
loss = criterion(log_probs, targets, input_lengths, target_lengths)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
optimizer.step()
```

Memorize this order:

1. **Clear old gradients** with `zero_grad()`.
2. **Forward pass:** model predicts `logits` from features.
3. **Calculate loss:** compare predictions with target text using CTC.
4. **Backward pass:** `loss.backward()` calculates gradients showing how parameters contributed to the error.
5. **Clip gradients:** limit excessively large updates.
6. **Update parameters:** `optimizer.step()` applies Adam’s update.

If `zero_grad()` is omitted, gradients accumulate between batches. If `backward()` is omitted, gradients are not calculated. If `optimizer.step()` is omitted, weights do not update.

The model is in training mode when an optimizer is supplied; evaluation mode disables gradient calculation:

```python
training = optimizer is not None
model.train(training)
with torch.set_grad_enabled(training):
    # forward pass and loss
```

## 10. Metrics: what should improve?

The script reports `loss` and `train_CER` after each epoch.

- **CTC loss:** prediction error used by training. It should generally trend downward.
- **CER (character error rate):** character edits divided by reference characters. It should generally trend downward too.
- **Approximate character accuracy:** this project prints `100% - CER` during evaluation. It should generally trend upward, but it is only an approximation.

An epoch is one complete pass through the training set. Batch size 8 means the 404 examples are split into batches of up to eight.

Training curves can wobble; they are not guaranteed to improve at every epoch. If the examiner asks for increasing performance, explain that accuracy should generally increase while loss and CER generally decrease. Do not fake or edit metric values to force a monotonic curve.

The reported training CER is measured on training examples. It is not an independent measure of performance on unseen audio. Use a separate validation set while tuning and keep the test set for a final check.

## 11. What can change if the model structure is fixed?

If the instructor says not to alter the model structure, preserve the LSTM and Linear definitions. If allowed, you can still tune training settings such as:

- `--epochs`: how many passes through the training examples.
- `--batch-size`: how many examples are processed per update.
- `--lr`: Adam’s learning rate, which controls update size.
- Data quality and transcript correctness.

The learning rate is especially important. Too high can make loss unstable; too low can make learning slow. More epochs may improve training scores but can also cause overfitting, where training improves while unseen-data performance gets worse.

Example training command that writes a separate checkpoint:

```bash
.venv/bin/python train_ctc.py \
  --manifest recordings_data/train_manifest.csv \
  --epochs 50 \
  --batch-size 8 \
  --lr 0.001 \
  --output checkpoints/exam-run.pt
```

Using a new `--output` path keeps the previous checkpoint intact.

## 12. `evaluate_ctc.py`: held-out evaluation

The evaluation script loads the checkpoint and reconstructs the same model configuration:

```python
checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
model = CTCRecognizer(
    checkpoint["n_mfcc"],
    len(char_to_id) + 1,
    checkpoint["hidden_size"],
    checkpoint["num_layers"],
    checkpoint.get("use_packed_sequences", False),
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
```

Then it loads `test_manifest.csv`, calculates loss and CER without an optimizer, and prints the results:

```python
loss, cer = run_epoch(
    model, loader, criterion, device,
    optimizer=None,
    id_to_char=id_to_char,
)
print(f"Test CER: {cer:.3f} ({cer:.1%})")
print(f"Approx. character accuracy (100% - CER): {1.0 - cer:.1%}")
```

The test set must not be used to train the model. Repeatedly tuning based on test results makes it less independent as a final check. Also, `100% - CER` is not the percentage of whole sentences that were exactly correct; this script does not calculate exact-sentence accuracy.

Run evaluation with:

```bash
.venv/bin/python evaluate_ctc.py
```

## 13. Short exam answer

> “The Dataset reads each WAV and its transcript, then extracts MFCC features. The DataLoader batches recordings and provides lengths because recordings can differ in duration. A bidirectional LSTM learns patterns over the feature sequence, and a Linear layer scores each character class per frame. CTC loss learns the alignment between those frame scores and the transcript without character timestamps. During training, backpropagation calculates gradients and Adam updates the parameters. I expect training loss and CER to generally decrease; performance should be checked on separate held-out recordings.”

## 14. Official study links

- [PyTorch: Datasets and DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [Torchaudio: MFCC transform](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.MFCC.html)
- [PyTorch: LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [PyTorch: CTC loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html)
- [PyTorch: Adam optimizer](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)
- [PyTorch: Optimizing model parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
