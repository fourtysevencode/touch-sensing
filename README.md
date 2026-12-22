# Touchless Capacitive Gesture Recognition
>An ESP32-based gesture recognition prototype that uses four aluminium-foil capacitive electrodes and machine learning to classify hand movement above a sensing surface. The project investigates how capacitive coupling changes with hand position and how those changes can be used to recognize gestures.

**[Read the full physics project report (PDF)](docs/project-report.pdf)**

![ESP32 capacitive gesture recognition prototype with four aluminium-foil electrodes and live inference interface](docs/prototype.jpeg)

An ESP32-based gesture recognition prototype that uses four aluminium-foil capacitive electrodes and machine learning to classify hand movement above a sensing surface. The project investigates how capacitive coupling changes with hand position and how those changes can be used to recognize gestures.

The current prototype recognizes four gestures: **left, right, clockwise and anticlockwise**. A computer collects sensor readings over USB serial, visualizes them, extracts spatial and temporal features, and trains a classifier that predicts a gesture from a two-second recording.

## Hardware and electrode layout

The sensing surface consists of four approximately 10 × 10 cm aluminium-foil electrodes arranged in a 2 × 2 grid on cardboard, with an intended gap of approximately 2 cm. Each electrode connects to a touch-capable GPIO pin on an ESP32-WROOM-32D development board.

| Electrode | GPIO | Wire colour |
| --- | --- | --- |
| Top left | GPIO14 | Yellow |
| Top right | GPIO32 | Green |
| Bottom left | GPIO27 | Blue |
| Bottom right | GPIO33 | Red |

```text
                 Top
       ┌──────────┬──────────┐
       │ GPIO14   │ GPIO32   │
       │ Yellow   │ Green    │
Left   ├──────────┼──────────┤   Right
       │ GPIO27   │ GPIO33   │
       │ Blue     │ Red      │
       └──────────┴──────────┘
                Bottom
```

The firmware in [`main.py`](main.py) uses MicroPython's `TouchPad` interface to read all four sensors and transmits the readings over serial. Each loop includes a nominal 50 ms delay. Sensor counts generally decrease as a hand increases the effective capacitive coupling of an electrode.

The values are raw sensor counts. Absolute capacitance in farads requires separate calibration. The electrode dimensions, gap, detection distance and noise characteristics require further controlled measurement.

## Project structure

| File or directory | Purpose |
| --- | --- |
| [`main.py`](main.py) | MicroPython firmware running on the ESP32. |
| [`scripts/get_capacitance.py`](scripts/get_capacitance.py) | Reads and parses timestamped measurements from the serial connection. |
| [`scripts/collect.py`](scripts/collect.py) | Captures one labelled recording and appends it to the dataset. |
| [`scripts/collect_all.py`](scripts/collect_all.py) | Captures one trial of each supported gesture. |
| [`data.csv`](data.csv) | Raw labelled sensor recordings. |
| [`scripts/visualize.py`](scripts/visualize.py) | Displays individual gesture trials. |
| [`scripts/visualize_combined.py`](scripts/visualize_combined.py) | Compares opposing directions using overlaid sensor traces. |
| [`docs/graphs/`](docs/graphs/) | Exported PNG graphs organized by gesture and comparison. |
| [`scripts/gesture_features.py`](scripts/gesture_features.py) | Shared preprocessing and temporal and differential feature extraction. |
| [`scripts/train_rotation.py`](scripts/train_rotation.py) | Standalone logistic regression rotation experiment. |
| [`gesture_training.ipynb`](gesture_training.ipynb) | Complete model training, evaluation and export notebook. |
| [`model.pkl`](model.pkl) | Fitted four-gesture classifier and feature scaler. |
| [`scripts/infer.py`](scripts/infer.py) | Live ESP32 inference and prediction from recorded CSV files. |
| [`requirements.txt`](requirements.txt) | Computer-side Python dependencies. |

## Installation

Use Python 3.14 for the computer-side environment. The ESP32 runs MicroPython independently.

Install the dependencies in a virtual environment using `uv`:

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install -r requirements.txt
```

If an existing virtual environment uses a different Python version, create a fresh Python 3.14 environment before installing the dependencies.

The inference window uses Tkinter. On macOS with Homebrew Python, install Tk support matching the Python version in your environment:

```bash
brew install python-tk@3.14
# For a Python 3.15 environment, use python-tk@3.15 instead.
```

### ESP32 setup

1. Connect the electrodes to the GPIO pins shown above.
2. Install MicroPython on the ESP32 and copy the project's `main.py` to the board as `main.py`.
3. Restart the ESP32 and connect it to the computer over USB.
4. Confirm the serial port. The collection scripts currently use `/dev/cu.usbserial-0001` at 115200 baud. Update `scripts/collect.py` if your device uses a different port.

The board continuously streams tab-separated readings in this format:

```text
GPIO32:340    GPIO33:343    GPIO27:351    GPIO14:305
```

## Dataset collection

Record one trial of each supported gesture with:

```bash
python scripts/collect_all.py
```

The recorder provides a three-second countdown before capturing approximately two seconds of data. Perform one gesture during this interval. Each recording is appended to `data.csv`, preserving previous trials.

To record a single gesture, set the gesture in `scripts/collect.py` and run:

```bash
python scripts/collect.py
```

The CSV schema is:

```csv
gesture,timestamp,GPIO32,GPIO33,GPIO27,GPIO14
```

`timestamp` is the elapsed host-side time in seconds since the recording began. Each GPIO column contains a raw capacitive sensor reading. A value of `-1` represents an invalid touch-pad measurement.

### Current dataset

| Gesture | Trials | Sensor rows |
| --- | ---: | ---: |
| Left | 28 | 1,949 |
| Right | 28 | 3,277 |
| Clockwise | 28 | 1,943 |
| Anticlockwise | 28 | 1,946 |
| **Total** | **112** | **9,115** |

The average recorded trial duration is approximately two seconds. The differing row counts reflect variation in the number of serial samples received per recording. At the current snapshot, there are zero `-1` values across the GPIO columns.

## Sensor visualization

The visualization scripts use a centred five-sample moving average. Invalid readings are displayed as gaps, and each trial is smoothed independently.

Individual plots display the four sensor traces and a median-centred left–right differential. Combined plots overlay opposing directions to make their response patterns easier to compare.

```bash
python scripts/visualize.py
python scripts/visualize_combined.py
```

Both scripts save PNG files under `docs/graphs/` before opening the plot windows. Filenames include the gesture and number of trials. Repeated exports receive a numeric suffix to preserve existing images.

### Left versus right

![Overlay of 28 left trials and 28 right trials, showing four GPIO channels and the horizontal differential](docs/graphs/left-vs-right/left-28-trials_vs_right-28-trials.png)

Individual GPIO readings overlap considerably across left and right trials. The horizontal differential in the lower panel tends to move in opposite directions for the two gestures during the central part of a recording. Several atypical traces and larger transient excursions remain visible. The differential gives the classifier a spatial feature that is less dependent on absolute sensor levels.

### Clockwise versus anticlockwise

![Overlay of 28 clockwise trials and 28 anticlockwise trials](docs/graphs/clockwise-vs-anticlockwise/clockwise-28-trials_vs_anticlockwise-28-trials.png)

Clockwise and anticlockwise gestures produce overlapping raw traces and horizontal differential responses. Their differences become more informative when the vertical axis and chronological order of the sensor responses are included. This motivated the temporal and two-axis differential features in the training notebook.

### Individual gesture trials

These earlier graphs show five trials per gesture. Green represents GPIO32, red represents GPIO33, blue represents GPIO27 and gold represents GPIO14. The purple trace shows the median-centred horizontal differential.

| Left | Right |
| --- | --- |
| ![Five left gesture trials](docs/graphs/left/left-5-trials.png) | ![Five right gesture trials](docs/graphs/right/right-5-trials.png) |

| Clockwise | Anticlockwise |
| --- | --- |
| ![Five clockwise gesture trials](docs/graphs/clockwise/clockwise-5-trials.png) | ![Five anticlockwise gesture trials](docs/graphs/anticlockwise/anticlockwise-5-trials.png) |

Earlier comparison graphs are retained to show how the dataset expanded during development.

| Trials per gesture | Horizontal comparison | Rotational comparison |
| ---: | --- | --- |
| 5 | [Left vs right](docs/graphs/left-vs-right/left-5-trials_vs_right-5-trials.png) | [Clockwise vs anticlockwise](docs/graphs/clockwise-vs-anticlockwise/clockwise-5-trials_vs_anticlockwise-5-trials.png) |
| 14 | [Left vs right](docs/graphs/left-vs-right/left-14-trials_vs_right-14-trials.png) | [Clockwise vs anticlockwise](docs/graphs/clockwise-vs-anticlockwise/clockwise-14-trials_vs_anticlockwise-14-trials.png) |
| 20 | [Left vs right](docs/graphs/left-vs-right/left-20-trials_vs_right-20-trials.png) | [Clockwise vs anticlockwise](docs/graphs/clockwise-vs-anticlockwise/clockwise-20-trials_vs_anticlockwise-20-trials.png) |
| 28 | [Left vs right](docs/graphs/left-vs-right/left-28-trials_vs_right-28-trials.png) | [Clockwise vs anticlockwise](docs/graphs/clockwise-vs-anticlockwise/clockwise-28-trials_vs_anticlockwise-28-trials.png) |

## Signal processing and feature extraction

The training notebook and inference script use the same feature extraction code in `scripts/gesture_features.py`.

### Preprocessing

1. Separate the dataset into trials using timestamp resets and gesture label changes.
2. Interpolate invalid readings within each trial and smooth each of the four channels using a five-sample centred moving average.
3. Resample each channel onto 41 evenly spaced points over two seconds, corresponding to a 50 ms grid.
4. Subtract the electrode's median over the opening 150 ms to estimate its baseline-relative response.
5. Divide the baseline-relative trace by its within-trial standard deviation, with a minimum denominator of one count.

This normalizes differences in absolute sensor levels and produces a fixed-length representation for every trial. The opening baseline is an estimate and may already contain motion.

### Horizontal and vertical differentials

Subtracting responses from opposing halves of the sensing array captures spatial variation. For the normalized sensor readings $z_{14}$, $z_{32}$, $z_{27}$ and $z_{33}$, the horizontal and vertical differentials are

$$D_x = \frac{z_{14} + z_{27} - z_{32} - z_{33}}{2}$$

$$D_y = \frac{z_{14} + z_{32} - z_{27} - z_{33}}{2}$$

$D_x$ compares the left and right halves of the array. $D_y$ compares the top and bottom halves. As the hand moves, these signals change over time and describe relative spatial response across the sensing surface.

The plots in `docs/graphs/` use a smoothed, median-centred horizontal differential of raw counts. The training pipeline calculates both axes from normalized readings and uses their temporal relationship.

### Temporal features

Temporal features describe how sensor responses relate to one another throughout a recording. For each of the six possible electrode pairs, the pipeline calculates three features.

| Feature | Meaning |
| --- | --- |
| Peak lag | Time difference between the strongest baseline-relative responses of two signals. |
| Cross-correlation lag | Relative time shift giving the highest cross-correlation within ±750 ms. |
| Signed trajectory score | Sum of consecutive cross-products along the two-channel signal trajectory, capturing its traversal orientation. |

For rotational gestures, the sequence in which electrodes respond is particularly important. The signed trajectory score for two signals $x$ and $y$ is calculated as

$$S = \sum_{t=0}^{N-2}(x_t y_{t+1} - y_t x_{t+1})$$

The sign of this score can help distinguish opposite traversal directions. Applying the same calculation to $D_x$ and $D_y$ captures orientation in the differential signal plane.

### Feature vector

| Feature group | Number of features |
| --- | ---: |
| Six electrode pairs × three temporal features | 18 |
| Temporal relationship between $D_x$ and $D_y$ | 3 |
| Eleven horizontal and eleven vertical differential samples at 200 ms intervals | 22 |
| **Total** | **43** |

Each recording becomes one feature vector, allowing the classifier to learn patterns across the complete motion.

## Model training

Open the training notebook from the project root:

```bash
jupyter lab gesture_training.ipynb
```

Run every cell to inspect the current dataset, calculate the features, compare models, evaluate the selected classifiers and export the final model.

The notebook compares four classifiers using scikit-learn.

| Model | Description |
| --- | --- |
| Random Forest | An ensemble of 500 decision trees. |
| Logistic Regression | Learns weighted combinations of features to estimate gesture probabilities. |
| Linear SVM | Finds a linear decision boundary separating gesture classes. |
| RBF SVM | Uses a nonlinear kernel to model more complex class boundaries. |

### Evaluation procedure

- Reserve the latest seven trials of each gesture for chronological held-out evaluation.
- Use the earlier 21 trials per gesture for stratified five-fold cross-validation and model selection.
- Compare temporal-only features with combined temporal and differential features.
- Fit feature scaling for Logistic Regression and SVM inside each training fold.
- Evaluate the selected model for each task on its reserved trials and report a confusion matrix and classification report.

This uses 84 development trials and 28 held-out trials. Whole recordings are the unit of splitting, so individual samples from a trial remain together.

## Results

For the current 112-trial dataset, Logistic Regression with combined temporal and differential features achieved the highest development cross-validation accuracy for each task. It tied with Linear SVM for horizontal gestures.

| Classification task | Selected model | Development CV accuracy | Held-out accuracy |
| --- | --- | ---: | ---: |
| Left vs right | Logistic Regression | 97.6% | 85.7% (12/14) |
| Clockwise vs anticlockwise | Logistic Regression | 61.9% | 92.9% (13/14) |
| All four gestures | Logistic Regression | 57.1% | 71.4% (20/28) |

### Rotational gesture confusion matrix

Rows represent actual gestures and columns represent predicted gestures.

| Actual / predicted | Anticlockwise | Clockwise |
| --- | ---: | ---: |
| Anticlockwise | 6 | 1 |
| Clockwise | 0 | 7 |

### Four-class confusion matrix

| Actual / predicted | Left | Right | Clockwise | Anticlockwise |
| --- | ---: | ---: | ---: | ---: |
| Left | 4 | 1 | 2 | 0 |
| Right | 0 | 5 | 1 | 1 |
| Clockwise | 1 | 0 | 6 | 0 |
| Anticlockwise | 0 | 1 | 1 | 5 |

Adding the two-axis differential features improved development cross-validation scores relative to temporal electrode-pair features alone. The rotation classifier correctly identified 13 of 14 held-out recordings. The lower development CV accuracy and the small number of test trials indicate that additional independent testing is essential to establish generalization.

After evaluation, the notebook refits each selected classifier on all labelled recordings. It saves the four-class classifier, including its feature scaler, to `model.pkl` using pickle. The saved model expects the same 43 input features used during training.

## Running inference

Connect the ESP32 running `main.py` and run:

```bash
python scripts/infer.py
```

The Tkinter window lets you edit the serial port, click **Capture gesture**, and perform one gesture when the recording prompt appears. It displays the predicted class, estimated probability and a history of recordings. Use **Open CSV** to classify existing recordings without connecting the board. To specify a serial port at startup:

```bash
python scripts/infer.py --port /dev/cu.usbserial-0001
```

You can also run inference from an existing CSV without connecting the board:

```bash
python scripts/infer.py --csv data.csv
```

For terminal-only inference, use `--cli`. The `--once` option captures one live recording in terminal mode.

```bash
python scripts/infer.py --cli --csv data.csv
python scripts/infer.py --cli --once
```

For each recording, inference extracts the same features used during training, selects the stored feature order, and calls the saved model. If the CSV includes gesture labels, the script prints the actual gesture alongside the prediction and estimated probability.

Predictions on all 112 existing trials have been checked against the notebook feature pipeline. Those same recordings were used to fit the exported model. Live inference still requires validation on the physical prototype, and the displayed probabilities have not been independently calibrated.

## Experimental limitations and future work

- **Sampling timing:** timestamps represent serial arrival at the computer. Buffered messages can cluster near the beginning of recordings and distort timing features. Add device-side timestamps and sample sequence numbers for precise timing analysis.
- **Calibration:** measure idle baseline and noise for each electrode and verify their physical mapping independently. Account for changes in environmental coupling and hardware between sessions.
- **Detection range:** measure repeatable responses at fixed hand heights and compare the effects of electrode area, separation and cross-coupling.
- **Data coverage:** record gestures at varied speeds and across independent sessions with a consistent start and explicit idle interval. Randomly interleave gesture types and record session identifiers.
- **Gesture scope:** the model recognizes four classes. Collect stationary or no-gesture recordings to support rejection of unintended movement and investigate additional vertical gestures.
- **Validation:** evaluate on untouched recordings from new sessions and report per-class precision, recall, confusion matrices and recording conditions alongside accuracy.

The project's central experiment investigates the relationship between capacitive coupling, electrode geometry and hand movement. The classifier demonstrates an application of those measurements, and the graphs and labelled recordings provide a basis for further controlled experiments.

---

_made with 💗 from fourtysevencode (Ronak Pal)_
