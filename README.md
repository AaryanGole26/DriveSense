# DriveSense

A driver monitor that runs on a laptop webcam, says why it is worried, and does something useful about it.

**[Try it on your own face, in the browser](https://drivesense-app.netlify.app/)** or **[watch the 44-second video](https://aaryan-gole.netlify.app/assets/videos/drivesense-demo.mp4?v=3)**

![A driver nods off at 2:40 am and the overhead sign changes from "Stop and rest" to "Wake up"](docs/demo.gif)

The windscreen shows what the driver sees. The lit patch follows their gaze, shrinks as they look away for too long, and the eyelids close when theirs do. The sign overhead is the alert.

| | |
|---|---|
| ![Plan a stop](docs/plan-a-stop.png) | ![Wake up](docs/wake-up.png) |
| ![Put the phone down](docs/phone.png) | ![Stopping the car](docs/stopping-the-car.png) |
| ![Eyes hidden by sunglasses](docs/sunglasses.png) | ![Easy does it, in traffic](docs/traffic.png) |

## Run it

The quickest way is [the website](https://drivesense-app.netlify.app/): press **Use my camera**. Nothing to install, and the video stays on your device. The first load takes a little while because it downloads the models.

To run it on your computer you need Python 3.10 to 3.13.

```bash
git clone https://github.com/AaryanGole26/DriveSense.git
cd DriveSense
python -m venv venv
venv\Scripts\activate            # macOS or Linux: source venv/bin/activate
pip install -r requirements.txt
python -m drivesense
```

The page opens by itself at `http://localhost:8000`, or the next free port if another app has that one, with eleven simulated situations. Press **Start camera** to use your own face. The first start downloads two MediaPipe models.

| Command | What it does |
|---|---|
| `python -m drivesense --video clip.mp4` | use a video file as the camera |
| `python -m drivesense --check` | run all eleven situations and report pass or fail |
| `python -m pytest` | run the tests (needs `requirements-train.txt`) |
| `python -m drivesense.export_demo` | re-record the situations for the static page |

`drivesense/web` also works on its own on any static host, camera included. The website runs the same Python engine inside the visitor's browser with Pyodide, and the same eye model in JavaScript (99.8% agreement on 3,000 held-out eyes). Video never leaves the device. It leaves out the "tense" check, which only the desktop app has.

## What happens in real situations

| Situation | What DriveSense does |
|---|---|
| Falling asleep at 2:40 am | Forecasts when the driver will be too tired, suggests a stop, sounds an alarm 1 second after the eyes shut |
| Reading a phone | Names the phone; limit is 3.5 s at 50 km/h and above, 6 s below that |
| Collapsing at the wheel | Recognises a slump, counts down 5 s, asks the car to stop, readies a help message |
| Boiling over in traffic | Calm audio and one breathing cue, never an alarm |
| Dark sunglasses | Says it cannot see the eyes and judges by head movement |
| Turning to the back seat repeatedly | Adds up short glances: 10 s in any 30 s |
| Ignoring the warning | Escalates to a countdown, and hands back control when the driver looks up |
| Napping in a lay-by | Stays quiet, then wakes the driver after 15 minutes |
| Singing, mirror checks, naturally narrow eyes | Nothing, on purpose |

Actions on the car (braking, lane keeping, hazards, cooling, help message) are **requests in software**. Nothing is wired to a vehicle and nothing calls anyone.

## What is different about it

- **Learns your face first.** 20 seconds of calibration, then frozen, so drooping lids never become the new normal.
- **Doubts its own network.** If the eye model is unsure about your open eyes on your camera, the engine leans on eye shape instead.
- **Forecasts fatigue.** "At this rate, too tired in about 5 min", and only when the trend is clear.
- **Learns which nudge works on you.** Chime, voice or seat, by Thompson sampling. Alarms always use everything.
- **Explains every alert** with the measurement and the limit it crossed.
- **Private.** Frames are measured and dropped. The trip database has no column that could hold an image. The server only answers this computer.
- **English and Hindi** voice prompts.
- **Finds real rest stops** from OpenStreetMap when it tells you to stop.

## Results

**Eye model**: 17,441 parameters, 40 KB, about 0.05 ms per eye on a server CPU. Trained on the MRL Eye Dataset (84,898 images).

| Test | Balanced accuracy | AUC |
|---|---|---|
| 9 people never seen in training (29,810 images) | **95.3%** | 0.991 |
| ... without glasses | 97.3% | 0.996 |
| ... with glasses | 89.2% | 0.974 |
| Same network, ordinary random split | 98.4% | 0.998 |

The last row is the number most projects would report. It is inflated: many people in MRL appear mostly in one state, so a random split rewards recognising the person.

**Whole pipeline on ordinary webcam frames** (672 labelled frames, two men, from [DDD-Dataset](https://github.com/pritam1984314/DDD-Dataset)):

| | Man 1, 581 frames | Man 2, 91 frames |
|---|---|---|
| Fixed eye-ratio cut-off of 0.25 | 92.6% | 52.5% |
| DriveSense, calibrated | 88.5% | 91.5% |

The fixed cut-off does well on one man and calls 95% of the other's open-eyed frames closed. The closing threshold was chosen while looking at these same frames, so treat them as a sanity check, not a benchmark.

## Limits

- Not a certified safety system. Do not rely on it to keep you awake.
- Fatigue weights and several thresholds are set by hand. `drivesense/config.py` marks which come from Euro NCAP or EU rules and which are ours.
- Glasses cut accuracy noticeably. An ordinary webcam sees nothing at night; a real installation needs an infrared camera.
- "Tense" comes from the v1 expression model, which is weak. It can only trigger comfort, never an alarm. `training/train_expression.py` trains a better one.
- The eleven situations use a simulated driver. They test the logic, not the camera.

## Train it yourself

```bash
pip install -r requirements-train.txt
python -m training.datasets                    # what is available, and what to watch out for
python -m training.datasets fetch mrl
python -m training.train_eye_state --leak-check
python -m training.export_web_model            # the browser's copy of the eye model
python -m training.train_expression            # streams FER-2013 from Hugging Face
python -m training.evaluate_frames path/to/folder   # with Open/ and Closed/ inside
```

See [docs/DATASETS.md](docs/DATASETS.md).

## Layout

```
drivesense/perception/   camera frame to numbers (MediaPipe landmarks, eye model)
drivesense/engine/       numbers to decisions; pure Python, no camera needed
drivesense/simulate.py   the eleven situations
drivesense/server.py     local web app
drivesense/web/          the dashboard
training/                datasets, training, evaluation
legacy/                  the original v1 app
```

## Sources

Euro NCAP [Driver Engagement protocol v1.2](https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf) · EU [2023/2590](https://eur-lex.europa.eu/eli/reg_del/2023/2590/oj) on distraction warnings · Reyner and Horne 1997, [caffeine with a short nap](https://pubmed.ncbi.nlm.nih.gov/9401427/) · [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html). Font: Overpass, based on highway lettering, under the SIL Open Font License.

MIT licensed.
