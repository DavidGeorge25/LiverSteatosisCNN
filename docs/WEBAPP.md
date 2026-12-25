# Steatosis web app

Upload an H&E slide, measure steatosis area with the U-Net, check the outlines, sign, and print a report. It runs on one computer and needs nothing beyond the project's own environment. To put it on a server instead, see [DEPLOY.md](DEPLOY.md).

## Start it

```bash
.venv/bin/python -m mashpath.webapp.server
```

Open http://127.0.0.1:8080. Options:

| Option | Meaning |
|---|---|
| `--slides FOLDER` | list the slides in a folder, so they can be analysed without being copied |
| `--data FOLDER` | where uploads and results are kept (default `outputs/webapp`) |
| `--model FILE` | use this weights file |
| `--port N` | default 8080 |
| `--auth FILE` | ask everyone to sign in; needed before it will answer to anything but localhost |
| `--allow-host NAME` | a host name to answer to, as well as localhost; repeat for more |
| `--behind-proxy` | trust `X-Forwarded-For` and `X-Forwarded-Proto` from the proxy in front |

A whole slide on the lab server, which has no GPU, runs at about 0.42 s a field: a 144-field slide took 61 seconds, so a 1,485-field one is around ten minutes. Single fields sent one at a time are slower per field, 1.16 s against 0.25 s on an M4 laptop, because each one pays the start-up cost on its own; a slide amortises it. The numbers agree to six decimal places on laptop and server: measured on 12 real H&E fields on 23 December 2026, identical steatosis area, droplet count and tissue area. The analysis runs in a queue, not during the request, so the browser is not waiting on it.

On a laptop there is no sign-in: the server answers only on 127.0.0.1, so whoever is at the keyboard is already the owner. Give it `--auth FILE` and it asks for a user name and password instead, and it refuses to start on a reachable address without one. Set a password with:

```bash
.venv/bin/python -m mashpath.webapp.auth auth.json mashai
```

The password is never written down, only a scrypt hash of it. A session is a signed cookie that lasts a week; five wrong passwords from one address shut it out for five minutes.

## Which model it runs

`mashpath/webapp/models.json` lists the models in order of preference, and the app uses the first one whose weights are on the computer. The final model (trained on batches 1 to 8) is first, and it is the one the app runs: its weights were copied from Fir on 19 December 2026 to `models/steatosis_final/best.keras` (sha256 `c30d542d…c555e80`). The model's name and checksum are on every result and report.

If that file is ever missing, the app falls back to cross-validation network 1 and says so. To put it back:

```bash
mkdir -p models/steatosis_final && scp fir:/scratch/davidg25/outputs/unet/final_r8/seed0/best.keras models/steatosis_final/
```

Restart the app. Results already there keep the model they were made with until "Run again". `models/` is not in git, so the weights do not travel with the repository.

## What it was checked against

| Check | Result |
|---|---|
| 36 held-out fields, each with the network that had not seen its batch | 321,401 steatosis pixels against 321,443 in the published run; largest field difference 25 pixels |
| Slide `R22-354_23_ACLY656 NASH4`, final model | 13.584%, against 13.59% published; same 1,485 fields and 93.9 mm² of tissue |
| The same slide, cross-validation network 1 | 13.39% |
| Eight cross-validation networks against the final model, 160 fields of that slide | Dice 0.971 to 0.983; network 1 is the closest |

`tests/test_webapp.py` covers the arithmetic, regions, signing, stopping and restarting, and refused requests, with a stand-in model.

## How it measures

- **Slides** go through `viewer/precompute.py`, the code behind the published numbers: 0.4953 µm per pixel, 512 px fields with at least half tissue, probability 0.5, areas under 150 px dropped.
- **Single images** (PNG, JPEG, flat TIFF) have no glass to find the tissue against, so the whole image is the denominator.
- **Scale** is read from the file. If the file has none the app asks, and does not guess.
- **Excluded areas** leave both the steatosis and the tissue. A droplet is dropped when its centre is excluded.
- **Warnings** (stain, focus, certainty) compare a slide with the training slides. The ranges are in `reference.json`.

## Limits

- Research use only. It is not a medical device.
- There are no user accounts, and a signature is a typed name. It answers only on the computer it runs on. Do not put it on a network without adding a login and HTTPS.
- Below 5% steatosis the outlines agree poorly with the pathologist (Dice 0.26). The app says so on those slides.
- Mouse liver H&E from one scanner. Lung and other organs have to be excluded by hand.
