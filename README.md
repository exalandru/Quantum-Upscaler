# Quantum Upscaler

![Upscaler comparing a 480p source with its 4K upscale](assets/screenshots/compare.png)

Quantum Upscaler is a native macOS app that turns low-resolution footage into clean, detailed 4K, 6K or 8K
video, and small or damaged stills into high-resolution images, entirely on your Mac. No account, no cloud, no per-minute
cost: your footage and photos never leave the machine.

For video it chains two restorers you can tune shot by shot:

- **SeedVR2** (3B, 7B, 7B sharp) is a diffusion video restorer that rebuilds detail the source never had: faces, hair,
  fabric, text. It works on whole shots, so detail stays consistent from frame to frame.
- **Hone 1.0** is a fast upscaler with denoise, sharpen and film grain controls, set automatically from the shot or by hand.

For stills (**Image** mode) it adds more models, grouped in the model menu by what they are good at:

- **Generative**: **SeedVR2** and **VOSR 2.0**, a one-step restorer focused on fine structure and text.
- **Photo**: **DRCT-L** (Nomos2 or RealWebPhoto), **DAT-2**, **HAT-L**, **SwinIR-L** and **Real-ESRGAN x4plus**:
  faithful upscalers that sharpen what is there and invent nothing (x4plus gives a smoother, denoised look).
- **Anime**: **Real-CUGAN** (five denoise levels), **Anime Video v3**, **HFA2k** (painted look) and
  **Real-ESRGAN anime 6B**, plus a community group (**AnimeJaNai HD V3**, **4x-AnimeSharp**, **4x-IllustrationJaNai**,
  **AniScale 2**, **Ani4K v2**) whose non-commercial licences are shown before the download. Real-CUGAN, Anime Video v3 and
  AnimeJaNai also work on anime video.
- **Finishing**: **Hone**, which on stills can run its super-resolution step on a small, fast network (*Compact*) or on
  DRCT (*Fine*).

SeedVR2 and Hone work on stills too. Video and image jobs share one render queue.

## What you can do

- **Open a clip and pick a preset** by output resolution (720p, 1080p, 4K, 6K, 8K) and quality: *Fast* (Hone only),
  *Balanced* (SeedVR2 3B), *Detail* (SeedVR2 7B sharp) or *Detail Stable* (*Detail* with temporal stabilisation against
  fine-detail shimmer). Every setting stays editable.
- **Switch to Image mode** with the Video | Image switch in the toolbar, or just drop pictures on the window: any of
  the models above, ×1 to ×4 depending on the model, any size (rendered in tiles), a whole batch at once. Output as
  PNG, TIFF 16-bit, JPEG, HEIC or JPEG 2000, next to the source or in a folder you choose. Five built-in image presets,
  every one ending at ×2: *Fast (Hone Compact)*, *Balanced (Hone Fine)*, *Detail (SeedVR2 7B → VOSR 35%)*,
  *Anime clean (Real-CUGAN)* and *Anime painted (HFA2k)*.
- **Preview a region** of a still at 100% or 200% through the chosen model before rendering the whole image.
- **Compare before you commit**: split view, side by side or A/B between the source, a single preview frame, or any
  finished render of the same shot.
- **Render only the part you need** by setting In and Out points on the filmstrip.
- **Keep motion steady**: optional temporal stabilisation removes the shimmer upscalers can add to fine texture.
- **Finish for your grade**: ProRes 422 HQ in Rec.709, or a flat / DaVinci Wide Gamut Intermediate log output for
  grading, with the original audio kept.
- **Queue as much as you like**: several shots, several versions of one shot, each in its own tab, and images alongside
  them. Upscaler renders them one at a time, keeps your Mac awake, checks memory before starting a job and never overwrites an earlier render.

## Requirements

- A Mac with Apple Silicon (M1 or later) running macOS 14 or newer.
- **Memory**: Hone runs on any Apple Silicon Mac. SeedVR2 needs about 22 GB to render a 480p shot ×2, and more for bigger
  outputs, so 32 GB of memory or more is recommended. Upscaler shows its estimate for every job and warns before one would not
  fit.
- **Disk**: 3 to 9 GB per installed SeedVR2 model, 3.5 GB for VOSR; the photo and anime networks are much smaller (the Models
  sheet shows every size). Video renders are ProRes: plan for large files.

## Install

1. Download `Quantum-Upscaler-1.1.0.dmg`, open it and drag **Quantum Upscaler** onto **Applications**.
2. Upscaler is not notarized yet. The first time, macOS will refuse to open it: go to **System Settings › Privacy & Security** and click **Open Anyway** (shown after the first launch attempt), or clear the quarantine flag once
   with `xattr -dr com.apple.quarantine "/Applications/Quantum Upscaler.app"`.
3. Launch Upscaler and open a video or an image: drag it onto the window or use **File > Open…** (⌘O).

Everything Upscaler needs is inside the app; there is nothing else to install.

## Image mode

![Image mode: a region previewed through SeedVR2 3B ×4, split against the source](assets/screenshots/image-mode.png)

Open pictures in the strip under the viewer, pick a model on the left and turn on **Preview region**: the region you
look at (at 100% or 200%) renders through the model, split against the source. **Add to render queue** adds the selected
images (⌘-click or Shift-click to select several). Output names follow `{name}_{model}_{scale}` and never overwrite an
earlier file.

Still-image output is 8-bit PNG (also JPEG and HEIC; only TIFF 16-bit keeps 16 bits per channel). Transparency is
flattened: a picture with an alpha channel comes back without one, on black. Metadata (EXIF, GPS, IPTC, XMP) is not kept;
the colour profile of an RGB source is.

Stack models like video stages: a still can go through up to four models in one job (each stage reads the previous stage's output),
with a per-stage **Mix** (stage 2 and later) that blends the stage back with the previous result. The built-in preset
*Detail* is SeedVR2 7B ×2 followed by VOSR ×1 at 35 % Mix. A/B and the preview can show any stage's output.

## First run: installing a model

![The Models sheet](assets/screenshots/install-model.png)

Upscaler ships without model weights. Models come from the `quantum-suite` organisation through QuantumStore, the model store
shared with other Quantum apps: a model installed once is available to every app that needs it, and removing it from Upscaler
does not remove it from the others. Open **Models…** in the status bar, pick a model (and, for SeedVR2, a precision). Upscaler
recommends the precision that suits your Mac:

- **q8** stays closest to the original model.
- **q6** is smaller and lighter, and looked the same as q8 in our comparisons.

**Install** downloads the model at that precision into the store and checks every file's SHA-256 against the store's
manifest. A cancelled download resumes where it stopped. Hone (5 MB) installs by itself the first time you use it.

| Model | Download and on disk | Best for |
|---|---|---|
| SeedVR2 3B | 4.16 GB (q8) / 3.33 GB (q6) | Faster renders, the *Balanced* presets |
| SeedVR2 7B | 9.34 GB (q8) / 7.3 GB (q6) | Natural restoration |
| SeedVR2 7B sharp | 9.34 GB (q8) / 7.3 GB (q6) | The most detail, the *Detail* and *Detail Stable* presets |
| Hone 1.0 | 5 MB | Fast upscaling with denoise, sharpen and grain, video and stills |
| VOSR 2.0 | 3.49 GB | Stills: generative, fine structure and text |
| DRCT-L Nomos2 | 113 MB | Stills: faithful ×2 / ×4 |
| DRCT-L RealWebPhoto, DAT-2, HAT-L, SwinIR-L, Real-ESRGAN x4plus | see the Models sheet | Stills: photos, ×2 / ×4 |
| Real-CUGAN, Anime Video v3, HFA2k, Real-ESRGAN anime 6B | see the Models sheet | Anime and illustration, stills (the first two also video) |
| AnimeJaNai HD V3, 4x-AnimeSharp, 4x-IllustrationJaNai, AniScale 2, Ani4K v2 | see the Models sheet | Anime, community models: non-commercial licences, shown before the download |

## Where your files are

| What | Where |
|---|---|
| Video renders | `~/Movies/Quantum Upscaler`, or the folder you choose in Settings or for a single job |
| Image renders | Next to the source, or the folder you choose for the job |
| Models | The shared QuantumStore, used by all Quantum apps (installed from **Models…**) |
| Queue and settings | `~/Library/Application Support/com.exalandru.qu/` |

To remove Upscaler completely, delete the app and that Application Support folder. Models stay in the store for the other apps.

## Models and licences

| Component | Maker | Licence |
|---|---|---|
| [SeedVR2](https://github.com/ByteDance-Seed/SeedVR), official checkpoints converted to MLX, published by the [quantum-suite](https://huggingface.co/quantum-suite) organisation | ByteDance Seed | Apache-2.0 |
| [Real-ESRGAN general x4v3](https://github.com/xinntao/Real-ESRGAN), weights from [mlx-community](https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3) | Xintao Wang | BSD-3-Clause |
| [VOSR](https://github.com/CSWRY/VOSR) 2.0 (with DINOv2), published by [quantum-suite](https://huggingface.co/quantum-suite) | CSWRY | Apache-2.0 |
| [4xNomos2_hq_drct-l](https://huggingface.co/Phips/4xNomos2_hq_drct-l), published by [quantum-suite](https://huggingface.co/quantum-suite) | Philip Hofmann (Phhofm) | CC-BY-4.0 (attribution in the notices) |
| Photo networks: DRCT-L RealWebPhoto v4, DAT-2 RealWebPhoto v4, HAT-L Nomos8k, SwinIR-L real GAN x4, Real-ESRGAN x4plus | Phhofm; the SwinIR authors; Xintao Wang | CC-BY-4.0; Apache-2.0 (SwinIR-L); BSD-3-Clause (x4plus) |
| Anime networks: Real-CUGAN, Anime Video v3, Real-ESRGAN anime 6B, HFA2k | bilibili; Xintao Wang; Phhofm | MIT; BSD-3-Clause; BSD-3-Clause; CC-BY-4.0 |
| Community anime networks: AnimeJaNai HD V3, 4x-AnimeSharp, 4x-IllustrationJaNai | their authors | CC-BY-NC-SA-4.0 (non-commercial), shown before the download |
| Community anime networks: AniScale 2 Compact, Ani4K v2 Compact | their authors | CC-BY-NC-4.0 (non-commercial), shown before the download |

The full notices ship in the app (`Quantum Upscaler.app/Contents/Resources/THIRD-PARTY-NOTICES.md`). Upscaler itself is Apache-2.0 (see
[LICENSE](LICENSE)).

## Building from source

You need Xcode with its Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`) and one more
checkout: the app depends on the shared Swift package QuantumKit, which must sit next to this repository as a sibling
directory `../QuantumKit` (https://github.com/exalandru/Quantum-Kit, clone it there before the first build). The app
package refers to it by that relative path.

```sh
make app       # dist/Quantum Upscaler.app
make install   # copy it to /Applications
make dmg       # dist/Quantum-Upscaler-<version>.dmg
make test      # engine and app test suites
make help      # every target
```

The built app checks for a new version once a day with one request to `api.github.com` (the releases of this project).
To turn it off, open Settings (the gear in the toolbar) and switch off "Tell me when a new version is available"; no
request is made after that.

All media I/O uses the AVFoundation, VideoToolbox, CoreVideo and ImageIO frameworks of macOS, so there is no third-party
media tool to build or bundle. Sources macOS cannot open (MKV, AVI, MXF, TS, DNxHD, ...) are refused with a message that
names the file: convert them to ProRes, H.264 or HEVC first. The app lives in `src/app` and the MLX engine that runs every stage in `src/engine`. The app also ships a command line,
`Quantum Upscaler.app/Contents/MacOS/qu-cli`, with the same queue and model installer (`qu-cli help`).

Parity tests and golden captures need upstream checkpoints: set `QUANTUM_DEV_DATA` to the folder that holds them; without it those tests skip.
