# Noise Suppression Benchmark

Made in Vancouver, Canada by [Picovoice](https://picovoice.ai)

This repo is a minimalist and extensible framework for benchmarking different noise suppression engines on 16kHz
monaural speech data across varying signal-to-noise ratios.

## Table of Contents

- [Data](#data)
- [Metrics](#metrics)
- [Engines](#engines)
- [Usage](#usage)
- [Results](#results)

## Data

The only currently implemented dataset is the `synthetic, no reverb` part of the test set of the first installment of
the Microsoft deep noise suppression challenge at Interspeech 2020. It consists of 150 noisy files across various SNR
levels as well as their clean reference files. The data is available
[here](https://github.com/microsoft/DNS-Challenge/tree/interspeech2020/master/datasets/test_set/synthetic/no_reverb)
within Microsoft's [DNS-Challenge repository](https://github.com/microsoft/DNS-Challenge).

Either clone the whole repo and switch to the `interspeech2020/master` branch, or run the following commands in a new
directory to sparsely check out the required files:

```console
git init
git remote add -f origin git@github.com:microsoft/DNS-Challenge.git
git sparse-checkout init
git switch interspeech2020/master
git sparse-checkout set datasets/test_set/synthetic/no_reverb
```

The `--data-folder` argument required for this benchmark needs to be set to
`/PATH/TO/DNS-Challenge/datasets/test_set/synthetic/no_reverb`.

## Metrics

### Short-Term Objective Intelligibility (STOI)

The STOI metric is a simple intrusive metric that quantifies the similarity between the denoising output and the clean
reference. The metric is a value between 0 and 1, where 1 means that the denoising result is exactly equal to the
reference.

### Real-Time Factor

Real-time factor (RTF) is the ratio of CPU (processing) time to the length of the input speech file. A noise suppression
engine with lower RTF is more computationally efficient.

## Engines

- [Mozilla RNNoise](https://github.com/xiph/rnnoise)
- [Picovoice Koala](https://github.com/Picovoice/koala)

## Usage

This benchmark has been developed and tested on `Ubuntu 22.04` using `Python 3.12`.

- Install [FFmpeg](https://www.ffmpeg.org/)
- Download the data
- Install the requirements:

```console
pip3 install -r requirements.txt
```

In the following commands, replace `${DATASET}` with one of the supported datasets and `${DATA_FOLDER}` with the path
to the dataset folder. See [Data](#data) for details.

### Remix at a specific SNR

In order to remix the dataset at a specific signal-to-noise ratio (SNR), add `--remix-snr-db ${SNR_DB}` to the
arguments to `python3 benchmark.py` and replace `${SNR_DB}` with your SNR in dB.

The mixer separates the clean data from the noise, scales the noise, and mixes them together again. The scaling is done
in such a way that

$$ \frac{\mathrm{power}(\mathrm{clean})}{\mathrm{power}(\mathrm{noise})} = 10^{\mathrm{SNR\_DB} / 10}. $$

To compute the $\mathrm{power}$ of a signal, we divide it into frames of 512 samples and take the sum of squared samples
in each frame. The $\mathrm{power}$ is then defined as the maximum frame-wise sum of squares in any frame.

### Mozilla RNNoise Instructions

Clone and build [RNNoise](https://github.com/xiph/rnnoise). The model is downloaded as part of the build:

```console
sudo apt install build-essential autoconf automake libtool wget
git clone https://github.com/xiph/rnnoise.git
cd rnnoise
git checkout 70f1d256acd4b34a572f999a05c87bf00b67730d
./autogen.sh
./configure --enable-x86-rtcd --disable-shared
make
```

Then run the following command from the root of this repository, replacing `${RNNOISE_FOLDER}` with the path to the root
folder of the RNNoise repository.

```console
python3 benchmark.py \
--engine mozilla_rnnoise \
--dataset ${DATASET} \
--data-folder ${DATA_FOLDER} \
--rnnoise-demo-path ${RNNOISE_FOLDER}/examples/rnnoise_demo
```

Note that since RNNoise operates at 48kHz, this benchmark internally resamples the audio. It also compensates for the
delay of RNNoise, so that the output is aligned with the clean reference.

### Picovoice Koala Instructions

Replace `${PICOVOICE_ACCESS_KEY}` with your AccessKey obtained from [Picovoice Console](https://console.picovoice.ai/).

```console
python3 benchmark.py \
--engine picovoice_koala \
--dataset ${DATASET} \
--data-folder ${DATA_FOLDER} \
--picovoice-access-key ${PICOVOICE_ACCESS_KEY}
```

## Results

### STOI on the original dataset

|          Engine           | Interspeech2020 |
|:-------------------------:|:---------------:|
| Original (no enhancement) |      0.915      |
|      Mozilla RNNoise      |      0.946      |
|      Picovoice Koala      |      0.960      |

### STOI on the remixed dataset at varying SNRs

![](results/plots/interspeech2020_bar_plot.png)

### RTF

Measurement is carried out on an `Ubuntu 22.04.3 LTS` machine with AMD CPU (`AMD Ryzen 9 5900X (12) @ 3.70GHz`), 64 GB
of RAM, and NVMe storage. Both engines run on a single CPU thread.

|     Engine      | RTF  |
|:---------------:|:----:|
| Mozilla RNNoise | 0.01 |
| Picovoice Koala | 0.01 |
