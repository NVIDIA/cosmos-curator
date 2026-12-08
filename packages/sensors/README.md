# Cosmos Curator Sensors

Read heterogeneous sensor data from multiple file formats through a common data
model. Work with each stream independently or align streams on a timeline you
define for sensor fusion.

The standalone package requires Python 3.13 and uses the `cosmos_curator.sensors`
import path.

## Install

Download a `cosmos_curator_sensors-*.whl` asset from
[GitHub Releases](https://github.com/NVIDIA/cosmos-curator/releases) when available,
or build the wheel from source below. Install it in an environment without the
full Curator distribution. Both packages contain the same sensor files, so
uninstalling one in a shared environment can break the other.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install ./cosmos_curator_sensors-VERSION-py3-none-any.whl
```

Replace `VERSION` with the version in the downloaded filename.
The default install includes nCore for calibration. On Linux, pip can select a
PyTorch build that brings in CUDA libraries.

## Use the library

Start with [decoding a frame from a local MP4](https://github.com/NVIDIA/cosmos-curator/blob/main/docs/curator/guides/composable-sensors.md#camera-frames).
For recordings with protobuf GPS, IMU, or ego trajectory messages, see
[reading measurements from MCAP](https://github.com/NVIDIA/cosmos-curator/blob/main/docs/curator/guides/composable-sensors.md#protobuf-measurements).
The guide also covers timestamp fields, clocks, sampling, and calibration.
Use the guide at the matching release tag when working with an older wheel.

## Build from source

From the repository root:

```bash
pixi run -e tools python tools/build_sensors_package.py
```

The build stages tracked sensor files from the working tree and uses the
Git-derived version. It writes a source archive and a wheel built from that
archive to `dist/sensors/`. To override the version, set
`SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COSMOS_CURATOR_SENSORS`.
