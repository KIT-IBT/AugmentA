# Testing Setup for AugmentA

Tests run inside the headless Docker image (no VNC/desktop), which is much faster than the VNC image.
See [docker/README.md](../docker/README.md) for building the images.

## Prerequisites
- Docker with Docker Compose
- A built headless image:
  - Apple Silicon: `docker build -f docker/Dockerfile-headless-arm64 -t augmenta_headless_arm64_image docker`
  - x86_64: `docker build -f docker/Dockerfile-headless -t augmenta_headless_image docker`
- Optional: `export AUGMENTA_DATA_DIR=/path/to/your/data` (mounted at `/headless/data`, defaults to a `data` folder next to the repository)

## Running Tests
Run from the repository root. The repository is mounted at `/headless/augmenta`, so code changes are picked up
without rebuilding the image.

Apple Silicon (native, fastest):
```bash
docker compose -f docker/Docker-compose-headless.yml run --rm augmenta_headless_arm64 pytest -v -s
```

x86_64 (pinned dependency versions, use this when results must match the reference outputs exactly):
```bash
docker compose -f docker/Docker-compose-headless.yml run --rm augmenta_headless pytest -v -s
```

Select a subset by passing a path, e.g. only the unit tests:
```bash
docker compose -f docker/Docker-compose-headless.yml run --rm augmenta_headless_arm64 pytest tests/Atrial_LDRBM
```

**Command options**:
- `-v` (verbose): Shows detailed test output including individual test names
- `-s` (no capture): Displays print statements and logging output during test execution

## Inspecting Test Output
Pytest writes outputs to a temporary directory inside the container, which is removed with `--rm`.
To keep them, write them to the mounted repository or data directory with `--basetemp`:
```bash
docker compose -f docker/Docker-compose-headless.yml run --rm augmenta_headless_arm64 \
    pytest tests/test_integration.py --basetemp=/headless/data/pytest_output
```
The files are then available on your machine in `$AUGMENTA_DATA_DIR/pytest_output`.

## Troubleshooting
### Tests not found or import errors
- Run the command from the repository root so the relative compose path and the repository mount resolve
- Ensure the submodules are checked out: `git submodule update --init --recursive`

### Image not found
- Build the image first (see Prerequisites); the image names must match those in `docker/Docker-compose-headless.yml`
