# Release runbook

`uniray` is published as a source distribution, a pure-Python source/JIT wheel,
Apple-silicon Metal wheels for CPython 3.11–3.13, and one native OptiX
manylinux wheel shared by all supported Python versions. Production publishing
is automated by `.github/workflows/release.yml`: a matching `v*` tag first
triggers version, prior-CI, package, metadata, sdist, wheel-install, and CPU Warp
smoke checks.

The reusable `metal-wheel.yml` workflow builds every native Metal wheel,
installs it into a clean environment, and runs the real Metal test suite with
`UNIRAY_REQUIRE_PREBUILT=1`; a silent JIT fallback therefore fails the release.
A Metal wheel contains an ABI-independent core dylib, a CPython/PyTorch-specific
bridge, and a manifest with the Python tag, exact Torch version, architecture,
deployment target, and native source hash. Its platform tag is
`macosx_26_0_arm64` by default because the current shaders require Metal Shading
Language 4.0. Other systems and Torch versions use the source/JIT wheel and need
Xcode command-line tools.

The reusable `optix-wheel.yml` workflow uses the CUDA 12.8 container to build an
ABI-independent OptiX core and PTX, packages them in a
`manylinux_2_28_x86_64` wheel, and verifies the manifest in a clean install. It
embeds SASS for SM 7.5/8.0/8.6/8.9/9.0 plus compute_75 PTX for forward JIT. One
wheel covers CPython 3.11–3.13 because the core has no Python or Torch ABI
dependency. The universal wheel retains the `nvcc` source fallback.

Before tagging, run the real OptiX path on an OptiX 9.0-compatible GPU against
the exact native wheel built from the release commit:

```bash
export UNIRAY_REQUIRE_PREBUILT=1
export UNIRAY_CACHE_DIR="$(mktemp -d)/uniray-must-stay-empty"
uniray info
uniray compile --backend optix
uniray smoke-test --backend optix
test ! -e "$UNIRAY_CACHE_DIR"
```

Publishing waits for all distribution jobs and then uses GitHub trusted
publishing from the protected `pypi` environment. A successful publish creates
the GitHub Release and attaches the source distribution and all five wheels.

The repository administrator must configure the PyPI trusted publisher once
with owner `unilabsim`, repository `uniray`, workflow `release.yml`, and
environment `pypi`. The GitHub environment must be named `pypi` and remain
protected.

Release procedure:

1. Confirm `CHANGELOG.md` has a section matching `project.version`.
2. Confirm `make check` passes locally and the prebuilt OptiX GPU smoke above passes.
3. Merge the release change and wait for `ci.yml` on the exact main commit.
4. Create and push an annotated matching tag:

   ```bash
   git tag -a v0.2.0 -m "release: uniray 0.2.0"
   git push origin v0.2.0
   ```

5. Inspect the release workflow, PyPI artifacts, and GitHub Release.

Never overwrite a published version. If an artifact is wrong, fix the source
and publish a new version.
