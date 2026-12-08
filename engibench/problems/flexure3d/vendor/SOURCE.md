# Copy of flexure_to

`flexure_to` is the simulator and optimiser behind the problem `Flexure3D`. This folder holds
a copy of its Python package, so that the problem needs no other checkout.

| | |
| --- | --- |
| Repository | `https://github.com/IDEALLab/TO_fixtures` |
| Tag | `v1.5.2` |
| Commit | `0d5d1b67258dc0ead72a80307a9864906cd891de` |
| Copied | the package `flexure_to/`, `LICENSE`, `LICENSE-GPL-3.0` and `THIRD_PARTY_NOTICES.md` |
| Changes | none |

**Licence:** MIT, except `flexure_to/mma.py`, which is GPL-3.0. `THIRD_PARTY_NOTICES.md` has the
details. EngiBench as a whole is GPL-3.0, which both licences allow.

**Do not edit these files.** The dataset was made with exactly this version, and a test
compares the files with `SHA256SUMS`. To work with another version, set the environment
variable `FLEXURE_TO_FIXTURES_DIR` to a clone of the repository.

To take over a new version, replace the files from its tag and write the checksums anew:

```bash
sha256sum LICENSE LICENSE-GPL-3.0 THIRD_PARTY_NOTICES.md flexure_to/* >SHA256SUMS
```

The reference energies in `../model/reference_energies.json` name the version that they belong
to. With another one they are not used, and `n` = 16, 24 and 32 are solved anew like every other
mesh.
