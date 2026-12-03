# Third-party notices

`flexure_to` is **MIT** (`LICENSE`) with **one GPL-3.0 component**, the optimiser
below (`LICENSE-GPL-3.0`). The boundary is exactly this list.

Because the repository ships that component, the *combined work as distributed* is
GPL-3.0: anyone who passes on `flexure_to/mma.py` passes on a GPL work. Remove or
replace it and the remaining work is MIT — nothing outside the optimiser path
imports it. `docs/licence-decision.md` records why the repository is arranged this
way and what the alternative would have cost.

## GCMMA-MMA-Python

- File: `flexure_to/mma.py`
- Upstream: <https://github.com/arjendeetman/GCMMA-MMA-Python>
- Licence: **GNU General Public License v3.0** (the upstream work is by Krister
  Svanberg, implemented in Python by Arjen Deetman)
- Used for: the method of moving asymptotes that updates the density field. It
  is imported lazily and only on the optimisation path.

This file is the one GPL-3.0 component, and the reason the combined distribution is
GPL-3.0. The modules around it — the finite-element model, the material law, the
solver, the filter, the exporter, the run-file layer and the viewer — are MIT and
do not import it, but they are distributed in the same work, so a redistributor of
the whole tree is bound by the GPL for that combination. If you redistribute this
repository, keep the copyright and attribution in `mma.py` intact and ship this
notice with it.

The three.js build in `viewer/web/kit/vendor/` is MIT licensed and carries its own
header — the same licence as the rest of the tree, so it changes nothing.
