# Publication status

**Do not make this repository public until the open questions below are answered.**

The research was developed jointly. The project files contain no licence, no copyright notice and no
list of authors, so nothing here records who may publish it. The technical notes mention team work.
This page lists what that affects. It is not legal advice, and it does not claim sole authorship.

| Asset | Where | Origin | Status |
|---|---|---|---|
| Simulator environment, training algorithms, original tools | `swarm/`, `train.py`, `evaluate.py`, `analyze.py`, `app.py`, `tests/`, `configs/` | Joint research | Permission needed from every contributor |
| 20 model checkpoints | `checkpoints/*.pt`, `archive/checkpoints/*.pt` | Joint research | Not in Git. Not served by the app |
| Training logs and earlier evaluations | `runs/`, `archive/evaluations/` | Joint research | Permission needed |
| Data served by the studio | `data/studio/` | Derived from the logs and checkpoints | Permission needed: derived from joint work |
| Studio web app, API, learning lab, pipeline, deployment files | `web/`, `server/`, `lab/`, `pipeline/`, `deploy/`, `docker/`, `tests_studio/` | Written for the studio | The owner decides |
| Original package, unmodified | `private/` | Joint research | Never published. Ignored by Git and Docker |

## Before publishing

1. Get written agreement from each contributor for the code, logs and derived results. A short email is enough.
2. Check whether the institution or course where the work began has rules about publishing it.
3. Choose a licence together. Until then the default is "all rights reserved", and the README says so.
4. Agree on credit. Add the names each contributor wants to the README.
5. Decide separately about the weights. The studio works without them.

Putting the studio online also publishes `data/studio/`, so points 1 and 2 apply to deployment as well as to the repository.

## Third-party software

Dependencies keep their own licences. The main ones are PyFlyt (MIT), PyBullet (zlib), PyTorch (BSD-style),
React, three.js and React Three Fiber (MIT), Lucide (ISC), FastAPI (MIT), and IBM Plex fonts (SIL Open Font License 1.1).
