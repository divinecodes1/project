# Running the RouteGuard training unattended (Kaggle or Colab)

The course allows the Linux workstation, Kaggle or Colab; never the Pi. Kaggle is the better
choice for the six-run grid because "Save & Run All" runs a notebook to the end without a browser
open. Run times are **to be measured**; nothing here is a measured figure.

## Kaggle

1. **Dataset**: zip `data/routeguard_dataset/` (images, labels, manifests, YAML, calib files)
   and upload it as a **private** Kaggle Dataset (it contains team members' images). It appears
   read-only under `/kaggle/input/<dataset-name>/`.
2. **Code**: upload the repo (or just `picar_os/routeguard/contract.py` + `training/`) as a
   second private dataset, or `git clone` a private repo with a Kaggle secret token
   (Add-ons -> Secrets; never paste tokens into a cell).
3. **Notebook settings**: Accelerator GPU (T4 or P100), Internet on, Persistence off.
4. **Cells**:
   ```bash
   !cp -r /kaggle/input/<code-dataset>/project /kaggle/working/project
   %cd /kaggle/working/project
   !pip install -q -r training/requirements.txt
   ```
   Manifests use `./images/...` paths relative to themselves, so only the YAML `path` changes.
   The input directory is read-only, so write the YAMLs into `/kaggle/working`:
   ```python
   import sys; sys.path.insert(0, "/kaggle/working/project")
   from training.dataset_tools import dataset_yaml
   root = "/kaggle/input/<dataset-name>"
   open("/kaggle/working/routeguard.yaml", "w").write(dataset_yaml(root))
   calib = dataset_yaml(root).replace("val: val.txt", "val: calib.txt").replace("train: train.txt", "train: calib.txt")
   open("/kaggle/working/calib.yaml", "w").write(calib)
   ```
   Then:
   ```bash
   !python training/train_grid.py --data /kaggle/working/routeguard.yaml --project /kaggle/working/runs/routeguard --workers 2
   !python training/export_imx500.py --summary /kaggle/working/runs/routeguard/grid_summary.csv \
       --calib /kaggle/working/calib.yaml --data /kaggle/working/routeguard.yaml
   ```
   Kaggle images are Linux x86-64, so the IMX export can run there; if its Python is outside
   3.10-3.12 or Java >= 17 is missing (`!java --version`), run the export on the workstation instead
   (`!apt-get install -y openjdk-17-jre-headless` may work when Internet is on).
5. **Save Version -> Save & Run All (Commit)**. The run continues with the browser closed.
   Outputs in `/kaggle/working` (runs, `grid_summary.csv`, `export_summary.json`, weights,
   `*_imx_model/`) become the version's output; download them from the Output tab.
6. **Session limit**: a Kaggle session has a hard time limit (check the current quota on the
   settings page). If the grid does not fit, split it across versions with `--only`, e.g.
   `--only 0.0005:0 0.0005:10` in one version and the rest in others, and merge the
   `grid_summary.csv` rows (same columns) before `export_imx500.py`.

## Colab

Colab disconnects idle or long sessions, so keep everything on Google Drive and rely on resume:

```python
from google.colab import drive; drive.mount("/content/drive")
%cd /content/drive/MyDrive/routeguard/project
!pip install -q -r training/requirements.txt
!python training/dataset_tools.py yaml --root /content/drive/MyDrive/routeguard/data/routeguard_dataset
!python training/train_grid.py --data /content/drive/MyDrive/routeguard/data/routeguard_dataset/routeguard.yaml \
    --project /content/drive/MyDrive/routeguard/runs/routeguard --skip-done
```

After a disconnect, rerun the same cell: `--skip-done` re-validates finished runs instead of
retraining them, and `grid_summary.csv` is rewritten after every run. A run killed mid-training
restarts from scratch (simplest and keeps the seed-0 determinism); Ultralytics' own
`resume=True` is not used by the script. Copying the dataset to `/content` before training is
faster than reading images from Drive.

## Reproducibility notes

- `seed=0, deterministic=True` makes runs repeatable on the same GPU type and library versions;
  different GPUs or CUDA versions can still give slightly different results. Report the GPU and
  the versions (`ultralytics` is recorded in `grid_summary.csv` and `export_summary.json`).
- Never use the test split for anything in these notebooks except the one final evaluation.
