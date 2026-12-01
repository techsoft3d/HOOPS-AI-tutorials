![HOOPS AI](images/HOOPS-AI.png)

# HOOPS AI 1.2 tutorials

Jupyter notebooks to learn HOOPS AI, the Python SDK of Tech Soft 3D for machine learning on CAD data.

Start with `00_quickstart.ipynb`: a short tour of the whole SDK. Each following notebook answers one question in depth,
shows the HOOPS AI calls behind it, and ends with the few calls to use in your own product.

- Documentation: https://docs.techsoft3d.com/hoops/ai/
- Release notes: https://docs.techsoft3d.com/hoops/ai/resources/release_notes/index.html

## Notebooks

Every notebook runs on its own, in any order. Times are approximate, on a recent laptop.

| Notebook | The question it answers | Time |
|---|---|---|
| `00_quickstart.ipynb` | What can HOOPS AI do? Every capability in a few lines each | About 1.5 min |
| `01_read_any_cad_file.ipynb` | Can your product read the CAD files your customers send? | About 1 min |
| `02_what_the_model_sees.ipynb` | What does a model see in a CAD part? | Under 1 min |
| `03_folder_to_dataset.ipynb` | How do I turn a shared drive of CAD files into an ML dataset? | About 1.5 min |
| `04_explore_a_large_dataset.ipynb` | Can I query a dataset of thousands of parts interactively? | Under 1 min |
| `05_find_similar_parts_v3.ipynb` | Can I find similar parts, and duplicates, across my library in under a second? | About 3 min |
| `06_shape_to_business_data.ipynb` | Can a new part's material, process, cost and lead time be filled in automatically? | About 1 min |
| `07_tune_the_context_layer.ipynb` | Our PLM export is messy and we already know some facts: how do we tune the predictions, and prove it helps? | About 2 min |
| `08_classify_parts.ipynb` | Can I auto-tag my parts library from a few tagged parts, with no training? | About 1 min |
| `09_train_embeddings_on_your_library.ipynb` | How well does the search model find my parts, and how can I adapt it to them? | About 6 min with a GPU |
| `10_recognize_machining_features.ipynb` | Can my software recognize machining features for quoting and CAM? | About 2.5 min |
| `11_part_intake_pipeline.ipynb` | What does HOOPS AI look like inside my product? | Under 1 min |

Each notebook starts with a configuration cell: the data folders, the model files and the options, such as the number
of parts or epochs. Change them there to try your own files. The notebooks write their files to `notebooks/out/<number>/`.

## Before you start

1. **Get a license.** Request an evaluation at https://www.techsoft3d.com/developers/products/hoops-ai.
2. **Install HOOPS AI 1.2** with all extras, in Python 3.12: `hoops-ai[all]`. See
   [Evaluate and install](https://docs.techsoft3d.com/hoops/ai/getting_started/evaluate.html). A GPU is optional:
   only the training steps of `09` and `10` are much faster with one.
3. **Set your license.** The notebooks read it from the `HOOPS_AI_LICENSE` environment variable. You can also put
   `HOOPS_AI_LICENSE=<your key>` in a `.env` file in the `notebooks` folder or in this folder. See
   [Set your license](https://docs.techsoft3d.com/hoops/ai/getting_started/license.html).
4. **Download the tutorial data** (about 2 GB): TODO add the download link of the HOOPS AI 1.2 tutorial data.
   Unzip it so that the `packages` folder sits next to the `notebooks` folder.
5. **Start JupyterLab** from the `notebooks` folder: `jupyter lab`.

```text
HOOPS-AI-tutorials/
├── images/              pictures shown in the notebooks
├── notebooks/           the notebooks, and their helper modules in notebooks/scripts/
└── packages/            the tutorial data you downloaded
    ├── cadfiles/            CAD files in many formats, FabWave and CADSynth parts
    ├── flows/               a ready-made dataset of 4,546 FabWave parts
    ├── trained_ml_models/   HOOPS Embeddings and the machining feature model
    └── vectorstores/        a ready-made search index of the FabWave parts, with thumbnails
```

## The tutorial data

The data includes everything the notebooks need, so no notebook has to wait for another:

- the search index of the FabWave parts (`vectorstores/fabwave_v3`), used by `00`, `04`, `05`, `06`, `07`, `08` and `11`.
  `05` rebuilds it when you set `REBUILD_INDEX = True`, for example to index your own parts. This takes about 25 minutes.
- the encoded FabWave dataset (`flows/ETL_Fabwave_training_b2`), used by `00` and `04`.

If you have never used Jupyter notebooks, the JupyterLab documentation is a good start: https://jupyterlab.readthedocs.io/
