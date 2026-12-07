![HOOPS AI](images/HOOPS-AI.png)

# HOOPS AI 1.2 tutorials

Jupyter notebooks to learn HOOPS AI, the Python SDK of Tech Soft 3D for machine learning on CAD data.

Start with `00_quickstart.ipynb`: a short tour of the whole SDK. Each following notebook answers one question in depth,
shows the HOOPS AI calls behind it, and ends with the few calls to use in your own product.

- Documentation: https://docs.techsoft3d.com/hoops/ai/
- Release notes: https://docs.techsoft3d.com/hoops/ai/resources/release_notes/index.html

## Notebooks

Every notebook runs on its own, in any order.

| Notebook | The question it answers |
|---|---|
| `00_quickstart.ipynb` | What can HOOPS AI do? Every capability in a few lines each |
| `01_read_any_cad_file.ipynb` | Can your product read the CAD files your customers send? |
| `02_what_the_model_sees.ipynb` | What does a model see in a CAD part? |
| `03_folder_to_dataset.ipynb` | How do I turn a shared drive of CAD files into an ML dataset? |
| `04_explore_a_large_dataset.ipynb` | Can I query a dataset of thousands of parts interactively? |
| `05_find_similar_parts_v3.ipynb` | Can I find similar parts, and duplicates, across my library in under a second? |
| `06_shape_to_business_data.ipynb` | Can a new part's material, process, cost and lead time be filled in automatically? |
| `07_tune_the_context_layer.ipynb` | Our PLM export is messy and we already know some facts: how do we tune the predictions, and prove it helps? |
| `08_classify_parts.ipynb` | Can I auto-tag my parts library from a few tagged parts, with no training? |
| `09_train_embeddings_on_your_library.ipynb` | How well does the search model find my parts, and how can I adapt it to them? |
| `10_recognize_machining_features.ipynb` | Can my software recognize machining features for quoting and CAM? |
| `11_part_intake_pipeline.ipynb` | What does HOOPS AI look like inside my product? |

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
4. **Download the tutorial data** (about 600 MB): https://transfer.techsoft3d.com/link/JuFvFgTOvlGEaERjXZ6xTd
   (ask your Tech Soft 3D representative for the download password). Unzip it so that the `packages` folder sits next to the `notebooks` folder.
5. **Download the FabWave parts.** `00`, `05` and `09` read the FabWave CAD files, which are not in the tutorial
   data. Download the three archives from https://www.dimelab.org/fabwave-dataset-downloads and unzip them into
   `packages/cadfiles/fabwave`, so that it holds `CAD_1_15_Classes`, `CAD16-24` and `CAD25-45_TOTAL1000`:
   - Classes 1-15, `CAD_1_15_Classes.zip`: https://www.researchgate.net/publication/337730990_FabWave_CAD_Repository_Categorized_Part_Classes_-_CAD_1_through_15_Classes_Part_13
   - Classes 16-24, `CAD16-24.zip`: https://www.researchgate.net/publication/337773218_FabWave_CAD_Repository_Categorized_Part_Classes_-_CAD_16_through_24_Classes
   - Classes 25-45, `CAD25-45_TOTAL1000.zip`: https://www.researchgate.net/publication/337776688_FabWave_CAD_Repository_Categorized_Part_Classes_-_CAD_25_through_45_Classes_Part_33
6. **Start JupyterLab** from the `notebooks` folder: `jupyter lab`.

```text
HOOPS-AI-tutorials/
├── images/              pictures shown in the notebooks
├── notebooks/           the notebooks, and their helper modules in notebooks/scripts/
└── packages/            the tutorial data you downloaded
    ├── cadfiles/            CAD files in many formats, and the FabWave parts you downloaded in cadfiles/fabwave
    ├── flows/               a ready-made dataset of 4,549 FabWave parts
    ├── trained_ml_models/   HOOPS Embeddings SIGNAL v1, v2 and v3, the part classification and machining feature models
    └── vectorstores/        a ready-made search index of the FabWave parts, with thumbnails
```

## The tutorial data

The data includes everything the notebooks need, so no notebook has to wait for another:

- the search index of the FabWave parts (`vectorstores/fabwave_signal_v3`), used by `00`, `04`, `05`, `06`, `07`, `08` and `11`.
  `05` rebuilds it when you set `REBUILD_INDEX = True`, for example to index your own parts.
- the encoded FabWave dataset (`flows/fabwave_flow_1_2_labels`), used by `00` and `04`.

The FabWave parts come from the FabWave CAD repository, released under the Creative Commons Attribution 4.0
license ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Please cite:

Starly, B., Bharadwaj, A., Angrish, A. (2019). *FabWave CAD Repository Categorized Part Classes - CAD 1 through 15 Classes (Part 1/3)*. https://doi.org/10.13140/RG.2.2.31167.87201

If you have never used Jupyter notebooks, the JupyterLab documentation is a good start: https://jupyterlab.readthedocs.io/
