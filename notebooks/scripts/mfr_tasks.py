"""Flow tasks that prepare labelled parts for fine-tuning the machining feature model (notebook 10).

The tasks live in a .py file, not in the notebook, because the flow runs them in several processes:
each process imports this module, so the license and the model settings are set here.

Each CAD file needs a label file with one feature label per face, in the same order as the faces:
    <data folder>/step/part.stp
    <data folder>/label/part.json    {"labels": [0, 0, 23, 23, ...]}
"""

import json
import os
import pathlib
from typing import List

import numpy as np

import hoops_ai
from hoops_ai.cadaccess import HOOPSLoader
from hoops_ai.flowmanager import flowtask
from hoops_ai.ml.EXPERIMENTAL import GraphNodeClassification
from hoops_ai.storage import CADFileRetriever, DataStorage, LocalStorageProvider, PyGGraphStoreHandler
from hoops_ai.storage.datasetstorage.schema_builder import SchemaBuilder
from hoops_ai.storage.helpers import generate_unique_id_from_path

license_key = os.environ.get("HOOPS_AI_LICENSE")
if not license_key:
    raise RuntimeError("Set HOOPS_AI_LICENSE as an environment variable or in a .env file.")
hoops_ai.set_license(license_key, validate=True, silent=True)

OUTPUT_DIR = pathlib.Path(__file__).parent.parent / "out" / "10"
FLOW_NAME = "machining_features_fine_tune"
FLOW_DIR = OUTPUT_DIR / "flows" / FLOW_NAME  # where the flow writes its dataset
TRAINING_DIR = OUTPUT_DIR / "training"         # where fine-tuning writes its models

# Same settings as the pretrained model, so its checkpoint can be loaded for fine-tuning.
feature_model = GraphNodeClassification(num_classes=25, result_dir=str(TRAINING_DIR))

_builder = SchemaBuilder(domain="Machining_Features", version="1.0", description="Face labels for machining feature recognition")
_builder.create_group("Labels", "faces", "Machining feature label of each face").create_array(
    "face_labels", ["faces"], "int64", "Machining feature label (0-24)"
)
schema = _builder.build()


def label_file_for(cad_file: str) -> pathlib.Path:
    """Label file of a CAD file: ../label/<name>.json next to its folder."""
    cad_path = pathlib.Path(cad_file)
    return cad_path.parent.parent / "label" / f"{cad_path.stem}.json"


def read_labels(cad_file: str) -> np.ndarray:
    """Feature label of each face of a CAD file, from its label file."""
    return np.asarray(json.loads(label_file_for(cad_file).read_text())["labels"], dtype=np.int64)


@flowtask.extract(name="Find labelled CAD files", inputs=["cad_datasources"], outputs=["cad_dataset"], parallel_execution=True)
def find_labelled_parts(source: str) -> List[str]:
    """CAD files in a folder that have a label file."""
    retriever = CADFileRetriever(storage_provider=LocalStorageProvider(directory_path=source), formats=[".stp", ".step"])
    return sorted(cad_file for cad_file in retriever.get_file_list() if label_file_for(cad_file).exists())


@flowtask.transform(name="Encode parts and their face labels", inputs=["cad_dataset"], outputs=["cad_files_encoded"], parallel_execution=True)
def encode_labelled_part(cad_file: str, cad_loader: HOOPSLoader, storage: DataStorage) -> str:
    """Encode one part for the feature model and store its face labels with it."""
    storage.set_schema(schema)
    face_count, _ = feature_model.encode_cad_data(cad_file, cad_loader, storage)

    labels = read_labels(cad_file)
    if len(labels) != face_count:
        raise ValueError(f"{pathlib.Path(cad_file).name}: {len(labels)} labels for {face_count} faces.")
    storage.save_data("Labels/face_labels", labels)
    storage.save_data("face_labels", labels)

    graph_file = FLOW_DIR / "graph_data" / f"{generate_unique_id_from_path(str(pathlib.Path(cad_file).with_suffix('')))}.pt"
    graph_file.parent.mkdir(parents=True, exist_ok=True)
    feature_model.convert_encoded_data_to_graph(storage, PyGGraphStoreHandler(), str(graph_file))

    storage.save_metadata("Item", str(cad_file))
    storage.compress_store()
    return storage.get_file_path("")
