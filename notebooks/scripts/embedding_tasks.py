"""Flow tasks for notebook 09: gather the CAD files of a library, then encode each one for the embedding model.

The flow runs these functions in parallel worker processes. Worker processes cannot see
functions defined in a notebook, so the tasks live in this file.
"""
import pathlib

from hoops_ai.cadaccess import HOOPSLoader
from hoops_ai.cadencoder.encode_cad_data import encode_cad_data
from hoops_ai.flowmanager import flowtask
from hoops_ai.ml.EXPERIMENTAL import EmbeddingEncodingConfig
from hoops_ai.storage import DataStorage

CAD_FORMATS = {".step", ".stp", ".iges", ".igs", ".sat", ".x_t", ".x_b", ".sldprt", ".catpart", ".prt", ".jt"}

# The encoding the HOOPS Embeddings SIGNAL v3 model was trained with. Training and search must use the same one.
ENCODING = EmbeddingEncodingConfig().to_encode_specifications()


@flowtask.extract(
    name="Gather CAD files",
    inputs=["cad_datasources"],
    outputs=["cad_dataset"],
    parallel_execution=True,
)
def gather_files(source: str) -> list[str]:
    """Return every CAD file in the source folder and its subfolders."""
    return sorted(
        str(path) for path in pathlib.Path(source).rglob("*")
        if path.is_file() and path.suffix.lower() in CAD_FORMATS
    )


@flowtask.transform(
    name="Encode for the embedding model",
    inputs=["cad_dataset"],
    outputs=["cad_files_encoded"],
    parallel_execution=True,
)
def encode_file(cad_file: str, cad_loader: HOOPSLoader, storage: DataStorage) -> str:
    """Read one CAD file and store what the embedding model needs from each of its bodies."""
    encode_cad_data(ENCODING, cad_file, cad_loader, storage)
    return storage.get_file_path("")
