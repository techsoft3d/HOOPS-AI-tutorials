"""Flow tasks for notebook 03: gather the CAD files of a folder, then encode each file.

The flow runs these functions in parallel worker processes. Worker processes cannot see
functions defined in a notebook, so the tasks live in this file.
"""
import pathlib

from hoops_ai.cadaccess import HOOPSLoader
from hoops_ai.cadencoder import EncodeDataSpecifications
from hoops_ai.cadencoder.encode_cad_data import encode_cad_data
from hoops_ai.flowmanager import flowtask
from hoops_ai.storage import DataStorage

# File extensions the flow picks up. Anything else in the folder is ignored.
CAD_FORMATS = {
    ".step", ".stp", ".iges", ".igs", ".sat", ".x_t", ".x_b",
    ".prt", ".sldprt", ".catpart", ".jt", ".3mf",
}

# What to extract from each body: the standard HOOPS AI geometry and topology arrays,
# plus the face neighbor counts, the extended adjacency and the size of each body,
# which the dataset profile uses.
ENCODING = EncodeDataSpecifications(
    push_face_neighbors_count=True,
    push_extended_adjacency=True,
    push_oriented_bounding_box=True,
    source_metadata="03_folder_to_dataset",  # also stores the source file path with every body
)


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
    name="Encode CAD files",
    inputs=["cad_dataset"],
    outputs=["cad_files_encoded"],
    parallel_execution=True,
)
def encode_file(cad_file: str, cad_loader: HOOPSLoader, storage: DataStorage) -> str:
    """Read one CAD file and store the geometry of each of its bodies."""
    encode_cad_data(ENCODING, cad_file, cad_loader, storage)
    return storage.get_file_path("")
