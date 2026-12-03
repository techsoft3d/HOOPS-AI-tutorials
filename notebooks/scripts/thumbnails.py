"""Thumbnails of the parts of a search index, saved when the index was built (notebook 05).

HOOPS AI names each thumbnail after the unique id of its CAD file and stores its path with every indexed part,
so the thumbnail is read from the index, not guessed from the file name.
"""

from __future__ import annotations

import collections
import pathlib

from scripts.fabwave_catalog import part_path


def thumbnails_by_file(library, images_dir) -> dict[str, pathlib.Path]:
    """The thumbnail of every file of an index, keyed by the file path the index stores.

    library is what CADSearch.load_shape_index returns; images_dir is the folder the thumbnails were written to.
    Files without a thumbnail are left out.
    """
    result: dict[str, pathlib.Path] = {}
    for body in library.bodies:
        if body.png_path and body.cad_file not in result:
            path = pathlib.Path(images_dir) / body.png_path
            if path.exists():
                result[body.cad_file] = path
    return result


def thumbnails_by_name(library, images_dir) -> dict[str, pathlib.Path]:
    """The same thumbnails, keyed by file name without extension.

    For data that records the files under other paths, such as a dataset made on another machine. A name shared by
    two files of the index is left out, because it cannot tell them apart.
    """
    by_file = thumbnails_by_file(library, images_dir)
    count = collections.Counter(part_path(path).stem for path in by_file)
    return {part_path(path).stem: thumbnail for path, thumbnail in by_file.items() if count[part_path(path).stem] == 1}
