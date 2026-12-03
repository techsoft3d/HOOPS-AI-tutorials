"""Mock product catalog for the FabWave tutorial parts.

This stands in for a company PLM or ERP system. It is not part of HOOPS AI.
Each part gets a material, process, finish, unit cost and lead time that are
typical for its family, with small stable variations per part. In your own
project, replace it with a connection to your real system.
"""

from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass

CATALOG_KEYS: list[str] = ["PartFamily", "Material", "Process", "Finish", "UnitCost_USD", "LeadTime_days"]
NUMERIC_KEYS: list[str] = ["UnitCost_USD", "LeadTime_days"]


@dataclass(frozen=True)
class FamilyProfile:
    """Typical manufacturing data for one group of part families."""

    materials: tuple[tuple[str, float], ...]
    processes: tuple[tuple[str, float], ...]
    finishes: tuple[tuple[str, float], ...]
    cost_range_usd: tuple[float, float]
    lead_time_range_days: tuple[int, int]


FASTENER = FamilyProfile(
    materials=(("Alloy steel", 0.5), ("Stainless steel 316", 0.3), ("Brass", 0.2)),
    processes=(("Cold heading", 0.6), ("CNC turning", 0.4)),
    finishes=(("Black oxide", 0.5), ("Zinc plated", 0.3), ("Passivated", 0.2)),
    cost_range_usd=(0.2, 4.0),
    lead_time_range_days=(3, 10),
)
SEAL = FamilyProfile(
    materials=(("Nitrile rubber", 0.6), ("EPDM", 0.25), ("Silicone", 0.15)),
    processes=(("Compression molding", 0.8), ("Die cutting", 0.2)),
    finishes=(("None", 1.0),),
    cost_range_usd=(0.1, 3.0),
    lead_time_range_days=(5, 15),
)
POWER_TRANSMISSION = FamilyProfile(
    materials=(("Case-hardening steel 20MnCr5", 0.6), ("Alloy steel 42CrMo4", 0.3), ("Cast iron", 0.1)),
    processes=(("Gear hobbing", 0.7), ("CNC milling", 0.3)),
    finishes=(("Carburized and ground", 0.6), ("Black oxide", 0.4)),
    cost_range_usd=(25.0, 180.0),
    lead_time_range_days=(15, 40),
)
SHAFT_AND_BEARING = FamilyProfile(
    materials=(("Carbon steel C45", 0.5), ("Stainless steel 304", 0.3), ("Bronze", 0.2)),
    processes=(("CNC turning", 0.8), ("Grinding", 0.2)),
    finishes=(("Ground", 0.5), ("Zinc plated", 0.3), ("None", 0.2)),
    cost_range_usd=(4.0, 60.0),
    lead_time_range_days=(7, 25),
)
PIPING = FamilyProfile(
    materials=(("Stainless steel 316", 0.4), ("Brass", 0.3), ("PVC", 0.3)),
    processes=(("Tube cutting and bending", 0.5), ("Casting", 0.3), ("Injection molding", 0.2)),
    finishes=(("Passivated", 0.5), ("None", 0.5)),
    cost_range_usd=(2.0, 45.0),
    lead_time_range_days=(5, 20),
)
SHEET_AND_STRUCTURE = FamilyProfile(
    materials=(("Galvanized steel", 0.5), ("Aluminium 5052", 0.35), ("Stainless steel 304", 0.15)),
    processes=(("Laser cutting and bending", 0.7), ("Stamping", 0.3)),
    finishes=(("Powder coated", 0.5), ("Galvanized", 0.3), ("Anodized", 0.2)),
    cost_range_usd=(3.0, 70.0),
    lead_time_range_days=(5, 18),
)

FAMILY_GROUPS: dict[FamilyProfile, tuple[str, ...]] = {
    FASTENER: (
        "Socket_Head_Screws", "HeadlessScrews", "Slotted_Flat_Head_Screws", "Hex_Head_Screws", "Thumb_Screws",
        "Bolts", "Nuts", "Washers", "Sleeve Washers", "Cotter_Pin", "Machine_Key", "External Retaining Rings",
        "Wide Grip External Retaining Ring", "Eyesbolts With Shoulders", "Holebolts With Shoulders",
        "Routing EyeBolts Bent Closed Eye", "Miter Gear Set Screw",
    ),
    SEAL: ("O_Rings", "Gasket", "Grommets", "Bushing_Damping_Liners"),
    POWER_TRANSMISSION: (
        "Gears", "Miter Gears", "Gear Rod Stock", "Rectangular Gear Rack", "Idler Sprocket",
        "Sprocket Taper-Lock Bushing",
    ),
    SHAFT_AND_BEARING: ("Rotary_Shaft", "Keyway_Shaft", "Shaft_Collar", "Bearings", "Bushing", "Rollers", "Collets"),
    PIPING: ("Pipes", "Pipe_Fittings", "Pipe_Joints", "Socket-Connect Flanges"),
    SHEET_AND_STRUCTURE: (
        "Brackets", "Strut Channel Side-Side", "Strut Channel Floor Mount", "Boxes", "Tag Holder", "Webbing Guide",
    ),
}
PROFILE_BY_FAMILY: dict[str, FamilyProfile] = {
    family: profile for profile, families in FAMILY_GROUPS.items() for family in families
}


# The top folders of the three FabWave archives. The family is the folder just below them, at any depth.
ARCHIVE_FOLDERS = ("CAD_1_15_Classes", "CAD16-24", "CAD25-45_TOTAL1000")


def part_path(part_id: str) -> pathlib.PureWindowsPath:
    """Return the file path a part id holds, split the same way on every system.

    The index keeps the paths of the machine that built it. A Windows path accepts both separators,
    so ids written on Windows or on Linux both split into their folders.
    """
    return pathlib.PureWindowsPath(part_id)


def family_of(part_id: str) -> str:
    """Return the FabWave family folder of a part, for example 'Gears'."""
    path = part_path(part_id)
    for index, part in enumerate(path.parts[:-2]):
        if part in ARCHIVE_FOLDERS:
            return path.parts[index + 1]
    return path.parent.parent.name if path.parent.name.upper() == "STEP" else path.parent.name


def display_family(part_id: str) -> str:
    """Return the family name in a readable form, for example 'Socket Head Screws'."""
    return family_of(part_id).replace("_", " ")


def short_id(part_id: str) -> str:
    """Return a short label for a part, for example 'Gears/0a1b2c3d'."""
    return f"{display_family(part_id)}/{part_path(part_id).stem[:8]}"


def _fraction(part_id: str, salt: str) -> float:
    """Stable number in [0, 1) for a part, so each part always gets the same values."""
    digest = hashlib.sha1(f"{part_path(part_id).stem}:{salt}".encode()).hexdigest()
    return int(digest[:8], 16) / 0x100000000


def _pick(options: tuple[tuple[str, float], ...], part_id: str, salt: str) -> str:
    target = _fraction(part_id, salt) * sum(weight for _, weight in options)
    for value, weight in options:
        target -= weight
        if target < 0:
            return value
    return options[-1][0]


def record_for(part_id: str) -> dict | None:
    """Catalog record of one part, or None when the part is not a known FabWave family."""
    profile = PROFILE_BY_FAMILY.get(family_of(part_id))
    if profile is None:
        return None
    low_cost, high_cost = profile.cost_range_usd
    low_days, high_days = profile.lead_time_range_days
    return {
        "PartFamily": display_family(part_id),
        "Material": _pick(profile.materials, part_id, "material"),
        "Process": _pick(profile.processes, part_id, "process"),
        "Finish": _pick(profile.finishes, part_id, "finish"),
        "UnitCost_USD": round(low_cost + (high_cost - low_cost) * _fraction(part_id, "cost"), 2),
        "LeadTime_days": int(low_days + (high_days - low_days) * _fraction(part_id, "lead")),
    }


def build_catalog(part_ids: list[str]) -> dict[str, dict]:
    """Catalog records for all known parts, keyed by part id."""
    records = {part_id: record_for(part_id) for part_id in part_ids}
    return {part_id: record for part_id, record in records.items() if record is not None}


# --- A messy export, for notebook 07 ---------------------------------------------------------------------------------
# Real PLM and ERP exports are not clean: the same material is written several ways, some fields hold a placeholder
# or are empty, and a few parts are filed under the wrong family. The functions below build such an export from the
# same FabWave parts. Unlike build_catalog, the material is mostly the same within a family (as in a real plant), and
# the unit cost depends on the process, so both can be predicted from similar parts and checked.

MATERIAL_SPELLINGS: dict[str, tuple[str, ...]] = {
    "Alloy steel": ("Alloy steel", "ALLOY STL", "Steel, alloy"),
    "Stainless steel 316": ("Stainless steel 316", "1.4401", "X5CrNiMo17-12-2", "SS316"),
    "Stainless steel 304": ("Stainless steel 304", "1.4301", "X5CrNi18-10", "SS304"),
    "Brass": ("Brass", "CuZn39Pb3", "CW614N"),
    "Nitrile rubber": ("Nitrile rubber", "NBR", "Buna-N"),
    "EPDM": ("EPDM", "EPDM rubber"),
    "Silicone": ("Silicone", "VMQ", "Silicone rubber"),
    "Case-hardening steel 20MnCr5": ("Case-hardening steel 20MnCr5", "20MnCr5", "1.7147", "20 MnCr 5"),
    "Alloy steel 42CrMo4": ("Alloy steel 42CrMo4", "42CrMo4", "1.7225", "AISI 4140"),
    "Cast iron": ("Cast iron", "EN-GJL-250", "GG25"),
    "Carbon steel C45": ("Carbon steel C45", "C45", "1.0503", "AISI 1045"),
    "Bronze": ("Bronze", "CuSn8", "CW453K"),
    "PVC": ("PVC", "PVC-U"),
    "Galvanized steel": ("Galvanized steel", "DX51D+Z", "GALV STEEL"),
    "Aluminium 5052": ("Aluminium 5052", "AlMg2.5", "EN AW-5052"),
}
PLACEHOLDERS: tuple[str, ...] = ("TBD", "SEE DRAWING", "N/A", "-")
_CANONICAL_BY_SPELLING: dict[str, str] = {
    " ".join(spelling.upper().split()): material
    for material, spellings in MATERIAL_SPELLINGS.items() for spelling in spellings
}

# Cost of a part relative to its family: a machined part costs more than a formed or molded one.
PROCESS_COST_FACTOR: dict[str, float] = {
    "Cold heading": 0.5, "CNC turning": 2.0, "Compression molding": 0.6, "Die cutting": 1.4, "Gear hobbing": 1.0,
    "CNC milling": 2.2, "Grinding": 2.5, "Tube cutting and bending": 0.7, "Casting": 1.3, "Injection molding": 0.5,
    "Laser cutting and bending": 0.8, "Stamping": 0.4,
}
MESSY_KEYS: list[str] = ["PartNumber", "PartFamily", "Material", "Process", "UnitCost_USD"]
MISLABELED_SHARE = 0.03  # parts filed under a wrong family


def canonical_material(value):
    """Map any spelling of a material to one name; placeholders and unknown values give None."""
    if value is None:
        return None
    return _CANONICAL_BY_SPELLING.get(" ".join(str(value).upper().split()))


def is_mislabeled(part_id: str) -> bool:
    """True for the parts that the messy export files under a wrong family."""
    return _fraction(part_id, "mislabel") < MISLABELED_SHARE and family_of(part_id) in PROFILE_BY_FAMILY


def true_record(part_id: str) -> dict | None:
    """What the messy export should say about a part: one material name, the real family, no blanks."""
    family = family_of(part_id)
    profile = PROFILE_BY_FAMILY.get(family)
    if profile is None:
        return None
    main_material = _pick(profile.materials, family, "main material")  # the usual material of the family
    others = tuple(option for option in profile.materials if option[0] != main_material)
    material = main_material if _fraction(part_id, "material") < 0.85 or not others else _pick(others, part_id, "other")
    process = _pick(profile.processes, part_id, "process")
    low_cost, high_cost = profile.cost_range_usd
    family_cost = (low_cost * high_cost) ** 0.5
    noise = 0.85 + 0.3 * _fraction(part_id, "cost")
    return {
        "PartNumber": f"PN-{int(_fraction(part_id, 'part number') * 1_000_000):06d}",
        "PartFamily": display_family(part_id),
        "Material": material,
        "Process": process,
        "UnitCost_USD": round(family_cost * PROCESS_COST_FACTOR[process] * noise, 2),
    }


def messy_record(part_id: str) -> dict | None:
    """The record of a part as a real export may hold it: other spellings, placeholders, blanks, wrong families."""
    record = true_record(part_id)
    if record is None:
        return None
    families = sorted(PROFILE_BY_FAMILY)
    if is_mislabeled(part_id):
        other_families = [f for f in families if PROFILE_BY_FAMILY[f] is not PROFILE_BY_FAMILY[family_of(part_id)]]
        record["PartFamily"] = other_families[int(_fraction(part_id, "wrong family") * len(other_families))].replace("_", " ")
    spellings = MATERIAL_SPELLINGS[record["Material"]]
    draw = _fraction(part_id, "material entry")
    if draw < 0.15:
        del record["Material"]  # empty field
    elif draw < 0.25:
        record["Material"] = PLACEHOLDERS[int(_fraction(part_id, "placeholder") * len(PLACEHOLDERS))]
    else:
        record["Material"] = spellings[int(_fraction(part_id, "spelling") * len(spellings))]
    if _fraction(part_id, "process entry") < 0.10:
        del record["Process"]
    if _fraction(part_id, "cost entry") < 0.10:
        del record["UnitCost_USD"]
    return record


def build_messy_catalog(part_ids: list[str]) -> dict[str, dict]:
    """Messy export records for all known parts, keyed by part id."""
    records = {part_id: messy_record(part_id) for part_id in part_ids}
    return {part_id: record for part_id, record in records.items() if record is not None}
