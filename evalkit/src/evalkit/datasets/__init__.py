"""Registered evaluation datasets: one module per upstream dataset or suite, each task listed here by ID."""

from typing import Any

from evalkit.datasets.astro_desi import AstroDesi
from evalkit.datasets.atom3d import Atom3dPsr
from evalkit.datasets.base import EvalDataset
from evalkit.datasets.beacon import BeaconNcRna
from evalkit.datasets.gue import GueSplice
from evalkit.datasets.hpancreas import HPancreas
from evalkit.datasets.llm4mat import Llm4MatJarvis
from evalkit.datasets.micro_bbbc021 import MicroBbbc021
from evalkit.datasets.mol3d_qm9 import Mol3dQm9
from evalkit.datasets.mpbind import MpbindBa1
from evalkit.datasets.msms_massspecgym import MsmsMassSpecGym
from evalkit.datasets.nmr_elucidation import NmrElucidation
from evalkit.datasets.qm9s import Qm9sAllSpectra
from evalkit.datasets.scits import ScitsNeu06, ScitsPhu01
from evalkit.datasets.simxrd import SimXrdOl
from evalkit.datasets.weather_era5 import WeatherEra5

DATASETS: dict[str, EvalDataset[Any]] = {
    dataset.name: dataset
    for dataset in (
        ScitsNeu06(),
        ScitsPhu01(),
        Llm4MatJarvis(),
        Qm9sAllSpectra(),
        Atom3dPsr(),
        GueSplice(),
        BeaconNcRna(),
        MpbindBa1(),
        SimXrdOl(),
        HPancreas(),
        MicroBbbc021(),
        AstroDesi(),
        Mol3dQm9(),
        NmrElucidation(),
        WeatherEra5(),
        MsmsMassSpecGym(),
    )
}
