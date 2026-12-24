"""Registered evaluation datasets: one module per upstream dataset or suite, each task listed here by ID."""

from typing import Any

from evalkit.datasets.astro_desi import AstroDesi
from evalkit.datasets.atom3d import Atom3dPsr
from evalkit.datasets.audio_beans import AudioBeans
from evalkit.datasets.base import EvalDataset
from evalkit.datasets.beacon import BeaconNcRna
from evalkit.datasets.cat_oc20 import CatOc20
from evalkit.datasets.em_uhcsdb import EmUhcsdb
from evalkit.datasets.eo_eurosat import EoEurosat
from evalkit.datasets.epi_encode import EpiEncode
from evalkit.datasets.gue import GueSplice
from evalkit.datasets.hep_jetclass import HepJetClass
from evalkit.datasets.hpancreas import HPancreas
from evalkit.datasets.llm4mat import Llm4MatJarvis
from evalkit.datasets.med3d_ct import Med3dCt
from evalkit.datasets.micro_bbbc021 import MicroBbbc021
from evalkit.datasets.mol3d_qm9 import Mol3dQm9
from evalkit.datasets.mol_multispectra import MolMultiSpectra
from evalkit.datasets.mpbind import MpbindBa1
from evalkit.datasets.msms_massspecgym import MsmsMassSpecGym
from evalkit.datasets.neuro_fmri import NeuroFmri
from evalkit.datasets.nmr_elucidation import NmrElucidation
from evalkit.datasets.pde_well import PdeWell
from evalkit.datasets.qm9s import Qm9sAllSpectra
from evalkit.datasets.scits import ScitsNeu06, ScitsPhu01
from evalkit.datasets.sensor_pamap2 import SensorPamap2
from evalkit.datasets.simxrd import SimXrdOl
from evalkit.datasets.video_livecell import VideoLiveCell
from evalkit.datasets.weather_era5 import WeatherEra5
from evalkit.datasets.wsi_pathology import WsiPathology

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
        SensorPamap2(),
        Med3dCt(),
        EmUhcsdb(),
        HepJetClass(),
        WsiPathology(),
        AudioBeans(),
        EoEurosat(),
        CatOc20(),
        MolMultiSpectra(),
        VideoLiveCell(),
        PdeWell(),
        NeuroFmri(),
        EpiEncode(),
    )
}
