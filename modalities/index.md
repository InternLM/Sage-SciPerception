# Supported Modalities

> Browse the scientific modalities supported by Sage-SciPerception across Chemistry, Materials, Biology, Medicine, Earth & Space, and Engineering & Physics.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Sage-SciPerception currently covers **33 representation modalities across 19 disciplines (50 benchmarks)**, projecting 3D molecular conformers, NMR & MS/MS spectra, IR/Raman/UV-Vis & multi-instrument molecular spectra, crystal graphs & 3D catalyst surfaces, XRD & SEM electron microscopy, biological sequences & epigenomic chromatin tracks, single-cell profiles, fluorescence microscopy, live-cell time-lapse video & WSI histopathology, EEG/ECG/wearable IMU/resting-state fMRI & 3D volumetric CT, optical galaxy spectra, 3D atmospheric grids & multispectral satellite EO, HEP particle jets, 2D fluid PDEs, and physical waveforms into a language model's embedding space. Click any supported modality card for its **overview**, **common datasets**, and **Sage-SciPerception benchmark results**.

<div class="scip-modality-showcase" data-scip-gallery>
  <div class="scip-modality-filters" role="group" aria-label="Filter modalities by domain"><button type="button"
            class="scip-modality-filter is-active"
            data-filter="all"
            aria-pressed="true">All</button><button type="button"
            class="scip-modality-filter"
            data-filter="chem"
            aria-pressed="false">Chemistry</button><button type="button"
            class="scip-modality-filter"
            data-filter="mat"
            aria-pressed="false">Materials</button><button type="button"
            class="scip-modality-filter"
            data-filter="bio"
            aria-pressed="false">Biology</button><button type="button"
            class="scip-modality-filter"
            data-filter="med"
            aria-pressed="false">Medicine</button><button type="button"
            class="scip-modality-filter"
            data-filter="earth"
            aria-pressed="false">Earth &amp; Space</button><button type="button"
            class="scip-modality-filter"
            data-filter="eng"
            aria-pressed="false">Engineering &amp; Physics</button></div>

  <div class="scip-modality-grid"><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/spectra/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/spectra.webp"
             alt="Spectra"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Spectra</h3></div>
        <p class="scip-modality-card__subtitle">How molecules absorb and scatter light</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">IR · Raman · UV-Vis</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/cif/"
       data-domain="mat" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--mat">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/cif.webp"
             alt="Crystals &amp; Catalysis"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Crystals &amp; Catalysis</h3></div>
        <p class="scip-modality-card__subtitle">Periodic crystal lattices and 3D catalyst-adsorbate surfaces</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">Materials</span>
          <span class="scip-modality-tag">CIF · Crystal Graph · OC20 Slab</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/xrd/"
       data-domain="mat" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--mat">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/xrd.webp"
             alt="XRD &amp; Electron Microscopy"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">XRD &amp; Electron Microscopy</h3></div>
        <p class="scip-modality-card__subtitle">Crystal diffraction fingerprints and SEM microstructure imaging</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">Materials</span>
          <span class="scip-modality-tag">1D Pattern · 2θ · SEM Micrograph</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/protein/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/protein.webp"
             alt="Proteins"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Proteins</h3></div>
        <p class="scip-modality-card__subtitle">Folded chains that carry out cellular function</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Sequence · Structure</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/dna/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/dna.webp"
             alt="DNA &amp; Epigenomics"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">DNA &amp; Epigenomics</h3></div>
        <p class="scip-modality-card__subtitle">Genomic sequences, splice sites, and chromatin regulatory tracks</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">A·C·G·T · ATAC / ChIP-seq</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/rna/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/rna.webp"
             alt="RNA"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">RNA</h3></div>
        <p class="scip-modality-card__subtitle">Messengers that fold, pair, and regulate</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">A·C·G·U · Secondary Structure</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/ecg/"
       data-domain="med" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--med">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/ecg.webp"
             alt="ECG &amp; Wearable Sensors"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">ECG &amp; Wearable Sensors</h3></div>
        <p class="scip-modality-card__subtitle">12-lead cardiac rhythms and multi-axis wearable IMU physiology</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">Medicine</span>
          <span class="scip-modality-tag">12-Lead ECG · 100 Hz IMU</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/eeg/"
       data-domain="med" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--med">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/eeg.webp"
             alt="Neuroimaging &amp; 3D Medical CT"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Neuroimaging &amp; 3D Medical CT</h3></div>
        <p class="scip-modality-card__subtitle">Scalp EEG oscillations, resting-state fMRI connectomes, and 3D CT volumes</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">Medicine</span>
          <span class="scip-modality-tag">EEG · fMRI · 3D Volumetric CT</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/molecule/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/molecule.webp"
             alt="3D Molecules"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">3D Molecules</h3></div>
        <p class="scip-modality-card__subtitle">3D atomic coordinates, chemical bonds, and quantum properties</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">3D Conformer · XYZ</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/nmr/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/nmr.webp"
             alt="NMR"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">NMR</h3></div>
        <p class="scip-modality-card__subtitle">Atomic nuclei acting as tiny local magnets</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">1H · 13C · ppm</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/ms/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/ms.webp"
             alt="Mass Spectrometry"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Mass Spectrometry</h3></div>
        <p class="scip-modality-card__subtitle">Weighing molecular fragments by mass-to-charge</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">MS/MS · m/z Peak List</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/singlecell/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/singlecell.webp"
             alt="Single-Cell"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Single-Cell</h3></div>
        <p class="scip-modality-card__subtitle">Reading tens of thousands of genes per cell</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Cell × Gene Matrix</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/bioacoustics/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/bioacoustics.webp"
             alt="Bioacoustics &amp; Audio Spectrograms"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Bioacoustics &amp; Audio Spectrograms</h3></div>
        <p class="scip-modality-card__subtitle">Wildlife acoustic waveforms and 2D bioacoustic spectrograms</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Waveform · 2D Spectrogram</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/astronomy/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/astronomy.webp"
             alt="Astronomy"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Astronomy</h3></div>
        <p class="scip-modality-card__subtitle">Optical galaxy spectra, gravitational-wave strains, and light curves</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">Earth &amp; Space</span>
          <span class="scip-modality-tag">DESI Spectra · GW · Light Curve</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/seismic/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/seismic.webp"
             alt="Seismology"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Seismology</h3></div>
        <p class="scip-modality-card__subtitle">Three-component ground motion and earthquake waveforms</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">Earth &amp; Space</span>
          <span class="scip-modality-tag">3-Component Seismic Waveform</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/weather/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/weather.webp"
             alt="Weather &amp; Earth Observation"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Weather &amp; Earth Observation</h3></div>
        <p class="scip-modality-card__subtitle">Global 3D atmospheric grids, station series, and 13-band Sentinel-2 EO</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">Earth &amp; Space</span>
          <span class="scip-modality-tag">ERA5 3D Grid · Sentinel-2 EO</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/radar/"
       data-domain="eng" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--eng">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/radar.webp"
             alt="Radar &amp; Particle Physics Jets"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Radar &amp; Particle Physics Jets</h3></div>
        <p class="scip-modality-card__subtitle">Modulated radar echoes and LHC high-energy particle jet point clouds</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--eng">Engineering &amp; Physics</span>
          <span class="scip-modality-tag">Radar Echo · LHC Jet Cloud</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/vibration/"
       data-domain="eng" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--eng">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/vibration.webp"
             alt="Vibration &amp; Fluid PDEs"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Vibration &amp; Fluid PDEs</h3></div>
        <p class="scip-modality-card__subtitle">High-frequency machinery diagnostics and 2D spatiotemporal fluid PDEs</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--eng">Engineering &amp; Physics</span>
          <span class="scip-modality-tag">12 kHz Vibration · 2D PDE Field</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/microscopy/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/microscopy.webp"
             alt="Microscopy, Video &amp; Pathology"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Microscopy, Video &amp; Pathology</h3></div>
        <p class="scip-modality-card__subtitle">Multi-channel fluorescence, live-cell time-lapse video, and WSI histopathology</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Fluorescence · Video · WSI H&amp;E</span>
        </div>
      </div>
    </a></div>

  <p class="scip-modality-caption">33 supported scientific modalities across 19 disciplines (50 benchmarks)</p>
</div>
<script>
(function () {
  var root = document.currentScript && document.currentScript.previousElementSibling;
  if (!root || !root.hasAttribute('data-scip-gallery')) return;
  var buttons = root.querySelectorAll('.scip-modality-filter');
  var cards = root.querySelectorAll('.scip-modality-card');
  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var filter = btn.getAttribute('data-filter');
      buttons.forEach(function (other) {
        var active = other === btn;
        other.classList.toggle('is-active', active);
        other.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      cards.forEach(function (card) {
        var show = filter === 'all'
          || (filter === 'wanted' ? card.getAttribute('data-status') === 'wanted' : card.getAttribute('data-domain') === filter);
        card.hidden = !show;
      });
    });
  });
})();
</script>

---

Section pages:

- [Chemistry](/Sage-SciPerception/modalities/chemistry/): Molecular spectroscopy and chemical modalities in Sage-SciPerception.
- [Materials](/Sage-SciPerception/modalities/materials/): Periodic crystal structures and X-ray diffraction modalities in Sage-SciPerception.
- [Biology](/Sage-SciPerception/modalities/biology/): Protein, DNA, and RNA sequence and structure modalities in Sage-SciPerception.
- [Medicine](/Sage-SciPerception/modalities/medicine/): Physiological time-series modalities (ECG and EEG) in Sage-SciPerception.
- [Earth & Space](/Sage-SciPerception/modalities/earth/): Astronomical, seismic, and meteorological time-series modalities in Sage-SciPerception.
- [Engineering & Physics](/Sage-SciPerception/modalities/engineering/): Radar electromagnetic waveforms and industrial machinery vibration modalities in Sage-SciPerception.
