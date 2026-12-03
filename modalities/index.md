# Supported Modalities

> Browse the scientific modalities supported by Sage-SciPerception across Chemistry, Materials, Biology, and Medicine.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Sage-SciPerception projects spectral patches, crystal graphs, diffraction profiles, biological sequences, and physiological recordings into a language model's embedding space. Click any supported modality card for its **overview**, **common datasets**, and **Sage-SciPerception benchmark results**; click a dashed **Wanted** card to claim a frontier modality on GitHub Issues.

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
            data-filter="wanted"
            aria-pressed="false">Community Wanted</button></div>

  <div class="scip-modality-grid"><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/spectra/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M8 52 H112" opacity="0.45"/>
          <path d="M12 52 C20 52, 23 18, 28 18 C33 18, 35 50, 42 50 C48 50, 50 32, 54 32 C58 32, 60 51, 66 51 C72 51, 75 12, 80 12 C85 12, 87 49, 93 49 C98 49, 100 38, 104 38 C108 38, 109 52, 112 52"/>
        </svg></div>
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
      <div class="scip-modality-card__art scip-modality-card__art--mat" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5">
          <polygon points="34,32 60,14 86,32 60,50" opacity="0.65"/>
          <line x1="60" y1="14" x2="60" y2="50" opacity="0.4"/>
          <line x1="34" y1="32" x2="86" y2="32" opacity="0.4"/>
          <circle cx="60" cy="14" r="3.8" fill="currentColor"/><circle cx="60" cy="50" r="3.8" fill="currentColor"/>
          <circle cx="34" cy="32" r="3.8" fill="currentColor"/><circle cx="86" cy="32" r="3.8" fill="currentColor"/>
          <circle cx="60" cy="32" r="4.5" fill="currentColor" opacity="0.75"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Crystals</h3></div>
        <p class="scip-modality-card__subtitle">Periodic arrangements of atoms in 3D space</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">Materials</span>
          <span class="scip-modality-tag">CIF · Crystal Graph</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/xrd/"
       data-domain="mat" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--mat" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round">
          <line x1="12" y1="52" x2="108" y2="52" opacity="0.45"/>
          <line x1="22" y1="52" x2="22" y2="26"/><line x1="32" y1="52" x2="32" y2="41"/>
          <line x1="42" y1="52" x2="42" y2="12"/><line x1="53" y1="52" x2="53" y2="34"/>
          <line x1="64" y1="52" x2="64" y2="20"/><line x1="75" y1="52" x2="75" y2="44"/>
          <line x1="86" y1="52" x2="86" y2="30"/><line x1="97" y1="52" x2="97" y2="40"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">X-ray Diffraction</h3></div>
        <p class="scip-modality-card__subtitle">Diffraction-angle fingerprints of crystal symmetry</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">Materials</span>
          <span class="scip-modality-tag">1D Pattern · 2θ</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/protein/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
          <path d="M16 34 C22 14, 28 50, 34 30 C40 12, 46 50, 52 30 C56 18, 62 24, 68 34"/>
          <line x1="74" y1="22" x2="102" y2="22" stroke-width="3.2" opacity="0.7"/>
          <line x1="74" y1="32" x2="98" y2="32" stroke-width="3.2" opacity="0.7"/>
          <line x1="74" y1="42" x2="104" y2="42" stroke-width="3.2" opacity="0.7"/>
        </svg></div>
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
      <div class="scip-modality-card__art scip-modality-card__art--bio" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
          <path d="M18 20 C32 20, 36 44, 50 44 C64 44, 68 20, 82 20 C96 20, 98 44, 104 44"/>
          <path d="M18 44 C32 44, 36 20, 50 20 C64 20, 68 44, 82 44 C96 44, 98 20, 104 20"/>
          <line x1="26" y1="22" x2="26" y2="42" opacity="0.5"/><line x1="42" y1="24" x2="42" y2="40" opacity="0.5"/>
          <line x1="58" y1="24" x2="58" y2="40" opacity="0.5"/><line x1="74" y1="22" x2="74" y2="42" opacity="0.5"/>
          <line x1="90" y1="22" x2="90" y2="42" opacity="0.5"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">DNA</h3></div>
        <p class="scip-modality-card__subtitle">Four-letter genomic sequences and regulatory sites</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">A·C·G·T Sequence</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/rna/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
          <path d="M52 54 V28 C52 14, 68 14, 68 28 V54"/>
          <line x1="52" y1="30" x2="68" y2="30" opacity="0.55"/><line x1="52" y1="37" x2="68" y2="37" opacity="0.55"/>
          <line x1="52" y1="44" x2="68" y2="44" opacity="0.55"/><line x1="52" y1="51" x2="68" y2="51" opacity="0.55"/>
          <circle cx="60" cy="14" r="2.2" fill="currentColor" opacity="0.65"/>
        </svg></div>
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
      <div class="scip-modality-card__art scip-modality-card__art--med" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M10 36 H30 L35 28 L40 36 H48 L53 43 L59 12 L65 51 L70 36 H82 L88 29 L94 36 H110"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Electrocardiogram</h3></div>
        <p class="scip-modality-card__subtitle">Electrical rhythms of the heart across 12 leads</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">Medicine</span>
          <span class="scip-modality-tag">12-Lead Time Series</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/eeg/"
       data-domain="med" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--med" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round">
          <path d="M16 18 Q24 11 32 18 T48 18 T64 18 T80 18 T96 18 T106 18"/>
          <path d="M16 32 Q23 26 30 32 T44 32 T58 32 T72 32 T86 32 T106 32" opacity="0.8"/>
          <path d="M16 46 Q25 39 34 46 T52 46 T70 46 T88 46 T106 46" opacity="0.65"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Electroencephalogram</h3></div>
        <p class="scip-modality-card__subtitle">Neural oscillations recorded through the scalp</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">Medicine</span>
          <span class="scip-modality-tag">Multi-Channel Time Series</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;3D&#43;molecules&#43;%28SMILES&#43;/&#43;Graph%29" target="_blank" rel="noopener noreferrer"
       data-domain="chem" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--chem" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5">
          <polygon points="60,16 74,24 74,40 60,48 46,40 46,24" opacity="0.7"/>
          <line x1="74" y1="24" x2="88" y2="16"/><line x1="46" y1="40" x2="32" y2="48"/>
          <circle cx="60" cy="16" r="3" fill="currentColor"/><circle cx="74" cy="24" r="3" fill="currentColor"/>
          <circle cx="46" cy="40" r="3" fill="currentColor"/><circle cx="88" cy="16" r="2.6" fill="currentColor" opacity="0.7"/>
          <circle cx="32" cy="48" r="2.6" fill="currentColor" opacity="0.7"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Molecules</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Atoms, chemical bonds, and 3D conformers</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">SMILES · Graph · 3D</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;NMR&#43;spectra" target="_blank" rel="noopener noreferrer"
       data-domain="chem" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--chem" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
          <line x1="12" y1="52" x2="108" y2="52" opacity="0.45"/>
          <path d="M24 52 V34 M28 52 V30 M46 52 V14 M49 52 V18 M52 52 V16 M74 52 V24 M78 52 V24 M92 52 V38"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">NMR</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Atomic nuclei acting as tiny local magnets</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">1H · 13C · ppm</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;mass&#43;spectrometry" target="_blank" rel="noopener noreferrer"
       data-domain="chem" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--chem" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
          <line x1="14" y1="52" x2="106" y2="52" opacity="0.45"/>
          <line x1="28" y1="52" x2="28" y2="38"/><line x1="42" y1="52" x2="42" y2="24"/>
          <line x1="56" y1="52" x2="56" y2="12"/><line x1="72" y1="52" x2="72" y2="31"/>
          <line x1="88" y1="52" x2="88" y2="41"/><circle cx="56" cy="12" r="2.4" fill="currentColor"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Mass Spectrometry</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Weighing molecular fragments by mass-to-charge</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">Chemistry</span>
          <span class="scip-modality-tag">m/z Peak List</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/modalities/singlecell/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.4">
          <circle cx="36" cy="24" r="2.4" fill="currentColor" opacity="0.7"/><circle cx="44" cy="20" r="2" fill="currentColor" opacity="0.5"/>
          <circle cx="40" cy="30" r="2.2" fill="currentColor" opacity="0.6"/><circle cx="76" cy="28" r="2.4" fill="currentColor" opacity="0.7"/>
          <circle cx="84" cy="24" r="2" fill="currentColor" opacity="0.5"/><circle cx="80" cy="36" r="2.2" fill="currentColor" opacity="0.6"/>
          <circle cx="58" cy="46" r="2.4" fill="currentColor" opacity="0.7"/><circle cx="66" cy="44" r="2" fill="currentColor" opacity="0.5"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Single-Cell</h3></div>
        <p class="scip-modality-card__subtitle">Reading tens of thousands of genes per cell</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Cell × Gene Matrix</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;microscopy&#43;imaging" target="_blank" rel="noopener noreferrer"
       data-domain="bio" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--bio" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.4">
          <ellipse cx="44" cy="34" rx="14" ry="10" opacity="0.65"/><circle cx="44" cy="34" r="3.5" fill="currentColor" opacity="0.6"/>
          <ellipse cx="76" cy="28" rx="12" ry="9" opacity="0.65"/><circle cx="76" cy="28" r="3" fill="currentColor" opacity="0.6"/>
          <ellipse cx="66" cy="46" rx="10" ry="7" opacity="0.5"/><circle cx="66" cy="46" r="2.5" fill="currentColor" opacity="0.5"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Microscopy</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Direct visual views of cells and organelles</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">Biology</span>
          <span class="scip-modality-tag">Multi-Channel · 3D Image</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;astronomy&#43;light&#43;curves&#43;and&#43;spectra" target="_blank" rel="noopener noreferrer"
       data-domain="earth" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--earth" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
          <circle cx="32" cy="18" r="1.5" fill="currentColor" opacity="0.5"/><circle cx="78" cy="16" r="1.8" fill="currentColor" opacity="0.6"/>
          <circle cx="94" cy="24" r="1.4" fill="currentColor" opacity="0.5"/>
          <path d="M16 42 H36 L40 50 L46 50 L50 42 H70 L74 49 L79 49 L83 42 H104"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Astronomy</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Flickering, shifting starlight and sky surveys</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">Earth &amp; Space</span>
          <span class="scip-modality-tag">Light Curve · Spectrum</span>
        </div>
      </div>
    </a><a class="scip-modality-card is-wanted"
       href="https://github.com/InternLM/Sage-SciPerception/issues/new?labels=help&#43;wanted&amp;title=feat%28modality%29:&#43;support&#43;weather&#43;and&#43;climate&#43;grids" target="_blank" rel="noopener noreferrer"
       data-domain="earth" data-status="wanted">
      <div class="scip-modality-card__art scip-modality-card__art--earth" aria-hidden="true"><svg viewBox="0 0 120 64" fill="none" stroke="currentColor" stroke-width="1.4">
          <circle cx="60" cy="32" r="20" opacity="0.65"/>
          <ellipse cx="60" cy="32" rx="20" ry="8" opacity="0.45"/>
          <ellipse cx="60" cy="32" rx="9" ry="20" opacity="0.45"/>
        </svg></div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">Weather &amp; Climate</h3><span class="scip-modality-badge">Wanted</span></div>
        <p class="scip-modality-card__subtitle">Modeling the atmosphere as a 3D fluid grid</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">Earth &amp; Space</span>
          <span class="scip-modality-tag">Lat × Lon × Level × Time</span>
        </div>
      </div>
    </a></div>

  <p class="scip-modality-caption">8 supported scientific modalities (9 benchmarks) + 7 frontier modalities open for community contribution (click dashed cards to claim on GitHub Issues)</p>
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
