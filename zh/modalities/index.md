# 支持模态

> 按化学、材料、生物、医学、地球与宇宙、物理与工程浏览 Sage-SciPerception 支持的科学模态、常见公开数据集与实测效果。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

书生·元征（Sage-SciPerception）当前支持 **33 类科学表征模态，覆盖 19 个学科方向（50 项基准）**，将三维分子构象、核磁共振（NMR）、串联质谱（MS/MS）、红外/拉曼/紫外及跨仪器多谱分子表征、晶体图与催化表面、XRD 与材料扫描电镜（SEM）、生物序列与表观基因组染色质轨迹、单细胞表达谱、荧光显微/活细胞延时视频/全切片病理（WSI）、心电/脑电/可穿戴传感/静息态 fMRI/3D 医学体积 CT、天文光学光谱、全球三维大气网格与多光谱卫星遥感、高能物理粒子喷注、二维流体 PDE 场以及物理时间序列波形映射到语言模型嵌入空间。点击任意模态卡片查看**模态简介**、**领域常见数据集**与 **Sage-SciPerception 实测效果**。

<div class="scip-modality-showcase" data-scip-gallery>
  <div class="scip-modality-filters" role="group" aria-label="按学科筛选模态"><button type="button"
            class="scip-modality-filter is-active"
            data-filter="all"
            aria-pressed="true">全部</button><button type="button"
            class="scip-modality-filter"
            data-filter="chem"
            aria-pressed="false">化学</button><button type="button"
            class="scip-modality-filter"
            data-filter="mat"
            aria-pressed="false">材料</button><button type="button"
            class="scip-modality-filter"
            data-filter="bio"
            aria-pressed="false">生物</button><button type="button"
            class="scip-modality-filter"
            data-filter="med"
            aria-pressed="false">医学</button><button type="button"
            class="scip-modality-filter"
            data-filter="earth"
            aria-pressed="false">地球与宇宙</button><button type="button"
            class="scip-modality-filter"
            data-filter="eng"
            aria-pressed="false">物理与工程</button></div>

  <div class="scip-modality-grid"><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/spectra/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/spectra.webp"
             alt="光谱"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">光谱</h3></div>
        <p class="scip-modality-card__subtitle">分子如何吸收与散射光</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">化学</span>
          <span class="scip-modality-tag">红外 · 拉曼 · 紫外-可见</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/cif/"
       data-domain="mat" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--mat">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/cif.webp"
             alt="晶体与催化表面"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">晶体与催化表面</h3></div>
        <p class="scip-modality-card__subtitle">周期性晶格结构与催化吸附三维原子表面</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">材料</span>
          <span class="scip-modality-tag">CIF · 晶格图 · OC20 催化表面</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/xrd/"
       data-domain="mat" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--mat">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/xrd.webp"
             alt="X 射线衍射与电镜"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">X 射线衍射与电镜</h3></div>
        <p class="scip-modality-card__subtitle">晶体衍射角指纹与材料扫描电镜微观组织</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--mat">材料</span>
          <span class="scip-modality-tag">一维图谱 · 2θ · SEM 电镜</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/protein/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/protein.webp"
             alt="蛋白质"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">蛋白质</h3></div>
        <p class="scip-modality-card__subtitle">折叠的链条，生命的执行者</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">序列 · 结构</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/dna/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/dna.webp"
             alt="DNA 与表观基因组"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">DNA 与表观基因组</h3></div>
        <p class="scip-modality-card__subtitle">基因组序列、剪接位点与染色质调控轨迹</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">A·C·G·T · ATAC / ChIP-seq</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/rna/"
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
        <p class="scip-modality-card__subtitle">会折叠、会行动的信使</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">A·C·G·U · 二级结构</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/ecg/"
       data-domain="med" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--med">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/ecg.webp"
             alt="心电与可穿戴传感"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">心电与可穿戴传感</h3></div>
        <p class="scip-modality-card__subtitle">12 导联心电节律与多轴可穿戴生理运动传感</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">医学</span>
          <span class="scip-modality-tag">12 导联 ECG · 100 Hz IMU</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/eeg/"
       data-domain="med" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--med">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/eeg.webp"
             alt="脑电、脑成像与 3D 医学影像"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">脑电、脑成像与 3D 医学影像</h3></div>
        <p class="scip-modality-card__subtitle">头皮脑电节律、静息态 fMRI 连接组与三维体积 CT</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--med">医学</span>
          <span class="scip-modality-tag">EEG · fMRI · 三维体积 CT</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/molecule/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/molecule.webp"
             alt="3D 分子"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">3D 分子</h3></div>
        <p class="scip-modality-card__subtitle">三维原子构象、化学键与量子化学性质</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">化学</span>
          <span class="scip-modality-tag">三维构象 · XYZ</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/nmr/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/nmr.webp"
             alt="核磁共振"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">核磁共振</h3></div>
        <p class="scip-modality-card__subtitle">把原子核当作微小的磁铁</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">化学</span>
          <span class="scip-modality-tag">1H · 13C · ppm</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/ms/"
       data-domain="chem" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--chem">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/ms.webp"
             alt="质谱"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">质谱</h3></div>
        <p class="scip-modality-card__subtitle">把分子打碎来称重</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--chem">化学</span>
          <span class="scip-modality-tag">MS/MS · m/z 峰列表</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/singlecell/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/singlecell.webp"
             alt="单细胞"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">单细胞</h3></div>
        <p class="scip-modality-card__subtitle">一次一个细胞，读出上万个基因</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">细胞 × 基因矩阵</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/bioacoustics/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/bioacoustics.webp"
             alt="生物声学与声谱图"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">生物声学与声谱图</h3></div>
        <p class="scip-modality-card__subtitle">野生动物原始声学波形与二维生物声学频谱图</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">原始波形 · 二维声谱图</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/astronomy/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/astronomy.webp"
             alt="天文信号与光谱"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">天文信号与光谱</h3></div>
        <p class="scip-modality-card__subtitle">河外光学光谱、引力波应变波形与恒星光变曲线</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">地球与宇宙</span>
          <span class="scip-modality-tag">DESI 光谱 · 引力波 · 光变曲线</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/seismic/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/seismic.webp"
             alt="地震波"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">地震波</h3></div>
        <p class="scip-modality-card__subtitle">三分量地表震动与地震事件波形</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">地球与宇宙</span>
          <span class="scip-modality-tag">三分量地震波形</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/weather/"
       data-domain="earth" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--earth">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/weather.webp"
             alt="气象与卫星遥感观测"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">气象与卫星遥感观测</h3></div>
        <p class="scip-modality-card__subtitle">全球三维大气网格、气象时序与 13 波段多光谱卫星遥感</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--earth">地球与宇宙</span>
          <span class="scip-modality-tag">ERA5 三维网格 · 多光谱遥感</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/radar/"
       data-domain="eng" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--eng">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/radar.webp"
             alt="雷达信号与高能物理喷注"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">雷达信号与高能物理喷注</h3></div>
        <p class="scip-modality-card__subtitle">雷达调制回波与大型强子对撞机粒子喷注点云</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--eng">物理与工程</span>
          <span class="scip-modality-tag">雷达回波 · 粒子喷注点云</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/vibration/"
       data-domain="eng" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--eng">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/vibration.webp"
             alt="工业振动与流体 PDE"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">工业振动与流体 PDE</h3></div>
        <p class="scip-modality-card__subtitle">旋转机械高频振动诊断与二维时空流体偏微分方程场</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--eng">物理与工程</span>
          <span class="scip-modality-tag">12 kHz 振动 · 二维 PDE 场</span>
        </div>
      </div>
    </a><a class="scip-modality-card"
       href="/Sage-SciPerception/zh/modalities/microscopy/"
       data-domain="bio" data-status="released">
      <div class="scip-modality-card__art scip-modality-card__art--bio">
        <img class="scip-modality-card__img"
             src="/Sage-SciPerception/images/modalities/microscopy.webp"
             alt="显微成像、活细胞视频与病理"
             width="640"
             height="360"
             loading="lazy"
             decoding="async" />
      </div>
      <div class="scip-modality-card__body">
        <div class="scip-modality-card__head">
          <h3 class="scip-modality-card__title">显微成像、活细胞视频与病理</h3></div>
        <p class="scip-modality-card__subtitle">多通道荧光显微、活细胞延时视频与全切片组织病理</p>
        <div class="scip-modality-card__tags">
          <span class="scip-modality-tag scip-modality-tag--bio">生物</span>
          <span class="scip-modality-tag">荧光显微 · 延时视频 · 全切片病理</span>
        </div>
      </div>
    </a></div>

  <p class="scip-modality-caption">已支持 33 类科学表征模态，覆盖 19 个学科方向（50 项基准）</p>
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

本节页面：

- [化学](/Sage-SciPerception/zh/modalities/chemistry/): Sage-SciPerception 中的分子光谱与化学表征模态。
- [材料](/Sage-SciPerception/zh/modalities/materials/): Sage-SciPerception 中的三维晶体与 X 射线衍射模态。
- [生物](/Sage-SciPerception/zh/modalities/biology/): Sage-SciPerception 中的蛋白质、DNA 与 RNA 生物序列及结构模态。
- [医学](/Sage-SciPerception/zh/modalities/medicine/): Sage-SciPerception 中的心电图与脑电图生理信号模态。
- [地球与宇宙](/Sage-SciPerception/zh/modalities/earth/): Sage-SciPerception 中的天文、地震波与气象时序科学模态。
- [物理与工程](/Sage-SciPerception/zh/modalities/engineering/): Sage-SciPerception 中的雷达电磁波形与工业机械振动模态。
