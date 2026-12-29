/**
 * English versions of the texts the backend, the geometry workers and the solver send (they always write Turkish).
 *
 * Each rule is [Turkish pattern, English template]. `{}` matches any text; the matches are translated by the same rules
 * and fill the `{}` of the template in order (`{0}`, `{1}`, ... pick one explicitly). `{;}` is a list joined with
 * "; ", translated item by item. A text without a rule is shown as it is, so a missing rule never hides a message.
 */
type Rule = readonly [string, string];

const PROGRESS: Rule[] = [
  // geometry processing (python/rka_py/geometry/cad.py, backend/app/geom_worker.py, geom_jobs.py)
  ['Sırada bekliyor', 'Waiting in the queue'],
  ['İşlem başladı', 'Processing started'],
  ['Hazır', 'Ready'],
  ['CAD dosyası okunuyor', 'Reading the CAD file'],
  ['{} yüzey okundu', '{} faces read'],
  ['Onarım denemesi {} (tolerans {} mm)', 'Healing attempt {} (tolerance {} mm)'],
  ['Onarım denemesi {}', 'Healing attempt {}'],
  ['Seçilen onarımla nihai ağ üretiliyor', 'Building the final mesh with the selected healing'],
  ['Nihai ağ üretiliyor', 'Building the final mesh'],
  ['Ağ onarılıyor', 'Repairing the mesh'],
  ['Ağ onarıldı (kaynak, delik doldurma)', 'Mesh repaired (welding, hole filling)'],
  ['Onarılmış model ağlanıyor', 'Meshing the healed model'],
  ['Önbellekteki model bu boyutta kapalı değil; onarım yeniden çalıştırılıyor', 'The cached model is not closed at this mesh size; running healing again'],
  ['Şekil ağlanıyor', 'Meshing the shape'],
  ['Ağ dosyası okunuyor', 'Reading the mesh file'],
  ['Ağ istatistikleri ve önbellek', 'Mesh statistics and cache'],
  ['Ağ istatistikleri', 'Mesh statistics'],
  // solver stages (apps/rka_solve, backend/mock_solver.py)
  ['Yoğun MoM matrisi dolduruluyor (N={})', 'Filling the dense MoM matrix (N={})'],
  ['MLFMA operatörü kuruluyor (N={})', 'Building the MLFMA operator (N={})'],
  ['LU ayrıştırması (doğrudan çözücü)', 'LU factorization (direct solver)'],
  ['Ön koşullayıcı kuruluyor ({})', 'Building the preconditioner ({})'],
  ['Ön koşullayıcı kuruluyor', 'Building the preconditioner'],
  ['{} uyarım çözülüyor', 'Solving {} excitations'],
  ['Sağ taraf vektörleri yazılıyor', 'Writing the right-hand side vectors'],
  ['Operatör {} vektöre uygulanıyor', 'Applying the operator to {} vectors'],
  ['Uzak alan ve RCS toplandı', 'Far field and RCS accumulated'],
  ['Uzak alan ve RCS hesaplanıyor', 'Computing the far field and RCS'],
  ['Sonuçlar yazılıyor', 'Writing the results'],
  ['Sonuç dosyası yazılıyor', 'Writing the result file'],
  ['Matris/ağ yapıları hazırlanıyor', 'Preparing the matrix and mesh structures'],
  ['Yoğun Z matrisi dolduruluyor', 'Filling the dense Z matrix'],
  ['Yakın alan matrisi ve MLFMA ağacı', 'Near-field matrix and MLFMA tree'],
  // training (backend/app/train_worker.py)
  ['Öznitelikler hazırlanıyor', 'Preparing the features'],
  ['Yerel kopyalar güncel', 'Local copies are up to date'],
];

const GEOMETRY: Rule[] = [
  ['Geometri bulunamadı: {}', 'Geometry not found: {}'],
  ['Geometri işlenemedi, ağ yok: {}', 'The geometry could not be processed, there is no mesh: {}'],
  ['Geometri işlenemedi: {}', 'The geometry could not be processed: {}'],
  ['Geometri işlenemedi', 'The geometry could not be processed'],
  ['Geometri işlemi başarısız: {}', 'Geometry processing failed: {}'],
  ['Geometri hâlâ işleniyor; hazır olunca tekrar deneyin', 'The geometry is still being processed; try again when it is ready'],
  ['Geometri hâlâ işleniyor; bitince yeniden ağ örebilirsiniz', 'The geometry is still being processed; you can remesh it when it is ready'],
  ['Geometri çalışan/bekleyen işler tarafından kullanılıyor: {}', 'The geometry is used by running or queued jobs: {}'],
  ['Geometri silinmiş', 'The geometry has been deleted'],
  ['Geometri modülü (rka_py.geometry) yüklenemedi: {}', 'Could not load the geometry module (rka_py.geometry): {}'],
  ['Özgün CAD dosyası bulunamadı; yeniden ağ örülemez', 'The original CAD file is missing; remeshing is not possible'],
  [
    'Yalnızca CAD (STEP/IGES) ve üretilmiş geometriler yeniden ağlanabilir; düz ağ dosyası için dosyayı yeniden yükleyin',
    'Only CAD (STEP/IGES) and generated geometries can be remeshed; upload a plain mesh file again instead',
  ],
  ["Desteklenmeyen dosya türü '{}'. Desteklenenler: {}", "Unsupported file type '{}'. Supported: {}"],
  ["scale 0'dan büyük sonlu bir sayı olmalı", 'scale must be a finite number greater than 0'],
  ['STEP/IGES için metre cinsinden pozitif bir hedef kenar uzunluğu girin', 'Enter a positive target edge length in metres for STEP/IGES'],
  ['Dosya çok büyük', 'The file is too large'],
  ['Dosya boş', 'The file is empty'],
  ["Bilinmeyen şekil: '{}'. Geçerli şekiller: {}", "Unknown shape: '{}'. Valid shapes: {}"],
  ['Bilinmeyen şekil: {}', 'Unknown shape: {}'],
  ["'{}' için bilinmeyen parametre(ler): {}. Geçerli parametreler: {}", "Unknown parameter(s) for '{}': {}. Valid parameters: {}"],
  ["'{}' ({}) 0'dan büyük olmalı (girilen: {})", "'{}' ({}) must be greater than 0 (entered: {})"],
  ["'{}' ({}) en az {} olmalı (girilen: {})", "'{}' ({}) must be at least {} (entered: {})"],
  ["'{}' ({}) en fazla {} olmalı (girilen: {})", "'{}' ({}) must be at most {} (entered: {})"],
  ['Ağ üretimi/okuma zaman aşımına uğradı (çok ince ağ boyutu olabilir)', 'Meshing or reading timed out (the mesh size may be too fine)'],
  ['Ağ verisi bulunamadı', 'Mesh data not found'],
  ['Ağ boyutu geçersiz', 'Invalid mesh size'],
  ['Ağda hiç üçgen yok', 'The mesh has no triangles'],
  ['İşlem yarıda kesildi: sunucu yeniden başlatıldı', 'Processing was interrupted: the server restarted'],
  ['İşlem iptal edildi', 'Processing was cancelled'],
  ['bilinmeyen işlem: {}', 'unknown operation: {}'],
  ['bilinmeyen hata', 'unknown error'],
  ['Yüzeyler için üçgen üretilemedi', 'The faces could not be triangulated'],
  ['CAD dosyasında ağ oluşturulabilecek yüzey/katı yok', 'The CAD file has no faces or solids that can be meshed'],
  ['CAD dosyasında ağ oluşturulabilecek yüzey yok', 'The CAD file has no faces that can be meshed'],
  ['CAD modelinin boyutu geçersiz', 'The CAD model has an invalid size'],
  ['CAD ağı üretilemedi: nihai ağ hiçbir onarım denemesiyle oluşturulamadı', 'CAD meshing failed: no healing attempt produced a final mesh'],
  ['CAD ağı üretilemedi: {}', 'CAD meshing failed: {}'],
  ['CAD dosyasından ağ üretilemedi: {;}', 'The CAD file could not be meshed: {;}'],
  ['zaman aşımı: bu deneme {} sn içinde bitmedi, iptal edildi', 'timeout: this attempt did not finish within {} s and was cancelled'],
  ['zaman bütçesi doldu, atlandı', 'time budget used up, skipped'],
  ['kaba ağ başarısız, ince ağla yeniden denenecek', 'the coarse mesh failed, trying again with the fine mesh'],
  ["desteklenmeyen CAD uzantısı '{}' (STEP/IGES: {})", "unsupported CAD extension '{}' (STEP/IGES: {})"],
  // warnings of the CAD report and of the mesh estimate
  ['CAD onarıldı: {} küçük delik dolduruldu', 'CAD healed: {} small holes filled'],
  ['CAD onarımı {} mm toleransla uygulandı', 'CAD healing applied with a tolerance of {} mm'],
  ['{} katı birleştirildi, yalnızca dış yüzey ağlandı', '{} solids fused, only the outer surface was meshed'],
  ['Katılar birleştirilemedi; iç yüzeyler kalmış olabilir', 'The solids could not be fused; internal faces may remain'],
  ['{} serbest yüzey katılara ait olmadığı için yok sayıldı', '{} free faces ignored because they belong to no solid'],
  ['Manifold olmayan {} kenar var', 'There are {} non-manifold edges'],
  [
    'Yüzey kapalı değil ({} sınır kenarı): CFIE kullanılamaz, EFIE seçilecek',
    'The surface is not closed ({} boundary edges): CFIE is not available, EFIE will be used',
  ],
  [
    'Önbellekteki onarım bu ağ boyutunda kapalı yüzey vermedi; onarım yeniden çalıştırıldı',
    'The cached healing gave no closed surface at this mesh size; healing was run again',
  ],
  ['OpenCASCADE mm → m, ek ölçek ×{}', 'OpenCASCADE mm → m, extra scale ×{}'],
  ['Ağda üçgen yok.', 'The mesh has no triangles.'],
  [
    'Ağ bu frekans için çok kaba: en uzun kenar λ/{} (λ/8 veya daha ince olmalı); doğruluk düşebilir.',
    'The mesh is too coarse for this frequency: longest edge λ/{} (should be λ/8 or finer); accuracy may suffer.',
  ],
  [
    'Ağ gereğinden çok ince (en uzun kenar < λ/40); bilinmeyen sayısı gereksiz yüksek olabilir.',
    'The mesh is finer than needed (longest edge < λ/40); the number of unknowns may be unnecessarily high.',
  ],
  ['Yüzey kapalı değil; MFIE/CFIE kullanılamaz, EFIE kullanılacaktır.', 'The surface is not closed; MFIE/CFIE are not available, EFIE will be used.'],
  [
    'Ağda {} çok yüzlü (non-manifold) kenar var; bu kenarlar RWG bilinmeyeni oluşturmaz.',
    'The mesh has {} non-manifold edges; these edges carry no RWG unknowns.',
  ],
  [
    'Bilinmeyen sayısı ({}) 1 milyonu aşıyor; bellek ve süre hedefleri aşılabilir.',
    'More than 1 million unknowns ({}); the memory and time targets may be exceeded.',
  ],
  ["Yoğun MoM matrisi 8 GB'ı aşıyor; MLFMA tercih edin.", 'The dense MoM matrix exceeds 8 GB; prefer MLFMA.'],
  // shapes (python/rka_py/geometry/shapes.py)
  ['Küre', 'Sphere'],
  ['Kare plaka', 'Rectangular plate'],
  ['Küp', 'Cube'],
  ['Silindir', 'Cylinder'],
  ['Çift ogive', 'Double ogive'],
  ['NASA badem', 'NASA almond'],
  ['Badem (NASA)', 'NASA almond'],
  ['Koni-küre', 'Cone-sphere'],
  ['Yarıçap', 'Radius'],
  ['Azami yarıçap', 'Max. radius'],
  ['Maks. yarıçap', 'Max. radius'],
  ['Taban yarıçapı', 'Base radius'],
  ['Küre yarıçapı', 'Sphere radius'],
  ['Koni yarı açısı', 'Cone half-angle'],
  ['Uç yarı açısı', 'Tip half-angle'],
  ['Uzunluk (x)', 'Length (x)'],
  ['Genişlik (y)', 'Width (y)'],
  ['X boyu', 'Length (x)'],
  ['Y boyu', 'Width (y)'],
  ['Uzunluk', 'Length'],
  ['Yarı uzunluk', 'Half-length'],
  ['Ön ogive uzunluğu', 'Front ogive length'],
  ['Arka ogive uzunluğu', 'Rear ogive length'],
  ['Toplam boy (z)', 'Total length (z)'],
  ['Boy (z)', 'Length (z)'],
  ['Kenar uzunluğu', 'Side length'],
  ['Kenar', 'Side'],
  ['Yükseklik', 'Height'],
];

const JOBS: Rule[] = [
  ['Geçersiz istek — {;}', 'Invalid request — {;}'],
  ['geçersiz değer', 'invalid value'],
  ['Bulunamadı', 'Not found'],
  ['Genel bağlantı anahtarı gerekli {}', 'Access token required {}'],
  ['İş bulunamadı: {}', 'Job not found: {}'],
  ['İş henüz tamamlanmadı (durum: {})', 'The job has not finished yet (status: {})'],
  ['İş henüz tamamlanmadı', 'The job has not finished yet'],
  ['İş yarıda kesildi: sunucu yeniden başlatıldı', 'The job was interrupted: the server restarted'],
  ['İç hata: {}', 'Internal error: {}'],
  [
    '{} yalnızca kapalı yüzeyler için kullanılabilir; bu geometri açık ({} sınır kenarı var). EFIE seçin.',
    '{} works on closed surfaces only; this geometry is open ({} boundary edges). Select EFIE.',
  ],
  [
    "'direct' çözücü yalnızca yoğun MoM ile kullanılabilir; bu geometri yaklaşık {} bilinmeyen içeriyor (auto yöntemi MLFMA seçer). Yöntemi 'mom' yapın veya çözücü türünü değiştirin.",
    "The 'direct' solver works with dense MoM only; this geometry has about {} unknowns (the auto method picks MLFMA). Set the method to 'mom' or change the solver type.",
  ],
  ["'direct' çözücü yalnızca {} ile kullanılabilir", "The 'direct' solver works with {} only"],
  ['direct çözücü yalnızca {} ile kullanılabilir', 'The direct solver works with {} only'],
  ['Geçersiz açı tanımı: {}', 'Invalid angle definition: {}'],
  ['geçersiz açı tanımı: {}', 'invalid angle definition: {}'],
  ['Uyarım sayısı çok fazla: {} (en fazla {})', 'Too many excitations: {} (at most {})'],
  ['Gözlem sayısı çok fazla: {} uyarım × {} gözlem', 'Too many observations: {} excitations × {} observations'],
  ['en az bir polarizasyon gerekli', 'at least one polarization is required'],
  ['edge_length_m veya frequency_hz verilmeli', 'edge_length_m or frequency_hz is required'],
  ['En az bir polarizasyon seçin', 'Select at least one polarization'],
  ['step sıfır olamaz', 'step cannot be zero'],
  ['step işareti start/stop yönüyle uyumsuz', 'the sign of step does not match the start/stop direction'],
  ['açı listesi boş olamaz', 'the angle list cannot be empty'],
  ['açı listesi boş', 'the angle list is empty'],
  ['açı aralığı boş', 'the angle range is empty'],
  ['açı sayısı çok büyük', 'too many angles'],
  ['uyarım sayısı çok büyük', 'too many excitations'],
  ['bistatik gözlem x uyarım sayısı çok büyük', 'too many bistatic observations × excitations'],
  ['açılar sonlu sayılar olmalı', 'the angles must be finite numbers'],
  ['açı sonlu bir sayı olmalı', 'the angle must be a finite number'],
  ['açı sonlu olmalı', 'the angle must be finite'],
  ['mesh için edge_length_m veya frequency_hz verilmeli', 'the mesh needs edge_length_m or frequency_hz'],
  // solver errors
  ['Çözücü başlatılamadı: {}', 'The solver could not be started: {}'],
  ['Çözücü çıktısı beklenmedik biçimde büyük bir satır içeriyor', 'The solver output contains an unexpectedly long line'],
  ['Çözücü başarıyla çıktı ancak sonuç dosyası üretilmedi', 'The solver exited normally but wrote no result file'],
  ['Çözücü {} numaralı sinyal ile sonlandı. Son çıktı: {}', 'The solver was terminated by signal {}. Last output: {}'],
  ['Çözücü {} numaralı sinyal ile sonlandı', 'The solver was terminated by signal {}'],
  ['Çözücü {} koduyla sonlandı. Son çıktı: {}', 'The solver exited with code {}. Last output: {}'],
  ['Çözücü {} koduyla sonlandı', 'The solver exited with code {}'],
  ['Çözücü yakınsamadı (sahte hata)', 'The solver did not converge (mock error)'],
  ['Çözücü hatası: {}', 'Solver error: {}'],
  ['Beklenmeyen hata: {}', 'Unexpected error: {}'],
  ['Beklenmeyen hata', 'Unexpected error'],
  ['{} ile durduruldu', 'Stopped by {}'],
  ['Geçersiz komut satırı: --config ve --output gerekli', 'Invalid command line: --config and --output are required'],
  ['Ağ dosyası okunamadı: dosya yok: {}', 'Could not read the mesh file: no such file: {}'],
  ['Ağ dosyası okunamadı: {}', 'Could not read the mesh file: {}'],
  ['Ağda çözülecek bilinmeyen yok (kapalı/kenar paylaşan üçgen bulunamadı)', 'The mesh has no unknowns to solve for (no triangles share an edge)'],
  ['{} yalnızca kapalı yüzeylerde kullanılabilir', '{} works on closed surfaces only'],
  ['Yoğun MoM için bellek ayrılamadı (N={})', 'Could not allocate memory for the dense MoM matrix (N={})'],
  [
    'Yoğun MoM için bellek yetersiz: {} gerekli, {} kullanılabilir (method=mlfma kullanın)',
    'Not enough memory for dense MoM: {} needed, {} available (use method=mlfma)',
  ],
  [
    'Yoğun MoM için bellek yetersiz: {} gerekli, {} kullanılabilir (MLFMA bu derlemede yok)',
    'Not enough memory for dense MoM: {} needed, {} available (this build has no MLFMA)',
  ],
  [
    'Bellek yetersiz: yoğun MoM {} gerektirir (kullanılabilir {}). MLFMA yöntemini deneyin.',
    'Not enough memory: dense MoM needs {} ({} available). Try the MLFMA method.',
  ],
  ['Bellek yetersiz {}', 'Out of memory {}'],
  ['MLFMA yakın alan matrisi yok', 'The MLFMA near-field matrix is missing'],
  ['job.json okunamadı: {}', 'Could not read job.json: {}'],
  ['job.json açılamadı: {}', 'Could not open job.json: {}'],
  ['job.json geçersiz: {}', 'Invalid job.json: {}'],
  ["{} geçersiz: '{}' (izin verilenler: {})", "{} is invalid: '{}' (allowed: {})"],
  ['HDF5 hatası: {}', 'HDF5 error: {}'],
  ['HDF5 dosyası kapatılamadı', 'Could not close the HDF5 file'],
  ['job.json bir nesne olmalı', 'job.json must be an object'],
  ["'{}' bir nesne olmalı", "'{}' must be an object"],
  ["açı tanımında '{}' eksik", "'{}' is missing in the angle definition"],
  ["açı tanımında '{}' {}", "angle definition: '{}' {}"],
  ['bir sayı olmalı', 'must be a number'],
  ['sonlu olmalı', 'must be finite'],
  ['açı listesi yalnızca sayı içermeli', 'the angle list may contain only numbers'],
  ['geçersiz açı tanımı (sayı, liste veya {start, stop, step} beklenir)', 'invalid angle definition (a number, a list or {start, stop, step} is expected)'],
  ['mesh.scale > 0 olmalı', 'mesh.scale must be > 0'],
  ['solver.initial_guess dosyası açılamadı: {}', 'Could not open the solver.initial_guess file: {}'],
  ['excitation.polarizations boş olmayan bir liste olmalı', 'excitation.polarizations must be a non-empty list'],
  ['zaman aşımı', 'timeout'],
  // results
  ['Sonuç dosyası geçersiz: {}', 'Invalid result file: {}'],
  ['Sonuç dosyası bulunamadı', 'Result file not found'],
  ['Sonuç dosyası okunamadı: {}', 'Could not read the result file: {}'],
  ['Sonuç dosyası yazılamadı: {}', 'Could not write the result file: {}'],
  ['Sonuç dosyası taşınamadı: {}', 'Could not move the result file: {}'],
  ['Sonuç dosyası oluşturulamadı: {}', 'Could not create the result file: {}'],
  [
    "Bu sonuçta '{}' ile uyarım yok (mevcut polarizasyonlar: {})",
    "This result has no excitation with '{}' (available polarizations: {})",
  ],
  ["Bu işte '{}' polarizasyonu yok", "This job has no '{}' polarization"],
  ['excitation_phi_deg={} için sonuç yok (mevcut φ değerleri: {})', 'No result for excitation_phi_deg={} (available φ values: {})'],
  ['excitation_theta_deg={} için sonuç yok (mevcut θ değerleri: {})', 'No result for excitation_theta_deg={} (available θ values: {})'],
  ['{} için sonuç yok', 'No result for {}'],
  ['Bistatik sonuç dosyasında gözlem açıları yok', 'The bistatic result file has no observation angles'],
  ['Bu işte yüzey akımı kaydedilmedi (outputs.save_currents = none)', 'No surface currents were saved for this job (outputs.save_currents = none)'],
  ['Bu iş için akım kaydedilmemiş', 'No currents were saved for this job'],
  ['Uyarım {} için akım kaydedilmedi (mevcut: {})', 'No current was saved for excitation {} (available: {})'],
  ['Uyarım {} için akım yok', 'There is no current for excitation {}'],
  // analytic references
  ['Analitik modül (rka_py.analytic) yüklenemedi: {}', 'Could not load the analytic module (rka_py.analytic): {}'],
  ['theta_stop, theta_start değerinden küçük olamaz', 'theta_stop cannot be less than theta_start'],
  ['f_stop, f_start değerinden büyük olmalı', 'f_stop must be greater than f_start'],
  ['Çok fazla açı noktası ({}); en fazla {}', 'Too many angle points ({}); at most {}'],
  ['Mie hesaplanamadı: {}', 'The Mie series could not be computed: {}'],
];

const DATA: Rule[] = [
  // datasets, models, demo, export
  ['Dosya veri seti klasörlerinin dışında', 'The file is outside the dataset folders'],
  ['Dosya bulunamadı: {}', 'File not found: {}'],
  ['{} ({} dosya)', '{} ({} files)'],
  ['Shard okunamadı ({}): {}', 'Could not read the shard ({}): {}'],
  ['Model klasörü model klasörlerinin dışında ya da geçersiz', 'The model folder is invalid or outside the model folders'],
  ['surrogate paketi / PyTorch yüklü değil: {}', 'The surrogate package or PyTorch is not installed: {}'],
  ['model yüklenemedi ({}): {}', 'could not load the model ({}): {}'],
  ["tasarım bulunamadı (veya durumu 'ok' değil): {}", "design not found (or its status is not 'ok'): {}"],
  ['frekans indeksi {} geçersiz ({})', 'invalid frequency index {} ({})'],
  ['bilinmeyen parametre: {}', 'unknown parameter: {}'],
  ['parametreler sonlu sayılar olmalı', 'the parameters must be finite numbers'],
  ['ailede tasarım yok: taban ağ bulunamadı', 'the family has no designs: no base mesh found'],
  ['aile bulunamadı: {}', 'family not found: {}'],
  ["polarizasyon 'theta' ya da 'phi' olmalı: {}", "the polarization must be 'theta' or 'phi': {}"],
  ['frekans aile aralığının çok dışında: {} GHz', 'the frequency is far outside the range of the family: {} GHz'],
  ['CPU ({} iş parçacığı)', 'CPU ({} threads)'],
  ['Tahmin yapılamadı: {}', 'Prediction failed: {}'],
  ['Süre ölçümü için bir model seçin.', 'Select a model to measure the time.'],
  ['görüntü çok büyük ({} MB)', 'the image is too large ({} MB)'],
  ['PNG değil', 'not a PNG file'],
  ['yazılamadı: {}', 'could not write: {}'],
];

const TRAINING: Rule[] = [
  ['Veri seti klasörlerinin dışında: {}', 'Outside the dataset folders: {}'],
  ['Klasörde shard dosyası yok: {}', 'The folder has no shard files: {}'],
  ['En az bir shard dosyası seçin.', 'Select at least one shard file.'],
  ['Ayarlar geçersiz — {;}', 'Invalid settings — {;}'],
  ['Seçilen dosyalarda eğitim (train) bölümünde tasarım yok.', 'The selected files have no designs in the train split.'],
  ['Frekans sayısı bilinmiyor: ayrı tutulacak frekans seçilemez.', 'The number of frequencies is unknown: no frequency can be held out.'],
  ['Ayrı tutulan frekans indisi {} aralığında olmalı.', 'The index of a held-out frequency must be in {}.'],
  ['Tüm frekanslar eğitimden çıkarılamaz.', 'Not all frequencies can be held out from training.'],
  [
    "Colab çalışma zamanında GPU yok: Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (L4 / A100 / T4) seçip hücreyi yeniden çalıştırın. CPU ile yalnızca 'Hızlı' ön ayarı anlamlıdır.",
    "The Colab runtime has no GPU: choose Runtime → Change runtime type → GPU (L4 / A100 / T4) and run the cell again. On a CPU only the 'Quick' preset makes sense.",
  ],
  [
    'RKA_MODEL_DIRS tanımlı değil: eğitimler {} altına yazılır ve model listesinde görünmez.',
    'RKA_MODEL_DIRS is not set: runs are written to {} and do not appear in the model list.',
  ],
  ['Bir eğitim çalışırken donanım denemesi yapılamaz (ölçüm yanlış olur).', 'Hardware trials cannot run during a training run (the measurement would be wrong).'],
  ['Bir donanım denemesi zaten sürüyor.', 'A hardware trial is already running.'],
  ['Deneme bulunamadı', 'Trial not found'],
  ['deneme sonlandı', 'the trial ended'],
  ['GPU bulunamadı: cihaz olarak CPU seçin.', 'No GPU found: select CPU as the device.'],
  ['GPU bulunamadı.', 'No GPU found.'],
  ['Eğitim bulunamadı', 'Training run not found'],
  [
    "Eğitim süreci sonlandı (çalışma zamanı yeniden başlatılmış olabilir; ayrıntı train.log'da). 'Devam ettir' ile last.ckpt'den sürdürülebilir.",
    "The training process ended (the runtime may have restarted; see train.log). Use 'Resume' to continue from last.ckpt.",
  ],
  [
    "Ad yalnızca harf, rakam, '.', '_' ve '-' içerebilir (en çok 64 karakter).",
    "The name may contain only letters, digits, '.', '_' and '-' (at most 64 characters).",
  ],
  ["'{}' adlı bir eğitim klasörü zaten var.", "A training folder named '{}' already exists."],
  ['Zaten çalışan bir eğitim var ({}). Önce onu durdurun.', 'A training run is already active ({}). Stop it first.'],
  ['cihaz cpu ya da gpu olmalı', 'the device must be cpu or gpu'],
  ['Yalnızca arayüzden başlatılan eğitimler devam ettirilebilir.', 'Only runs started from this interface can be resumed.'],
  ['Bu eğitim zaten çalışıyor.', 'This run is already active.'],
  ['last.ckpt yok: bu eğitim baştan başlatılmalı.', 'There is no last.ckpt: this run must be started from scratch.'],
  ['Bu eğitim arayüzden başlatılmadı; buradan durdurulamaz.', 'This run was not started from this interface and cannot be stopped here.'],
  [
    'Yerel diskte yer yok: {} GiB kopyalanacak, {} GiB boş ({}). Daha az shard seçin ya da diskte yer açın.',
    'Not enough space on the local disk: {} GiB to copy, {} GiB free ({}). Select fewer shards or free up space.',
  ],
  ['Yerel diskte yer yok: {} GiB gerekli, {} GiB boş', 'Not enough space on the local disk: {} GiB needed, {} GiB free'],
  // auto-tuning: reasons, notes, trial progress (backend/app/autotune.py, autotune_worker.py)
  ['{} iş parçacığı: {}', '{} threads: {}'],
  ['RKA_TRAIN_THREADS={} ile sabitlendi', 'fixed by RKA_TRAIN_THREADS={}'],
  ['{} çekirdekten biri arayüz sunucusuna bırakıldı', 'one of the {} cores is left to the web server'],
  ['bf16 destekli GPU (Ampere ve sonrası)', 'GPU with bf16 support (Ampere or newer)'],
  ['GPU bf16 desteklemiyor (ör. T4): fp16 + dinamik kayıp ölçekleme', 'GPU without bf16 support (e.g. T4): fp16 + dynamic loss scaling'],
  ['fp32 matris çarpımları TF32 ile (Ampere+; diğerlerinde etkisiz)', 'fp32 matrix products use TF32 (Ampere+; no effect elsewhere)'],
  ['CPU ile eğitim (GPU bulunamadı)', 'training on the CPU (no GPU found)'],
  ['CPU ile eğitim', 'training on the CPU'],
  ['CPU: tam fp32', 'CPU: full fp32'],
  ["batch {}: GPU boş belleğinin %{}'i ({} GiB), deneme ile ölçüldü", 'batch {}: {}% of the free GPU memory ({} GiB), measured by trial'],
  [
    "batch {}: ön ayar (CPU'da büyük batch adımı yalnızca yavaşlatır), deneme ile ölçüldü",
    'batch {}: preset value (on a CPU a larger batch only slows down the step), measured by trial',
  ],
  ["batch {}: tahmini {} GiB, boş belleğin %{}'i (analitik tahmin ±2x)", 'batch {}: about {} GiB, {}% of the free memory (analytic estimate, ±2x)'],
  ["batch {}: CPU'da ön ayar korunur (tahmini {} GiB RAM)", 'batch {}: the preset value is kept on a CPU (about {} GiB RAM)'],
  ["batch {}: RAM'e sığması için küçültüldü", 'batch {}: reduced to fit in RAM'],
  [
    "Tahmine göre bellek çok dar: batch 1, akım parçası 8. 'Otomatik ayarla' ile ölçün.",
    "The estimate leaves very little memory: batch 1, current chunk 8. Measure it with 'Auto-tune'.",
  ],
  ['ön ayardaki değer', 'preset value'],
  ['bellek için {} → {} uyarım/öğe', '{} → {} excitations per item to save memory'],
  ['bellek için {} → {}', '{} → {} to save memory'],
  ['geri yayılımda yeniden hesaplama açık: bellek az, adım ~%{} yavaş', 'gradient checkpointing on: little memory, steps ~{}% slower'],
  ['kapalı: bellek yeterli, daha hızlı', 'off: enough memory, faster'],
  ['uyarım/öğe sayısını aşamaz', 'cannot exceed the excitations per item'],
  ['{} çekirdek ({} boş), RAM {} GiB boş → {} işçi', '{} cores ({} free), {} GiB RAM free → {} workers'],
  ['{} çekirdek: ayrı veri işçisi için yer yok (ana süreç okur)', '{} cores: no room for separate data workers (the main process reads)'],
  ['işçi başına {} batch önceden', '{} batches prefetched per worker'],
  ['işçi yok', 'no workers'],
  ["GPU'ya eşzamansız kopyalama", 'asynchronous copies to the GPU'],
  ['CPU eğitiminde çekirdekler hesaba ayrılır', 'when training on a CPU the cores are kept for the computation'],
  ['GPU yok', 'no GPU'],
  [
    "Tasarım bilgileri en çok ~{} GiB tutar (boş RAM {} GiB): sığmayanlar yerel diskten okunur, eğitim yavaşlayabilir.",
    'Design data take at most ~{} GiB (free RAM {} GiB): what does not fit is read from the local disk, training may slow down.',
  ],
  [
    "Öznitelik önbelleği RAM'de ~{} GiB tutabilir (boş {} GiB): daha az shard seçin.",
    'The feature cache may take ~{} GiB of RAM ({} GiB free): select fewer shards.',
  ],
  ["öznitelik önbelleği hızlı yerel diskte (Drive'da değil)", 'feature cache on the fast local disk (not on Drive)'],
  ['{} saat × {} adım/sn (ölçülen) × 0,8 (veri + doğrulama payı)', '{} h × {} steps/s (measured) × 0.8 (allowance for data + validation)'],
  ["Süre hedefinden adım sayısı için hız ölçülmeli: 'Otomatik ayarla'.", "The speed must be measured to turn the time budget into steps: 'Auto-tune'."],
  ["doğrulama (ve last.ckpt) her {} adımda ≈ {} dk'da bir", 'validation (and last.ckpt) every {} steps ≈ every {} min'],
  ["doğrulama (ve last.ckpt) her {} adımda ≈ {} sn'de bir", 'validation (and last.ckpt) every {} steps ≈ every {} s'],
  ["kısa eğitim: ısınma adımların %10'u", 'short run: warm-up is 10% of the steps'],
  ['Başlatılıyor…', 'Starting…'],
  ['GPU istendi ama PyTorch CUDA göremiyor.', 'A GPU was requested but PyTorch does not see CUDA.'],
  ["Seçilen shard'larda eğitim (train) tasarımı yok.", 'The selected shards have no designs in the train split.'],
  ['Veri hazırlanıyor: {} eğitim tasarımı (öznitelikler önbelleğe yazılır)', 'Preparing data: {} training designs (features are written to the cache)'],
  ['GPU {}: boş {} / {} GiB, hedef ≤ {} GiB', 'GPU {}: {} / {} GiB free, target ≤ {} GiB'],
  ['batch {} deneniyor (uyarım/öğe {}, parça {}, checkpoint açık)', 'trying batch {} ({} excitations per item, chunk {}, checkpointing on)'],
  ['batch {} deneniyor (uyarım/öğe {}, parça {}, checkpoint kapalı)', 'trying batch {} ({} excitations per item, chunk {}, checkpointing off)'],
  ['batch {}: bellek yetmedi → sınır', 'batch {}: out of memory → limit'],
  ['batch {}: tepe {} GiB → sınır', 'batch {}: peak {} GiB → limit'],
  ['batch {}: tepe {} GiB', 'batch {}: peak {} GiB'],
  ['En küçük ayarla bile GPU belleği yetmiyor.', 'Even the smallest setting does not fit in the GPU memory.'],
  ['checkpoint kapalı deneniyor (daha hızlı)', 'trying without checkpointing (faster)'],
  ['Adım süresi ölçülüyor (batch {})', 'Measuring the step time (batch {})'],
  ['Hız ölçümü başarısız (bellek).', 'The speed measurement failed (memory).'],
  ['Bitti: batch {}, {} adım/sn', 'Done: batch {}, {} steps/s'],
];

/** Sections, presets, validation and key help of the training config (backend/app/train_config.py). */
const CONFIG: Rule[] = [
  ['Genel', 'General'],
  ['Veri', 'Data'],
  ['Kayıp fonksiyonu', 'Loss function'],
  ['Eğitim', 'Training'],
  ['Metrikler', 'Metrics'],
  ['Hızlı (demo)', 'Quick (demo)'],
  ['Küçük model, birkaç dakika: eğrilerin nasıl aktığını göstermek için.', 'Small model, a few minutes: shows how the curves evolve.'],
  ['Standart (akım odaklı)', 'Standard (current-focused)'],
  [
    'Anchor omurga, loss.coef 3, öğe başına 8 katsayılı uyarım, EMA 0.999, en iyi kayıt val/coef_rel ile; {}',
    'Anchor backbone, loss.coef 3, 8 excitations with coefficients per item, EMA 0.999, best checkpoint by val/coef_rel; {}',
  ],
  ['Uzun', 'Long'],
  ['Standart ayarlar, daha uzun eğitim; {}', 'Standard settings, longer training; {}'],
  ['Sunum (PRIME, akım odaklı)', 'Presentation (PRIME, current-focused)'],
  [
    "surrogate/configs/sweeps/prime_akim.yaml: gpu24.yaml + akım odaklı ayarlar (loss.coef 3, 8 katsayılı uyarım, freq_terms 3, EMA 0.999, val/coef_rel); akim_query: AB-UPT sorgu çözücüsü (rastgele RWG'lerde noktasal akım kaybı); akim_abupt / akim_abupt_q: makaledeki AB-UPT mimarisi (16k rastgele çapa RWG, ViT-tiny, Lion, batch 1; _q: ayrıca 16k sorgu RWG'sinde kayıp).",
    'surrogate/configs/sweeps/prime_akim.yaml: gpu24.yaml + current-focused settings (loss.coef 3, 8 excitations with coefficients, freq_terms 3, EMA 0.999, val/coef_rel); akim_query: AB-UPT query decoder (pointwise current loss at random RWGs); akim_abupt / akim_abupt_q: the AB-UPT architecture of the paper (16k random anchor RWGs, ViT-tiny, Lion, batch 1; _q: also a loss at 16k query RWGs).',
  ],
  ['İHA (1 milyon bilinmeyen)', 'UAV (1 million unknowns)'],
  [
    'Her tasarımın kendi ağı olan İHA seti için. iha_8m: 8,1 milyon parametre, 32 bin çapa; iha_3m: 2,6 milyon parametre; iha_8m_16k: 16 bin çapa, daha hızlı adım. A100 önerilir.',
    'For the UAV set, in which every design has its own mesh. iha_8m: 8.1 million parameters, 32k anchors; iha_3m: 2.6 million parameters; iha_8m_16k: 16k anchors, faster steps. An A100 is recommended.',
  ],
  ['İHA hazır ayarı bu sürümde yok ({}).', 'The UAV preset is not part of this version ({}).'],
  ['Sunum hazır ayarı bu sürümde yok ({}).', 'The Presentation preset is not part of this version ({}).'],
  ["Sunum hazır ayarının '{}' değişkeni yok ({}).", "The Presentation preset has no variant '{}' ({})."],
  ['bilinmeyen hazır ayar: {}', 'unknown preset: {}'],
  // values
  ['train.max_steps: 0 olamaz (sınırsız için -1)', 'train.max_steps: cannot be 0 (-1 for unlimited)'],
  ['model.dim ({}) model.n_heads ({}) ile tam bölünmeli', 'model.dim ({}) must be divisible by model.n_heads ({})'],
  ['model.decoder query yalnız model.backbone anchor ile çalışır', 'model.decoder query works only with model.backbone anchor'],
  [
    'train.ff_every yalnız model.arch abupt ile kullanılır (diğer modeller her adımda uzak alanı hesaplar)',
    'train.ff_every is used only with model.arch abupt (the other models compute the far field at every step)',
  ],
  ["data.geo_radius: 'auto' ya da pozitif bir sayı olmalı", "data.geo_radius: must be 'auto' or a positive number"],
  ['train.monitor val/coef_rel için train.val_coef açık olmalı', 'train.monitor val/coef_rel requires train.val_coef to be on'],
  [
    'data.train_freq_indices: negatif olmayan tam sayılardan oluşan boş olmayan bir liste olmalı',
    'data.train_freq_indices: must be a non-empty list of non-negative integers',
  ],
  ['data.n_anchor: model.arch abupt için en az 1 çapa RWG gerekli', 'data.n_anchor: model.arch abupt needs at least 1 anchor RWG'],
  [
    'data.geo_supernodes data.geo_points değerinden büyük olamaz (süper düğümler geometri noktalarından seçilir)',
    'data.geo_supernodes cannot be greater than data.geo_points (the supernodes are chosen from the geometry points)',
  ],
  [
    'model.arch abupt: data.batch_size × (data.n_anchor + data.n_query) çok büyük — adım başına ~{} GiB ara bellek tahmini (sınır {} GiB)',
    'model.arch abupt: data.batch_size × (data.n_anchor + data.n_query) is too large — about {} GiB of activations per step (limit {} GiB)',
  ],
  ['batch, çapa ya da sorgu sayısını küçültün', 'reduce the batch size or the number of anchors or queries'],
  ['{} {} değerinden büyük olamaz', '{} cannot be greater than {}'],
  ['model.arch={} bu sürümde yok ({})', 'model.arch={} is not part of this version ({})'],
  ['train.trainer_kwargs: desteklenmeyen anahtar(lar): {} (izin verilen: {})', 'train.trainer_kwargs: unsupported key(s): {} (allowed: {})'],
  ['Model kurulamadı: {}', 'The model could not be built: {}'],
  ['{}: boş bırakılamaz', '{}: cannot be empty'],
  ['{}: evet/hayır (true/false) olmalı', '{}: must be true or false'],
  ['{}: tam sayı olmalı', '{}: must be an integer'],
  ['{}: sayı olmalı', '{}: must be a number'],
  ['{}: metin olmalı', '{}: must be a text'],
  ['{}: liste okunamadı', '{}: could not read the list'],
  ['{}: eşleme okunamadı', '{}: could not read the mapping'],
  ['{}: liste olmalı (ör. {})', '{}: must be a list (e.g. {})'],
  ['{}: eşleme olmalı (ör. {})', '{}: must be a mapping (e.g. {})'],
  ['{}: bilinmeyen ayar', '{}: unknown setting'],
  ['{}: şunlardan biri olmalı: {}', '{}: must be one of: {}'],
  ['{}: en az {} olmalı', '{}: must be at least {}'],
  ['{}: en çok {} olmalı', '{}: must be at most {}'],
  // key help
  ['çalışma adı (arayüzde eğitim adından gelir)', 'run name (taken from the name entered in the interface)'],
  ['çalışma klasörünün üst klasörü (model klasörü)', 'parent of the run folder (the model folder)'],
  ['rastgelelik tohumu (ağırlık başlatma, örnekleme)', 'random seed (weight initialization, sampling)'],
  ['adım başına (tasarım, frekans) öğesi sayısı', '(design, frequency) items per step'],
  ['kısmi etiket seçiminin tohumu', 'seed of the partial label selection'],
  ['eğitimde kullanılan bölümler', 'splits used for training'],
  ['doğrulama bölümleri', 'validation splits'],
  ["doğrulamaya ayrılan eğitim tasarımı oranı (shard'larda val yoksa)", 'fraction of the training designs used for validation (if the shards have no val split)'],
  ['öznitelik hazırlığında paralel süreç sayısı (boş = çekirdek − 1; 0 = sıralı)', 'parallel processes for feature preparation (empty = cores − 1; 0 = serial)'],
  ['test bölümleri (yalnız son değerlendirme)', 'test splits (final evaluation only)'],
  ['gövde genişliği (token gömme boyutu)', 'trunk width (token embedding size)'],
  ["dikkat başı sayısı (dim'i tam bölmeli)", 'attention heads (must divide dim)'],
  ['rastgele Fourier öznitelik boyutu', 'size of the random Fourier features'],
  ['uyarım başlığının gizli genişliği', 'hidden width of the excitation head'],
  ['uyarım başlığının katman sayısı', 'layers of the excitation head'],
  ['uyarım koşullama (FiLM) boyutu', 'size of the excitation conditioning (FiLM)'],
  ['xattn çözücüsünün baş sayısı', 'heads of the xattn decoder'],
  ['başlık karıştırma baş sayısı', 'heads of the head mixer'],
  ['başlık karıştırma dilim sayısı', 'slices of the head mixer'],
  ['σ (dB) kayıp ağırlığı', 'weight of the σ (dB) loss'],
  ['uzak alan F (karmaşık) kayıp ağırlığı', 'weight of the (complex) far field F loss'],
  ['RWG katsayısı (yüzey akımı) kayıp ağırlığı', 'weight of the RWG coefficient (surface current) loss'],
  ['burun sektörü ortalaması kayıp ağırlığı', 'weight of the nose sector mean loss'],
  ['lob ağırlığı (güçlü saçılma yönleri daha ağır)', 'lobe weight (directions of strong scattering count more)'],
  ['burun sektörünün yarı açısı (°)', 'half-angle of the nose sector (°)'],
  ['burun yönü θ (°)', 'nose direction θ (°)'],
  ['sıralama kaybı marjı (dB)', 'margin of the ranking loss (dB)'],
  ['sıralama kaybı sıcaklığı (dB)', 'temperature of the ranking loss (dB)'],
  ['gradyan normu kırpma', 'gradient norm clipping'],
  [
    "also write last.ckpt every N minutes of training, independent of validation ('Devam ettir' resumes from it; 0 = only at validation)",
    "also write last.ckpt every N minutes of training, independent of validation ('Resume' continues from it; 0 = only at validation)",
  ],
  ['kaç adımda bir metrik yazılır', 'steps between metric log entries'],
  ['en yüksek öğrenme oranı (AdamW)', 'peak learning rate (AdamW)'],
  ['en çok epoch (adım sınırı genelde önce gelir)', 'maximum epochs (the step limit usually comes first)'],
  ['eğitim adımı sayısı (-1: sınırsız)', 'training steps (-1: unlimited)'],
  ['öğrenme oranı ısınma adımları', 'learning rate warm-up steps'],
  ['ağırlık sönümü (AdamW / Lion)', 'weight decay (AdamW / Lion)'],
];

/** Generic endings, tried last. */
const GENERIC: Rule[] = [
  ['{} boş olamaz', '{} cannot be empty'],
  ['{} pozitif olmalı', '{} must be positive'],
  ['{} sonlu bir sayı olmalı', '{} must be a finite number'],
  ['{} bir tamsayı olmalı', '{} must be an integer'],
  ['{} bir sayı olmalı', '{} must be a number'],
  ['{} bir metin olmalı', '{} must be a text'],
  ['{} true/false olmalı', '{} must be true or false'],
  ['{} sonlu olmalı', '{} must be finite'],
  ['{}: {}', '{}: {}'],
];

const RANGE: Rule[] = [
  ['incidence_index 0..{} aralığında olmalı', 'incidence_index must be in 0..{}'],
  ['excitation 0..{} aralığında olmalı', 'excitation must be in 0..{}'],
  ['frequency_hz {} aralığında olmalı', 'frequency_hz must be in {}'],
  ['formulation.alpha {} aralığında olmalı', 'formulation.alpha must be in {}'],
  ['mlfma.digits {} aralığında olmalı', 'mlfma.digits must be in {}'],
  ['mlfma.leaf_box_wavelengths {} aralığında olmalı', 'mlfma.leaf_box_wavelengths must be in {}'],
  ['solver.restart {} aralığında olmalı', 'solver.restart must be in {}'],
  ['solver.tol {} aralığında olmalı', 'solver.tol must be in {}'],
  ['solver.max_iter {} aralığında olmalı', 'solver.max_iter must be in {}'],
];

export const BACKEND_RULES: readonly Rule[] = [...PROGRESS, ...GEOMETRY, ...JOBS, ...DATA, ...TRAINING, ...CONFIG, ...RANGE, ...GENERIC];

const HOLE = /\{(;|\d*)\}/g;
const exact = new Map<string, string>();
const patterns: { re: RegExp; lists: boolean[]; out: string }[] = [];
for (const [from, to] of BACKEND_RULES) {
  if (!/\{(;|\d*)\}/.test(from)) {
    exact.set(from, to);
    continue;
  }
  const lists = [...from.matchAll(HOLE)].map((m) => m[1] === ';');
  const body = from
    .split(/\{(?:;|\d*)\}/)
    .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
    .join('([\\s\\S]*?)');
  patterns.push({ re: new RegExp(`^${body}$`), lists, out: to });
}

const cache = new Map<string, string>();
const MAX_CACHE = 2000;

/** English version of a backend text; the text itself when no rule matches. */
export function translateBackend(text: string, depth = 0): string {
  const hit = exact.get(text) ?? cache.get(text);
  if (hit !== undefined) return hit;
  let out = text;
  if (depth < 5) {
    for (const p of patterns) {
      const m = p.re.exec(text);
      if (!m) continue;
      const parts = m
        .slice(1)
        .map((x, i) => (p.lists[i] ? x.split('; ').map((y) => translateBackend(y, depth + 1)).join('; ') : translateBackend(x, depth + 1)));
      let k = 0;
      out = p.out.replace(HOLE, (_, n: string) => parts[n && n !== ';' ? Number(n) : k++] ?? '');
      break;
    }
  }
  if (cache.size >= MAX_CACHE) cache.clear();
  cache.set(text, out);
  return out;
}
